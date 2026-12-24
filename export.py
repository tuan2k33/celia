"""YOLO26 weights + a background model -> one TensorRT engine laid out for nvinfer.
    python export.py weight/yolo26n.pt [--batch 4] [--size 384 640] [--boost 0.5] [--rate 5] [--form 5] [--cap 600] [--thr 25]
    -> weight/<name>-motion/ : model.onnx, model.engine, model.json, labels.txt
Inputs: `image` float32 [B,3,H,W] RGB 0..1, already letterboxed by nvinfer ("resize" of model.json can ask for stretched); `state` float32 [B,8,H/2,W/2], the memory of the camera in that row
(zeros at the start; the patched nvinfer of deepstream/ keeps one per camera). Outputs: `detections` [B,300,6] x1 y1 x2 y2 score class in network pixels,
`state_out`, `mask` float16 [B,1,H/2,W/2] (1 = differs from the background).
State channels: 0-2 background RGB, 3 its weight (inferences it has been seen for, at most `cap`), 4-6 candidate RGB, 7 candidate count.
A pixel that matches the background raises its weight; one that does not feeds the candidate, which replaces the background once its count passes that weight
(at the start the weight is 0, so the first frame is the background). When most of the frame stops matching at once, the weights drop to `form`.
A box whose centre is on the mask gets `boost` added to the logit of its score: on blurred or small video a moving object is pushed over the threshold.
--rate is how often nvinfer runs the engine per camera, per second (fps / (interval + 1)); --form and --cap are seconds.
--plain leaves the background out: weight/<name>/, the same `image` and `detections`, no state, so no rate.
    python export.py classifier.onnx --classifier labels.txt [--name NAME] [--batch 16] [--color bgr] [--scale 1] [--offsets 0 0 0]
    -> weight/<name>/ : the same, for a second model. The ONNX takes one float32 image [B,3,H,W] and every output is probabilities [B,n]; line i of
labels.txt names the n values of output i, separated by ';'. A pair `no_<x>;<x>` is the attribute <x> with its probability, anything else a choice.
    python export.py weight/dfine_n_coco.pt --dfine [--batch 4] [--size 640 640] [--name NAME] [--resize stretch] [--queries 300] [--layers 3] [--pixel-anchors] [--relu]
    -> weight/dfine-n/ : the same as --plain but for frames stretched to --size, as D-FINE was trained ("resize" of model.json), from D-FINE-seg detection weights (downloaded when missing). Needs a venv with `dfine-seg`, not ultralytics.
The network is FP16 but for the encoder's first FPN block, where TensorRT 11.5 built engines that give NaN at batch 1; the boxes, scores and classes of `detections` are put together in FP32. The engine is run once at batch 1 and at --batch, and
removed if it gives NaN or inf. --queries is also the rows of `detections`."""
import argparse, json, math, subprocess, sys
from pathlib import Path

import numpy as np, onnx, torch
import torch.nn.functional as F
from onnx import TensorProto as T, helper as h, numpy_helper as nh

POOL = 2
ALPHA = 0.05  # a matched background pixel moves at least this far towards the frame per update, so it follows slow light changes however old it is
FLOOD = 0.5


class Background(torch.nn.Module):
    def __init__(self, form, cap, thr):
        super().__init__()
        self.form, self.cap, self.thr = float(form), float(cap), float(thr)

    def forward(self, image, state):
        x = F.avg_pool2d(image * 255, POOL)
        bg, w, cand, cnt = state[:, 0:3], state[:, 3:4], state[:, 4:7], state[:, 7:8]
        hit = ((x - bg).abs().amax(1, keepdim=True) < self.thr) & (w > 0)
        hit_c = ((x - cand).abs().amax(1, keepdim=True) < self.thr) & (cnt > 0)

        flood = (~hit).float().mean((1, 2, 3), keepdim=True) > FLOOD  # most of the frame changed at once: the light, not objects, so the background is re-formed
        w = torch.where(flood, w.clamp(max=self.form), w)
        w1 = torch.where(hit, (w + 1).clamp(max=self.cap), w)
        bg1 = torch.where(hit, bg + (x - bg) * (1 / w1.clamp(min=1)).clamp(min=ALPHA), bg)
        new = ~hit & ~hit_c & (cnt <= 1)  # the candidate loses a count each time something else shows and is replaced at zero: what is there most of the time wins, even on a busy path
        cnt1 = torch.where(hit_c & ~hit, cnt + 1, torch.where(new, torch.ones_like(cnt), (cnt - 1).clamp(min=0)))
        cand1 = torch.where(hit_c & ~hit, cand + (x - cand) / cnt1, torch.where(new, x, cand))
        swap = cnt1 > w1  # the candidate has been there longer than the background: they trade places, the old background stays remembered as the candidate
        out = torch.cat([torch.where(swap, cand1, bg1), torch.where(swap, cnt1, w1), torch.where(swap, bg1, cand1), torch.where(swap, w1, cnt1)], 1)

        m = (~hit).float()
        m = -F.max_pool2d(-m, 3, 1, 1)  # drop specks
        m = F.max_pool2d(m, 5, 1, 2)
        return out, m


def fuse(det_onnx, path, size, form, cap, thr, boost):
    det = onnx.load(det_onnx)
    g, (H, W) = det.graph, size
    torch.onnx.export(Background(form, cap, thr), (torch.zeros(1, 3, H, W), torch.zeros(1, 8, H // POOL, W // POOL)), str(path), dynamo=False,
                      opset_version=det.opset_import[0].version, input_names=["image", "state"], output_names=["state_out", "maskf"],
                      dynamic_axes={"image": {0: "B"}, "state": {0: "B"}, "state_out": {0: "B"}, "maskf": {0: "B"}})
    bg = onnx.load(path)
    keep = {"image", "state", "state_out", "maskf"}
    name = lambda n: n if n in keep or not n else "bg/" + n
    for n in bg.graph.node:
        n.name = name(n.name)
        n.input[:], n.output[:] = [name(i) for i in n.input], [name(o) for o in n.output]
    for i in bg.graph.initializer:
        i.name = name(i.name)

    def c(n, v, t=np.float32):
        g.initializer.append(nh.from_array(np.array(v, t), n))
        return n

    n = h.make_node
    two, four, five, six = (c(f"mo_{k}", [k], np.int64) for k in (2, 4, 5, 6))
    zero, ax, out, yolo_in = c("mo_0", [0], np.int64), c("mo_ax", [2], np.int64), g.output[0].name, g.input[0].name
    nodes = [n("Cast", ["image"], [yolo_in], to=T.FLOAT16)] + list(g.node) + list(bg.graph.node) + [
        n("Slice", [out, zero, two, ax], ["mo_p1"]), n("Slice", [out, two, four, ax], ["mo_p2"]), n("Slice", [out, zero, four, ax], ["mo_box"]),
        n("Slice", [out, four, five, ax], ["mo_conf"]), n("Slice", [out, five, six, ax], ["mo_cls"]),
        n("Add", ["mo_p1", "mo_p2"], ["mo_sum"]), n("Mul", ["mo_sum", c("mo_norm", [1 / W, 1 / H])], ["mo_n2"]),  # box centre x y, as 0..2 across the frame
        n("Sub", ["mo_n2", c("mo_one", 1.0)], ["mo_g"]), n("Unsqueeze", ["mo_g", ax], ["mo_grid"]),
        n("GridSample", ["maskf", "mo_grid"], ["mo_s"], mode="nearest", padding_mode="zeros", align_corners=0),
        n("Reshape", ["mo_s", c("mo_shape", [0, -1, 1], np.int64)], ["mo_fg"]),
        # sigmoid(logit(s) + boost) = s k / (1 + s (k - 1)) with k = e^boost
        n("Mul", ["mo_fg", c("mo_k", math.exp(boost) - 1)], ["mo_k1"]), n("Add", ["mo_k1", "mo_one"], ["mo_kk"]),
        n("Mul", ["mo_conf", "mo_kk"], ["mo_num"]), n("Mul", ["mo_conf", "mo_k1"], ["mo_d"]), n("Add", ["mo_d", "mo_one"], ["mo_den"]),
        n("Div", ["mo_num", "mo_den"], ["mo_new"]), n("Concat", ["mo_box", "mo_new", "mo_cls"], ["detections"], axis=2),
        n("Cast", ["maskf"], ["mask"], to=T.FLOAT16)]  # a cast, not maskf itself: TensorRT 11.4 returns a wrong tensor when an output is also read inside the graph
    del g.node[:], g.input[:], g.output[:]
    g.node.extend(nodes)
    g.initializer.extend(bg.graph.initializer)
    g.input.extend([h.make_tensor_value_info("image", T.FLOAT, ["B", 3, H, W]), h.make_tensor_value_info("state", T.FLOAT, ["B", 8, H // POOL, W // POOL])])
    g.output.extend([h.make_tensor_value_info("detections", T.FLOAT, ["B", 300, 6]), h.make_tensor_value_info("state_out", T.FLOAT, ["B", 8, H // POOL, W // POOL]),
                     h.make_tensor_value_info("mask", T.FLOAT16, ["B", 1, H // POOL, W // POOL])])
    onnx.save(det, path)


def plain(det_onnx, path, size):
    det = onnx.load(det_onnx)
    g = det.graph
    yolo_in, out = g.input[0].name, g.output[0].name
    nodes = [h.make_node("Cast", ["image"], [yolo_in], to=T.FLOAT16)] + list(g.node) + [h.make_node("Identity", [out], ["detections"])]
    del g.node[:], g.input[:], g.output[:]
    g.node.extend(nodes)
    g.input.extend([h.make_tensor_value_info("image", T.FLOAT, ["B", 3, *size])])
    g.output.extend([h.make_tensor_value_info("detections", T.FLOAT, ["B", 300, 6])])
    onnx.save(det, path)


def half(src, dst):
    """every float32 tensor of the graph becomes float16, except what ONNX only takes as float32 (the scales of a Resize, the thresholds of an NMS)
    and whatever those are computed from; float32 is kept at the input and the outputs"""
    model = onnx.load(src)
    g = model.graph
    made = {o: n for n in g.node for o in n.output}
    at = {"Resize": (2,), "Upsample": (1,), "NonMaxSuppression": (3, 4)}
    full, todo = set(), [n.input[i] for n in g.node for i in at.get(n.op_type, ()) if i < len(n.input)]
    while todo:
        name = todo.pop()
        if name and name not in full:
            full.add(name)
            if name in made and made[name].op_type not in ("Shape", "Size"):
                todo += made[name].input
    for t in list(g.initializer) + [a.t for n in g.node if not full & set(n.output) for a in n.attribute if a.name == "value"]:
        if t.data_type == T.FLOAT and t.name not in full:
            t.CopyFrom(nh.from_array(nh.to_array(t).astype(np.float16), t.name))
    for n in g.node:
        for a in n.attribute:
            if n.op_type == "Cast" and a.name == "to" and a.i == T.FLOAT and not full & set(n.output):
                a.i = T.FLOAT16
    weights = {t.name for t in g.initializer}
    image, = [i for i in g.input if i.name not in weights]
    inner = "image_fp16"
    for n in g.node:
        n.input[:] = [inner if i == image.name else i for i in n.input]
    nodes = [h.make_node("Cast", [image.name], [inner], to=T.FLOAT16)] + list(g.node)
    outputs = []
    for o in g.output:
        for n in nodes:
            n.input[:] = [o.name + "_fp16" if i == o.name else i for i in n.input]
            n.output[:] = [o.name + "_fp16" if i == o.name else i for i in n.output]
        nodes.append(h.make_node("Cast", [o.name + "_fp16"], [o.name], to=T.FLOAT))
        outputs.append(h.make_tensor_value_info(o.name, T.FLOAT, ["B", *[d.dim_value for d in o.type.tensor_type.shape.dim[1:]]]))
    size = [d.dim_value for d in image.type.tensor_type.shape.dim[1:]]
    keep = [h.make_tensor_value_info(image.name, T.FLOAT, ["B", *size])]
    del g.node[:], g.input[:], g.output[:], g.value_info[:]
    g.node.extend(nodes)
    g.input.extend(keep)
    g.output.extend(outputs)
    onnx.save(model, dst)
    return image.name, size, len(outputs)


def keep_fp32(path, prefix):
    """casts the nodes named `prefix...` of an FP16 graph back to float32"""
    model = onnx.load(path)
    g = model.graph
    inside = [n for n in g.node if n.name.startswith(prefix)]
    assert inside, f"no node named {prefix}..."
    made = {o for n in inside for o in n.output}
    weights = {t.name: t for t in g.initializer}
    weights.update({n.output[0]: a.t for n in g.node if n.op_type == "Constant" for a in n.attribute if a.name == "value"})
    enter, leave = {}, {}
    for n in inside:
        for i, x in enumerate(n.input):
            if x in weights:
                if weights[x].data_type == T.FLOAT16:
                    weights[x].CopyFrom(nh.from_array(nh.to_array(weights[x]).astype(np.float32), weights[x].name))
            elif x and x not in made:
                n.input[i] = enter.setdefault(x, x + "/fp32")
    for n in g.node:
        if not n.name.startswith(prefix):
            for i, x in enumerate(n.input):
                if x in made:
                    n.input[i] = leave.setdefault(x, x + "/fp16")
    nodes = []
    for n in g.node:
        if n.name == inside[0].name:
            nodes += [h.make_node("Cast", [x], [y], name=y, to=T.FLOAT) for x, y in enter.items()]
        nodes.append(n)
        nodes += [h.make_node("Cast", [o], [leave[o]], name=leave[o], to=T.FLOAT16) for o in n.output if o in leave]
    del g.node[:], g.value_info[:]
    g.node.extend(nodes)
    onnx.save(model, path)


class Raw(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        out = self.model(image)
        return out["pred_logits"], out["pred_boxes"]


class Detections(torch.nn.Module):
    def __init__(self, post, size):
        super().__init__()
        self.post, self.size = post, size

    def forward(self, logits, boxes):
        cls, box, score = self.post({"pred_logits": logits, "pred_boxes": boxes}, *self.size)
        return torch.cat([box, score.unsqueeze(2), cls.unsqueeze(2).float()], 2)


def chain(first, second, prefix):
    """appends `second`, whose inputs are outputs of `first` by name; every other name of `second` gets `prefix`"""
    keep = {t.name for t in (*second.graph.input, *second.graph.output)}
    name = lambda n: n if n in keep or not n else prefix + n
    for n in second.graph.node:
        n.name = name(n.name)
        n.input[:], n.output[:] = [name(i) for i in n.input], [name(o) for o in n.output]
    for i in second.graph.initializer:
        i.name = name(i.name)
    first.graph.node.extend(second.graph.node)
    first.graph.initializer.extend(second.graph.initializer)
    del first.graph.output[:]
    first.graph.output.extend(second.graph.output)
    return first


def network_size(size, dfine):
    """D-FINE was trained at 640x640; the YOLO models here take 16:9 frames at 384x640"""
    return size or ((640, 640) if dfine else (384, 640))


def size_anchors(decoder, size, trained=640):
    """the decoder's anchors are fractions of the input: give them the pixels they had at the trained size"""
    anchors = decoder.anchors.sigmoid()
    anchors[..., 2:] *= anchors.new_tensor([trained / size[1], trained / size[0]])
    decoder.valid_mask.copy_(((anchors > decoder.eps) & (anchors < 1 - decoder.eps)).all(-1, keepdim=True))
    decoder.anchors.copy_(torch.where(decoder.valid_mask, torch.logit(anchors), torch.inf))


def rectify(network):
    """The backbone's `s * relu(x) + b` become a plain relu: s goes into the batch norm before it, b into the next convolutions (the same but at the borders)"""
    def absorb(conv, norm, offset):
        seen = offset.view(conv.groups, -1).repeat_interleave(conv.out_channels // conv.groups, 0)
        norm.bias += (conv.weight.sum((2, 3)) * seen).sum(1) * norm.weight / (norm.running_var + norm.eps).sqrt()

    def take(m, offset):
        absorb(m.conv, m.bn, offset)
        low = torch.zeros_like(m.bn.bias)
        if not isinstance(m.lab, torch.nn.Identity):
            assert m.lab.scale > 0, "a negative scale cannot go through relu"
            m.bn.weight *= m.lab.scale
            m.bn.bias *= m.lab.scale
            low += m.lab.bias
            m.lab = torch.nn.Identity()
        return low

    backbone, outs = network.backbone, []
    stem = backbone.stem
    first = take(stem.stem1, offset=stem.stem1.conv.weight.new_zeros(3))
    offset = torch.cat([first, take(stem.stem2b, take(stem.stem2a, first))])
    offset = take(stem.stem4, take(stem.stem3, offset))
    for stage in backbone.stages:
        if not isinstance(stage.downsample, torch.nn.Identity):
            offset = take(stage.downsample, offset)
        for block in stage.blocks:
            seen = [offset]
            for layer in block.layers:
                seen.append(take(layer.conv2, take(layer.conv1, seen[-1])) if hasattr(layer, "conv1") else take(layer, seen[-1]))
            new = take(block.aggregation[1], take(block.aggregation[0], torch.cat(seen)))
            offset = new + offset if block.residual else new
        outs.append(offset)
    for proj, i in zip(network.encoder.input_proj, backbone.return_idx):
        absorb(proj.conv, proj.norm, outs[i])


def dfine(a):
    from dfine_seg.api.ckpt import load_and_describe
    from dfine_seg.api.coco_names import COCO_NAMES
    from dfine_seg.dl.export import DFINEPostProcessor, prepare_model
    from dfine_seg.model.utils import ensure_pretrained

    weights = Path(ensure_pretrained(a.weights))
    state, spec = load_and_describe(weights)
    assert spec["task"] in ("detect", "segment"), f"{weights}: a {spec['task']} checkpoint, not a detector"
    spec.update(task="detect", img_size=tuple(a.size))
    classes = spec["num_classes"]
    names = spec["names"] or (COCO_NAMES if classes == len(COCO_NAMES) else None)
    assert names, f"{weights}: no class names in the checkpoint for its {classes} classes"
    out = weights.parent / (a.name or f"dfine-{spec['model_name']}")
    out.mkdir(parents=True, exist_ok=True)

    network = prepare_model(spec, state, "cuda")
    if a.relu:
        with torch.no_grad():
            rectify(network)
    decoder = network.decoder
    layers = a.layers or decoder.decoder.eval_idx + 1
    assert 1 <= layers <= decoder.decoder.eval_idx + 1, f"--layers: 1 to {decoder.decoder.eval_idx + 1}"
    decoder.decoder.eval_idx = layers - 1
    decoder.num_queries = a.queries
    if a.pixel_anchors:
        size_anchors(decoder, a.size)
    model = Raw(network).eval()
    post = Detections(DFINEPostProcessor(classes, a.queries), tuple(a.size))
    path, tail, batch = out / "model.onnx", out / "post.onnx", {0: "B"}
    image = torch.zeros(2, 3, *a.size, device="cuda")
    with torch.no_grad():
        torch.onnx.export(model, (image,), str(path), dynamo=False, opset_version=19, input_names=["image"], output_names=["logits", "boxes"],
                          dynamic_axes={n: batch for n in ("image", "logits", "boxes")})
        torch.onnx.export(post, model(image), str(tail), dynamo=False, opset_version=19, input_names=["logits", "boxes"], output_names=["detections"],
                          dynamic_axes={n: batch for n in ("logits", "boxes", "detections")})
    half(path, path)
    keep_fp32(path, "/model/encoder/fpn_blocks.0/")
    det = chain(onnx.load(path), onnx.load(tail), "post/")
    tail.unlink()
    del det.graph.output[:]
    det.graph.output.append(h.make_tensor_value_info("detections", T.FLOAT, ["B", post.post.num_top_queries, 6]))
    assert not any(n.op_type == "GridSample" for n in det.graph.node), "TensorRT mis-executes GridSample here (NVIDIA/TensorRT#4813)"
    onnx.checker.check_model(det)
    onnx.save(det, path)

    n = a.batch or 4
    (out / "model.json").write_text(json.dumps({"batch": n, "size": list(a.size), "parser": "NvDsInferParseYolo", "resize": a.resize}))
    (out / "labels.txt").write_text("\n".join(names[i] for i in range(classes)) + "\n")
    shapes = lambda b: f"image:{b}x3x{a.size[0]}x{a.size[1]}"
    engine(out, shapes, n)
    finite(out, [shapes(b) for b in sorted({1, n})])


def finite(path, shapes):
    """TensorRT can build an FP16 engine that gives NaN at one batch size only, so both ends are run once"""
    for batch in shapes:
        r = subprocess.run(["trtexec", f"--loadEngine={path / 'model.engine'}", f"--shapes={batch}", "--iterations=1", "--warmUp=0", "--duration=0",
                            f"--exportOutput={path / 'output.json'}"], capture_output=True, text=True)
        assert r.returncode == 0, "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "[E]" in l)
        text = (path / "output.json").read_text()
        (path / "output.json").unlink()
        if "nan" in text or "inf" in text:
            (path / "model.engine").unlink()
            sys.exit(f"the engine gives NaN or inf with {batch}: removed, try another --size")


def engine(path, shapes, batch):
    r = subprocess.run(["trtexec", f"--onnx={path / 'model.onnx'}", f"--saveEngine={path / 'model.engine'}", f"--minShapes={shapes(1)}", f"--optShapes={shapes(batch)}",
                        f"--maxShapes={shapes(batch)}"], capture_output=True, text=True)
    assert r.returncode == 0, "\n".join(l for l in (r.stdout + r.stderr).splitlines() if "[E]" in l)
    print("\n".join(l.split("] ", 2)[-1] for l in r.stdout.splitlines() if "] Latency:" in l))
    print(f"engine: {path / 'model.engine'}")


def classifier(a):
    out = Path(a.out or "weight") / (a.name or Path(a.weights).stem)
    out.mkdir(parents=True, exist_ok=True)
    labels = [line.strip() for line in Path(a.classifier).read_text(encoding="utf-8").splitlines() if line.strip()]
    name, (c, height, width), outputs = half(a.weights, out / "model.onnx")
    assert len(labels) == outputs, f"{a.classifier}: {len(labels)} lines for {outputs} outputs"
    batch = a.batch or 16
    meta = {"batch": batch, "size": [height, width], "attributes": [l.split(";") for l in labels], "input": name, "color": a.color, "scale": a.scale, "offsets": a.offsets}
    (out / "model.json").write_text(json.dumps(meta))
    (out / "labels.txt").write_text("\n".join(labels) + "\n")
    engine(out, lambda b: f"{name}:{b}x{c}x{height}x{width}", batch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--batch", type=int, help="the most cameras (a detector, 4) or objects (a classifier, 16) per call")
    ap.add_argument("--classifier", metavar="LABELS")
    ap.add_argument("--name")
    ap.add_argument("--dfine", action="store_true", help="D-FINE-seg detection weights")
    ap.add_argument("--resize", choices=["stretch", "letterbox"], default="stretch", help="D-FINE: how nvinfer fits a frame into --size (model.json)")
    ap.add_argument("--queries", type=int, default=300, help="D-FINE: boxes the decoder works on, and rows of `detections`")
    ap.add_argument("--layers", type=int, help="D-FINE: decoder layers kept (all of them)")
    ap.add_argument("--pixel-anchors", action="store_true", help="D-FINE: anchors as large in pixels as at the trained 640, for other sizes")
    ap.add_argument("--relu", action="store_true", help="D-FINE: a plain relu in the backbone, faster and a little different at the borders")
    ap.add_argument("--out", help="folder to hold weight/<name>/ of a classifier")
    ap.add_argument("--color", choices=["rgb", "bgr"], default="rgb")
    ap.add_argument("--scale", type=float, default=1)
    ap.add_argument("--offsets", type=float, nargs=3)
    ap.add_argument("--size", type=int, nargs=2, help="network height width, multiples of 32 (384 640; D-FINE: 640 640)")
    ap.add_argument("--boost", type=float, default=0.5, help="added to the logit of the score of a box whose centre is on the mask")
    ap.add_argument("--rate", type=float, default=5, help="inferences per camera per second")
    ap.add_argument("--form", type=float, default=5, help="seconds the background takes to re-form after most of the frame changes at once (lights on or off)")
    ap.add_argument("--cap", type=float, default=600, help="seconds: the most weight a background can gather, so the longest a still object stays an object")
    ap.add_argument("--thr", type=float, default=25, help="a pixel matches when no channel differs by more than this (0..255)")
    ap.add_argument("--plain", action="store_true", help="the detector alone, without the background")
    a = ap.parse_args()
    a.size = network_size(a.size, a.dfine)
    if a.classifier:
        sys.exit(classifier(a))
    if a.dfine:
        sys.exit(dfine(a))
    from ultralytics import YOLO

    a.batch = a.batch or 4
    model = YOLO(a.weights)
    out = Path(a.weights).parent / (Path(a.weights).stem + ("" if a.plain else "-motion"))
    out.mkdir(parents=True, exist_ok=True)
    det = model.export(format="onnx", imgsz=tuple(a.size), nms=False, max_det=300, half=True, dynamic=True, device=0)
    if a.plain:
        plain(det, out / "model.onnx", a.size)
        meta = {"batch": a.batch, "size": list(a.size), "parser": "NvDsInferParseYolo"}
    else:
        fuse(det, out / "model.onnx", a.size, *(max(1, round(s * a.rate)) for s in (a.form, a.cap)), a.thr, a.boost)
        meta = {"batch": a.batch, "size": list(a.size), "rate": a.rate, "boost": a.boost}
    (out / "model.json").write_text(json.dumps(meta))
    (out / "labels.txt").write_text("\n".join(model.names[i] for i in range(len(model.names))) + "\n")
    shapes = lambda b: f"image:{b}x3x{a.size[0]}x{a.size[1]}" + ("" if a.plain else f",state:{b}x8x{a.size[0] // POOL}x{a.size[1] // POOL}")
    engine(out, shapes, a.batch)
