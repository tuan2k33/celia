"""Second models and fixed objects, without DeepStream: which pad feeds which model with which classes, the configs of nvdspreprocess and
nvinfer for one model, and attributes from classifier results."""
import json

COLORS = {"rgb": 0, "bgr": 1}
FIXED_ID = 2 ** 63


def second_models(root, cameras, labels):
    """-> class names of the objects (the detector's, then those only fixed objects have), one entry per second model"""
    classes = labels + sorted({f["class"] for c in cameras for f in c.fixed.values()} - set(labels))
    names = sorted({a["model"] for c in cameras for a in c.attributes})
    models = []
    for k, name in enumerate(names):
        meta = json.loads((root / "weight" / name / "model.json").read_text(encoding="utf-8"))
        meta = {key: meta[key] for key in ("batch", "size", "attributes", "input", "color", "scale", "offsets")}
        if meta["color"] not in COLORS:
            raise ValueError(f"weight/{name}: color must be rgb or bgr")
        groups = {}
        for pad, cam in enumerate(cameras):
            ids = {classes.index(c) for a in cam.attributes if a["model"] == name for c in a["on"] if c in classes}
            if ids:
                groups.setdefault(tuple(sorted(ids)), []).append(pad)
        if groups:
            models.append({"name": name, "folder": root / "weight" / name, "meta": meta, "gie": 2 + k,
                           "native": len(groups) == 1 and len(next(iter(groups.values()))) == len(cameras),
                           "groups": [(pads, list(ids)) for ids, pads in groups.items()]})
    return classes, models


def preprocess_config(model, width, height, library):
    meta, join = model["meta"], lambda values: ";".join(map(str, values))
    h, w = meta["size"]
    text = f"""[property]
enable=1
target-unique-ids={model['gie']}
operate-on-gie-id=1
unique-id={model['gie'] + 10}
gpu-id=0
network-input-order=0
process-on-frame=0
maintain-aspect-ratio=0
processing-width={w}
processing-height={h}
network-input-shape={meta['batch']};3;{h};{w}
network-color-format={COLORS[meta['color']]}
tensor-data-type=0
tensor-name={meta['input']}
scaling-buf-pool-size=6
tensor-buf-pool-size=6
scaling-pool-memory-type=0
scaling-pool-compute-hw=1
scaling-filter=1
custom-lib-path={library}
custom-tensor-preparation-function=CustomTensorPreparation

[user-configs]
pixel-normalization-factor={meta['scale']}
"""
    if meta["offsets"]:
        text += f"offsets={join(meta['offsets'])}\n"
    for i, (pads, ids) in enumerate(model["groups"]):
        rois = "".join(f"roi-params-src-{pad}=0;0;{width};{height}\n" for pad in pads)
        text += f"""
[group-{i}]
src-ids={join(pads)}
operate-on-class-ids={join(ids)}
custom-input-transformation-function=CustomAsyncTransformation
process-on-all-objects=1
input-object-min-width=16
input-object-min-height=16
{rois}"""
    return text


def classifier_config(model, fps):
    """A native model (every camera, the same classes) is fed by nvinfer's own crop, which classifies a track again only every half second
    or once it has grown, and puts the last result on the frames between; else nvdspreprocess feeds it every object of every frame."""
    meta = model["meta"]
    h, w = meta["size"]
    text = f"""[property]
gpu-id=0
model-engine-file={model['folder'] / 'model.engine'}
labelfile-path={model['folder'] / 'labels.txt'}
batch-size={meta['batch']}
infer-dims=3;{h};{w}
network-type=1
process-mode=2
gie-unique-id={model['gie']}
operate-on-gie-id=1
classifier-type={model['name']}
classifier-threshold=0
"""
    if model["native"]:
        text += f"""operate-on-class-ids={';'.join(map(str, model['groups'][0][1]))}
secondary-reinfer-interval={max(round(fps / 2) - 1, 0)}
input-object-min-width=16
input-object-min-height=16
scaling-filter=1
net-scale-factor={meta['scale']}
model-color-format={COLORS[meta['color']]}
"""
        if meta["offsets"]:
            text += f"offsets={';'.join(map(str, meta['offsets']))}\n"
    return text


def attributes(outputs, label_id, class_id, prob):
    """label_id: index of the output, class_id: its winning label, prob: that label's probability"""
    labels = outputs[label_id]
    if len(labels) == 2 and labels[0] == f"no_{labels[1]}":
        return {labels[1]: round(prob if class_id == 1 else 1 - prob, 3)}
    return {labels[class_id]: round(prob, 3)}


def fixed_tracks(camera, attrs):
    """the fixed objects of a camera as tracks, ids -1, -2, ... in config order; attrs: {index: {name: p}} read by the second models"""
    return [(-i - 1, f["class"], 1.0, tuple(f["box"]), *([attrs[i]] if i in attrs else [])) for i, f in enumerate(camera.fixed.values())]
