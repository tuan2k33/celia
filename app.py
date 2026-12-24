"""RTSP cameras -> one nvinfer (the YOLO + background engine of export.py, a background per camera) -> NvSORT -> nvdsanalytics lines and zones -> annotated video.
    source deepstream/env.sh && .venv/bin/python app.py [config.txt] [--masks DIR] [--live PORT]
The video goes to an H264 mp4, or with --live PORT as MJPEG on tcp://127.0.0.1:PORT (web.py relays it to the browser and starts this script itself).
[model] conf, [count] classes and the [camN] lines and zones are re-read while running (the counts start again from zero); the rest is read at the start.
output/status.json is rewritten every second: frames per second, objects and counts per camera, and the elements of the pipeline.
--masks DIR saves each camera's foreground mask as a PNG every 5 seconds (the check that every camera has kept its own background)."""
import argparse, configparser, json, math, os, signal, threading, time
from pathlib import Path

from pyservicemaker import BatchMetadataOperator, Pipeline, Probe

from celia.feed import resize_config

HERE = Path(__file__).resolve().parent
TRACKER_LIB = os.environ["DS_ROOT"] + "/lib/libnvds_nvmultiobjecttracker.so"
ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(HERE / "config.txt"))
ap.add_argument("--masks")
ap.add_argument("--live", type=int)
a = ap.parse_args()


def read_config():
    """-> cfg, urls (every slot), cams (the slots that are plugged in: batch pad p carries camera cams[p]), live (what can change while running)"""
    cfg = configparser.ConfigParser(inline_comment_prefixes="#")
    cfg.read(a.config)
    urls = cfg.get("sources", "urls").split()
    cams = [i for i in range(len(urls)) if cfg.getboolean(f"cam{i}", "enabled", fallback=True)]
    shapes = lambda kind: {i: {k[5:]: [float(v) for v in cfg[f"cam{i}"][k].split(",")] for k in cfg[f"cam{i}"] if k.startswith(kind + ".")} for i in cams if cfg.has_section(f"cam{i}")}
    classes = [c.strip() for c in cfg.get("count", "classes", fallback="").split(",") if c.strip()]
    return cfg, urls, cams, {"conf": cfg.getfloat("model", "conf"), "classes": classes, "lines": shapes("line"), "zones": shapes("zone")}


cfg, urls, cams, live = read_config()
model = HERE / cfg.get("model", "dir")
names = (model / "labels.txt").read_text().split("\n")[:-1]
meta = json.loads((model / "model.json").read_text())
assert 0 < len(cams) <= meta["batch"], f"{len(cams)} cameras plugged in, the engine takes 1 to {meta['batch']} (export.py --batch)"
width, height, interval = cfg.getint("pipeline", "width"), cfg.getint("pipeline", "height"), cfg.getint("pipeline", "infer_interval")
run_seconds = 0 if a.live else cfg.getint("pipeline", "run_seconds", fallback=0)
out = HERE / (cfg.get("pipeline", "output_file", fallback="") or f"output/{time.strftime('%Y%m%d_%H%M%S')}.mp4")
out.parent.mkdir(parents=True, exist_ok=True)
INFER, ANALYTICS, CONF, STATUS = (HERE / "output" / n for n in ("config_infer.txt", "config_analytics.txt", "conf.txt", "status.json"))
os.environ["CELIA_CONF_FILE"] = str(CONF)  # read by the parser (deepstream/nvdsparse_yolo.cpp): the threshold moves without reloading nvinfer


def write_infer():
    INFER.write_text(f"""[property]
gpu-id=0
model-engine-file={model / 'model.engine'}
labelfile-path={model / 'labels.txt'}
batch-size={len(cams)}
net-scale-factor={1 / 255}
model-color-format=0
network-type=0
num-detected-classes={len(names)}
infer-dims=3;{meta['size'][0]};{meta['size'][1]}
{resize_config(meta)}
cluster-mode=4
gie-unique-id=1
output-tensor-meta={int(bool(a.masks))}
parse-bbox-func-name=NvDsInferParseYolo
custom-lib-path={HERE / 'deepstream/lib/libnvdsparse_yolo.so'}

[class-attrs-all]
pre-cluster-threshold={live['conf']}
""")


def write_live(live):
    CONF.write_text(f"{live['conf']}\n")
    ids = ";".join(str(names.index(c)) for c in live["classes"]) or "-1"
    text = f"[property]\nenable=1\nconfig-width={width}\nconfig-height={height}\nosd-mode=2\ndisplay-font-size=12\n"
    for pad, cam in enumerate(cams):
        if live["lines"].get(cam):
            text += f"\n[line-crossing-stream-{pad}]\nenable=1\nclass-id={ids}\nextended=0\nmode=loose\n"
        for name, (x1, y1, x2, y2) in live["lines"].get(cam, {}).items():
            mx, my, k = (x1 + x2) / 2, (y1 + y2) / 2, 40 / max(1, math.hypot(x2 - x1, y2 - y1))
            nx, ny = -(y2 - y1) * k, (x2 - x1) * k  # 40 px across the line, towards the right-hand side of the arrow from point 1 to point 2
            for label, s in ((name, 1), (name + "-back", -1)):
                text += f"line-crossing-{label}=" + ";".join(str(round(v)) for v in (mx - s * nx, my - s * ny, mx + s * nx, my + s * ny, x1, y1, x2, y2)) + "\n"
        if live["zones"].get(cam):
            text += f"\n[roi-filtering-stream-{pad}]\nenable=1\nclass-id={ids}\ninverse-roi=0\n"
        for name, points in live["zones"].get(cam, {}).items():
            text += f"roi-{name}=" + ";".join(str(round(v)) for v in points) + "\n"
    ANALYTICS.write_text(text)


class Counts(BatchMetadataOperator):
    def __init__(self):
        super().__init__()
        self.lines, self.zones, self.objects, self.per_cam, self.frames, self.batches = {}, {}, {}, {}, 0, 0

    def handle_metadata(self, batch):
        self.batches += 1
        for frame in batch.frame_items:
            cam, n = cams[frame.pad_index], 0
            self.frames += 1
            self.per_cam[cam] = self.per_cam.get(cam, 0) + 1
            for obj in frame.object_items:
                obj.text_params.display_text = f"{names[obj.class_id]} {obj.object_id}"
                n += 1
            self.objects[cam] = n
            for item in frame.nvdsanalytics_frame_items:
                item = item.as_nvdsanalytics_frame()
                lines, self.zones[cam] = dict(item.obj_lc_cum_cnt), dict(item.obj_in_roi_cnt)
                if lines != self.lines.get(cam):
                    self.lines[cam] = lines
                    if not a.live:
                        print(f"cam{cam} #{frame.frame_number}: " + "  ".join(f"{k}={v}" for k, v in sorted(lines.items())), flush=True)


class Masks(BatchMetadataOperator):
    def __init__(self):
        super().__init__()
        self.last = {}
        Path(a.masks).mkdir(parents=True, exist_ok=True)

    def handle_metadata(self, batch):
        import cv2, torch
        for frame in batch.frame_items:
            cam = cams[frame.pad_index]
            if time.time() - self.last.get(cam, 0) < 5:
                continue
            for item in frame.tensor_items:
                self.last[cam] = time.time()
                mask = torch.utils.dlpack.from_dlpack(item.as_tensor_output().get_layers()["mask"]).float().cpu().numpy()[0]
                cv2.imwrite(f"{a.masks}/cam{cam}_{frame.frame_number:05d}.png", (mask * 255).astype("uint8"))
                print(f"cam{cam} #{frame.frame_number}: foreground {100 * mask.mean():.1f}%", flush=True)


def build():
    p = Pipeline("celia")
    for i in cams:
        p.add("nvurisrcbin", f"cam{i}", {"uri": urls[i], "latency": 500, "drop-on-latency": True})
    # file sources keep their own timestamps; WSL2 needs pinned buffers between the decoder and the mux (DS_NVBUF_MEMTYPE=1)
    mux = {"batch-size": len(cams), "width": width, "height": height, "live-source": not all(urls[i].startswith("file:") for i in cams), "batched-push-timeout": 40000, "compute-hw": 1}
    if os.environ.get("DS_NVBUF_MEMTYPE"):
        mux["nvbuf-memory-type"] = int(os.environ["DS_NVBUF_MEMTYPE"])
    p.add("nvstreammux", "mux", mux)
    for i in cams:
        p.link((f"cam{i}", "mux"), ("vsrc_%u", ""))
    cols = math.ceil(math.sqrt(len(cams)))
    rows = math.ceil(len(cams) / cols)
    chain = [("nvinfer", "infer", {"config-file-path": str(INFER), "interval": interval}),
             ("nvtracker", "tracker", {"ll-lib-file": TRACKER_LIB, "ll-config-file": str(HERE / "deepstream/tracker_NvSORT.yml"), "tracker-width": 640, "tracker-height": 384, "gpu-id": 0}),
             ("nvdsanalytics", "analytics", {"config-file": str(ANALYTICS)}),
             ("nvmultistreamtiler", "tiler", {"rows": rows, "columns": cols, "width": width * (cols if a.live else 1), "height": height * (rows if a.live else 1)}),  # live: every tile at full size
             ("nvvideoconvert", "conv1", {}), ("nvdsosd", "osd", {"process-mode": 0, "display-text": True}), ("nvvideoconvert", "conv2", {})]
    if a.live:
        chain += [("capsfilter", "caps", {"caps": "video/x-raw(memory:NVMM),format=I420"}), ("nvjpegenc", "jpeg", {"quality": 75}),
                  ("multipartmux", "parts", {"boundary": "frame"}), ("tcpserversink", "sink", {"host": "127.0.0.1", "port": a.live, "sync": False, "async": False})]
    else:  # NV12 named here: without it the encoder is handed I420 and the colours break; idrinterval: iframeinterval alone leaves too few seek points
        chain += [("capsfilter", "caps", {"caps": "video/x-raw(memory:NVMM),format=NV12"}), ("nvv4l2h264enc", "enc", {"bitrate": 8000000, "iframeinterval": 25, "idrinterval": 25}),
                  ("h264parse", "parse", {}), ("mp4mux", "mp4", {}), ("filesink", "sink", {"location": str(out), "sync": False, "async": False})]
    last = "mux"
    for kind, name, props in chain:
        p.add(kind, name, props)
        p.link(last, name)
        last = name
    p.attach("analytics", Probe("counts", counts))
    if a.masks:
        p.attach("infer", Probe("masks", Masks()))
    return p, [("nvstreammux", "mux", mux)] + chain


def watch(pipeline, graph, stop):
    mtime, active, before, t = 0, live, {}, time.time()
    while not stop.wait(1):
        now, per_cam = time.time(), dict(counts.per_cam)
        status = {"time": now, "started": t0, "width": width, "height": height, "cams": cams, "live": active, "graph": [{"kind": k, "name": n, "props": p} for k, n, p in graph],
                  "per_cam": {i: {"fps": round((per_cam.get(i, 0) - before.get(i, 0)) / (now - t), 1), "objects": counts.objects.get(i, 0),
                                  "lines": counts.lines.get(i, {}), "zones": counts.zones.get(i, {})} for i in cams}}
        before, t = per_cam, now
        STATUS.with_suffix(".tmp").write_text(json.dumps(status))
        os.replace(STATUS.with_suffix(".tmp"), STATUS)
        if os.stat(a.config).st_mtime == mtime:
            continue
        mtime = os.stat(a.config).st_mtime
        try:
            new = read_config()[3]
            if new != active:
                write_live(new)
                if (new["classes"], new["lines"], new["zones"]) != (active["classes"], active["lines"], active["zones"]):
                    pipeline["analytics"].set({"config-file": str(ANALYTICS)})
                    counts.lines.clear(), counts.zones.clear()
                active = new
                print(f"config changed: {new}", flush=True)
        except Exception as e:
            print(f"config not applied: {e!r}", flush=True)


write_infer()
write_live(live)
counts = Counts()
(pipeline, graph), done, stop, t0 = build(), threading.Event(), threading.Event(), time.time()


def finish(*_):
    if not stop.is_set():
        stop.set()
        time.sleep(0 if a.live else 5)  # let the frames in flight reach the file
        pipeline.stop()


signal.signal(signal.SIGINT, finish)
signal.signal(signal.SIGTERM, finish)
threading.Thread(target=lambda: (pipeline.start().wait(), done.set()), daemon=True).start()
threading.Thread(target=watch, args=(pipeline, graph, stop), daemon=True).start()
if run_seconds:
    threading.Timer(run_seconds, finish).start()
print(f"cameras {cams}, infer every {interval + 1} frames, " + (f"MJPEG on tcp://127.0.0.1:{a.live}" if a.live else f"{f'{run_seconds} s' if run_seconds else 'until Ctrl+C'} -> {out}"), flush=True)
done.wait()
stop.set()
seconds = time.time() - t0
print(f"{counts.frames} frames in {counts.batches} batches, {counts.frames / len(cams) / seconds:.1f} per camera per second (start-up included)")
for cam, c in sorted(counts.lines.items()):
    print(f"cam{cam}: " + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
if not a.live:
    fixed = out.with_name(out.stem + "_fixed.mp4")  # the live timestamps leave an mp4 some players stall on: one pass through libx264
    if os.system(f"ffmpeg -y -loglevel error -fflags +discardcorrupt+igndts -i {out} -fps_mode passthrough -c:v libx264 -preset fast -crf 23 -movflags +faststart {fixed}") == 0:
        os.replace(fixed, out)
    print(f"done -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
