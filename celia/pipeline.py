"""config -> nvurisrcbin x N (+ videorate) -> nvstreammux -> nvinfer -> nvtracker -> ([nvdspreprocess ->] nvinfer per second model) -> fakesink.
A probe after the tracker adds the cameras' fixed objects, when there are second models to look at them; one read-only probe at the end
hands each frame's tracks to a rule thread. Needs `source deepstream/env.sh`."""
import logging, os, re, signal, sys, threading, time
from datetime import datetime, timedelta

from pyservicemaker import BatchMetadataOperator, Pipeline, Probe

from .block import Block
from .cascade import FIXED_ID, attributes, classifier_config, fixed_tracks, preprocess_config
from .config import REPO
from .feed import Clock, FrameQueue, normalise, plan, tracker_config
from .health import Health
from .media import Media
from .replay import Recorder
from .watch import Watcher, write_floor

log = logging.getLogger("celia")
QUEUE = 256
UNTRACKED = 2 ** 64 - 1
IDLE = 10
STARTUP = 90
STALL = 120
SHUTDOWN = 150
RESTART = 3


def infer_config(path, config, meta, labels, cameras):
    model = config.root / "weight" / cameras[0].model
    path.write_text(f"""[property]
gpu-id=0
model-engine-file={model / 'model.engine'}
labelfile-path={model / 'labels.txt'}
batch-size={len(cameras)}
net-scale-factor={1 / 255}
model-color-format=0
network-type=0
num-detected-classes={len(labels)}
infer-dims=3;{meta['size'][0]};{meta['size'][1]}
maintain-aspect-ratio=1
symmetric-padding=1
cluster-mode=4
gie-unique-id=1
parse-bbox-func-name={meta.get('parser', 'NvDsInferParseYolo')}
custom-lib-path={REPO / 'deepstream/lib/libnvdsparse_yolo.so'}

[class-attrs-all]
pre-cluster-threshold=0.01
""")


def source_properties(cam):
    props = {"uri": cam.source}
    if cam.source.startswith("rtsp"):
        if cam.source.startswith("rtspt:"):
            props = {"uri": "rtsp:" + cam.source[6:], "select-rtp-protocol": 4}
        props |= {"latency": 500, "init-rtsp-reconnect-interval": 5, "rtsp-reconnect-interval": 10, "rtsp-reconnect-attempts": -1}
    if cam.decode == "keyframe":
        props["dec-skip-frames"] = 2
    return props


def build(config, cameras, infer_path, models, media=None):
    p = Pipeline("celia")
    tracker = infer_path.with_name("tracker.yml")
    tracker.write_text(tracker_config((REPO / f"deepstream/tracker_{config.system.tracker}.yml").read_text(), config.system.infer_fps))
    width, height = config.system.width, config.system.height
    mux = {"batch-size": len(cameras), "width": width, "height": height, "compute-hw": 1, "batched-push-timeout": int(1e6 / config.system.infer_fps),
           "live-source": any(not c.source.startswith("file:") for c in cameras)}
    if os.environ.get("DS_NVBUF_MEMTYPE"):
        mux["nvbuf-memory-type"] = int(os.environ["DS_NVBUF_MEMTYPE"])
    for i, cam in enumerate(cameras):
        p.add("nvurisrcbin", f"source{i}", {"source-id": i, **source_properties(cam), **(media.source_properties(i, cam) if media else {})})
        p.add("videorate", f"rate{i}", {"drop-only": True, "max-rate": int(config.system.infer_fps)})
    p.add("nvstreammux", "mux", mux)
    for i in range(len(cameras)):
        p.link((f"source{i}", f"rate{i}"), ("vsrc_%u", ""))
        p.link((f"rate{i}", "mux"), ("", "sink_%u"))
    p.add("nvinfer", "infer", {"config-file-path": str(infer_path)})
    p.add("nvtracker", "tracker", {"ll-lib-file": os.environ["DS_ROOT"] + "/lib/libnvds_nvmultiobjecttracker.so",
                                   "ll-config-file": str(tracker), "tracker-width": 640, "tracker-height": 384, "gpu-id": 0})
    p.add("fakesink", "sink", {"sync": False, "async": False})
    chain = ["mux", "infer", "tracker"]
    library = os.environ["DS_ROOT"] + "/lib/gst-plugins/libcustom2d_preprocess.so"
    for model in models:
        name = model["name"]
        prep, classify = infer_path.with_name(f"config_preprocess_{name}.txt"), infer_path.with_name(f"config_infer_{name}.txt")
        classify.write_text(classifier_config(model, config.system.infer_fps))
        if not model["native"]:
            prep.write_text(preprocess_config(model, width, height, library))
            p.add("nvdspreprocess", f"prep_{name}", {"config-file": str(prep)})
            chain.append(f"prep_{name}")
        p.add("nvinfer", f"infer_{name}", {"config-file-path": str(classify), **({} if model["native"] else {"input-tensor-meta": True})})
        chain.append(f"infer_{name}")
    p.link(*chain, "sink")
    return p, chain[-1]


class Fixed(BatchMetadataOperator):
    """adds every camera's fixed objects to its frames as if the detector had found them, so the second models read them"""

    def __init__(self, cameras, classes):
        super().__init__()
        self.cameras, self.classes = cameras, classes

    def handle_metadata(self, batch):
        for frame in batch.frame_items:
            for i, f in enumerate(self.cameras[frame.pad_index].fixed.values()):
                x1, y1, x2, y2 = f["box"]
                obj = batch.acquire_object_meta()
                obj.class_id, obj.confidence, obj.object_id, obj.unique_component_id = self.classes.index(f["class"]), 1.0, FIXED_ID + i, 1
                obj.rect_params.left, obj.rect_params.top = x1 * frame.pipeline_width, y1 * frame.pipeline_height
                obj.rect_params.width, obj.rect_params.height = (x2 - x1) * frame.pipeline_width, (y2 - y1) * frame.pipeline_height
                frame.append(obj)


class Feed(BatchMetadataOperator):
    """reads the metadata only: no frame, no file, network or database here"""

    def __init__(self, cameras, labels, queue, models=()):
        super().__init__()
        self.cameras, self.labels, self.queue = cameras, labels, queue
        self.outputs = {m["gie"]: m["meta"]["attributes"] for m in models}
        self.clocks = [Clock() for _ in cameras]
        self.frames, self.seconds = [0] * len(cameras), 0

    def handle_metadata(self, batch):
        start, waited = time.perf_counter(), 0
        for frame in batch.frame_items:
            pad = frame.pad_index
            cam, width, height = self.cameras[pad], frame.pipeline_width, frame.pipeline_height
            tracks, fixed = [], {}
            for obj in frame.object_items:
                confidence, track = obj.confidence, obj.object_id
                if track == UNTRACKED:
                    continue
                if track >= FIXED_ID:
                    fixed[track - FIXED_ID] = self.read(obj)
                elif confidence >= cam.conf:
                    box, attrs = obj.rect_params, self.read(obj)
                    tracks.append((track, self.labels[obj.class_id], round(confidence, 3), normalise(box.left, box.top, box.width, box.height, width, height),
                                   *([attrs] if attrs else [])))
            tracks += fixed_tracks(cam, {i: attrs for i, attrs in fixed.items() if attrs})
            self.frames[pad] += 1
            live = not cam.source.startswith("file:")
            before = time.perf_counter()
            self.queue.put(cam.id, live, (self.clocks[pad](frame.buffer_pts), tracks, datetime.now().astimezone() if live else None))
            waited += time.perf_counter() - before
        self.seconds += time.perf_counter() - start - waited

    def read(self, obj):
        """-> {name: p} of what the second models said about an object"""
        found = {}
        if self.outputs:
            for item in obj.classifier_items:
                outputs = self.outputs.get(item.unique_component_id)
                if outputs:
                    for info in map(item.get_label_info, range(item.n_labels)):
                        found.update(attributes(outputs, info.label_id, info.class_id, info.prob))
        return found


def report(events, counts):
    for event in events:
        counts[event.camera] = counts.get(event.camera, 0) + 1
        print(f"event {event.camera} {event.rule} {event.type} t={event.t} {event.data}", flush=True)


def apply_rules(block, queue, spent, counts, recorder=None):
    while item := queue.get():
        camera, (t, tracks, at) = item
        start = time.perf_counter()
        try:
            if recorder:
                recorder.write(camera, t, tracks, at or block.start + timedelta(seconds=t))
            report(block.feed(camera, t, tracks, at), counts)
        except Exception:
            log.exception("rules of %s", camera)
        spent[0] += time.perf_counter() - start


def run(config, flush=30, record=False, restart_on_change=False):
    """-> exit code: 0 when the files ended or on SIGINT or SIGTERM; 1 when nothing can run, when frames stopped coming, or when the pipeline or
    the rule thread ended by itself; 3, only with restart_on_change, when cameras/ changed in a way that needs a restart"""
    cameras, meta, labels, problems = plan(config)
    for problem in problems:
        print(problem, file=sys.stderr, flush=True)
    if not cameras:
        return 1
    infer_path = config.root / "output/config_infer.txt"
    infer_path.parent.mkdir(parents=True, exist_ok=True)
    floor = infer_path.with_name("conf_floor.txt")
    write_floor(floor, cameras)
    os.environ["CELIA_CONF_FILE"] = str(floor)
    infer_config(infer_path, config, meta, labels, cameras)

    media = Media(config) if config.system.media else None
    block, queue, spent, counts = Block(config, media, media), FrameQueue(QUEUE), [0], {}
    if media:
        media.ready = block.evidence
    models = meta["second"]
    feed = Feed(cameras, meta["classes"], queue, models)
    pipeline, last = build(config, cameras, infer_path, models, media)
    if media:
        media.attach(pipeline)
    if models and any(c.fixed for c in cameras):
        pipeline.attach("tracker", Probe("fixed", Fixed(cameras, meta["classes"])))
    pipeline.attach(last, Probe("feed", feed))
    recorder = Recorder(config.root / "output/tracks.jsonl") if record else None
    rules = threading.Thread(target=apply_rules, args=(block, queue, spent, counts, recorder), name="rules", daemon=True)
    rules.start()
    try:
        done, stopped, broken = threading.Event(), threading.Event(), []
        for name in (signal.SIGINT, signal.SIGTERM):
            signal.signal(name, lambda *_: stopped.set())
        start, cpu = time.time(), time.process_time()

        def play():
            try:
                pipeline.start().wait()
            except BaseException:
                broken.append(True)
                log.exception("pipeline")
            finally:
                done.set()

        threading.Thread(target=play, daemon=True).start()
        files = all(c.source.startswith("file:") for c in cameras)
        print(f"cameras {', '.join(f'{c.id} (source {i})' for i, c in enumerate(cameras))}, {config.system.infer_fps:g} frames per second each, until "
              + ("every file has ended" if files else "Ctrl+C"), flush=True)

        reported, frames, moved, stalled, restart = {}, 0, time.monotonic(), False, False
        ticked, watcher = time.monotonic(), Watcher(config, block, floor)
        health = Health([None if c.source.startswith("file:") else c.id for c in cameras], ticked, datetime.now().astimezone())
        while not done.wait(0.2) and not stopped.is_set() and rules.is_alive():
            now = time.monotonic()
            if frames != sum(feed.frames):
                frames, moved = sum(feed.frames), now
            elif now - moved > (STALL if not files else IDLE if frames else STARTUP):
                log.error("no frame for %d s and the pipeline has not ended: stopping (no frame at all from %s)", now - moved,
                          ", ".join(c.id for c, n in zip(cameras, feed.frames) if not n) or "none")
                stalled = True
                break
            if now - ticked < 1:
                continue
            ticked = now
            report(block.tick(), counts)
            for camera, state, since in health.poll(feed.frames, now, datetime.now().astimezone()):
                log.warning("camera %s is %s", camera, state)
                report(filter(None, [block.camera_state(camera, state, since)]), counts)
            if watcher.poll() and restart_on_change:
                restart = True
                break
            if int(time.time() - start) % 10 == 9 and dict(queue.dropped) != reported:
                reported = dict(queue.dropped)
                log.warning("the rules are behind, live frames dropped so far: %s", reported)

        asked = time.time()
        wanted = stopped.is_set() or restart
        failed = bool(broken) or stalled or not rules.is_alive() or not (files or wanted)
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(SHUTDOWN)
        queue.close()
        rules.join(30)
        if recorder:
            recorder.close()
        if media and not done.is_set() and not stalled:
            media.drain()
        report(block.finish(cut=True if wanted or stalled else None), counts)
        if not done.is_set():
            threading.Thread(target=pipeline.stop, daemon=True).start()
            done.wait(10 if files else 2)
        if stopped.is_set():
            print(f"stopped in {time.time() - asked:.1f} s", flush=True)
        seconds, cpu = time.time() - start, time.process_time() - cpu

        if media:
            media.close(20 if stopped.is_set() else 60)
        end = time.monotonic() + (2 if stopped.is_set() else flush)
        while block.outbox.pending() and time.monotonic() < end:
            time.sleep(0.1)
        unsent, unwanted, lost = block.outbox.pending(), block.outbox.failed(), block.outbox.lost()
        block.close()
        signal.alarm(0)

        frames = sum(feed.frames)
        print(f"{frames} frames in {seconds:.2f} s ({frames / seconds:.1f} per second, start-up included), CPU {cpu:.2f} s")
        print(f"per frame: probe {1e6 * feed.seconds / max(frames, 1):.0f} us, rules and outbox {1e6 * spent[0] / max(frames, 1):.0f} us")
        for i, cam in enumerate(cameras):
            print(f"{cam.id}: {feed.frames[i]} frames, {counts.get(cam.id, 0)} events, {queue.dropped[cam.id]} dropped")
        print(f"outbox: {unsent} unsent (sent on the next run), {unwanted} failed, {lost} lost", flush=True)
        code = 1 if failed else RESTART if restart else 0
        if failed:
            log.error("the run did not end as it should")
    except BaseException:
        log.exception("run")
        queue.close()
        rules.join(5)
        sys.stderr.flush()
        os._exit(1)
    if not done.is_set():
        sys.stderr.flush()
        os._exit(code)
    return code
