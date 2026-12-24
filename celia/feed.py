"""What `run` needs between the config and the pipeline that works without DeepStream: the checks across cameras, stream time, boxes and the frame queue."""
import collections, json, re, threading
from pathlib import Path
from urllib.parse import unquote, urlparse

from .cascade import second_models

RESIZE = {"letterbox": 1, "stretch": 0}


def plan(config):
    """-> cameras in pad order, the model's model.json, its labels, problems; with no camera in the first, nothing can run"""
    cameras, problems = [], []
    for cam in config.cameras.values():
        if not cam.enabled:
            continue
        if cam.source.startswith("file:") and not Path(unquote(urlparse(cam.source).path)).is_file():
            problems.append(f"cameras/{cam.id}.yaml: source: no such file")
        else:
            cameras.append(cam)
    if not cameras:
        return [], None, [], problems + ["no camera to run"]
    models = sorted({c.model for c in cameras})
    if len(models) > 1:
        return [], None, [], problems + [f"the enabled cameras must share one model, not {', '.join(models)}"]
    folder = config.root / "weight" / models[0]
    try:
        meta = json.loads((folder / "model.json").read_text())
        labels = [n.strip() for n in (folder / "labels.txt").read_text(encoding="utf-8").splitlines() if n.strip()]
        batch, size = int(meta["batch"]), meta["size"]
        assert (folder / "model.engine").is_file() and len(size) == 2
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        return [], None, [], problems + [f"weight/{models[0]}: needs model.engine, labels.txt and model.json with batch and size"]
    fps = config.system.infer_fps
    fatal = []
    if len(cameras) > batch:
        fatal.append(f"{len(cameras)} enabled cameras, the engine of {models[0]} takes {batch}")
    if fps != int(fps):
        fatal.append(f"system.yaml: infer_fps: must be a whole number to run, not {fps:g}")
    if meta.get("resize", "letterbox") not in tuple(RESIZE):
        fatal.append(f"weight/{models[0]}/model.json: resize: letterbox or stretch, not {meta['resize']!r}")
    if "rate" in meta and meta["rate"] != fps:
        fatal.append(f"system.yaml: infer_fps: {fps:g}, but the background of {models[0]} was exported for {meta['rate']:g} (export.py --rate)")
    try:
        meta["classes"], meta["second"] = second_models(config.root, cameras, labels)
    except (OSError, ValueError, KeyError, TypeError) as e:
        fatal.append(f"a second model cannot be used, export it again with export.py --classifier: {e}")
    return ([] if fatal else cameras), meta, labels, problems + fatal


def resize_config(meta):
    """-> the lines of nvinfer's [property] for model.json "resize": "letterbox" (the default) keeps the aspect ratio and pads both sides,
    "stretch" fills the network's input"""
    return f"maintain-aspect-ratio={RESIZE[meta.get('resize', 'letterbox')]}\nsymmetric-padding=1"


def tracker_config(template, fps):
    """-> the NvSORT config for `fps` frames a second: an unseen object is kept 2 s, the default `lost` of the rules, and counted in frames"""
    text, found = re.subn(r"(maxShadowTrackingAge:\s*)\d+", rf"\g<1>{round(2 * fps)}", template)
    assert found == 1, "the tracker config needs maxShadowTrackingAge"
    return text


class Clock:
    """seconds since the first frame of one source, from the frames' own timestamps in nanoseconds"""

    def __init__(self):
        self.base = None

    def __call__(self, pts):
        if self.base is None or pts < self.base:
            self.base = pts
        return (pts - self.base) / 1e9


def normalise(left, top, width, height, frame_width, frame_height):
    x1, y1, x2, y2 = left / frame_width, top / frame_height, (left + width) / frame_width, (top + height) / frame_height
    return tuple(round(min(max(v, 0), 1), 4) for v in (x1, y1, x2, y2))


class FrameQueue:
    """Bounded. A full queue makes a file wait; a live frame pushes out the oldest live one, which is counted in `dropped`."""

    def __init__(self, size):
        self.size, self.items, self.dropped = size, collections.deque(), collections.Counter()
        self.changed, self.closed = threading.Condition(), False

    def put(self, camera, live, item):
        with self.changed:
            if self.closed:
                return
            while len(self.items) >= self.size and not self.closed:
                oldest = next((i for i, (_, droppable, _) in enumerate(self.items) if droppable), None) if live else None
                if oldest is None:
                    self.changed.wait()
                else:
                    self.dropped[self.items[oldest][0]] += 1
                    del self.items[oldest]
            self.items.append((camera, live, item))
            self.changed.notify_all()

    def get(self):
        """-> camera, item; None once closed and empty"""
        with self.changed:
            while not self.items and not self.closed:
                self.changed.wait()
            if not self.items:
                return None
            camera, _, item = self.items.popleft()
            self.changed.notify_all()
            return camera, item

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()
