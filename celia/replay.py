"""Run the rules on recorded tracks, without video or GPU, to try a rule or a threshold in seconds. Events are printed, never sent.
    python -m celia.replay TRACKS.jsonl... [--root DIR] [--camera ID]
One line per frame: {"camera": id, "t": seconds in the stream, "tracks": [[track_id, class, score, [x1, y1, x2, y2], {attribute: p}]],
"time": wall clock, optional}, the arguments of Block.feed. Recorder writes it; give <file>.1 before <file> to include what it rotated.
The camera's conf is applied again, so it can be raised but, what was dropped not being there, not lowered."""
import argparse, json, logging, os, sys, tempfile
from datetime import datetime
from pathlib import Path

from .block import Block
from .config import REPO, ConfigError, load

log = logging.getLogger("celia")


class Recorder:
    """Appends frames to `path`; past `max_mb` it becomes <path>.1, so about twice that is kept. A disk that cannot be written only logs."""

    def __init__(self, path, max_mb=100):
        self.path, self.max_bytes, self.file, self.failing = Path(path), max_mb * 1e6, None, False

    def write(self, camera, t, tracks, at=None):
        frame = {"camera": camera, "t": t, "tracks": tracks, **({"time": at.isoformat()} if at else {})}
        line = (json.dumps(frame, separators=(",", ":"), default=dict) + "\n").encode()
        try:
            if not self.file:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.file = self.path.open("ab", buffering=0)
            if self.file.tell() and self.file.tell() + len(line) > self.max_bytes:
                self.close()
                os.replace(self.path, self.path.with_name(self.path.name + ".1"))
                self.file = self.path.open("ab", buffering=0)
            self.file.write(line)
            self.failing = False
        except OSError as e:
            if not self.failing:
                log.warning("tracks cannot be recorded: %s", e)
            self.failing = True
            self.close()

    def close(self):
        if self.file:
            self.file.close()
            self.file = None


class Unset(dict):
    """The environment of a replay: nothing is connected to, so a ${...} without a value is no problem."""

    def __contains__(self, name):
        return True

    def __getitem__(self, name):
        return os.environ.get(name, "unset")

    def get(self, name, default=None):
        return self[name]


def frames(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                try:
                    frame = json.loads(line)
                    at = datetime.fromisoformat(frame["time"]) if "time" in frame else None
                    yield frame["camera"], frame["t"], frame["tracks"], at
                except (ValueError, KeyError, TypeError):
                    log.warning("%s line %d: not a frame, skipped", path, n)


def replay(config, paths, only=None):
    """-> the events the rules of `config` make of the recorded frames, what is open at the end included"""
    with tempfile.TemporaryDirectory() as folder:
        config.system.outbox.path, config.outputs = str(Path(folder) / "outbox.db"), {}
        for cam in config.cameras.values():
            cam.enabled, cam.outputs = True, []
        block, skipped = Block(config), set()
        try:
            for camera, t, tracks, at in frames(paths):
                if only and camera != only:
                    continue
                if camera not in block.cameras:
                    if camera not in skipped:
                        log.warning("no camera '%s' in the config, its frames are skipped", camera)
                    skipped.add(camera)
                    continue
                conf = block.cameras[camera].conf
                yield from block.feed(camera, t, [k for k in tracks if k[0] < 0 or k[2] >= conf], at)
            yield from block.finish()
        finally:
            block.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m celia.replay")
    ap.add_argument("tracks", nargs="+", type=Path)
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--camera")
    a = ap.parse_args(argv)
    logging.basicConfig(format="%(message)s")
    try:
        config = load(a.root, Unset(), check_models=False)
        for problem in config.problems + config.warnings:
            print(problem, file=sys.stderr)
        count = 0
        for count, event in enumerate(replay(config, a.tracks, a.camera), 1):
            print(event.json())
    except (ConfigError, OSError) as e:
        sys.exit(str(e))
    print(f"{count} events", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
