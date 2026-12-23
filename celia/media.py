"""The `media` of events, made by ffmpeg on a few background threads. Every RTSP camera with a rule is recorded all the time, without
re-encoding, as chunks of `chunk` seconds that follow each other, by the smart record of its nvurisrcbin (the patched library of
deepstream/setup.sh); a video file needs no recording. evidence.py says which chunks each rule's video is made of. An event carries the path
of its snapshot at once; when the video is made a second event of type `evidence` carries its path and the ids of the events in it, with the
boxes of every tracked object next to it as JSON lines. The oldest files are deleted past `max_mb`."""
import collections, ctypes, functools, json, logging, os, queue, re, shutil, subprocess, threading, time, uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

from .evidence import JOIN, Chunk, Evidence

log = logging.getLogger("celia")
WORKERS = max(1, min(4, (os.cpu_count() or 2) // 2))
LIBRARY = "libnvdsgst_smartrecord.so"
CACHE = 10
AHEAD = 2
CLOSING = 10
KEEP = 10
OURS = re.compile(r"[0-9a-f]{8}-[0-9a-f-]{27}(\.part)?\.(mp4|jpg|jsonl)")


def patched(library=LIBRARY):
    try:
        return hasattr(ctypes.CDLL(library), "nvdssr_chunked")
    except OSError:
        return False


def opened_at(name):
    """-> when a chunk was started, from its name <prefix>..._<milliseconds since 1970>_<pid>; None when the name says nothing"""
    try:
        return int(Path(name).stem.split("_")[-2]) / 1000
    except (IndexError, ValueError):
        return None


def trim(folder, limit):
    """delete the oldest of our files until they fit in `limit` bytes"""
    files = []
    for path in folder.iterdir():
        if OURS.fullmatch(path.name):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            files.append((stat.st_mtime_ns, path.name, stat.st_size, path))
    files.sort()
    total = sum(size for _, _, size, _ in files)
    for _, _, size, path in files:
        if total <= limit:
            break
        path.unlink(missing_ok=True)
        total -= size


class Media:
    def __init__(self, config, size=64, workers=WORKERS):
        self.settings, self.root = config.system.media, config.root
        self.folder = self.root / self.settings.dir
        self.folder.mkdir(parents=True, exist_ok=True)
        self.raw = self.folder / ".raw"
        for path in [*self.folder.glob("*.part.*"), *self.raw.glob("sr*")]:
            path.unlink(missing_ok=True)
        cameras = [c for c in config.cameras.values() if c.enabled]
        self.sources = {c.id: unquote(urlparse(c.source).path) for c in cameras if c.source.startswith("file:")}
        self.wanted = self.settings.clip or self.settings.snapshot
        if self.wanted and not shutil.which("ffmpeg"):
            log.warning("ffmpeg is not installed: no media")
            self.wanted = False
        rules = {c.id: [r.id for r in c.rules if config.rules[r.type].Rule.video] if self.settings.clip and self.wanted else [] for c in cameras}
        self.evidence = Evidence(rules, self.settings.longest)
        self.jobs, self.dropped, self.told = queue.Queue(), 0, set()
        self.size = size
        self.live, self.recorded, self.pipeline, self.ready = {}, set(), None, None
        self.origin, self.next, self.seen, self.last = {}, {}, {}, {}
        self.trail = collections.defaultdict(collections.deque)
        self.old = collections.deque()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.threads = [threading.Thread(target=self.work, name=f"media{i}", daemon=True) for i in range(workers)]
        for thread in self.threads:
            thread.start()

    def source_properties(self, index, cam):
        """-> what nvurisrcbin needs to record this camera, nothing for one that cannot or need not"""
        if not cam.source.startswith("rtsp") or not self.wanted or not cam.rules:
            return {}
        if not patched():
            raise SystemExit(f"recording needs the patched {LIBRARY}: bash deepstream/setup.sh, then source deepstream/env.sh "
                             "(the one of the SDK can crash and leaves holes); or take `media` out of system.yaml")
        os.environ["NVDSSR_CHUNKS"] = "1"
        self.raw.mkdir(exist_ok=True)
        self.live[cam.id] = [f"source{index}", False]
        return {"smart-record": 2, "smart-rec-cache": CACHE, "smart-rec-container": 1, "smart-rec-mode": 1, "smart-rec-dir-path": str(self.raw),
                "smart-rec-file-prefix": f"sr{index}"}

    def attach(self, pipeline):
        self.pipeline = pipeline

    def frame(self, camera, t, at, tracks):
        """every frame the rules see: at, its wall clock in seconds"""
        with self.lock:
            self.seen[camera] = time.monotonic()
            self.last[camera] = at
            if self.settings.clip:
                trail = self.trail[camera]
                trail.append((at, tracks))
                oldest = self.evidence.oldest(camera)
                keep = min(at, oldest or at) - 2 * self.settings.chunk
                while trail[0][0] < keep:
                    trail.popleft()
            if camera in self.sources:
                self.origin.setdefault(camera, at - t)
                start = self.next.setdefault(camera, at)
                while at >= start + self.settings.chunk:
                    self.evidence.chunk(camera, Chunk(self.sources[camera], start, self.settings.chunk))
                    start = self.next[camera] = start + self.settings.chunk
                self.collect()
            source = self.live.get(camera)
        if source and source[1] is False and self.pipeline:
            source[1] = True
            self.pipeline.start_recording(source[0], 0, max(int(self.settings.chunk), 1), functools.partial(self.saved, camera))

    def state(self, camera, rule, now, items):
        with self.lock:
            self.evidence.state(camera, rule, now, items)
            self.collect()

    def event(self, camera, rule, id, start, end):
        with self.lock:
            self.evidence.event(camera, rule, id, start, end)

    def saved(self, camera, info):
        """called by the pipeline when a chunk is on disk"""
        with self.lock:
            name = info.file_name
            if name in self.recorded:
                return
            self.recorded.add(name)
            start, length = opened_at(name), info.duration / 1000
            if start is None or length <= 0:
                return log.warning("%s: chunk %s cannot be used", camera, name)
            previous = self.next.get(camera)
            if previous is not None and abs(start - previous) < JOIN:
                start = previous
            elif previous is not None and start > previous:
                log.warning("%s: %.1f s not recorded", camera, start - previous)
            self.next[camera] = start + length
            self.evidence.chunk(camera, Chunk(str(self.raw / name), start, length))
            self.collect()

    def ended(self, camera):
        """a video file has ended, or starts again"""
        with self.lock:
            if camera not in self.sources or camera not in self.next:
                return
            start, last = self.next.pop(camera), self.last[camera]
            if last > start:
                self.evidence.chunk(camera, Chunk(self.sources[camera], start, last - start))
            self.lost(camera)
            self.origin.pop(camera, None)
            self.trail.pop(camera, None)

    def lost(self, camera):
        with self.lock:
            self.evidence.lost(camera)
            self.collect()

    def collect(self):
        """call with the lock: queue the videos that are due and delete the chunks nothing has needed for KEEP seconds, which leaves
        the snapshots of their last moments time to be taken"""
        for video in self.evidence.videos():
            origin = self.origin.get(video.camera)
            lines = [{"t": round(at - video.start, 3), "track_id": k[0], "class": k[1], "score": k[2], "box": list(k[3]),
                      **({"attributes": dict(k[4])} if len(k) > 4 and k[4] else {})}
                     for at, tracks in self.trail[video.camera] if video.start <= at < video.end for k in tracks]
            self.jobs.put((self.video, video, origin, lines))
        now = time.monotonic()
        self.old.extend((now + KEEP, Path(chunk.path)) for chunk in self.evidence.spent() if Path(chunk.path).parent == self.raw)
        self.sweep(now)

    def sweep(self, now):
        while self.old and self.old[0][0] <= now:
            self.old.popleft()[1].unlink(missing_ok=True)

    def __call__(self, event):
        """-> the path of the snapshot an event of a rule will have, None without one"""
        if not self.wanted or not self.settings.snapshot:
            return None
        source, moment = self.sources.get(event.camera), (event.boxes_at or datetime.fromisoformat(event.time)).timestamp()
        if not source and event.camera not in self.live:
            if event.camera not in self.told:
                self.told.add(event.camera)
                log.warning("%s: no media for this source (only files and RTSP)", event.camera)
            return None
        if self.jobs.qsize() >= self.size:
            self.dropped += 1
            return None
        path = self.folder / f"{event.id}.jpg"
        seen = event.t if event.boxes_t is None else event.boxes_t
        due = time.monotonic() + (0 if source else AHEAD)
        self.jobs.put((self.snapshot, event.camera, path.name, source, seen, moment, [o["box"] for o in event.objects], due))
        return self.relative(path)

    def relative(self, path):
        return str(path.relative_to(self.root) if path.is_relative_to(self.root) else path)

    def snapshot(self, camera, name, source, seen, moment, boxes, due):
        time.sleep(max(due - time.monotonic(), 0))
        if not source:
            prefix = f"sr{self.live[camera][0].removeprefix('source')}_"
            found = [(opened_at(p.name), p) for p in self.raw.glob(prefix + "*")]
            found = [(at, p) for at, p in found if at is not None and at <= moment]
            if not found:
                return log.warning("media %s: no recording of that moment", name)
            start, source = max(found)
            seen = moment - start
        draw = ",".join(f"drawbox=x=iw*{x1}:y=ih*{y1}:w=iw*{x2 - x1:.4f}:h=ih*{y2 - y1:.4f}:color=red:t=3" for x1, y1, x2, y2 in boxes)
        self.ffmpeg(name, ["-ss", f"{max(seen, 0):.3f}", "-i", str(source), "-frames:v", "1", *(["-vf", draw] if draw else [])])

    def video(self, video, origin, lines):
        name = str(uuid.uuid7())
        target, boxes = self.folder / f"{name}.mp4", self.folder / f"{name}.jsonl"
        listing = self.raw / f"sr-{name}.txt"
        try:
            if video.camera in self.sources:
                arguments = ["-ss", f"{max(video.start - origin, 0):.3f}", "-t", f"{video.end - video.start:.3f}", "-i", video.chunks[0].path,
                             "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
            else:
                listing.write_text("".join(f"file '{c.path}'\n" for c in video.chunks))
                arguments = ["-f", "concat", "-safe", "0", "-i", str(listing), "-map", "0:v", "-c", "copy", "-movflags", "+faststart"]
            if not self.ffmpeg(target.name, arguments):
                return
            boxes.write_text("".join(json.dumps(line) + "\n" for line in lines))
            if self.ready:
                self.ready(video, self.relative(target), self.relative(boxes))
        finally:
            listing.unlink(missing_ok=True)
            with self.lock:
                self.evidence.done(video)
                self.collect()

    def ffmpeg(self, name, arguments):
        """-> whether the file was made"""
        target = self.folder / name
        part = target.with_name(f"{target.stem}.part{target.suffix}")
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *arguments, str(part)], capture_output=True, text=True, timeout=600)
            if r.returncode or not part.is_file():
                log.warning("media %s: %s", name, r.stderr.strip()[-300:] or "nothing written")
                return False
            os.replace(part, target)
            return True
        except (OSError, subprocess.TimeoutExpired) as e:
            log.warning("media %s: %s", name, type(e).__name__)
            return False
        finally:
            part.unlink(missing_ok=True)

    def work(self):
        while not (self.stop.is_set() and self.jobs.empty()):
            try:
                make, *arguments = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                make(*arguments)
                trim(self.folder, self.settings.max_mb * 1e6)
            except Exception:
                log.exception("media")

    def drain(self):
        """before the pipeline stops: close the open chunk of every live camera and wait for it"""
        with self.lock:
            now = time.monotonic()
            open_ = {camera: self.next.get(camera) for camera, (_, on) in self.live.items() if on and now - self.seen.get(camera, 0) < 2}
        for camera, source in self.live.items():
            if source[1]:
                source[1] = None
                self.pipeline.stop_recording(source[0])
        end = time.monotonic() + CLOSING
        while any(self.next.get(camera) == before for camera, before in open_.items()) and time.monotonic() < end:
            time.sleep(0.05)

    def close(self, timeout=60):
        with self.lock:
            for camera in list(self.next):
                self.ended(camera)
            self.evidence.close()
            self.collect()
        self.stop.set()
        end = time.monotonic() + timeout
        for thread in self.threads:
            thread.join(max(end - time.monotonic(), 0))
        with self.lock:
            self.sweep(float("inf"))
        left = self.jobs.qsize() + sum(thread.is_alive() for thread in self.threads)
        if left or self.dropped:
            log.warning("media not made: %d jobs unfinished, %d events dropped", left, self.dropped)
