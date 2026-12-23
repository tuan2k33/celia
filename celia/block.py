"""config -> the rules of every enabled camera -> feed(camera, t, tracks) -> outbox -> outputs.
    block = Block(load()); block.feed("cam", t, [(track_id, class, score, (x1, y1, x2, y2), {attribute: p})]); block.close()
Call feed for every frame, also one without tracks. The fifth element is optional; fixed objects come with ids -1, -2, ... in config order.
finish() reports what is still open (a presence, a meeting) when a video ends; close() does it for every camera not finished. tick()
does the same for a live camera that has gone silent.
camera_state() sends that a camera went down or came back. set_threshold changes config.cameras[camera].conf, which the pipeline reads for every frame, or a rule's conf or score."""
import logging, math, threading, time
from datetime import datetime, timedelta

from .config import ConfigError
from .event import new_event
from .outbox import Outbox
from .runner import Runner

log = logging.getLogger("celia")


class Block:
    def __init__(self, config, media=None, watch=None):
        """media: called with each event of a rule before it is stored, -> the value of its `media` or None; event.boxes_t and boxes_at say
        which frame the boxes are from. watch: told every frame, what each rule has open and every event of a rule, for the evidence video"""
        self.config, self.start, self.media, self.watch = config, datetime.now().astimezone(), media, watch
        outputs = {name: module.Output(params, config.root) for name, (module, params) in config.outputs.items()}
        box = config.system.outbox
        self.cameras = {c.id: c for c in config.cameras.values() if c.enabled}
        self.runners = {i: self.build(c) for i, c in self.cameras.items()}
        self.last, self.heard = {}, {}
        self.lock = threading.RLock()
        self.outbox = Outbox(config.root / box.path, outputs, box.keep, box.retry_min, box.retry_max, box.max_rejects, box.max_mb)

    def build(self, camera):
        return [Runner(spec, self.config.rules[spec.type], camera.zones, camera.lines, camera.softmax) for spec in camera.rules]

    def feed(self, camera, t, tracks, at=None):
        """t: position of the frame in the stream, seconds; at: its wall-clock time, by default start of the run + t for a file and now for a stream"""
        cam = self.cameras[camera]
        at = at or (self.start + timedelta(seconds=t) if cam.source.startswith("file:") else datetime.now().astimezone())
        events = []
        if t < self.last.get(camera, (t,))[0] - 1:
            events = self.finish(camera, cut=True)
            with self.lock:
                self.runners[camera] = self.build(cam)
        with self.lock:
            self.last[camera], self.heard[camera] = (t, at), time.monotonic()
            found = [self.timed(runner, hit, t, at) for runner in self.runners[camera] for hit in runner.update(t, tracks, at)]
            now = at.timestamp()
            opened = [(runner.spec.id, [(now - (t - since), sure, holds) for since, sure, holds in runner.open()])
                      for runner in self.runners[camera]] if self.watch else []
        events += [self.emit(cam, *one) for one in found]
        if self.watch:
            self.watch.frame(camera, t, now, tracks)
            for rule, items in opened:
                self.watch.state(camera, rule, now, items)
        return events

    def finish(self, camera=None, cut=None):
        """Report what is still open of one camera, or of all. cut: the video did not end here; by default true for a live stream."""
        events = []
        for name in [camera] if camera else list(self.last):
            cam = self.cameras[name]
            with self.lock:
                if name not in self.last:
                    continue
                t, at = self.last.pop(name)
                open_cut = not cam.source.startswith("file:") if cut is None else cut
                found = [self.timed(runner, hit, t, at) for runner in self.runners[name] for hit in runner.finish(open_cut, t)]
            events += [self.emit(cam, *one) for one in found]
            if self.watch:
                self.watch.ended(name)
        return events

    def tick(self, now=None):
        """Call about once a second. Close what a live camera that stopped sending left open: each interval rule after its `gap` plus 5 s
        without a frame, marked `open`. Files are never ticked. now: time.monotonic()."""
        now = time.monotonic() if now is None else now
        events = []
        for name, cam in self.cameras.items():
            if cam.source.startswith("file:"):
                continue
            with self.lock:
                if name not in self.last:
                    continue
                t, at = self.last[name]
                silent = now - self.heard[name]
                found = [self.timed(runner, hit, t, at) for runner in self.runners[name] for hit in runner.stale(t, silent)]
            events += [self.emit(cam, *one) for one in found]
        return events

    def camera_state(self, camera, state, since=None):
        """Report that a camera went "down" or came "up": an event of rule and type `camera` with data.state and no objects, to that camera's
        outputs, without media. since: aware datetime; for "down" the event's `start`, for "up" the start of the outage, which `end` closes.
        -> the event; None, logged, for a camera that is not running or another state"""
        cam = self.cameras.get(camera)
        if not cam or state not in ("down", "up"):
            log.error("no state '%s' of camera '%s' to report", state, camera)
            return None
        with self.lock:
            t = self.last[camera][0] if camera in self.last else 0.0
        event = new_event(camera, "camera", "camera", datetime.now().astimezone(), t, None, None, [], {"state": state}, site=self.config.system.site)
        if since:
            event.start = since.isoformat(timespec="milliseconds")
            event.end = event.time if state == "up" else None
        self.outbox.put(event, cam.outputs)
        if self.watch and state == "down":
            self.watch.lost(camera)
        return event

    def evidence(self, video, path, boxes):
        """the second message of events whose video is made: type `evidence`, media the video"""
        cam = self.cameras[video.camera]
        length, start = video.end - video.start, datetime.fromtimestamp(video.start).astimezone()
        data = {"events": [{"id": i, "offset": offset} for i, offset in video.events], "part": video.part, "seconds": round(length, 3), "boxes": boxes}
        event = new_event(cam.id, video.rule, "evidence", start + timedelta(seconds=length), length, None, None, [], data, 0, length,
                          self.config.system.site)
        event.t, event.media = 0.0, path
        self.outbox.put(event, cam.outputs)
        return event

    def timed(self, runner, hit, t, at):
        """-> the hit with its frame's times and, for the end of an alert, the `start` text the alert was sent with: the wall clock of a
        live stream jitters, so it cannot be computed twice"""
        phase, wall = hit.data.get("phase"), None
        if phase == "start" and runner.paired:
            wall = runner.walls[hit.start] = (at - timedelta(seconds=t - hit.start)).isoformat(timespec="milliseconds")
        elif phase == "end":
            wall = runner.walls.pop(hit.start, None)
        return runner, hit, t, at, wall

    def emit(self, cam, runner, hit, t, at, start):
        spec = runner.spec
        event = new_event(cam.id, spec.id, spec.type, at, t, runner.zone, runner.line, hit.tracks, hit.data, hit.start, hit.end, self.config.system.site)
        event.start = start or event.start
        event.boxes_t = t if hit.seen is None else hit.seen
        event.boxes_at = at - timedelta(seconds=t - event.boxes_t)
        if self.media:
            try:
                event.media = self.media(event)
            except Exception:
                log.exception("media of event %s", event.id)
        self.outbox.put(event, cam.outputs)
        if self.watch:
            moment = lambda text: datetime.fromisoformat(text or event.time).timestamp()
            self.watch.event(cam.id, spec.id, event.id, moment(event.start), moment(event.end))
        return event

    def set_threshold(self, camera, rule, name, value):
        """rule None: the camera's conf, else the rule's conf or score (None: a rule's conf is the camera's again). A rule's conf may never be
        below the camera's, so when both rise set the rules first and when both fall the camera first."""
        cam = self.cameras.get(camera)
        if not cam:
            raise ConfigError([f"{camera}: -: no running camera of this name"])
        where = f"cameras/{camera}.yaml"
        with self.lock:
            spec = next((s for s in cam.rules if s.id == rule), None)
            key = name if rule is None else f"rules.{rule}.{name}"
            if rule is not None and not spec:
                raise ConfigError([f"{where}: rules.{rule}: no rule of this name"])
            if not (name == "conf" or name == "score" and spec and hasattr(spec.params, "score")):
                raise ConfigError([f"{where}: {key}: not a threshold that can be set"])
            if value is None and spec and name == "conf":
                spec.conf = None
                return
            number = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            if not (number and 0 < value and (value < 1 or name == "score" and value == 1)):
                raise ConfigError([f"{where}: {key}: must be between 0 and 1"])
            if name == "score":
                spec.params.score = value
            elif spec:
                if value < cam.conf:
                    raise ConfigError([f"{where}: {key}: must not be below the conf of the camera, {cam.conf:g}"])
                spec.conf = value
            else:
                lower = [s.id for s in cam.rules if s.conf is not None and s.conf < value]
                if lower:
                    raise ConfigError([f"{where}: conf: rules {', '.join(lower)} have a lower conf"])
                cam.conf = value

    def close(self, timeout=10):
        self.finish()
        end = time.monotonic() + min(timeout, 2)
        while any(self.outbox.pending(name) for name in self.outbox.outputs) and time.monotonic() < end:
            time.sleep(0.05)
        self.outbox.close(timeout)
