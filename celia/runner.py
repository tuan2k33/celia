import math

from .rule import Track, has

FORGET = 60


def centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class Runner:
    """One rule on one camera, with what every rule gets: class, conf, schedule and moving filters, the tolerance for a lost track and
    the cooldown per track, which forgets a track not seen for FORGET seconds (a tracker does not give its id again). `while` is here too:
    the rule only counts as long as an object of a class, maybe with an attribute, is there. A fixed object (negative track id) is only given to a rule that names its class in `classes`."""

    def __init__(self, spec, module, zones, lines, softmax=()):
        self.spec, self.rule, self.softmax = spec, module.Rule(spec.params, zones, lines), softmax
        self.zone, self.line = getattr(spec.params, "zone", None), getattr(spec.params, "line", None)
        self.seen, self.fired, self.origin, self.moved = {}, {}, {}, set()
        self.paired = getattr(spec.params, "when", None) == "both"
        self.alerts, self.walls = {}, {}
        self.running, self.on_at = False, None

    def switched_on(self, t, everything):
        """-> whether the rule gets this frame's tracks. A rule with intervals of its own is told `on` and breaks them itself; any other
        gets no tracks once `while` has been off for longer than its `gap`, or `lost` without one."""
        only = self.spec.only
        if not only:
            return True
        self.rule.on = any(k.cls == only.cls and (not only.attribute or has(k, only.attribute, only.want, only.score))
                           for k in self.rule.within(everything, only.zone))
        if self.rule.own_while:
            return True
        if self.rule.on:
            self.on_at = t
        return self.on_at is not None and t - self.on_at <= getattr(self.spec.params, "gap", self.spec.lost) + 1e-6

    def read(self, values):
        track = Track(*values)
        for labels in self.softmax:
            if any(name in track.attributes for name in labels):
                track = track._replace(attributes={**dict.fromkeys(labels, 0.0), **track.attributes})
        return track

    def wanted(self, t, track):
        spec = self.spec
        if track.track_id < 0:
            return track.cls in spec.classes
        if spec.classes and track.cls not in spec.classes or spec.conf is not None and track.score < spec.conf:
            return False
        if not spec.moving or track.track_id in self.moved:
            return True
        here = centre(track.box)
        first = self.origin.get(track.track_id, (here,))[0]
        self.origin[track.track_id] = first, t
        if math.dist(here, first) < spec.min_move:
            return False
        self.moved.add(track.track_id)
        return True

    def update(self, t, tracks, at=None):
        """at: aware datetime of the frame, needed by `schedule`"""
        spec = self.spec
        if spec.schedule and at and not spec.schedule.contains(at.astimezone()):
            return self.finish(True, t) if self.running else []
        self.running = True
        everything = [self.read(k) for k in tracks]
        now = {k.track_id: k for k in everything if self.wanted(t, k)}
        for i, track in now.items():
            self.seen[i] = t, track
        for i, (at_, track) in list(self.seen.items()):
            if i not in now:
                if t - at_ > spec.lost + 1e-6:
                    del self.seen[i]
                else:
                    now[i] = track._replace(held=True)
        self.origin = {i: (first, last) for i, (first, last) in self.origin.items() if i in self.seen or t - last <= spec.lost + 1e-6}
        self.moved &= self.origin.keys() | self.seen.keys()
        self.rule.others = everything
        for track in everything:
            if track.track_id in self.fired:
                self.fired[track.track_id] = self.fired[track.track_id][0], t
        return self.fresh(t, self.rule.update(t, list(now.values()) if self.switched_on(t, everything) else []))

    def fresh(self, t, found):
        """-> the hits the cooldown lets through. The end of an alert follows its start: sent if that was, whatever the cooldown says."""
        cooldown = self.spec.cooldown if t is not None else 0
        if cooldown:
            gone = max(FORGET, self.spec.lost)
            self.fired = {i: (at, seen) for i, (at, seen) in self.fired.items() if t - at < cooldown - 1e-6 and t - seen <= gone}
        hits = []
        for hit in found:
            phase = hit.data.get("phase")
            if phase == "end" and hit.start in self.alerts:
                if self.alerts.pop(hit.start):
                    hits.append(hit)
                continue
            ids = [k.track_id for k in hit.tracks]
            muted = bool(cooldown and ids) and all(i in self.fired for i in ids)
            if phase == "start" and self.paired:
                self.alerts[hit.start] = not muted
            if muted:
                continue
            if cooldown:
                self.fired.update(dict.fromkeys(ids, (t, t)))
            hits.append(hit)
        return hits

    def open(self):
        return self.rule.open() if self.running else []

    def stale(self, t, silent):
        """-> hits closed by a stream that has sent nothing for `silent` seconds since the frame at t"""
        return self.fresh(t, self.rule.stale(silent))

    def finish(self, cut, t=None):
        """-> hits of what was still open; the rule then starts from nothing"""
        hits = self.fresh(t, self.rule.finish(cut))
        self.seen, self.fired, self.origin, self.moved, self.alerts, self.running, self.on_at = {}, {}, {}, set(), {}, False, None
        return hits
