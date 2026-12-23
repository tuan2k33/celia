"""Every `every` seconds of frame time, how many new tracks appeared, in the zone if one is named, in total and per class. A track is new
when it is first seen there; one unseen for `forget` seconds is forgotten. A period with none is reported only with `zeros: true`; the
part of a period that is left is reported at the end. Time the stream sent nothing for gives no periods."""
from collections import Counter

from pydantic import Field

from celia import plugins, rule


class Params(plugins.Params):
    zone: str | None = None
    every: float = Field(3600, gt=0)
    zeros: bool = False
    forget: float = Field(60, gt=0)


class Rule(rule.Rule):
    video = False

    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.seen, self.new, self.start, self.last = {}, Counter(), None, None

    def update(self, t, tracks):
        every, hits = self.params.every, []
        if self.start is None:
            self.start = t
        elif t - self.start >= every - 1e-6:
            hits = self.report(self.start + every)
            self.start += every * int((t - self.start + 1e-6) // every)
        self.seen = {i: at for i, at in self.seen.items() if t - at <= self.params.forget}
        for track in self.within(tracks, self.params.zone):
            if not track.held:
                if track.track_id not in self.seen:
                    self.new[track.cls] += 1
                self.seen[track.track_id] = t
        self.last = t
        return hits

    def report(self, end, **more):
        found, self.new = self.new, Counter()
        if not found and not self.params.zeros:
            return []
        data = {"count": found.total(), "classes": dict(found), "seconds": round(end - self.start, 3), **more}
        return [rule.Hit([], data, self.start, end)]

    def finish(self, cut):
        hits = [] if self.start is None else self.report(self.last, partial=True)
        self.seen, self.start = {}, None
        return hits
