"""For rules about something that lasts: from the first frame where it holds to the last, over breaks of at most `gap` seconds."""
from typing import Literal

from pydantic import Field

from . import plugins, rule

JUMP = 5


class Interval:
    def __init__(self, gap, longest=None):
        self.gap, self.longest, self.start, self.last, self.state = gap, longest, None, None, {}

    def step(self, t, holds):
        """-> (start, end, state) of an interval this frame closes, else None. While `start` is set the rule fills `state`.
        An interval of `longest` seconds is closed and the next one starts afresh; so is one with no frames for gap + JUMP seconds."""
        closed = None
        if self.start is not None and t - self.last > self.gap + (JUMP if holds else 0) + 1e-6:
            closed = self.close()
        if holds:
            if self.start is None:
                self.start, self.state = t, {}
            self.last = t
            if self.longest and not closed and t - self.start >= self.longest - 1e-6:
                closed = self.close()
        return closed

    def open(self, t, seconds):
        return [] if self.start is None else [(self.start, self.last - self.start >= seconds - 1e-6, self.last == t)]

    def close(self):
        if self.start is None:
            return None
        closed, self.start = (self.start, self.last, self.state), None
        return closed


class LastingParams(plugins.Params):
    seconds: float = Field(ge=0)
    gap: float = Field(ge=0)
    when: Literal["start", "end", "both"] = "end"
    max_seconds: float | None = Field(3600, gt=0)


class Lasting(rule.Rule):
    """A condition that lasts, reported when it is over (`when: end`), at the moment it has lasted `seconds` (`start`, no `end` yet) or
    both, told apart by data.phase and paired by the same `start`. Only with `end` is a long one split at `max_seconds`: with an alert
    sent there is nothing to be silent about. A subclass gives look(tracks) -> (holds, how bad, those tracks, numbers for data).
    `while` going off is a break like any other, up to `gap`."""

    own_while = True

    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.interval, self.now = Interval(params.gap, params.max_seconds if params.when == "end" else None), None

    def look(self, tracks):
        raise NotImplementedError

    def update(self, t, tracks):
        holds, worse, here, numbers = self.look(tracks)
        holds = holds and self.on
        self.now = t
        hits = self.report(self.interval.step(t, holds))
        start, state = self.interval.start, self.interval.state
        if not holds or start is None:
            return hits
        rank = worse, sum(not k.held for k in here)
        if rank >= state.get("rank", rank):
            state.update(rank=rank, tracks=here, numbers=numbers, seen=t)
        if self.params.when != "end" and not state.get("alerted") and t - start >= self.params.seconds - 1e-6:
            state["alerted"] = True
            hits.append(rule.Hit(here, {"phase": "start", "seconds": round(t - start, 3), **numbers}, start))
        return hits

    def open(self):
        return self.interval.open(self.now, self.params.seconds)

    def report(self, closed, **more):
        if not closed or self.params.when == "start" or closed[1] - closed[0] < self.params.seconds - 1e-6 or not closed[2]:
            return []
        start, end, state = closed
        data = {"phase": "end", "seconds": round(end - start, 3), **state["numbers"], **more}
        return [rule.Hit(state["tracks"], data, start, end, state["seen"])]

    def stale(self, silent):
        return self.finish(True) if silent > self.params.gap + JUMP else []

    def finish(self, cut):
        return self.report(self.interval.close(), **({"open": True} if cut else {}))
