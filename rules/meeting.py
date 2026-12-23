"""A meeting lasts while at least `min` people are in the zone, over breaks of up to `gap` seconds. A participant is someone seen there
for `grace` seconds; late: came more than `grace` after the start; early: left before `seconds` had passed and more than `grace` before
the end. Valid: lasted `seconds` and, if `punctual`, nobody late or early. One event when it is over, for the `report`ed kind only, with those there when it was fullest."""
from typing import Literal

from pydantic import Field

from celia import plugins, rule
from celia.interval import JUMP, Interval


class Params(plugins.Params):
    zone: str | None = None
    min: int = Field(2, ge=2)
    seconds: float = Field(300, gt=0)
    gap: float = Field(30, ge=0)
    grace: float = Field(10, ge=0)
    punctual: bool = True
    report: Literal["valid", "invalid"] = "invalid"
    max_seconds: float = Field(14400, gt=0)


class Rule(rule.Rule):
    own_while = True

    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.interval, self.pruned, self.now = Interval(params.gap, params.max_seconds), 0, None

    def update(self, t, tracks):
        here = self.within(tracks, self.params.zone)
        holds = self.on and len(here) >= self.params.min
        self.now = t
        closed = self.interval.step(t, holds)
        if self.interval.start is not None:
            people = self.interval.state.setdefault("people", {})
            for track in here:
                if not track.held:
                    people[track.track_id] = people.get(track.track_id, (t,))[0], t
            rank = len(here), sum(not k.held for k in here)
            if rank >= self.interval.state.get("rank", rank):
                self.interval.state.update(rank=rank, count=len(here), tracks=here, seen=t)
            self.forget(t, people)
        return self.report(closed, False)

    def open(self):
        return [(since, False, holds) for since, _, holds in self.interval.open(self.now, 0)]

    def forget(self, t, people):
        """drop, now and then, those seen too briefly to take part and gone since"""
        p, unseen = self.params, self.params.gap + self.params.grace
        if not 0 <= t - self.pruned <= unseen:
            self.pruned = t
            for i in [i for i, (first, last) in people.items() if last - first < p.grace - 1e-6 and t - last > unseen]:
                del people[i]

    def report(self, closed, cut):
        p = self.params
        if not closed:
            return []
        start, end, state = closed
        long_enough = end - start >= p.seconds - 1e-6
        people = {i: v for i, v in state.get("people", {}).items() if v[0] <= end and v[1] - v[0] >= p.grace - 1e-6}
        if len(people) < p.min or cut and not long_enough:
            return []
        late = [i for i, (first, _) in people.items() if first - start > p.grace + 1e-6]
        early = [i for i, (_, last) in people.items() if last < min(start + p.seconds, end - p.grace) - 1e-6]
        kind = "valid" if long_enough and not (p.punctual and (late or early)) else "invalid"
        if kind != p.report:
            return []
        data = {"report": kind, "seconds": round(end - start, 3), "count": state["count"], "participants": len(people), "late": late, "early": early}
        return [rule.Hit(state["tracks"], data | ({"open": True} if cut else {}), start, end, state["seen"])]

    def stale(self, silent):
        return self.finish(True) if silent > self.params.gap + JUMP else []

    def finish(self, cut):
        return self.report(self.interval.close(), cut)
