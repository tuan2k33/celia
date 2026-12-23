"""One event when a track has had (`is: true`) or lacked (`is: false`) the attribute for `seconds`; nothing more while that goes on.
Frames where it is not known count neither way; after `gap` seconds without a matching frame it starts over, and so it needs `share` of
the known frames to match. `given` limits the rule to tracks known to have (true) or lack (false) other attributes."""
from pydantic import Field

from celia import plugins, rule


class Params(plugins.Params):
    zone: str | None = None
    attribute: str
    want: bool = Field(True, alias="is")
    score: float = Field(0.5, gt=0, le=1)
    seconds: float = Field(2, ge=0)
    gap: float = Field(2, ge=0)
    share: float = Field(0.7, gt=0, le=1)
    given: dict[str, bool] = Field(default_factory=dict)

    def refs(self):
        return [("attribute", "attribute", self.attribute)] + [(f"given.{name}", "attribute", name) for name in self.given]


class Rule(rule.Rule):
    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.states, self.now = {}, None

    def update(self, t, tracks):
        p, hits = self.params, []
        self.now = t
        self.states = {k.track_id: self.states[k.track_id] for k in tracks if k.track_id in self.states}
        for track in self.within(tracks, p.zone):
            state = self.states.get(track.track_id)
            if state and t - state["last"] > p.gap + 1e-6:
                state = None
                del self.states[track.track_id]
            if track.held or p.attribute not in track.attributes or not all(rule.has(track, n, v, 0.5) for n, v in p.given.items()):
                continue
            matches = rule.has(track, p.attribute, p.want, p.score)
            if not state:
                if not matches:
                    continue
                state = self.states[track.track_id] = {"since": t, "matched": 0, "known": 0, "done": False}
            state["known"] += 1
            if not matches:
                continue
            state["matched"] += 1
            state["last"] = t
            if not state["done"] and t - state["since"] >= p.seconds - 1e-6 and state["matched"] >= p.share * state["known"]:
                state["done"] = True
                data = {"seconds": round(t - state["since"], 3), "attribute": p.attribute, "is": p.want, "p": round(track.attributes[p.attribute], 3)}
                hits.append(rule.Hit([track], data))
        return hits

    def open(self):
        return [(s["since"], s["done"], s["last"] == self.now) for s in self.states.values()]

    def finish(self, cut):
        self.states = {}
        return []
