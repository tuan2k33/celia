"""Too many without the attribute for those with it: more than `max_per_one` objects lacking it per object having it, in the zone (the
whole frame without one), for `seconds`; breaks of up to `gap` seconds are ignored. Each track keeps what was last known of it, an object
never classified is not counted. One event when it is over, with its start, end and worst count, at the latest after `max_seconds` (`when` as in presence)."""
from pydantic import Field

from celia import rule
from celia.interval import Lasting, LastingParams


class Params(LastingParams):
    zone: str | None = None
    attribute: str
    score: float = Field(0.5, gt=0, le=1)
    max_per_one: float = Field(gt=0)
    seconds: float = Field(600, ge=0)
    gap: float = Field(5, ge=0)

    def refs(self):
        return [("attribute", "attribute", self.attribute)]


class Rule(Lasting):
    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.known = {}

    def look(self, tracks):
        name, score = self.params.attribute, self.params.score
        here = self.within(tracks, self.params.zone)
        self.known = {k.track_id: self.known.get(k.track_id) for k in tracks}
        for track in here:
            if name in track.attributes:
                self.known[track.track_id] = rule.has(track, name, True, score)
        kinds = [self.known[k.track_id] for k in here]
        having, lacking = kinds.count(True), kinds.count(False)
        excess = lacking - self.params.max_per_one * having
        return excess > 0, excess, here, {"with": having, "without": lacking}

    def finish(self, cut):
        self.known = {}
        return super().finish(cut)
