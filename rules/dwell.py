"""One event when a track has stayed in the zone for `seconds`; nothing more while it stays. Leaving the zone starts it over."""
from pydantic import Field

from celia import plugins, rule


class Params(plugins.Params):
    zone: str
    seconds: float = Field(5, gt=0)


class Rule(rule.Rule):
    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.stays = {}

    def update(self, t, tracks):
        zone, hits, stays = self.zones[self.params.zone], [], {}
        for track in tracks:
            if not rule.inside(rule.anchor(track.box), zone):
                continue
            since, done = self.stays.get(track.track_id, (t, False))[:2]
            if not done and not track.held and t - since >= self.params.seconds - 1e-6:
                done = True
                hits.append(rule.Hit([track], {"seconds": round(t - since, 3)}))
            stays[track.track_id] = since, done, not track.held
        self.stays = stays
        return hits

    def open(self):
        return list(self.stays.values())

    def finish(self, cut):
        self.stays = {}
        return []
