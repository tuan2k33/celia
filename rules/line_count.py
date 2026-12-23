"""An event per crossing of the line segment, "in" towards the right-hand side of the arrow from point 1 to point 2 (y down), with the totals.
A track changes side only once it is `margin` (0..1 of the frame) away from the line, so jitter on the line counts nothing."""
import math

from pydantic import Field

from celia import plugins, rule


class Params(plugins.Params):
    line: str
    margin: float = Field(0.01, ge=0, lt=0.5)


class Rule(rule.Rule):
    def __init__(self, params, zones, lines):
        super().__init__(params, zones, lines)
        self.states, self.totals = {}, {"in": 0, "out": 0}

    def update(self, t, tracks):
        (x1, y1), (x2, y2) = self.lines[self.params.line]
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        hits, states = [], {}
        for track in tracks:
            x, y = rule.anchor(track.box)
            d = (dx * (y - y1) - dy * (x - x1)) / length
            side, last, through = self.states.get(track.track_id, (0, None, False))
            if d:
                if last and (last[2] > 0) != (d > 0):
                    f = last[2] / (last[2] - d)
                    cx, cy = last[0] + f * (x - last[0]), last[1] + f * (y - last[1])
                    through = 0 <= (cx - x1) * dx + (cy - y1) * dy <= length * length
                last = x, y, d
            if d and abs(d) >= self.params.margin:
                new = 1 if d > 0 else -1
                if side and new != side and through:
                    direction = "in" if new > 0 else "out"
                    self.totals[direction] += 1
                    hits.append(rule.Hit([track], {"direction": direction, **self.totals}))
                side = new
            states[track.track_id] = side, last, through
        self.states = states
        return hits

    def finish(self, cut):
        self.states = {}
        return []
