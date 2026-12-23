"""What a rule file in rules/ builds on: `class Params(Params)` and `class Rule(Rule)` with update(t, tracks) -> [Hit].
A box is x1 y1 x2 y2 in 0..1 of the frame; zones and lines are tested against its anchor, the bottom centre (where the object stands).
`held` marks a track that is not in this frame but was seen within the rule's `lost` seconds; it keeps its last box.
`attributes` is {name: p}, p the probability that the object has it; a name that is absent is unknown, neither had nor lacked.
Hit.seen is the stream time of the frame its tracks and their boxes are from, when that is not the frame of the report.
Params may define refs() -> [(field, "zone" | "class" | "attribute", name)] to have those names checked against the camera; a fourth
element of an attribute names the classes it is read on, by default the rule's `classes`."""
from types import MappingProxyType
from typing import NamedTuple

from .plugins import Params


class Track(NamedTuple):
    track_id: int
    cls: str
    score: float
    box: tuple
    attributes: dict = MappingProxyType({})
    held: bool = False


class Hit(NamedTuple):
    tracks: list
    data: dict
    start: float | None = None
    end: float | None = None
    seen: float | None = None


def anchor(box):
    return (box[0] + box[2]) / 2, box[3]


def inside(point, polygon):
    x, y = point
    hit = False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            hit = not hit
    return hit


def has(track, name, want, score):
    """True when it is known that the track has (want) or lacks (not want) the attribute; `score` is the least p that counts as having it."""
    p = track.attributes.get(name)
    return p is not None and (p >= score) == want


class Rule:
    own_while = False
    on = True
    video = True

    def __init__(self, params, zones, lines):
        self.params, self.zones, self.lines = params, zones, lines
        self.others = []

    def within(self, tracks, zone):
        """those standing in the zone of this name, all of them without a zone"""
        return [k for k in tracks if inside(anchor(k.box), self.zones[zone])] if zone else list(tracks)

    def update(self, t, tracks):
        """tracks: those this rule is about; self.others: every track of the frame, whatever its class"""
        raise NotImplementedError

    def open(self):
        """-> [(since, sure, holds)] of what is going on and not over: since when, whether it has passed the rule's own test, and whether it
        still held in the last frame; the evidence video is kept for it"""
        return []

    def stale(self, silent):
        """The stream has sent nothing for `silent` seconds: -> hits of what that already closes."""
        return []

    def finish(self, cut):
        """Close what is open and forget every track. cut: what was open may have gone on (the schedule ended, a live stream was stopped),
        so report only what is already certain."""
        return []
