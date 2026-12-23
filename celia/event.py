import json, uuid
from dataclasses import asdict, dataclass
from datetime import timedelta


@dataclass
class Event:
    """boxes_t, boxes_at: stream time and aware datetime of the frame the boxes of `objects` are from, for media; not part of the contract."""

    v: int
    id: str
    camera: str
    rule: str
    type: str
    time: str
    t: float
    zone: str | None
    line: str | None
    objects: list
    data: dict
    media: str | None = None
    start: str | None = None
    end: str | None = None
    site: str | None = None
    boxes_t = None
    boxes_at = None

    def json(self):
        return json.dumps(asdict(self), ensure_ascii=False)


def new_event(camera, rule, type, at, t, zone, line, tracks, data, start=None, end=None, site=None):
    """at: aware datetime of the frame, t: its position in the stream in seconds; start, end: stream positions of an event that lasted"""
    objects = [{"track_id": k.track_id, "class": k.cls, "score": k.score, "box": list(k.box)} for k in tracks]
    wall = lambda v: None if v is None else (at - timedelta(seconds=t - v)).isoformat(timespec="milliseconds")
    return Event(1, str(uuid.uuid7()), camera, rule, type, wall(t), round(t, 3), zone, line, objects, data, None, wall(start), wall(end), site)
