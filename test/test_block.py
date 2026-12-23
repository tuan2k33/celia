import json, time
from datetime import timedelta

from celia.block import Block
from celia.config import load
from celia.outbox import Outbox
from conftest import ENV
from test_outputs import until


def box(x, y):
    return (x - 0.05, y - 0.2, x + 0.05, y)


def test_from_config_to_jsonl(site):
    site.add("file-cam", source="file:///tmp/a.mp4")
    site.add("live-cam")
    site.add("off", enabled=False)
    block = Block(load(site.root, ENV))
    assert sorted(block.runners) == ["file-cam", "live-cam"]
    events = []
    for n in range(15):
        events += block.feed("file-cam", n * 0.2, [(7, "person", 0.8, box(0.3, 0.4 if n < 3 else 0.6))])
        block.feed("live-cam", n * 0.2, [])
    until(lambda: block.outbox.pending() == 0)
    block.close()
    written = [json.loads(s) for s in (site.root / "output/events.jsonl").read_text().splitlines()]
    assert [(e["camera"], e["rule"], e["type"], e["t"], e["zone"], e["line"]) for e in written] == [
        ("file-cam", "count", "line_count", 0.6, None, "gate"), ("file-cam", "wait", "dwell", 1.0, "door", None)]
    assert [e.id for e in events] == [e["id"] for e in written]
    assert written[0]["objects"] == [{"track_id": 7, "class": "person", "score": 0.8, "box": list(box(0.3, 0.6))}]
    assert written[0]["data"] == {"direction": "in", "in": 1, "out": 0}
    assert events[0].time == (block.start + timedelta(seconds=0.6)).isoformat(timespec="milliseconds")


def test_close_sends_what_was_queued_just_before_it(site, monkeypatch):
    deliver = Outbox.deliver
    monkeypatch.setattr(Outbox, "deliver", lambda self, name: (time.sleep(0.2), deliver(self, name)))
    site.add()
    block = Block(load(site.root, ENV))
    block.camera_state("cam-1", "down")
    block.close()
    assert len((site.root / "output/events.jsonl").read_text().splitlines()) == 1


def test_a_stream_that_starts_over_resets_the_rules(site):
    site.add(source="file:///tmp/a.mp4")
    block = Block(load(site.root, ENV))
    stay = lambda: [e for n in range(10) for e in block.feed("cam-1", n * 0.2, [(1, "person", 0.8, box(0.3, 0.9))])]
    assert len(stay()) == 1 and len(stay()) == 1
    block.close()


def test_a_camera_that_goes_down_and_comes_back_is_an_event(site, caplog):
    site.system(site="north", media={})
    site.add()
    asked = []
    block = Block(load(site.root, ENV), media=asked.append)
    since = block.start - timedelta(seconds=30)
    down = block.camera_state("cam-1", "down", since)
    up = block.camera_state("cam-1", "up", since)
    assert block.camera_state("nope", "down") is None and block.camera_state("cam-1", "asleep") is None
    until(lambda: block.outbox.pending() == 0)
    block.close()
    written = [json.loads(s) for s in (site.root / "output/events.jsonl").read_text().splitlines()]
    assert [(e["camera"], e["rule"], e["type"], e["data"], e["objects"], e["site"]) for e in written] == [
        ("cam-1", "camera", "camera", {"state": s}, [], "north") for s in ("down", "up")]
    assert down.start == up.start == since.isoformat(timespec="milliseconds") and down.end is None and up.end == up.time and asked == []


def test_no_rule_may_be_called_camera(site):
    site.add(rules=[{"id": "camera", "type": "dwell", "zone": "door"}])
    assert load(site.root, ENV).problems == ["cameras/cam-1.yaml: rules.0.id: 'camera' is taken by the events about the camera itself"]
