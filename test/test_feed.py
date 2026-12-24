import json, threading, time

import pytest

from celia.config import load
from celia.config import REPO
from celia.feed import Clock, FrameQueue, normalise, plan, resize_config, tracker_config
from conftest import ENV


def ready(site, **meta):
    (site.root / "weight/toy/model.json").write_text(json.dumps({"batch": 2, "size": [384, 640], **meta}))
    return load(site.root, ENV)


def test_plan_orders_the_enabled_cameras(site):
    site.add("b")
    site.add("a", source="rtspt://h/s")
    site.add("off", enabled=False, model="other")
    cameras, meta, labels, problems = plan(ready(site))
    assert [c.id for c in cameras] == ["a", "b"] and labels == ["person", "truck"] and meta["batch"] == 2 and problems == []


def test_one_missing_file_does_not_stop_the_others(site):
    site.add("good")
    site.add("gone", source="file:///no/such.mp4")
    cameras, _, _, problems = plan(ready(site))
    assert [c.id for c in cameras] == ["good"] and problems == ["cameras/gone.yaml: source: no such file"]


def test_what_cannot_run(site):
    for name in ("a", "b", "c"):
        site.add(name)
    cameras, _, _, problems = plan(ready(site, rate=4))
    text = "\n".join(problems)
    assert cameras == [] and "3 enabled cameras, the engine of toy takes 2" in text and "exported for 4" in text
    site.system(infer_fps=2.5)
    assert "whole number" in "\n".join(plan(ready(site))[3])
    (site.root / "weight/other").mkdir()
    for f in (site.root / "weight/toy").iterdir():
        (site.root / "weight/other" / f.name).write_bytes(f.read_bytes())
    site.add("c", model="other")
    assert "must share one model, not other, toy" in "\n".join(plan(ready(site))[3])


def test_a_background_model_at_its_rate(site):
    site.add()
    assert plan(ready(site, rate=5.0))[3] == []


def test_a_model_is_letterboxed_unless_its_model_json_says_stretch(site):
    site.add()
    assert "maintain-aspect-ratio=1" in resize_config({})
    assert "maintain-aspect-ratio=1" in resize_config({"resize": "letterbox"})
    assert "maintain-aspect-ratio=0" in resize_config({"resize": "stretch"})
    cameras, meta, _, problems = plan(ready(site, resize="stretch"))
    assert problems == [] and "maintain-aspect-ratio=0" in resize_config(meta)
    cameras, _, _, problems = plan(ready(site, resize="crop"))
    assert cameras == [] and "weight/toy/model.json: resize: letterbox or stretch, not 'crop'" in problems


def test_stream_time_starts_at_zero_and_restarts_when_the_timestamps_do():
    clock = Clock()
    assert [clock(n) for n in (7_000_000_000, 7_200_000_000, 8_000_000_000)] == [0, 0.2, 1]
    assert clock(1_000_000_000) == 0 and clock(1_500_000_000) == 0.5


def test_boxes_are_fractions_of_the_frame():
    assert normalise(320, 180, 640, 360, 1280, 720) == (0.25, 0.25, 0.75, 0.75)
    assert normalise(-5, 700, 2000, 100, 1280, 720) == (0, 0.9722, 1, 1)


def test_full_queue_drops_the_oldest_live_frame_and_counts_it():
    q = FrameQueue(3)
    q.put("file", False, 1)
    for n in range(2, 6):
        q.put("live", True, n)
    q.close()
    q.put("live", True, 6)
    assert [q.get() for _ in range(4)] == [("file", 1), ("live", 4), ("live", 5), None]
    assert q.dropped == {"live": 2}


def test_full_queue_makes_a_file_wait():
    q = FrameQueue(2)
    done = []
    t = threading.Thread(target=lambda: [q.put("file", False, n) or done.append(n) for n in range(4)], daemon=True)
    t.start()
    time.sleep(0.05)
    assert done == [0, 1]
    assert [q.get()[1] for _ in range(4)] == [0, 1, 2, 3]
    t.join(1)
    assert not t.is_alive() and not q.dropped


@pytest.mark.parametrize("text", ["person\ntruck", "person\ntruck\n", "person\r\n\ntruck\r\n\n", " person \ntruck\n  \n"])
def test_labels_are_read_as_the_config_reads_them(site, text):
    site.add()
    (site.root / "weight/toy/labels.txt").write_bytes(text.encode())
    assert plan(ready(site))[2] == ["person", "truck"]


def test_the_tracker_keeps_an_unseen_object_two_seconds_at_any_rate():
    for kind in ("steady", "fast"):
        template = (REPO / f"deepstream/tracker_{kind}.yml").read_text()
        for fps, frames in ((10, 20), (15, 30), (5, 10)):
            assert f"maxShadowTrackingAge: {frames}\n" in tracker_config(template, fps)
