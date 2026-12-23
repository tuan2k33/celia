"""test/examples is a config root with one camera per typical use; here each runs on made-up tracks."""
import shutil
from datetime import datetime, timedelta

import pytest

from celia.block import Block
from celia.config import REPO, load

EXAMPLES = REPO / "test/examples"
MODELS = {"role": "staff", "phone": "phone", "helmet": "helmet", "gate": "open"}


@pytest.fixture
def block(tmp_path):
    shutil.copytree(EXAMPLES, tmp_path, dirs_exist_ok=True, ignore=shutil.ignore_patterns("output"))
    for name, attribute in MODELS.items():
        (tmp_path / f"weight/{name}").mkdir(parents=True)
        (tmp_path / f"weight/{name}/model.json").write_text(f'{{"attributes": [["no_{attribute}", "{attribute}"]]}}')
        (tmp_path / f"weight/{name}/model.engine").write_text("")
    (tmp_path / "weight/yolo26n").mkdir()
    for name, text in (("labels.txt", "person\n"), ("model.json", "{}"), ("model.engine", "")):
        (tmp_path / "weight/yolo26n" / name).write_text(text)
    config = load(tmp_path, {})
    assert config.problems == [] and len(config.cameras) == 8
    block = Block(config)
    yield block
    block.close()


def person(i, t, walking=True, x=0.3, **attributes):
    x += 0.05 * (int(t) % 2) if walking else 0
    return (i, "person", 0.9, (x - 0.02, 0.5, x + 0.02, 0.9), attributes)


def run(block, camera, seconds, scene, clock="10:00"):
    """scene(t) -> tracks, a frame a second -> the events, what is open at the end included"""
    start = datetime.fromisoformat(f"2026-12-23T{clock}").astimezone()
    events = [e for t in range(seconds) for e in block.feed(camera, t, scene(t), start + timedelta(seconds=t))]
    return events + block.finish(camera)


def test_the_examples_load_without_models():
    config = load(EXAMPLES, {}, check_models=False)
    assert config.problems == [] and len(config.cameras) == 8


def queue(staff, total=8):
    return lambda t: [person(i, t, x=0.1 * i, staff=0.9 if i <= staff else 0.1) for i in range(1, total + 1)]


def test_too_few_staff_for_the_queue(block):
    camera = "too-few-staff-for-the-queue"
    event, = run(block, camera, 400, queue(1))
    assert (event.rule, event.data["with"], event.data["without"], event.data["seconds"]) == ("quiet", 1, 7, 399)
    assert run(block, camera, 400, queue(2)) == []
    assert run(block, camera, 250, queue(1)) == []
    assert run(block, camera, 400, queue(1), clock="12:00") == []


def test_briefing_too_short_or_not_all_on_time(block):
    camera = "briefing-too-short-or-not-all-on-time"
    pair = lambda t: [person(1, t), person(2, t, x=0.6)]
    event, = run(block, camera, 100, lambda t: pair(t) if t < 60 else [])
    assert event.data["report"] == "invalid" and event.data["seconds"] == 60
    assert run(block, camera, 200, lambda t: pair(t) if t < 150 else []) == []
    event, = run(block, camera, 250, lambda t: pair(t) + ([person(3, t, x=0.45)] if t > 40 else []) if t < 200 else [])
    assert event.data["late"] == [3] and event.data["early"] == []


def test_briefing_held_long_enough(block):
    camera = "briefing-held-long-enough"
    pair = lambda until: lambda t: [person(1, t), person(2, t, x=0.6)] if t < until else []
    event, = run(block, camera, 200, pair(150))
    assert event.data["report"] == "valid" and event.start[11:19] == "10:00:00"
    assert run(block, camera, 200, pair(60)) == []


def test_long_stay_at_the_loading_dock(block):
    camera = "long-stay-at-the-loading-dock"
    visit = lambda t: [person(1, t)] if t < 200 or 1000 < t < 1200 else []
    event, = run(block, camera, 3000, visit)
    assert event.data["seconds"] >= 1198 and event.data["count"] == 1
    assert run(block, camera, 2000, lambda t: [person(1, t)] if t < 200 else []) == []


def test_person_in_the_driveway_while_the_gate_is_open(block):
    camera = "person-in-the-driveway-while-the-gate-is-open"
    gate = lambda p: (-1, "gate", 1.0, (0.70, 0.10, 0.76, 0.22), {"open": p})
    scene = lambda p, walking=True: lambda t: [person(1, t, walking), gate(p)]
    alert, event = run(block, camera, 30, scene(0.9))
    assert [alert.data["phase"], event.data["phase"]] == ["start", "end"] and alert.start == event.start and alert.end is None
    assert event.data["count"] == 1 and [o["class"] for o in event.objects] == ["person"]
    assert run(block, camera, 30, scene(0.1)) == []
    assert run(block, camera, 30, scene(0.9, walking=False)) == []


def test_staff_using_a_phone(block):
    camera = "staff-using-a-phone"
    event, = run(block, camera, 20, lambda t: [person(1, t, staff=0.9, phone=0.8)])
    assert (event.type, event.t) == ("attribute", 1)
    assert run(block, camera, 20, lambda t: [person(2, t, staff=0.1, phone=0.8)]) == []
    assert run(block, camera, 20, lambda t: [person(3, t, staff=0.9, phone=0.2)]) == []


def test_person_without_a_helmet_in_the_yard(block):
    camera = "person-without-a-helmet-in-the-yard"
    event, = run(block, camera, 20, lambda t: [person(1, t, helmet=0.1)])
    assert event.data["is"] is False and event.start is None
    assert run(block, camera, 20, lambda t: [person(2, t, walking=False, helmet=0.1)]) == []
    assert run(block, camera, 20, lambda t: [person(3, t, helmet=0.8)]) == []


def test_no_helmet_while_the_gate_is_open(block):
    camera = "no-helmet-while-the-gate-is-open"
    gate = lambda p: (-1, "gate", 1.0, (0.70, 0.10, 0.76, 0.22), {"open": p})
    bare = lambda i, p: lambda t: [person(i, t, helmet=0.1), gate(p)]
    event, = run(block, camera, 20, bare(1, 0.9))
    assert (event.rule, event.data["is"]) == ("no-helmet", False)
    assert run(block, camera, 20, bare(2, 0.1)) == []
    assert run(block, camera, 20, lambda t: [person(3, t, helmet=0.9), gate(0.9)]) == []
    event, = run(block, camera, 20, lambda t: [person(4, t, helmet=0.1), gate(0.1 if t < 10 else 0.9)])
    assert event.t == 12
