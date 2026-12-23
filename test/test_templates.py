import time
from datetime import datetime, timedelta

import pytest

from celia.block import Block
from celia.config import load
from celia.runner import Runner
from conftest import ENV

ZONES = {"area": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], "lamp": [(0.8, 0.0), (1.0, 0.0), (1.0, 0.3), (0.8, 0.3)]}
LABELS = [["no_helmet", "helmet"], ["no_phone", "phone"], ["no_staff", "staff"], ["no_on", "on"], ["idle", "welding", "cutting"]]
LAMP = (-1, "signal", 1.0, (0.85, 0.05, 0.9, 0.2))


def make(site, rule):
    import json
    folder = site.root / "weight/kind"
    folder.mkdir(exist_ok=True)
    (folder / "model.json").write_text(json.dumps({"attributes": LABELS}))
    (folder / "model.engine").write_text("")
    site.add(rules=[rule], zones={k: [list(p) for p in v] for k, v in ZONES.items()}, attributes=[{"model": "kind", "on": ["person", "signal"]}],
             fixed={"light": {"class": "signal", "box": list(LAMP[3])}})
    config = load(site.root, ENV)
    assert config.problems == []
    cam = config.cameras["cam-1"]
    spec = cam.rules[0]
    return Runner(spec, config.rules[spec.type], ZONES, {}, cam.softmax)


def person(i=1, x=0.25, score=0.9, **attributes):
    return (i, "person", score, (x - 0.05, 0.5, x + 0.05, 0.9), attributes)


def lamp(**attributes):
    return (*LAMP, attributes)


def run(runner, *parts, step=1, finish=True, cut=False):
    """parts: (seconds, tracks) one after the other -> [(frame t of the report, hit)]"""
    frames = [tracks for seconds, tracks in parts for _ in range(int(seconds / step))]
    out = [(n * step, hit) for n, tracks in enumerate(frames) for hit in runner.update(n * step, tracks)]
    return out + ([(None, hit) for hit in runner.finish(cut)] if finish else [])


def spans(out):
    return [(t, hit.start, hit.end, hit.data.get("count")) for t, hit in out]


def presence(site, **more):
    return make(site, {"id": "p", "type": "presence", "zone": "area", "classes": ["person"], "seconds": 10, "gap": 3, "lost": 0, **more})


def test_presence_reports_once_with_start_end_and_largest_count(site):
    out = run(presence(site), (5, [person()]), (5, [person(), person(2, 0.3)]), (2, []), (5, [person()]), (10, []))
    assert spans(out) == [(20, 0, 16, 2)]


def test_presence_too_short_or_outside_the_zone_is_nothing(site):
    assert run(presence(site), (8, [person()]), (10, []), (30, [person(x=0.7)])) == []


def test_presence_open_at_the_end_of_a_video_and_after_max_seconds(site):
    assert spans(run(presence(site), (15, [person()]))) == [(None, 0, 14, 1)]
    assert run(presence(site), (15, [person()]), cut=True)[0][1].data["open"] is True
    out = run(presence(site, max_seconds=20), (45, [person()]), finish=False)
    assert spans(out) == [(20, 0, 20, 1), (41, 21, 41, 1)]


def phases(out):
    return [(t, hit.data["phase"], hit.start, hit.end, hit.data["count"]) for t, hit in out]


def test_presence_can_alert_at_once_and_report_the_end(site):
    parts = (25, [person()]), (3, [person(), person(2, 0.3)]), (10, [])
    assert phases(run(presence(site, when="both"), *parts)) == [(10, "start", 0, None, 1), (31, "end", 0, 27, 2)]
    assert phases(run(presence(site, when="start"), *parts)) == [(10, "start", 0, None, 1)]
    assert phases(run(presence(site), *parts)) == [(31, "end", 0, 27, 2)]
    assert run(presence(site, when="both"), (8, [person()]), (10, [])) == []


def test_a_long_interval_with_an_alert_is_not_split_and_ends_on_finish(site):
    out = run(presence(site, when="both", max_seconds=20), (100, [person()]), cut=True)
    assert phases(out) == [(10, "start", 0, None, 1), (None, "end", 0, 99, 1)] and out[1][1].data["open"] is True
    out = run(presence(site, when="start", max_seconds=20), (100, [person()]))
    assert len(out) == 1


def test_cooldown_never_swallows_the_end_of_a_sent_alert(site):
    parts = (20, [person()]), (10, []), (20, [person()]), (10, [])
    got = phases(run(presence(site, when="both", cooldown=1000), *parts))
    assert [(phase, start) for _, phase, start, _, _ in got] == [("start", 0), ("end", 0)]
    got = phases(run(presence(site, when="both", cooldown=5), *parts))
    assert [(phase, start) for _, phase, start, _, _ in got] == [("start", 0), ("end", 0), ("start", 30), ("end", 30)]
    assert len(run(presence(site, cooldown=1000), *parts)) == 1


def test_both_events_carry_the_same_start_even_when_the_wall_clock_jitters(site):
    site.add(rules=[{"id": "p", "type": "presence", "zone": "door", "classes": ["person"], "seconds": 2, "when": "both"}])
    block = Block(load(site.root, ENV))
    start = datetime(2026, 12, 23, 10).astimezone()
    events = [e for n in range(20) for e in block.feed("cam-1", n * 0.2, [person()[:4]], start + timedelta(seconds=n * 0.2 + (n % 3) * 0.05))]
    events += block.finish()
    block.close()
    assert [e.data["phase"] for e in events] == ["start", "end"] and events[0].start == events[1].start and events[0].end is None


def test_presence_at_most(site):
    rule = presence(site, max=1, seconds=5)
    out = run(rule, (4, [person(), person(2, 0.3)]), (8, [person()]), (8, [person(), person(2, 0.3)]))
    assert spans(out) == [(15, 4, 11, 1)]


def test_presence_while_a_signal_is_on(site):
    only = {"class": "signal", "zone": "lamp", "attribute": "on", "score": 0.6}
    make_rule = lambda: presence(site, **{"while": only})
    assert run(make_rule(), (20, [person(), lamp(on=0.1)])) == []
    assert run(make_rule(), (20, [person(), lamp()])) == []
    out = run(make_rule(), (5, [person(), lamp(on=0.1)]), (15, [person(), lamp(on=0.9)]), (10, [person(), lamp(on=0.1)]))
    assert spans(out) == [(23, 5, 19, 1)]


def meeting(site, **more):
    return make(site, {"id": "m", "type": "meeting", "zone": "area", "classes": ["person"], "seconds": 60, "gap": 10, "grace": 5, "lost": 0, **more})


A, B, C = person(1, 0.1), person(2, 0.2), person(3, 0.3)


def test_a_short_meeting_is_invalid(site):
    out = run(meeting(site), (30, [A, B]), (20, [A]))
    assert [(h.start, h.end, h.data["report"], h.data["participants"]) for _, h in out] == [(0, 29, "invalid", 2)]
    assert run(meeting(site, report="valid"), (30, [A, B]), (20, [A])) == []
    assert run(meeting(site), (30, [A])) == []


def test_late_and_early_make_a_long_meeting_invalid(site):
    parts = (20, [A, B]), (30, [A, B, C]), (20, [A, C]), (20, [])
    (_, hit), = run(meeting(site), *parts)
    assert (hit.data["late"], hit.data["early"], hit.data["count"]) == ([3], [2], 3)
    assert run(meeting(site, report="valid"), *parts) == []
    assert len(run(meeting(site, report="valid", punctual=False), *parts)) == 1


def test_a_valid_meeting(site):
    (_, hit), = run(meeting(site, report="valid"), (90, [A, B]), (20, []))
    assert (hit.data["seconds"], hit.data["late"], hit.data["early"]) == (89, [], [])


def test_a_meeting_cut_off_before_it_is_long_enough_is_not_judged(site):
    assert run(meeting(site), (30, [A, B]), cut=True) == []
    assert len(run(meeting(site), (30, [A, B]))) == 1


def helmet(site, **more):
    return make(site, {"id": "h", "type": "attribute", "classes": ["person"], "attribute": "helmet", "is": False, "score": 0.6, "seconds": 3, **more})


def test_lacking_an_attribute_once(site):
    out = run(helmet(site), (10, [person(helmet=0.2)]))
    assert [(t, h.data["seconds"], h.start) for t, h in out] == [(3, 3, None)]
    assert run(helmet(site), (10, [person(helmet=0.7)])) == []


def test_unknown_neither_has_nor_lacks(site):
    assert run(helmet(site), (10, [person()])) == []
    assert run(helmet(site, **{"is": True}), (10, [person()])) == []
    off, unknown = [person(helmet=0.1)], [person()]
    assert [t for t, _ in run(helmet(site), (2, off), (1, unknown), (3, off))] == [3]
    assert run(helmet(site), (2, off), (3, unknown), (3, off)) == []


def test_an_attribute_that_flickers_starts_over_or_is_not_enough(site):
    on, off = [person(helmet=0.9)], [person(helmet=0.1)]
    assert run(helmet(site), (2, off), (3, on), (2, off), (3, on)) == []
    assert run(helmet(site, seconds=8), *[(1, off), (1, on)] * 10) == []


def test_given_another_attribute(site):
    rule = {"attribute": "phone", "is": True, "score": 0.5, "given": {"staff": True}}
    assert run(helmet(site, **rule), (10, [person(phone=0.9, staff=0.1)])) == []
    assert run(helmet(site, **rule), (10, [person(phone=0.9)])) == []
    assert len(run(helmet(site, **rule), (10, [person(phone=0.9, staff=0.8)]))) == 1


def test_softmax_a_better_label_means_lacking_the_others(site):
    rule = {"attribute": "welding", "is": False}
    assert len(run(helmet(site, **rule), (10, [person(idle=0.8)]))) == 1
    assert run(helmet(site, **rule), (10, [person(welding=0.8)])) == []
    assert run(helmet(site, **rule), (10, [person()])) == []


def test_moving_skips_what_never_moved_and_conf_is_the_rules(site):
    still = [person(helmet=0.1)]
    assert run(helmet(site, moving=True), (20, still)) == []
    walk = [(1, [person(x=0.1 + 0.02 * n, helmet=0.1)]) for n in range(10)]
    assert [t for t, _ in run(helmet(site, moving=True), *walk)] == [4]
    assert run(helmet(site, conf=0.5), (10, [person(score=0.4, helmet=0.1)])) == []


def test_moving_survives_a_missed_frame_and_forgets_tracks_that_left(site):
    walker = lambda n: [person(x=0.1 + 0.004 * n, helmet=0.1)]
    runner = helmet(site, moving=True)
    out = run(runner, *[(1, walker(n) if n % 3 else []) for n in range(1, 20)], finish=False)
    assert len(out) == 1
    runner.update(100, [])
    assert runner.origin == {} and runner.moved == set()


def test_a_fixed_object_counts_only_when_its_class_is_named(site):
    rule = {"id": "p", "type": "presence", "seconds": 1}
    assert run(make(site, rule), (10, [lamp()])) == []
    assert len(run(make(site, {**rule, "classes": ["signal"]}), (10, [lamp()]))) == 1


def test_ratio(site):
    rule = {"id": "r", "type": "ratio", "classes": ["person"], "attribute": "staff", "max_per_one": 2, "seconds": 10, "gap": 3, "lost": 0}
    staff, others = person(1, staff=0.9), [person(i, staff=0.1) for i in (2, 3, 4)]
    assert run(make(site, rule), (30, [staff, *others[:2]])) == []
    assert run(make(site, rule), (30, [person(1), person(2)])) == []
    out = run(make(site, rule), (20, [staff, *others]), (2, [staff, person(5, staff=0.9), *others]), (5, [person(1), *[person(i) for i in (2, 3, 4)]]), (20, [staff]))
    assert [(h.start, h.end, h.data["with"], h.data["without"]) for _, h in out] == [(0, 26, 1, 3)]


@pytest.mark.parametrize("schedule, hours", [
    ({"days": ["wed"], "from": "08:00", "to": "17:00"}, {8, 16}),
    ({"days": ["wed"], "from": "22:00", "to": "06:00"}, {22, 23, 2}),
])
def test_schedule(site, schedule, hours):
    wednesday = datetime(2026, 12, 23).astimezone()
    seen = set()
    for hour in (2, 7, 8, 16, 17, 22, 23, 26):
        runner = make(site, {"id": "w", "type": "dwell", "zone": "area", "seconds": 1, "schedule": schedule})
        if any(runner.update(n, [person()], wednesday + timedelta(hours=hour, seconds=n)) for n in range(5)):
            seen.add(hour)
    assert seen == ({8, 16} if 8 in hours else {22, 23, 26})


def test_leaving_the_schedule_reports_what_was_open(site):
    runner = make(site, {"id": "p", "type": "presence", "seconds": 5, "classes": ["person"], "schedule": {"to": "08:00"}})
    start = datetime(2026, 12, 23, 7, 59, 40).astimezone()
    out = [(n, h) for n in range(40) for h in runner.update(n, [person()], start + timedelta(seconds=n))]
    assert [(n, h.start, h.end, h.data["open"]) for n, h in out] == [(20, 0, 19, True)]


def test_times_of_an_interval_event_and_the_end_of_a_video(site):
    site.add(source="file:///tmp/a.mp4", rules=[{"id": "p", "type": "presence", "zone": "door", "classes": ["person"], "seconds": 2, "gap": 1}])
    block = Block(load(site.root, ENV))
    assert [e for n in range(20) for e in block.feed("cam-1", n * 0.2, [person()[:4]])] == []
    event, = block.finish("cam-1")
    wall = lambda t: (block.start + timedelta(seconds=t)).isoformat(timespec="milliseconds")
    assert (event.start, event.end, event.time, event.t) == (wall(0), wall(3.8), wall(3.8), 3.8)
    assert block.finish() == []
    block.close()


@pytest.mark.parametrize("source, open_data", [("file:///tmp/a.mp4", None), ("rtsp://h/s", True)])
def test_close_reports_what_is_open(site, source, open_data):
    site.add(source=source, rules=[{"id": "p", "type": "presence", "zone": "door", "classes": ["person"], "seconds": 2}])
    block = Block(load(site.root, ENV))
    for n in range(20):
        block.feed("cam-1", n * 0.2, [person()[:4]])
    block.close()
    lines = (site.root / "output/events.jsonl").read_text().splitlines()
    assert len(lines) == 1 and ('"open": true' in lines[0]) == bool(open_data)


@pytest.mark.parametrize("rule, part", [
    ({"type": "attribute", "attribute": "gloves"}, "rules.0.attribute: no model of this camera gives the attribute 'gloves'"),
    ({"type": "attribute", "attribute": "helmet", "given": {"gloves": True}}, "rules.0.given.gloves:"),
    ({"type": "presence", "while": {"class": "cat"}}, "rules.0.while.class:"),
    ({"type": "presence", "while": {"class": "person", "zone": "nowhere"}}, "rules.0.while.zone:"),
    ({"type": "presence", "min": 3, "max": 1}, "min is above max"),
])
def test_names_a_rule_refers_to_are_checked(site, rule, part):
    (site.root / "weight/kind").mkdir()
    (site.root / "weight/kind/model.json").write_text('{"attributes": [["no_helmet", "helmet"]]}')
    (site.root / "weight/kind/model.engine").write_text("")
    site.add(attributes=[{"model": "kind", "on": ["person"]}], rules=[{"id": "r", **rule}])
    assert part in "\n".join(load(site.root, ENV).problems)


@pytest.mark.parametrize("source, ticked", [("rtsp://h/s", True), ("file:///tmp/a.mp4", False)])
def test_a_live_camera_that_goes_silent_is_closed_by_tick(site, source, ticked):
    site.add(source=source, rules=[{"id": "p", "type": "presence", "zone": "door", "classes": ["person"], "seconds": 2, "gap": 3, "when": "both"},
                                   {"id": "m", "type": "meeting", "zone": "door", "seconds": 60, "grace": 1, "gap": 3}])
    block = Block(load(site.root, ENV))
    two = [person()[:4], person(2, 0.3)[:4]]
    started = [e for n in range(20) for e in block.feed("cam-1", n * 0.2, two)]
    assert [e.data["phase"] for e in started] == ["start"]
    now = time.monotonic()
    assert block.tick(now + 7) == []
    events = block.tick(now + 9)
    assert [(e.rule, e.data["phase"], e.data["open"], e.start) for e in events] == ([("p", "end", True, started[0].start)] if ticked else [])
    assert block.tick(now + 60) == []
    block.close()


def count(site, **more):
    return make(site, {"id": "n", "type": "count", "every": 10, "forget": 5, **more})


def periods(out):
    return [(t, hit.start, hit.end, hit.data["count"], hit.data.get("partial", False)) for t, hit in out]


def test_count_new_tracks_per_period(site):
    parts = (8, [person(1), person(2)]), (4, [person(1), person(3), (4, "truck", 0.9, person()[3], {})]), (13, []), (3, [person(1)])
    out = run(count(site), *parts)
    assert periods(out) == [(10, 0, 10, 4, False), (None, 20, 27, 1, True)]
    assert out[0][1].data["classes"] == {"person": 3, "truck": 1}


def test_count_with_zeros_and_after_a_silent_stream(site):
    assert [hit.data["count"] for _, hit in run(count(site, zeros=True), (25, []))] == [0, 0, 0]
    assert run(count(site), (25, [])) == []
    runner = count(site, zeros=True)
    assert runner.update(0, [person()]) == []
    hit, = runner.update(1000, [person(2)])
    assert (hit.start, hit.end, hit.data["count"]) == (0, 10, 1)
    hit, = runner.finish(False)
    assert (hit.start, hit.end, hit.data["count"]) == (1000, 1000, 1)


def test_count_only_in_the_zone(site):
    out = run(count(site, zone="area"), (12, [person(1), person(2, 0.7)]))
    assert [hit.data["count"] for _, hit in out] == [1]


ON = {"class": "signal", "zone": "lamp", "attribute": "on"}


def light(p):
    return lamp(on=p)


@pytest.mark.parametrize("rule, events", [
    ({"type": "dwell", "zone": "area", "seconds": 5}, 1),
    ({"type": "count", "every": 100}, 1),
    ({"type": "meeting", "zone": "area", "seconds": 8, "grace": 1}, 1),
    ({"type": "ratio", "attribute": "staff", "max_per_one": 0.5, "seconds": 8}, 1),
    ({"type": "attribute", "attribute": "helmet", "is": False, "seconds": 5}, 1),
])
def test_while_applies_to_every_rule(site, rule, events):
    people = [person(1, 0.2, staff=0.1, helmet=0.1), person(2, 0.3, staff=0.1, helmet=0.1)]
    full = {"id": "r", "classes": ["person"], "while": ON, **rule}
    if rule["type"] == "meeting":
        full["report"] = "valid"
    assert run(make(site, full), (30, [*people, light(0.1)])) == []
    assert run(make(site, full), (30, people)) == []
    out = run(make(site, full), (30, [*people, light(0.9)]))
    assert len(out) >= events


def test_while_going_off_for_a_moment_is_tolerated_up_to_gap(site):
    rule = {"id": "r", "type": "attribute", "classes": ["person"], "attribute": "helmet", "is": False, "seconds": 8, "gap": 3, "while": ON}
    bare, on, off = person(helmet=0.1), light(0.9), light(0.1)
    assert [t for t, _ in run(make(site, rule), (5, [bare, on]), (2, [bare, off]), (5, [bare, on]))] == [8]
    assert run(make(site, rule), (5, [bare, on]), (6, [bare, off]), (5, [bare, on])) == []


def test_line_crossings_count_only_while_on(site):
    rule = make(site, {"id": "r", "type": "line_count", "line": "gate", "classes": ["person"], "while": ON})
    rule.rule.lines = {"gate": [(0.0, 0.8), (1.0, 0.8)]}
    step = lambda y: (1, "person", 0.9, (0.2, y - 0.2, 0.3, y), {})
    walk = [step(y) for y in (0.7, 0.9, 0.7, 0.9)]
    out = run(rule, *[(1, [k, light(0.1)]) for k in walk], (5, [step(0.7), light(0.1)]), *[(1, [k, light(0.9)]) for k in walk[:2]])
    assert [hit.data["direction"] for _, hit in out] == ["in"]


@pytest.mark.parametrize("rule", [{"type": "presence", "seconds": 1, "gap": 1}, {"type": "meeting", "seconds": 60, "grace": 1, "gap": 1}])
def test_media_is_told_which_frame_the_boxes_are_from(site, rule):
    site.add(source="file:///tmp/a.mp4", rules=[{"id": "r", "zone": "door", **rule}])
    block = Block(load(site.root, ENV))
    two = [person()[:4], person(2, 0.3)[:4]]
    scene = lambda n: two if 10 <= n < 20 else two[:1] if 20 <= n < 25 and rule["type"] == "presence" else []
    events = [e for n in range(60) for e in block.feed("cam-1", n * 0.2, scene(n))] + block.finish()
    block.close()
    event, = events
    assert len(event.objects) == 2 and 2 <= event.boxes_t < 4 and event.t > event.boxes_t
    assert event.boxes_at == block.start + timedelta(seconds=event.boxes_t) and "boxes" not in event.json()


def test_an_alert_has_the_boxes_of_its_own_frame(site):
    site.add(rules=[{"id": "w", "type": "dwell", "zone": "door", "seconds": 1}])
    block = Block(load(site.root, ENV))
    event, = [e for n in range(10) for e in block.feed("cam-1", n * 0.2, [person()[:4]])]
    block.close()
    assert event.boxes_t == event.t and event.boxes_at.isoformat(timespec="milliseconds") == event.time
