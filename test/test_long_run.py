"""Hours of made-up tracks with ever new ids: what a rule keeps stays bounded and a frame does not get slower."""
import time

import pytest

from test_templates import make

HOUR = 3600
RULES = {
    "dwell": {"type": "dwell", "zone": "area", "seconds": 5, "cooldown": 1e9},
    "line_count": {"type": "line_count", "line": "gate"},
    "attribute": {"type": "attribute", "classes": ["person"], "attribute": "helmet", "is": False, "seconds": 3, "cooldown": 1e9, "moving": True},
    "presence": {"type": "presence", "zone": "area", "seconds": 5, "when": "both", "cooldown": 1e9},
    "ratio": {"type": "ratio", "classes": ["person"], "attribute": "staff", "max_per_one": 1, "seconds": 5},
    "meeting": {"type": "meeting", "zone": "area", "seconds": 60, "max_seconds": 1800},
    "count": {"type": "count", "every": 60},
}


def crowd(t):
    """somebody new every 5 s who stays 40 s and walks across, and every second a box that is there for one frame"""
    tracks = []
    for n in range(max(0, (t - 40) // 5 + 1), t // 5 + 1):
        x, y = 0.05 + 0.01 * (t - 5 * n), 0.3 if t - 5 * n < 20 else 0.8
        tracks.append((n + 1, "person", 0.9, (x - 0.02, y - 0.2, x + 0.02, y), {"helmet": 0.1, "staff": 0.1 if n % 3 else 0.9}))
    return tracks + [(10 ** 6 + t, "person", 0.9, (0.1, 0.5, 0.15, 0.9), {"helmet": 0.1})]


def entries(value):
    if isinstance(value, dict):
        return len(value) + sum(map(entries, value.values()))
    if isinstance(value, (list, set, tuple)):
        return len(value) + sum(map(entries, value))
    return entries(vars(value)) if type(value).__name__ == "Interval" else 0


def kept(runner):
    return sum(entries(v) for o in (runner, runner.rule) for k, v in vars(o).items() if k not in ("spec", "rule", "params", "zones", "lines", "softmax"))


@pytest.mark.parametrize("kind", RULES)
def test_hours_of_new_ids(site, kind):
    runner = make(site, {"id": "r", "lost": 1, **RULES[kind]})
    if kind == "line_count":
        runner.rule.lines = {"gate": [(0.0, 0.5), (1.0, 0.5)]}
    largest, spent, events = [], [], 0
    for hour in range(3):
        most, start = 0, time.perf_counter()
        for t in range(hour * HOUR, (hour + 1) * HOUR):
            events += len(runner.update(t, crowd(t)))
            if not t % 97:
                most = max(most, kept(runner))
        spent.append(time.perf_counter() - start)
        largest.append(most)
    assert events, "the rule must have been at work"
    assert max(largest[1:]) <= 1.25 * largest[0] + 20, largest
    assert spent[2] <= 2.5 * spent[0] + 0.05, spent


def test_a_meeting_forgets_boxes_that_were_there_for_a_moment(site):
    runner = make(site, {"id": "r", **RULES["meeting"], "max_seconds": 14400})
    for t in range(HOUR):
        runner.update(t, [(i, "person", 0.9, (0.1, 0.5, 0.15, 0.9), {}) for i in (1, 2, 10 + t)])
    assert len(runner.rule.interval.state["people"]) <= 2 + 2 * (runner.rule.params.gap + runner.rule.params.grace) + 2


def test_an_id_used_again_after_a_restart_is_new(site):
    runner = make(site, {"id": "r", **RULES["dwell"]})
    person = [(1, "person", 0.9, (0.1, 0.5, 0.15, 0.9), {})]
    assert sum(len(runner.update(t, person)) for t in range(20)) == 1
    assert runner.finish(True) == [] and runner.fired == {}
    assert sum(len(runner.update(t, person)) for t in range(20)) == 1
