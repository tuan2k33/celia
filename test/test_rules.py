import time

from celia.config import REPO, load
from celia.runner import Runner
from conftest import ENV

ZONES = {"door": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]}
LINES = {"gate": [(0.2, 0.5), (0.8, 0.5)]}
IN, OUT = 0.3, 0.7
ZONES_YAML = {k: [list(p) for p in v] for k, v in ZONES.items()}
LINES_YAML = {k: [list(p) for p in v] for k, v in LINES.items()}


def runner(site, rule):
    site.add(rules=[rule], zones=ZONES_YAML, lines=LINES_YAML)
    config = load(site.root, ENV)
    assert config.problems == []
    spec = config.cameras["cam-1"].rules[0]
    return Runner(spec, config.rules[spec.type], ZONES, LINES)


def at(x, y, i=1, cls="person"):
    return (i, cls, 0.9, (x - 0.05, y - 0.2, x + 0.05, y))


def run(r, frames, step=0.2):
    return [(round(n * step, 3), hit) for n, tracks in enumerate(frames) for hit in r.update(n * step, tracks)]


def dwell(site, **changes):
    return runner(site, {"id": "w", "type": "dwell", "zone": "door", "seconds": 1, **changes})


def count(site, **changes):
    return runner(site, {"id": "c", "type": "line_count", "line": "gate", **changes})


def walk(ys, x=0.5):
    return [[at(x, y)] for y in ys]


def test_dwell_once_per_stay(site):
    events = run(dwell(site), [[at(IN, 0.5)]] * 40)
    assert [(t, h.data) for t, h in events] == [(1.0, {"seconds": 1.0})]


def test_dwell_uses_the_bottom_centre(site):
    low = (1, "person", 0.9, (0.45, 0.1, 0.75, 0.5))
    assert run(dwell(site), [[low]] * 20) == []


def test_dwell_leaving_resets(site):
    frames = [[at(IN, 0.5)]] * 4 + [[at(OUT, 0.5)]] + [[at(IN, 0.5)]] * 8
    assert [t for t, _ in run(dwell(site), frames)] == [2.0]


def test_dwell_again_after_leaving_and_cooldown_drops_it(site):
    frames = [[at(IN, 0.5)]] * 7 + [[at(OUT, 0.5)]] + [[at(IN, 0.5)]] * 7
    assert [t for t, _ in run(dwell(site), frames)] == [1.0, 2.6]
    assert [t for t, _ in run(dwell(site, cooldown=60), frames)] == [1.0]
    assert [t for t, _ in run(dwell(site, cooldown=1.6), frames)] == [1.0, 2.6]


def test_cooldown_is_per_track(site):
    frames = [[at(IN, 0.5, 1)]] * 6 + [[at(IN, 0.5, 1), at(IN, 0.6, 2)]] * 8
    assert [h.tracks[0].track_id for _, h in run(dwell(site, cooldown=60), frames)] == [1, 2]


def test_dwell_short_gap_is_tolerated_long_gap_resets(site):
    here = [[at(IN, 0.5)]] * 3
    assert [t for t, _ in run(dwell(site), here + [[]] * 2 + here)] == [1.0]
    assert [t for t, _ in run(dwell(site), here + [[]] * 13 + here * 3)] == [4.2]


def test_dwell_no_event_for_a_track_that_is_gone(site):
    r = dwell(site, lost=5)
    assert run(r, [[at(IN, 0.5)]] * 3 + [[]] * 40) == []
    assert r.seen == {} and r.rule.stays == {}


def test_class_filter(site):
    assert run(dwell(site, classes=["truck"]), [[at(IN, 0.5)]] * 20) == []
    assert len(run(dwell(site, classes=["truck"]), [[at(IN, 0.5, cls="truck")]] * 20)) == 1


def test_line_directions_and_totals(site):
    events = run(count(site), walk([0.4, 0.45, 0.55, 0.6, 0.55, 0.45, 0.4, 0.6]))
    assert [h.data for _, h in events] == [{"direction": "in", "in": 1, "out": 0}, {"direction": "out", "in": 1, "out": 1}, {"direction": "in", "in": 2, "out": 1}]


def test_line_only_the_segment(site):
    assert run(count(site), walk([0.4, 0.6, 0.4, 0.6], x=0.9)) == []
    around = [[at(x, y)] for x, y in ((0.5, 0.4), (0.9, 0.4), (0.9, 0.6), (0.5, 0.6))]
    assert run(count(site), around) == []


def test_line_jitter_counts_once(site):
    r = count(site)
    events = run(r, walk([0.4, 0.495, 0.505, 0.495, 0.505, 0.5, 0.495, 0.505, 0.6, 0.505, 0.495, 0.505, 0.6]))
    assert [h.data["direction"] for _, h in events] == ["in"]


def test_line_slow_and_fast_crossing(site):
    assert len(run(count(site), walk([0.45, 0.496, 0.5, 0.504, 0.55]))) == 1
    assert len(run(count(site), walk([0.1, 0.9]))) == 1


def test_line_crossing_during_a_short_gap(site):
    assert len(run(count(site), walk([0.4]) + [[]] * 2 + walk([0.6]))) == 1
    assert run(count(site), walk([0.4]) + [[]] * 13 + walk([0.6])) == []


def test_line_state_is_freed(site):
    r = count(site)
    run(r, [[at(0.5, 0.4, i)] for i in range(100)] + [[]] * 15)
    assert r.seen == {} and r.rule.states == {} and r.fired == {}


def test_frame_time_not_wall_time(site):
    frames = [[at(IN, 0.4)]] * 3 + [[at(IN, 0.6)]] * 8

    def events(pause):
        r, out = dwell(site), []
        for n, tracks in enumerate(frames):
            time.sleep(pause)
            out += [(n, h.data) for h in r.update(n * 0.2, tracks)]
        return out

    assert events(0) == events(0.12) == [(5, {"seconds": 1.0})]


def test_a_new_rule_is_one_file(site, tmp_path_factory):
    rules = tmp_path_factory.mktemp("rules")
    for path in (REPO / "rules").glob("*.py"):
        (rules / path.name).write_text(path.read_text())
    (rules / "crowd.py").write_text("""from celia import plugins, rule


class Params(plugins.Params):
    zone: str
    size: int = 2


class Rule(rule.Rule):
    def update(self, t, tracks):
        here = [k for k in tracks if rule.inside(rule.anchor(k.box), self.zones[self.params.zone])]
        return [rule.Hit(here, {"count": len(here)})] if len(here) >= self.params.size else []
""")
    site.add(rules=[{"id": "many", "type": "crowd", "zone": "door"}])
    config = load(site.root, ENV, rules_dir=rules)
    assert config.problems == []
    spec = config.cameras["cam-1"].rules[0]
    r = Runner(spec, config.rules["crowd"], ZONES, LINES)
    assert r.update(0, [at(IN, 0.5, 1), at(IN, 0.5, 2)])[0].data == {"count": 2}
    assert "size" in config.rules["crowd"].Params.model_json_schema()["properties"]


def test_a_broken_rule_file_is_reported(site, tmp_path_factory):
    rules = tmp_path_factory.mktemp("rules")
    (rules / "oops.py").write_text("def (\n")
    site.add(rules=[])
    config = load(site.root, ENV, rules_dir=rules)
    assert config.problems[0].startswith(f"{rules.name}/oops.py: -: SyntaxError") and list(config.cameras) == ["cam-1"]
