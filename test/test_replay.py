import json, subprocess, sys
from datetime import datetime, timedelta

from celia.block import Block
from celia.config import REPO, load
from celia.replay import Recorder, Unset, replay
from conftest import ENV

RULES = [{"id": "p", "type": "presence", "zone": "door", "classes": ["person"], "seconds": 2, "when": "both", "schedule": {"from": "08:00", "to": "18:00"}},
         {"id": "d", "type": "dwell", "zone": "door", "seconds": 1, "conf": 0.5}]


def scene(n):
    return [(1, "person", 0.9, (0.25, 0.5, 0.35, 0.9), {"helmet": 0.2}), (-1, "lamp", 1.0, (0.7, 0.1, 0.8, 0.2))] if n < 30 else []


def plain(events):
    return [{k: v for k, v in json.loads(e.json()).items() if k != "id"} for e in events]


def record(site, path, **limits):
    site.add(rules=RULES)
    block, recorder = Block(load(site.root, ENV)), Recorder(path, **limits)
    start = datetime(2026, 12, 23, 10).astimezone()
    events = []
    for n in range(50):
        at = start + timedelta(seconds=n * 0.2)
        recorder.write("cam-1", n * 0.2, scene(n), at)
        events += block.feed("cam-1", n * 0.2, scene(n), at)
    events += block.finish()
    recorder.close()
    block.close()
    return events


def test_a_replay_gives_the_events_of_the_direct_feed_and_sends_nothing(site, tmp_path):
    path = tmp_path / "tracks.jsonl"
    events = record(site, path)
    assert [e.type for e in events] == ["dwell", "presence", "presence"]
    sent = (site.root / "output/events.jsonl").read_bytes()
    outbox = (site.root / "output/outbox.db").stat().st_mtime_ns
    again = list(replay(load(site.root, Unset(), check_models=False), [path]))
    assert plain(again) == plain(events)
    assert (site.root / "output/events.jsonl").read_bytes() == sent and (site.root / "output/outbox.db").stat().st_mtime_ns == outbox


def test_the_command_tries_a_changed_rule(site, tmp_path):
    path = tmp_path / "tracks.jsonl"
    record(site, path)
    with path.open("a") as f:
        f.write('{"camera": "cam-9", "t": 0, "tracks": []}\n{"camera": "cam-1", "t"')
    site.add(enabled=False, conf=0.95, rules=[{**RULES[0], "seconds": 4}])
    command = [sys.executable, "-m", "celia.replay", str(path), "--root", str(site.root)]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, env={})
    assert done.returncode == 0 and done.stdout == "" and "0 events" in done.stderr, done.stderr
    assert "no camera 'cam-9'" in done.stderr and "not a frame, skipped" in done.stderr
    site.add(rules=[{**RULES[0], "seconds": 4}])
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, env={})
    assert [json.loads(s)["data"]["phase"] for s in done.stdout.splitlines()] == ["start", "end"], done.stderr


def test_the_recorder_stays_within_its_size(site, tmp_path):
    path = tmp_path / "tracks.jsonl"
    record(site, path, max_mb=0.002)
    old = path.with_name("tracks.jsonl.1")
    assert 0 < path.stat().st_size <= 2000 and 0 < old.stat().st_size <= 2000
    times = [json.loads(s)["t"] for p in (old, path) for s in p.read_text().splitlines()]
    assert times == sorted(times) and times[-1] == 49 * 0.2
    Recorder(tmp_path / "tracks.jsonl/no", max_mb=1).write("cam-1", 0, [])
