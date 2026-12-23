import json, socket, subprocess, sys, threading, time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from celia.config import REPO, ConfigError, load
from conftest import ENV
from celia.event import new_event
from celia.outbox import Outbox
from celia.plugins import load as plugins_load
from celia.rule import Track

OUTPUTS = plugins_load(REPO / "outputs", "Output")[0]


def event(n=0):
    return new_event("cam-1", "wait", "dwell", datetime.now().astimezone(), n, "door", None, [Track(n, "person", 0.9, (0, 0, 1, 1))], {"seconds": 1.0})


def webhook(port, root, **params):
    module = OUTPUTS["webhook"]
    return module.Output(module.Params(url=f"http://127.0.0.1:{port}/events", **params), root)


def jsonl(root):
    module = OUTPUTS["jsonl"]
    return module.Output(module.Params(), root)


HELD = {}


def free_port():
    """-> a port that refuses connections and that nobody else is given: it stays bound until a Receiver listens on it"""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    HELD[s.getsockname()[1]] = s
    return s.getsockname()[1]


def until(condition, seconds=5):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


class Receiver:
    def __init__(self, port, statuses=()):
        self.got, self.statuses = [], list(statuses)
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status = receiver.statuses.pop(0) if receiver.statuses else 200
                receiver.got.append((status, body))
                self.send_response(status)
                self.send_header("Location", "/elsewhere")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler, bind_and_activate=False)
        self.server.socket.close()
        self.server.socket, self.server.server_port = HELD.pop(port), port
        self.server.server_activate()
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()

    def delivered(self):
        return [body["id"] for status, body in self.got if status < 300]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def outbox(root, outputs, **settings):
    return Outbox(root / "outbox.db", outputs, **{"retry_min": 0.02, "retry_max": 0.05, **settings})


def lines(root):
    path = root / "output/events.jsonl"
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def test_event_fields_and_ids():
    events = [event(i) for i in range(50)]
    assert list(json.loads(events[0].json())) == ["v", "id", "camera", "rule", "type", "time", "t", "zone", "line", "objects", "data", "media", "start", "end", "site"]
    assert [e.id for e in events] == sorted(e.id for e in events)
    assert datetime.fromisoformat(events[0].time).utcoffset() is not None
    assert events[0].objects[0] == {"track_id": 0, "class": "person", "score": 0.9, "box": [0, 0, 1, 1]}


def test_receiver_down_then_up_and_others_not_blocked(tmp_path):
    port = free_port()
    box = outbox(tmp_path, {"webhook": webhook(port, tmp_path), "jsonl": jsonl(tmp_path)})
    events = [event(i) for i in range(20)]
    start = time.monotonic()
    for e in events:
        box.put(e, ["webhook", "jsonl"])
    assert time.monotonic() - start < 2
    until(lambda: box.pending("jsonl") == 0)
    time.sleep(0.2)
    assert box.pending("webhook") == 20 and len(lines(tmp_path)) == 20
    receiver = Receiver(port)
    until(lambda: box.pending() == 0)
    assert receiver.delivered() == [e.id for e in events]
    box.close()
    receiver.close()


@pytest.mark.parametrize("status", [500, 404, 302, 408, 429])
def test_not_2xx_is_retried_with_the_same_id(tmp_path, status):
    receiver = Receiver(free_port(), [status, status])
    box = outbox(tmp_path, {"webhook": webhook(receiver.server.server_port, tmp_path)})
    e = event()
    box.put(e, ["webhook"])
    until(lambda: box.pending() == 0)
    assert [(s, b["id"]) for s, b in receiver.got] == [(status, e.id), (status, e.id), (200, e.id)]
    box.close()
    receiver.close()


def test_a_rejected_event_is_marked_failed_and_the_next_ones_go_on(tmp_path, caplog):
    receiver = Receiver(free_port(), [400] * 3)
    box = outbox(tmp_path, {"webhook": webhook(receiver.server.server_port, tmp_path)}, max_rejects=3)
    bad, good = event(0), event(1)
    box.put(bad, ["webhook"])
    box.put(good, ["webhook"])
    until(lambda: box.pending() == 0)
    assert [(s, b["id"]) for s, b in receiver.got] == [(400, bad.id)] * 3 + [(200, good.id)]
    assert box.failed("webhook") == 1 and box.failed() == 1
    assert [r.getMessage() for r in caplog.records if "marked failed" in r.getMessage()] == [f"output webhook: event {bad.id} rejected 3 times (HTTP 400), marked failed"]
    box.close()
    receiver.close()


@pytest.mark.parametrize("status", [500, 429])
def test_errors_that_may_pass_are_retried_past_max_rejects(tmp_path, status):
    receiver = Receiver(free_port(), [status] * 6)
    box = outbox(tmp_path, {"webhook": webhook(receiver.server.server_port, tmp_path)}, max_rejects=2)
    box.put(event(), ["webhook"])
    until(lambda: box.pending() == 0)
    assert len(receiver.delivered()) == 1 and box.failed() == 0
    box.close()
    receiver.close()


def test_failed_rows_are_pruned_after_keep(tmp_path):
    receiver = Receiver(free_port(), [410])
    box = outbox(tmp_path, {"webhook": webhook(receiver.server.server_port, tmp_path)}, keep=0, max_rejects=1)
    box.put(event(), ["webhook"])
    until(lambda: len(receiver.got) == 1 and box.pending() == 0)
    time.sleep(0.05)
    box.prune()
    assert box.failed() == 0 and box.db.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
    box.close()
    receiver.close()


def test_put_does_not_wait_for_a_silent_receiver(tmp_path):
    with socket.socket() as silent:
        silent.bind(("127.0.0.1", 0))
        silent.listen()
        box = outbox(tmp_path, {"webhook": webhook(silent.getsockname()[1], tmp_path, timeout=1)})
        start = time.monotonic()
        for i in range(20):
            box.put(event(i), ["webhook"])
        assert time.monotonic() - start < 0.5
        box.close(3)


def test_restart_resumes_unsent_events(tmp_path):
    port = free_port()
    script = f"""import os, sys
sys.path[:0] = [{str(REPO)!r}, {str(REPO / 'test')!r}]
from pathlib import Path
from test_outputs import event, outbox, webhook
box = outbox(Path({str(tmp_path)!r}), {{"webhook": webhook({port}, Path("."))}})
for i in range(5):
    e = event(i)
    box.put(e, ["webhook"])
    print(e.id, flush=True)
os._exit(0)
"""
    ids = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.split()
    receiver = Receiver(port)
    box = outbox(tmp_path, {"webhook": webhook(port, tmp_path)})
    until(lambda: box.pending() == 0)
    assert len(ids) == 5 and receiver.delivered() == ids
    box.close()
    receiver.close()


def test_old_delivered_rows_are_pruned_unsent_ones_stay(tmp_path):
    outputs = {"jsonl": jsonl(tmp_path), "webhook": webhook(free_port(), tmp_path)}
    box = outbox(tmp_path, outputs, keep=0)
    for i in range(3):
        box.put(event(i), ["jsonl"])
    box.put(event(3), ["jsonl", "webhook"])
    until(lambda: box.pending("jsonl") == 0)
    rows = lambda table: box.db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    box.prune()
    with box.lock:
        assert (rows("events"), rows("delivery")) == (1, 1)
    box.close()


def big(n):
    e = event(n)
    e.data = {"pad": "x" * 2000}
    return e


def size(root):
    return sum(p.stat().st_size for p in root.glob("outbox.db*") if not p.name.endswith("-shm"))


def test_past_max_mb_the_oldest_unsent_events_go_and_are_counted(tmp_path, caplog):
    port = free_port()
    box = outbox(tmp_path, {"webhook": webhook(port, tmp_path)}, max_mb=0.3)
    events, sizes = [big(i) for i in range(1500)], []
    for i, e in enumerate(events):
        box.put(e, ["webhook"])
        if not i % 100:
            sizes.append(size(tmp_path))
    assert box.used() <= 0.3e6 * 1.1 and max(sizes) < 0.3e6 * 1.6, sizes
    kept = box.pending()
    assert 50 < kept < 200 and box.lost("webhook") == box.lost() == 1500 - kept and box.lost("jsonl") == 0
    assert len([r for r in caplog.records if "events lost" in r.getMessage()]) == 1
    receiver = Receiver(port)
    until(lambda: box.pending() == 0)
    assert receiver.delivered() == [e.id for e in events[-kept:]]
    box.close()
    receiver.close()


def test_sent_events_still_kept_go_first(tmp_path):
    box = outbox(tmp_path, {"jsonl": jsonl(tmp_path)}, max_mb=0.3)
    for i in range(600):
        box.put(big(i), ["jsonl"])
        if i % 20 == 19:
            until(lambda: box.pending() == 0)
    assert box.lost() == 0 and len(lines(tmp_path)) == 600 and box.used() <= 0.3e6 * 1.1 and size(tmp_path) < 0.3e6 * 1.6
    box.close()


def test_a_limit_below_the_empty_database_keeps_the_newest(tmp_path):
    box = outbox(tmp_path, {"webhook": webhook(free_port(), tmp_path)}, max_mb=0.001)
    for i in range(20):
        box.put(event(i), ["webhook"])
    assert box.pending() == 1 and box.lost() == 19
    box.close()


def test_a_full_disk_loses_the_event_not_the_caller(tmp_path, caplog):
    box = outbox(tmp_path, {"webhook": webhook(free_port(), tmp_path)})
    box.put(big(0), ["webhook"])
    with box.lock:
        box.db.execute(f"PRAGMA max_page_count={box.db.execute('PRAGMA page_count').fetchone()[0]}")
    for i in range(1, 30):
        box.put(big(i), ["webhook"])
    assert box.lost("webhook") > 20 and box.pending() == 30 - box.lost()
    said = [r.getMessage() for r in caplog.records if "could not be written" in r.getMessage()]
    assert len(said) == 1 and "database or disk is full" in said[0]
    with box.lock:
        box.db.execute("PRAGMA max_page_count=1000000")
    before = box.pending()
    box.put(big(30), ["webhook"])
    assert box.pending() == before + 1
    box.close()


def test_max_mb_must_be_positive(site):
    site.add()
    assert load(site.root, ENV).system.outbox.max_mb == 500
    site.system(outbox={"max_mb": 0})
    with pytest.raises(ConfigError, match="outbox.max_mb"):
        load(site.root, ENV)


def test_jsonl_rotates_without_losing_or_repeating_a_line(tmp_path):
    module = OUTPUTS["jsonl"]
    output = module.Output(module.Params(max_mb=0.01), tmp_path)
    path = tmp_path / "output/events.jsonl"
    old = path.with_name("events.jsonl.1")
    ids, seen, inode = [], [], None
    for i in range(200):
        e = event(i)
        ids.append(e.id)
        output.send(json.loads(e.json()))
        assert path.stat().st_size <= 0.01e6 and (not old.exists() or old.stat().st_size <= 0.01e6)
        if old.exists() and old.stat().st_ino != inode:
            inode = old.stat().st_ino
            seen += [json.loads(s)["id"] for s in old.read_text().splitlines()]
    seen += [json.loads(s)["id"] for s in path.read_text().splitlines()]
    assert seen == ids and old.exists()
    output = module.Output(module.Params(max_mb=0.000001), tmp_path)
    output.send({"id": "big"})
    output.send({"id": "bigger"})
    assert path.read_text() == '{"id": "bigger"}\n' and old.read_text() == '{"id": "big"}\n'
    with pytest.raises(ValueError):
        module.Params(max_mb=0)
