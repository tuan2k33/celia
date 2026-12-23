import signal, sys, threading, types

import pytest


class Anything:
    def __init__(self, *a, **k):
        pass


try:
    import pyservicemaker
except ImportError:
    sys.modules["pyservicemaker"] = types.SimpleNamespace(BatchMetadataOperator=Anything, Pipeline=Anything, Probe=Anything)

from celia import pipeline
from celia.config import load


class Stuck:
    """a pipeline that starts, sends nothing and ends only when stopped"""

    def __init__(self):
        self.ended = threading.Event()

    def start(self):
        return types.SimpleNamespace(wait=self.ended.wait)

    def stop(self):
        self.ended.set()

    def attach(self, *a):
        pass


class Exit(BaseException):
    pass


def leave(code):
    raise Exit(code)


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "cameras").mkdir()
    (tmp_path / "output").mkdir()
    (tmp_path / "system.yaml").write_text("infer_fps: 5\nwidth: 1280\nheight: 720\n")

    def go(source="file:///tmp/a.mp4", **options):
        (tmp_path / "cameras/a.yaml").write_text(f"id: a\nsource: {source}\nmodel: toy\n")
        config = load(tmp_path, check_models=False)
        monkeypatch.setattr(pipeline, "plan", lambda c: (list(c.cameras.values()), {"classes": ["person"], "second": []}, ["person"], []))
        monkeypatch.setattr(pipeline, "infer_config", lambda *a: None)
        monkeypatch.setattr(pipeline, "build", lambda *a: (Stuck(), "tracker"))
        monkeypatch.setattr(pipeline, "Probe", Anything)
        monkeypatch.setattr(pipeline.os, "_exit", leave)
        try:
            return pipeline.run(config, flush=1, **options)
        except Exit as e:
            return e.args[0]

    old = {name: signal.getsignal(name) for name in (signal.SIGINT, signal.SIGTERM)}
    yield go
    signal.alarm(0)
    for name, handler in old.items():
        signal.signal(name, handler)


def test_files_that_never_send_a_frame_end_with_1(run, monkeypatch):
    monkeypatch.setattr(pipeline, "STARTUP", 0.5)
    assert run() == 1


def test_an_error_in_the_main_loop_leaves_with_1_instead_of_hanging(run, monkeypatch):
    def broken(self, now=None):
        raise RuntimeError("tick")

    monkeypatch.setattr(pipeline.Block, "tick", broken)
    assert run() == 1
    assert not any(t.name == "rules" and t.is_alive() for t in threading.enumerate())


def test_a_dead_rule_thread_ends_the_run_with_1(run, monkeypatch):
    monkeypatch.setattr(pipeline, "apply_rules", lambda *a: None)
    assert run("rtsp://127.0.0.1/x") == 1


def test_a_change_that_needs_a_restart_ends_with_3_only_when_asked(run, monkeypatch):
    monkeypatch.setattr(pipeline.Watcher, "poll", lambda self: True)
    assert run("rtsp://127.0.0.1/x", restart_on_change=True) == 3
    monkeypatch.setattr(pipeline, "STALL", 2)
    assert run("rtsp://127.0.0.1/x") == 1


def test_a_recorder_that_fails_does_not_kill_the_rule_thread(tmp_path):
    class Broken:
        def write(self, *a):
            raise TypeError("cannot be written")

    queue = pipeline.FrameQueue(4)
    queue.put("a", False, (0.0, [], None))
    queue.put("a", False, (0.1, [], None))
    queue.close()
    pipeline.apply_rules(types.SimpleNamespace(start=pipeline.datetime.now()), queue, [0], {}, Broken())
    assert queue.get() is None
