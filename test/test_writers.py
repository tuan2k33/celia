import json, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from celia.camfile import Cameras
from celia.config import REPO, load
from celia.jobs import make
from celia.remote import apply, fetch
from conftest import ENV, camera


@pytest.fixture
def api():
    state = {"status": 200, "body": [], "keys": []}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            state["keys"].append(self.headers.get("X-Api-Key"))
            body = state["body"] if isinstance(state["body"], bytes) else json.dumps(state["body"]).encode()
            self.send_response(state["status"])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    state["url"] = f"http://127.0.0.1:{server.server_port}/cameras"
    yield state
    server.shutdown()
    server.server_close()


def files(site):
    return sorted(p.name for p in (site.root / "cameras").glob("*"))


def sync(site, api):
    return apply(Cameras(site.root, ENV), fetch(api["url"], "X-Api-Key", "made-up-key"))


def test_remote_cameras_are_written_updated_and_disabled(site, api):
    site.add("by-hand")
    attributes = [{"id": "r", "type": "presence", "schedule": {"from": "08:00", "to": "17:00"}}]
    api["body"] = [camera("a", rules=attributes), camera("b")]
    assert sync(site, api) == [] and api["keys"] == ["made-up-key"]
    config = load(site.root, ENV)
    assert config.problems == [] and sorted(config.cameras) == ["a", "b", "by-hand"]
    assert config.cameras["a"].rules[0].schedule.end == "17:00"
    assert "s3cret" not in (site.root / "cameras/a.yaml").read_text()
    before = (site.root / "cameras/a.yaml").stat().st_ino
    api["body"] = [camera("a", rules=attributes)]
    assert sync(site, api) == []
    config = load(site.root, ENV)
    assert (config.cameras["b"].enabled, config.cameras["by-hand"].enabled) == (False, True)
    assert (site.root / "cameras/a.yaml").stat().st_ino == before
    api["body"] = [camera("a", conf=0.5), camera("b")]
    assert sync(site, api) == []
    config = load(site.root, ENV)
    assert config.cameras["a"].conf == 0.5 and config.cameras["b"].enabled
    api["body"] = []
    assert sync(site, api) == []
    assert [c.enabled for c in load(site.root, ENV).cameras.values()] == [False, False, True]
    assert files(site) == ["a.yaml", "b.yaml", "by-hand.yaml"]


def test_a_bad_remote_camera_keeps_the_old_file(site, api):
    api["body"] = [camera("a"), camera("b")]
    assert sync(site, api) == []
    old = (site.root / "cameras/a.yaml").read_text()
    api["body"] = [camera("a", conf=7), camera("../x"), camera("c", source="rtsp://h/${HF_TOKEN}"), camera("b"), camera("b")]
    text = "\n".join(sync(site, api))
    assert "cameras/a.yaml: conf:" in text and "id: must be" in text and "not HF_TOKEN" in text and "listed twice" in text
    assert (site.root / "cameras/a.yaml").read_text() == old and files(site) == ["a.yaml", "b.yaml"]
    assert all(c.enabled for c in load(site.root, ENV).cameras.values())
    api["body"] = [camera("a"), {"source": "file:///x"}]
    assert "entry 1: id: missing" in sync(site, api)
    assert load(site.root, ENV).cameras["b"].enabled


@pytest.mark.parametrize("status, body", [(500, []), (302, []), (200, {"a": 1}), (200, b"not json")])
def test_an_api_that_fails_changes_nothing(site, api, status, body):
    api["body"] = [camera("a")]
    sync(site, api)
    api["status"], api["body"] = status, body
    with pytest.raises((OSError, ValueError)):
        sync(site, api)
    assert load(site.root, ENV).cameras["a"].enabled


def test_remote_command(site, api):
    api["body"] = [camera("a", source="file:///tmp/a.mp4")]
    command = [sys.executable, "-m", "celia.remote", api["url"], "--root", str(site.root)]
    done = subprocess.run(command, cwd=REPO, capture_output=True, text=True, env={"no_proxy": "127.0.0.1"})
    assert done.returncode == 0 and files(site) == ["a.yaml"], done.stderr


def test_one_camera_per_video(site, tmp_path):
    videos = [tmp_path / "day one.mp4", tmp_path / "x/day one.mp4", tmp_path / "other.mp4"]
    (tmp_path / "x").mkdir()
    for video in videos:
        video.write_bytes(b"")
    template = camera("template")
    site.add("other")
    made, problems = make(Cameras(site.root, ENV), template, [*videos, tmp_path / "gone.mp4"])
    assert sorted(made) == ["day-one", "day-one-2", "other-2"] and problems == [f"{tmp_path / 'gone.mp4'}: no such file"]
    config = load(site.root, ENV)
    assert config.problems == []
    assert config.cameras["day-one"].source == videos[0].as_uri() and " " not in config.cameras["day-one"].source
    assert config.cameras["other"].source.startswith("rtsp://")
    assert sorted(make(Cameras(site.root, ENV), template, videos)[0]) == sorted(made)


def test_jobs_command_and_a_bad_template(site, tmp_path):
    (tmp_path / "a.mp4").write_bytes(b"")
    template = tmp_path / "template.yaml"
    template.write_text("model: toy\nrules: [{id: r, type: fly}]\n")
    command = [sys.executable, "-m", "celia.jobs", str(template), "--root", str(site.root), str(tmp_path / "a.mp4")]
    bad = subprocess.run(command, cwd=REPO, capture_output=True, text=True)
    assert bad.returncode == 1 and "unknown rule 'fly'" in bad.stderr and files(site) == []
    template.write_text("model: toy\nrules: [{id: r, type: presence}]\n")
    (tmp_path / "list.txt").write_text(f"{tmp_path / 'a.mp4'}\n\n")
    good = subprocess.run(command[:-1] + ["--list", str(tmp_path / "list.txt")], cwd=REPO, capture_output=True, text=True)
    assert good.returncode == 0 and files(site) == ["a.yaml"], good.stderr
