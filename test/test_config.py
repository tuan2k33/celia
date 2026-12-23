import subprocess, sys

import pytest

from celia.config import REPO, ConfigError, load
from conftest import ENV


def test_good_camera(site):
    site.add()
    config = load(site.root, ENV)
    cam = config.cameras["cam-1"]
    assert config.problems == []
    assert cam.source == "rtsp://made-up-user:made-up-s3cret@192.0.2.10/s"
    assert [r.type for r in cam.rules] == ["dwell", "line_count"]
    assert "s3cret" not in repr(config)


def test_every_problem_of_a_file_and_the_good_one_still_loads(site):
    site.add("good")
    site.add("bad", id="other", colour="red", conf=3, decode="some", zones={"door": [[0, 0], [1, 1]], "wide": [[0, 0], [1, 2], [1, 1]]}, lines={"gate": [[0, 0]]},
             rules=[{"id": "a", "type": "dwell", "zone": "nowhere", "seconds": -1, "speed": 2, "classes": ["cat"]},
                    {"id": "a", "type": "fly"}, {"id": "b", "type": "line_count", "line": "none"}],
             outputs=["jsonl", "pigeon", "webhook"])
    config = load(site.root, ENV)
    assert list(config.cameras) == ["good"]
    text = "\n".join(config.problems)
    assert all(p.startswith("cameras/bad.yaml: ") for p in config.problems)
    for part in ("id: must be the file name", "colour: Extra", "conf:", "decode:", "zones.door:", "zones.wide.1.1:", "lines.gate:",
                 "rules.0.zone: no zone 'nowhere'", "rules.0.seconds:", "rules.0.speed:", "rules.0.classes: 'cat'", "rules.1.id: 'a' is used twice",
                 "rules.1.type: unknown rule 'fly'", "rules.2.line: no line 'none'", "unknown output 'pigeon'", "outputs.2.system.yaml.webhook.url:"):
        assert part in text, part


@pytest.mark.parametrize("source", ["http://${CAM_USER}:${CAM_PASS}@192.0.2.10/s", "rtsp://${CAM_USER}:${CAM_PASS}@host/a b", "${CAM_PASS}", "rtsp://${CAM_PASS}:${NOT_SET}@h/s"])
def test_password_is_never_in_a_message(site, source):
    site.add(source=source, conf=9, outputs=["nope"])
    config = load(site.root, ENV)
    text = "\n".join(config.problems)
    assert "source:" in text and "s3cret" not in text and "made-up" not in text


def test_unset_variable_is_an_error_of_that_camera(site):
    site.add("good", source="file:///tmp/a.mp4")
    site.add("bad")
    config = load(site.root, {})
    assert list(config.cameras) == ["good"]
    assert "cameras/bad.yaml: source: environment variable CAM_PASS is not set" in config.problems


def test_disabled_camera_needs_neither_variables_nor_model(site):
    site.add(enabled=False, model="absent")
    assert load(site.root, {}).problems == []


def test_model_folder_and_skipping_it(site):
    site.add(model="absent")
    assert "weight/absent has no model.engine" in load(site.root, ENV).problems[0]
    assert load(site.root, ENV, check_models=False).problems == []


def test_broken_yaml(site):
    site.add("good")
    (site.root / "cameras/broken.yaml").write_text("id: [1,\n")
    config = load(site.root, ENV)
    assert list(config.cameras) == ["good"]
    assert config.problems[0].startswith("cameras/broken.yaml: -: not valid YAML at line")


@pytest.mark.parametrize("changes, part", [
    ({"infer_fps": 0, "extra": 1}, "system.yaml: extra:"),
    ({"outputs": {"pigeon": {}}}, "system.yaml: outputs.pigeon: unknown output"),
    ({"outputs": {"webhook": {"url": "${HOOK}"}}}, "environment variable HOOK is not set"),
    ({"outputs": {"webhook": {"url": "ftp://made-up-s3cret@host"}}}, "outputs.webhook.url:"),
])
def test_bad_system_stops(site, changes, part):
    site.add()
    site.system(**changes)
    with pytest.raises(ConfigError) as e:
        load(site.root, ENV)
    assert part in str(e.value) and "s3cret" not in str(e.value)


def check(root, *args):
    return subprocess.run([sys.executable, "-m", "celia", "check", "--root", str(root), *args], cwd=REPO, capture_output=True, text=True, env={**ENV})


def test_check_command(site):
    site.add()
    good = check(site.root)
    assert good.returncode == 0 and "cameras: cam-1" in good.stdout
    site.add("bad", conf=2)
    bad = check(site.root)
    assert bad.returncode == 1 and "cameras/bad.yaml: conf:" in bad.stderr and "s3cret" not in bad.stdout + bad.stderr


def test_the_examples_in_the_repo_load():
    config = load(REPO, {}, check_models=False)
    assert config.problems == []
    assert not any(c.enabled for c in config.cameras.values() if c.id == "example")


def test_a_value_yaml_cannot_build_or_an_unreadable_labels_file_is_a_problem_not_a_crash(site):
    site.add("good", model="toy")
    (site.root / "cameras/bad.yaml").write_text("id: bad\nnote: 2026-13-45\n")
    config = load(site.root, ENV)
    assert list(config.cameras) == ["good"] and config.problems == ["cameras/bad.yaml: -: cannot be read (ValueError)"]
    (site.root / "weight/toy/labels.txt").write_bytes(b"\xff\xfe")
    assert "cameras/good.yaml: model: weight/toy/labels.txt cannot be read (UnicodeDecodeError)" in load(site.root, ENV).problems


def test_a_line_count_with_the_steady_tracker_is_warned_about(site):
    site.add("a", rules=[{"id": "n", "type": "line_count", "line": "gate"}], lines={"gate": [[0, 0.5], [1, 0.5]]})
    assert any("rules.n: counts over a line with `tracker: steady`" in w for w in load(site.root, ENV).warnings)
    site.system(tracker="fast")
    assert not load(site.root, ENV).warnings
