from dataclasses import fields

from celia import watch
from celia.block import Block
from celia.config import Camera, RuleSpec, load
from celia.watch import CAMERA as CAMERA_FIELDS, RULE, Watcher

CAMERA = """id: door
source: file:///tmp/door.mp4
model: toy
conf: {conf}
zones:
  all: [[0, 0], [1, 0], [1, 1], [0, 1]]
rules:
  - {{id: stay, type: dwell, zone: all, classes: [person], seconds: {seconds}, conf: {rule}}}
"""


def start(tmp_path):
    (tmp_path / "cameras").mkdir()
    (tmp_path / "system.yaml").write_text("infer_fps: 5\nwidth: 1280\nheight: 720\n")
    path = tmp_path / "cameras/door.yaml"

    def write(conf=0.3, rule=0.5, seconds=2, text=None):
        path.write_text(text or CAMERA.format(conf=conf, rule=rule, seconds=seconds))

    write()
    config = load(tmp_path, check_models=False)
    block = Block(config)
    watcher = Watcher(config, block, tmp_path / "floor.txt", check_models=False)

    def values():
        cam = block.cameras["door"]
        return cam.conf, cam.rules[0].conf

    return write, watcher, block, values


def test_threshold_edits_are_applied_in_either_direction(tmp_path):
    write, watcher, block, values = start(tmp_path)
    write(conf=0.6, rule=0.7)
    watcher.poll()
    assert values() == (0.6, 0.7)
    assert (tmp_path / "floor.txt").read_text() == "0.6\n"
    write(conf=0.11, rule=0.2)
    watcher.poll()
    assert values() == (0.11, 0.2)
    block.close()


def test_a_bad_file_or_another_change_keeps_the_running_values(tmp_path, caplog):
    write, watcher, block, values = start(tmp_path)
    write(text="id: door\nconf: [")
    watcher.poll()
    assert values() == (0.3, 0.5) and "is invalid" in caplog.text
    write(conf=0.4, seconds=30)
    watcher.poll()
    assert values() == (0.3, 0.5) and "rules.stay parameters" in caplog.text
    write(conf=0.45, rule=0.8)
    watcher.poll()
    assert values() == (0.45, 0.8)
    block.close()


def test_every_field_is_compared_or_is_a_threshold():
    camera = {f.name for f in fields(Camera)} - {"id", "conf", "rules"}
    rule = {f.name for f in fields(RuleSpec)} - {"id", "conf", "params"}
    assert camera == set(CAMERA_FIELDS) and rule == set(RULE)


def test_poll_says_when_a_restart_is_needed(tmp_path):
    write, watcher, block, values = start(tmp_path)
    cameras = tmp_path / "cameras"
    assert watcher.poll() is False
    write(conf=0.4, rule=0.6)
    assert watcher.poll() is False
    write(text="id: door\nconf: [")
    assert watcher.poll() is False
    write(seconds=30)
    assert watcher.poll() is True and watcher.poll() is False
    write(text=CAMERA.format(conf=0.4, rule=0.6, seconds=2).replace("seconds: 2", "seconds: 2, while: {class: truck}"))
    assert watcher.poll() is True
    write(text=CAMERA.format(conf=0.4, rule=0.6, seconds=2) + "enabled: false\n")
    assert watcher.poll() is True
    other = CAMERA.format(conf=0.3, rule=0.5, seconds=2).replace("id: door", "id: yard")
    (cameras / "yard.yaml").write_text(other + "enabled: false\n")
    assert watcher.poll() is False
    (cameras / "yard.yaml").write_text("id: yard\nconf: 9\n")
    assert watcher.poll() is False
    (cameras / "yard.yaml").write_text(other)
    assert watcher.poll() is True
    (cameras / "yard.yaml").unlink()
    assert watcher.poll() is False
    (cameras / "door.yaml").unlink()
    assert watcher.poll() is True
    block.close()


def test_poll_never_raises(tmp_path, caplog, monkeypatch):
    write, watcher, block, values = start(tmp_path)
    watcher.floor = tmp_path / "no/such/folder/floor.txt"
    write(conf=0.4, rule=0.6)
    assert watcher.poll() is False and values() == (0.4, 0.6) and "could not be applied" in caplog.text

    def broken(*args, **kwargs):
        raise OSError("disk")

    monkeypatch.setattr(watch, "load", broken)
    write(conf=0.5, rule=0.7)
    assert watcher.poll() is False and "could not be checked" in caplog.text
    block.close()
