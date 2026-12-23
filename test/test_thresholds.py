import pytest
import yaml

from celia.block import Block
from celia.config import ConfigError, Loader, load
from conftest import ENV


def box(x, y):
    return (x - 0.05, y - 0.2, x + 0.05, y)


def test_media_section(site):
    site.add()
    assert load(site.root, ENV).system.media is None
    site.system(media={})
    media = load(site.root, ENV).system.media
    assert (media.dir, media.max_mb, media.chunk, media.longest, media.clip, media.snapshot) == ("output/media", 1000, 30, 600, True, True)
    site.system(media={"max_mb": 0, "chunk": 1, "extra": 1})
    with pytest.raises(ConfigError) as e:
        load(site.root, ENV)
    assert all(f"system.yaml: media.{key}:" in str(e.value) for key in ("max_mb", "chunk", "extra"))


def test_attributes_and_fixed_objects(site):
    (site.root / "weight/ppe").mkdir()
    (site.root / "weight/ppe/model.json").write_text('{"attributes": [["no_helmet", "helmet"], ["idle", "welding", "cutting"]]}')
    (site.root / "weight/ppe/model.engine").write_text("")
    site.add(attributes=[{"model": "ppe", "on": ["person", "signal"]}], fixed={"lamp": {"class": "signal", "box": [0.1, 0.1, 0.2, 0.2]}},
             rules=[{"id": "w", "type": "dwell", "zone": "door", "classes": ["signal"]}])
    config = load(site.root, ENV)
    cam = config.cameras["cam-1"]
    assert config.problems == []
    assert cam.attributes == [{"model": "ppe", "on": ["person", "signal"]}]
    assert cam.fixed == {"lamp": {"class": "signal", "box": (0.1, 0.1, 0.2, 0.2)}}
    assert cam.softmax == [["idle", "welding", "cutting"]]
    site.add(attributes=[{"model": "absent", "on": ["cat"]}], fixed={"lamp": {"class": "signal", "box": [0.3, 0.1, 0.2, 0.2]}})
    text = "\n".join(load(site.root, ENV).problems)
    assert "fixed.lamp.box:" in text
    site.add(attributes=[{"model": "absent", "on": ["cat"]}])
    text = "\n".join(load(site.root, ENV).problems)
    assert "attributes.0.on: 'cat'" in text and "attributes.0.model: weight/absent" in text
    assert "weight/absent" not in "\n".join(load(site.root, ENV, check_models=False).problems)


def test_common_fields_of_a_rule(site):
    site.add(rules=[{"id": "w", "type": "dwell", "zone": "door", "conf": 0.1, "schedule": {"from": "08:00", "to": "08:00"}}])
    text = "\n".join(load(site.root, ENV).problems)
    assert "rules.0.schedule:" in text
    site.add(rules=[{"id": "w", "type": "dwell", "zone": "door", "conf": 0.1}])
    assert "rules.0.conf: must not be below" in load(site.root, ENV).problems[0]


def test_set_threshold_while_running(site):
    site.add(source="file:///tmp/a.mp4", rules=[{"id": "w", "type": "dwell", "zone": "door", "seconds": 0.2}])
    block = Block(load(site.root, ENV))
    stay = lambda i, start: [e for n in range(3) for e in block.feed("cam-1", start + n * 0.2, [(i, "person", 0.5, box(0.3, 0.9))])]
    block.set_threshold("cam-1", "w", "conf", 0.6)
    assert stay(1, 0) == []
    block.set_threshold("cam-1", "w", "conf", 0.4)
    assert len(stay(2, 2)) == 1
    for rule, name, value in ((None, "conf", 0.5), ("w", "conf", 0.1), ("w", "score", 0.5), ("x", "conf", 0.5), (None, "conf", 2), (None, "conf", None)):
        with pytest.raises(ConfigError):
            block.set_threshold("cam-1", rule, name, value)
    block.set_threshold("cam-1", "w", "conf", None)
    block.set_threshold("cam-1", None, "conf", 0.6)
    assert block.config.cameras["cam-1"].conf == 0.6
    block.close()


def test_media_and_site(site):
    site.system(site="north gate")
    site.add(source="file:///tmp/a.mp4", rules=[{"id": "w", "type": "dwell", "zone": "door", "seconds": 0.2}])
    seen = []

    def media(event):
        seen.append(event.id)
        if len(seen) > 1:
            raise RuntimeError("no disk")
        return f"{event.id}.jpg"

    block = Block(load(site.root, ENV), media=media)
    events = [e for n in range(3) for e in block.feed("cam-1", n * 0.2, [(1, "person", 0.5, box(0.3, 0.9)), (2, "person", 0.5, box(0.2, 0.9))])]
    block.close()
    assert [e.media for e in events] == [f"{seen[0]}.jpg", None]
    assert [e.site for e in events] == ["north gate"] * 2 and events[0].start is None and events[0].end is None


def test_yaml_words_that_stay_strings(site):
    (site.root / "weight/helmet").mkdir()
    (site.root / "weight/helmet/model.json").write_text('{"attributes": [["no_helmet", "helmet"]]}')
    (site.root / "weight/helmet/model.engine").write_text("")
    (site.root / "cameras/cam-1.yaml").write_text("""id: cam-1
enabled: true
source: file:///tmp/a.mp4
model: toy
attributes:
  - {model: helmet, on: [person]}
zones:
  den: [[0, 0], [1, 0], [1, 1]]
rules:
  - {id: khong-mu, type: attribute, classes: [person], attribute: helmet, is: false, score: 0.6, seconds: 2, moving: true}
  - {id: thieu-nguoi, type: presence, zone: den, max: 1, seconds: 60, schedule: {days: [mon], from: 08:00, to: 17:00}}
""")
    config = load(site.root, ENV)
    cam = config.cameras["cam-1"]
    assert config.problems == [] and cam.attributes == [{"model": "helmet", "on": ["person"]}]
    assert cam.rules[0].params.want is False and (cam.rules[1].schedule.start, cam.rules[1].schedule.end) == ("08:00", "17:00")
    text = yaml.safe_dump({"a": "on", "b": "17:00", "c": True, "d": "no", "e": 1020})
    assert yaml.load(text, Loader) == {"a": "on", "b": "17:00", "c": True, "d": "no", "e": 1020}
    assert yaml.load("[on, off, yes, no, TRUE, False, 17:00, 010, -3]", Loader) == ["on", "off", "yes", "no", True, False, "17:00", 8, -3]
    assert yaml.safe_load("on") is True


def test_warnings_are_not_problems(site):
    (site.root / "weight/helmet").mkdir()
    (site.root / "weight/helmet/model.json").write_text('{"attributes": [["no_helmet", "helmet"]]}')
    (site.root / "weight/helmet/model.engine").write_text("")
    lamp = {"class": "signal", "box": [0.1, 0.1, 0.2, 0.2]}
    rules = [{"id": "h", "type": "attribute", "classes": ["person", "truck"], "attribute": "helmet", "is": False},
             {"id": "l", "type": "presence", "while": {"class": "signal", "attribute": "helmet"}}]
    site.add(attributes=[{"model": "helmet", "on": ["person"]}], fixed={"lamp": lamp, "door": {**lamp, "class": "door"}}, rules=rules)
    for check in (True, False):
        config = load(site.root, ENV, check_models=check)
        assert config.problems == [] and list(config.cameras) == ["cam-1"]
        text = "\n".join(config.warnings)
        assert len(config.warnings) == 3, text
        assert "rules.h.attribute: no model looks at truck" in text and "rules.l.while.attribute: no model looks at signal" in text
        assert "fixed.door: no rule or model uses it" in text
    site.add()
    site.system(tracker="fast")
    assert load(site.root, ENV).warnings == []
