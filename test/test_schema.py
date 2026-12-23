import json, subprocess, sys

import pytest

from celia.config import REPO, read_yaml
from celia.schema import schema

jsonschema = pytest.importorskip("jsonschema")


def validate(data, part):
    jsonschema.Draft202012Validator(part).validate(json.loads(json.dumps(data)))


def test_every_example_follows_the_schema():
    s = schema()
    for part in [s["camera"], s["rule"], s["system"], *s["rules"].values(), *s["outputs"].values()]:
        jsonschema.Draft202012Validator.check_schema(part)
    examples = sorted((REPO / "test/examples/cameras").glob("*.yaml")) + [REPO / "cameras/example.yaml"]
    assert len(examples) == 9
    for path in examples:
        camera = read_yaml(path, path.name, [])
        validate(camera, s["camera"])
        for entry in camera["rules"]:
            validate({k: v for k, v in entry.items() if k in s["rule"]["properties"]}, s["rule"])
            validate({k: v for k, v in entry.items() if k not in s["rule"]["properties"]}, s["rules"][entry["type"]])
    for root in (REPO, REPO / "test/examples"):
        system = read_yaml(root / "system.yaml", "system.yaml", [])
        validate(system, s["system"])
        for name, section in system["outputs"].items():
            validate(section or {}, s["outputs"][name])


def test_keys_are_those_of_the_yaml():
    s = schema()
    assert "is" in s["rules"]["attribute"]["properties"] and "want" not in s["rules"]["attribute"]["properties"]
    assert "while" in s["rule"]["properties"] and "class" in s["rule"]["$defs"]["While"]["properties"] and "while" not in s["rules"]["presence"]["properties"]
    assert {"from", "to"} <= set(s["rule"]["$defs"]["Schedule"]["properties"]) and "class" in s["camera"]["$defs"]["FixedObject"]["properties"]
    with pytest.raises(jsonschema.ValidationError):
        validate({"attribute": "helmet", "want": True}, s["rules"]["attribute"])


def test_the_command_prints_one_document():
    done = subprocess.run([sys.executable, "-m", "celia.schema"], cwd=REPO, capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == schema()
