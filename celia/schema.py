"""One JSON document with the schemas the config files follow, keys as they are written in YAML, for a form to be built from.
    python -m celia.schema
camera: cameras/<id>.yaml; rule: the settings every entry of its `rules` has; rules.<type>: what that type adds; system: system.yaml;
outputs.<name>: its section there. What one field means for another (a zone named must exist) is checked by `python -m celia check`."""
import json

from . import plugins
from .config import REPO, CameraFile, CommonRule, SystemFile


def schema():
    """raises ValueError when a rule or output file cannot be loaded"""
    rules, problems = plugins.load(REPO / "rules", "Rule")
    outputs, broken = plugins.load(REPO / "outputs", "Output")
    if problems + broken:
        raise ValueError("\n".join(problems + broken))
    of = lambda model: model.model_json_schema(by_alias=True)
    return {"camera": of(CameraFile), "rule": of(CommonRule), "rules": {n: of(m.Params) for n, m in rules.items()},
            "system": of(SystemFile), "outputs": {n: of(m.Params) for n, m in outputs.items()}}


if __name__ == "__main__":
    print(json.dumps(schema(), indent=2))
