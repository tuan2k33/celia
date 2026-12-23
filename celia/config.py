import json, os, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from . import plugins
from .plugins import Params

REPO = Path(__file__).resolve().parent.parent
VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
SCHEMES = ("rtsp://", "rtspt://", "file:///")
Coord = Annotated[float, Field(ge=0, le=1)]
Point = tuple[Coord, Coord]


class OutboxSettings(Params):
    path: str = "output/outbox.db"
    keep: float = Field(86400, ge=0)
    retry_min: float = Field(1, gt=0)
    retry_max: float = Field(60, gt=0)
    max_rejects: int = Field(5, ge=1)
    max_mb: float = Field(500, gt=0)


class MediaSettings(Params):
    dir: str = "output/media"
    max_mb: float = Field(1000, gt=0)
    chunk: int = Field(30, ge=2, le=300)
    longest: float = Field(600, ge=2)
    clip: bool = True
    snapshot: bool = True


class SystemFile(Params):
    site: str | None = None
    media: MediaSettings | None = None
    infer_fps: float = Field(gt=0)
    tracker: Literal["steady", "fast"] = "steady"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    outbox: OutboxSettings = Field(default_factory=OutboxSettings)
    outputs: dict[str, dict | None] = Field(default_factory=dict)


class AttributeModel(Params):
    model: str = Field(pattern=r"^[A-Za-z0-9_-][A-Za-z0-9_.-]*$")
    on: list[str] = Field(min_length=1)


class FixedObject(Params):
    cls: str = Field(alias="class", min_length=1)
    box: tuple[Coord, Coord, Coord, Coord]

    @field_validator("box")
    @classmethod
    def ordered(cls, box):
        if box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("must be x1, y1, x2, y2 with x1 < x2 and y1 < y2")
        return box


DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


class Schedule(Params):
    """Local time of the frame. `to` before `from` passes midnight and belongs to the day it starts on."""

    days: list[Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]] = Field(default_factory=lambda: list(DAYS), min_length=1)
    start: str = Field("00:00", alias="from", pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field("24:00", alias="to", pattern=r"^(([01]\d|2[0-3]):[0-5]\d|24:00)$")

    @model_validator(mode="after")
    def not_empty(self):
        if self.start == self.end:
            raise ValueError("from and to are the same time")
        return self

    def contains(self, at):
        now, today = f"{at.hour:02d}:{at.minute:02d}", at.weekday()
        if self.start < self.end:
            return DAYS[today] in self.days and self.start <= now < self.end
        return now >= self.start and DAYS[today] in self.days or now < self.end and DAYS[today - 1] in self.days


class CameraFile(Params):
    id: str
    enabled: bool = True
    source: str
    decode: Literal["all", "keyframe"] = "all"
    model: str
    conf: float = Field(0.25, gt=0, lt=1)
    zones: dict[str, Annotated[list[Point], Field(min_length=3)]] = Field(default_factory=dict)
    lines: dict[str, Annotated[list[Point], Field(min_length=2, max_length=2)]] = Field(default_factory=dict)
    rules: list[dict] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    attributes: list[AttributeModel] = Field(default_factory=list)
    fixed: dict[str, FixedObject] = Field(default_factory=dict)


class While(Params):
    """An object that has to be there for a rule to count: of this class, in this zone, having (`is`) this attribute when one is named."""

    cls: str = Field(alias="class", min_length=1)
    zone: str | None = None
    attribute: str | None = None
    want: bool = Field(True, alias="is")
    score: float = Field(0.5, gt=0, le=1)

    def refs(self):
        named = [("while.class", "class", self.cls), ("while.zone", "zone", self.zone), ("while.attribute", "attribute", self.attribute, [self.cls])]
        return [r for r in named if r[2]]


class CommonRule(Params):
    id: str = Field(min_length=1)
    type: str
    classes: list[str] = Field(default_factory=list)
    cooldown: float = Field(0, ge=0)
    lost: float = Field(2, ge=0)
    conf: float | None = Field(None, gt=0, lt=1)
    schedule: Schedule | None = None
    moving: bool = False
    min_move: float = Field(0.02, gt=0, lt=1)
    only: While | None = Field(None, alias="while")


COMMON = {f.alias or name for name, f in CommonRule.model_fields.items()}


def refs(spec_or_common, params):
    """every name a rule refers to, its own and those of `while`"""
    return [*(params.refs() if hasattr(params, "refs") else []), *(spec_or_common.only.refs() if spec_or_common and spec_or_common.only else [])]


@dataclass
class RuleSpec:
    id: str
    type: str
    classes: list
    cooldown: float
    lost: float
    params: Params
    conf: float | None = None
    schedule: Schedule | None = None
    moving: bool = False
    min_move: float = 0.02
    only: While | None = None


@dataclass
class Camera:
    id: str
    enabled: bool
    source: str = field(repr=False)
    decode: str
    model: str
    conf: float
    zones: dict
    lines: dict
    rules: list
    outputs: list
    attributes: list = field(default_factory=list)
    fixed: dict = field(default_factory=dict)
    softmax: list = field(default_factory=list)


@dataclass
class Config:
    root: Path
    system: SystemFile
    cameras: dict
    problems: list
    rules: dict
    outputs: dict = field(repr=False)
    warnings: list = field(default_factory=list)


class ConfigError(Exception):
    def __init__(self, problems):
        super().__init__("\n".join(problems))
        self.problems = problems


def validate(model, data, where, found, prefix=()):
    try:
        return model.model_validate(data)
    except ValidationError as e:
        found += [f"{where}: {'.'.join(map(str, (*prefix, *err['loc']))) or '-'}: {err['msg']}" for err in e.errors()]


BOOL, INT = "tag:yaml.org,2002:bool", "tag:yaml.org,2002:int"


class Loader(yaml.SafeLoader):
    """SafeLoader without two YAML 1.1 surprises: only true and false are booleans, so `on` is a key and not True, and 17:00 is a string,
    not the base-60 number 1020."""

    yaml_implicit_resolvers = {first: [r for r in found if r[0] not in (BOOL, INT)] for first, found in yaml.SafeLoader.yaml_implicit_resolvers.items()}


Loader.add_implicit_resolver(BOOL, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))
Loader.add_implicit_resolver(INT, re.compile(r"^(?:[-+]?0b[0-1_]+|[-+]?0x[0-9a-fA-F_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*))$"), list("-+0123456789"))


def read_yaml(path, where, found):
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader)
    except yaml.MarkedYAMLError as e:
        line = f" at line {e.problem_mark.line + 1}" if e.problem_mark else ""
        return found.append(f"{where}: -: not valid YAML{line}: {e.problem}")
    except (OSError, ValueError, RecursionError, yaml.YAMLError) as e:
        return found.append(f"{where}: -: cannot be read ({type(e).__name__})")
    if not isinstance(data, dict):
        return found.append(f"{where}: -: must be a mapping of keys")
    return data


def expand(text, env, where, name, found):
    if "${" in VAR.sub("", text):
        found.append(f"{where}: {name}: malformed ${{...}}")
    found += [f"{where}: {name}: environment variable {var} is not set" for var in VAR.findall(text) if var not in env]
    return VAR.sub(lambda m: env.get(m[1], m[0]), text)


def load_system(root, env, outputs):
    found = []
    data = read_yaml(root / "system.yaml", "system.yaml", found)
    system = None if data is None else validate(SystemFile, data, "system.yaml", found)
    settings = {}
    for name, section in (system.outputs if system else {}).items():
        if name not in outputs:
            found.append(f"system.yaml: outputs.{name}: unknown output")
            continue
        before = len(found)
        section = {k: expand(v, env, "system.yaml", f"outputs.{name}.{k}", found) if isinstance(v, str) else v for k, v in (section or {}).items()}
        if len(found) == before:
            settings[name] = validate(outputs[name].Params, section, "system.yaml", found, ("outputs", name))
    if found:
        raise ConfigError(found)
    return system, settings


def model_outputs(folder):
    """-> the labels of every output of a classifier, from its model.json; None when it has none. A pair no_<x>, <x> is the attribute <x>
    with its probability; any other output is a choice (softmax), of which only the best label arrives."""
    try:
        outputs = json.loads((folder / "model.json").read_text(encoding="utf-8"))["attributes"]
        assert outputs and all(isinstance(o, list) and len(o) >= 2 and all(isinstance(n, str) and n for n in o) for o in outputs)
        return outputs
    except (OSError, ValueError, KeyError, TypeError, AssertionError):
        return None


def load_attributes(cam, root, classes, check, where, found):
    """-> {attribute the models of a camera give: the classes they look at} (None: not checked), the label groups of its softmax outputs"""
    names, softmax = {}, []
    for i, entry in enumerate(cam.attributes if cam else []):
        folder = root / "weight" / entry.model
        outputs = model_outputs(folder)
        if classes:
            found += [f"{where}: attributes.{i}.on: '{c}' is not a class of the model or of a fixed object" for c in entry.on if c not in classes]
        if check and not (outputs and (folder / "model.engine").is_file()):
            found.append(f"{where}: attributes.{i}.model: weight/{entry.model} needs model.engine and model.json with attributes")
        for labels in outputs or []:
            pair = len(labels) == 2 and labels[0] == f"no_{labels[1]}"
            for name in labels[1:] if pair else labels:
                names.setdefault(name, set()).update(entry.on)
            if not pair:
                softmax.append(labels)
    return names if check and cam else None, softmax


def unused(cam, specs):
    """-> names of the fixed objects no rule or model looks at"""
    classes = {c for spec in specs for c in spec.classes} | {c for a in cam.attributes for c in a.on}
    classes |= {name for spec in specs for _, ref, name, *_ in refs(spec, spec.params) if ref == "class"}
    return [name for name, f in cam.fixed.items() if f.cls not in classes]


def uncovered(cam, specs, given):
    """-> (rule id, field, attribute, classes of the rule that no model giving it looks at)"""
    on = {}
    for a in cam.attributes:
        for labels in given.get(a.model) or []:
            for name in labels:
                on.setdefault(name, set()).update(a.on)
    for i, spec in enumerate(specs):
        for key, ref, name, *about in refs(spec, spec.params):
            missing = [c for c in (about[0] if about else spec.classes) if c not in on.get(name, ())]
            if ref == "attribute" and name in on and missing:
                yield spec.id, key, name, missing


def load_rules(entries, zones, lines, labels, modules, where, found, conf=None, attributes=None):
    specs, ids = [], set()
    for i, entry in enumerate(entries):
        at = ("rules", i)
        common = validate(CommonRule, {k: v for k, v in entry.items() if k in COMMON}, where, found, at)
        rule_id, kind = entry.get("id"), entry.get("type")
        if rule_id == "camera":
            found.append(f"{where}: rules.{i}.id: 'camera' is taken by the events about the camera itself")
        if isinstance(rule_id, str):
            if rule_id in ids:
                found.append(f"{where}: rules.{i}.id: '{rule_id}' is used twice")
            ids.add(rule_id)
        if common and labels:
            found += [f"{where}: rules.{i}.classes: '{c}' is not a class of the model" for c in common.classes if c not in labels]
        if not isinstance(kind, str):
            continue
        if kind not in modules:
            found.append(f"{where}: rules.{i}.type: unknown rule '{kind}' (known: {', '.join(modules)})")
            continue
        params = validate(modules[kind].Params, {k: v for k, v in entry.items() if k not in COMMON}, where, found, at)
        if common and common.conf is not None and conf is not None and common.conf < conf:
            found.append(f"{where}: rules.{i}.conf: must not be below the conf of the camera, {conf:g}")
        for key, ref, name, *_ in refs(common, params):
            if ref == "zone" and name not in zones:
                found.append(f"{where}: rules.{i}.{key}: no zone '{name}' in this camera")
            elif ref == "class" and labels and name not in labels:
                found.append(f"{where}: rules.{i}.{key}: '{name}' is not a class of the model or of a fixed object")
            elif ref == "attribute" and attributes is not None and name not in attributes:
                found.append(f"{where}: rules.{i}.{key}: no model of this camera gives the attribute '{name}' (known: {', '.join(sorted(attributes)) or 'none'})")
        for key, shapes in (("zone", zones), ("line", lines)):
            name = entry.get(key)
            if key in modules[kind].Params.model_fields and isinstance(name, str) and name not in shapes:
                found.append(f"{where}: rules.{i}.{key}: no {key} '{name}' in this camera")
        if common and params:
            specs.append(RuleSpec(common.id, common.type, common.classes, common.cooldown, common.lost, params,
                                  common.conf, common.schedule, common.moving, common.min_move, common.only))
    return specs


def load_camera(path, root, env, rules, outputs, settings, check_models, warnings=None):
    where, found = f"cameras/{path.name}", []
    data = read_yaml(path, where, found)
    if data is None:
        return None, found
    cam = validate(CameraFile, data, where, found)
    enabled = data.get("enabled", True) is not False
    if isinstance(data.get("id"), str) and data["id"] != path.stem:
        found.append(f"{where}: id: must be the file name, '{path.stem}'")

    source = data.get("source")
    if isinstance(source, str):
        if enabled:
            before = len(found)
            source = expand(source, env, where, "source", found)
        if (enabled and len(found) == before or not enabled and not source.startswith("${")) and (not source.startswith(SCHEMES) or " " in source):
            found.append(f"{where}: source: must be rtsp://, rtspt:// or file:///, without spaces")

    labels, model = [], data.get("model")
    if isinstance(model, str):
        folder = root / "weight" / model
        if model in ("", ".", "..") or "/" in model:
            found.append(f"{where}: model: must be the name of a folder in weight/")
        else:
            if (folder / "labels.txt").is_file():
                try:
                    labels = [n.strip() for n in (folder / "labels.txt").read_text(encoding="utf-8").splitlines() if n.strip()]
                except (OSError, UnicodeError) as e:
                    found.append(f"{where}: model: weight/{model}/labels.txt cannot be read ({type(e).__name__})")
            missing = [n for n in ("model.engine", "labels.txt", "model.json") if not (folder / n).is_file()]
            if check_models and enabled and missing:
                found.append(f"{where}: model: weight/{model} has no {', '.join(missing)}")

    section = lambda key, kind: data[key] if isinstance(data.get(key), kind) else kind()
    zones, lines = section("zones", dict), section("lines", dict)
    for name, points in (cam.lines if cam else {}).items():
        if points[0] == points[1]:
            found.append(f"{where}: lines.{name}: the two points are the same")
    entries = [e if isinstance(e, dict) else {} for e in section("rules", list)]
    fixed = {name: {"class": f.cls, "box": f.box} for name, f in (cam.fixed if cam else {}).items()}
    classes = labels + [f["class"] for f in fixed.values()] if labels else []
    attributes, softmax = load_attributes(cam, root, classes, check_models and enabled, where, found)
    specs = load_rules(entries, zones, lines, classes, rules, where, found, cam.conf if cam else None, attributes)

    used = [n for n in section("outputs", list) if isinstance(n, str)]
    for i, name in enumerate(used):
        if name in used[:i]:
            found.append(f"{where}: outputs.{i}: '{name}' is listed twice")
        elif name not in outputs:
            found.append(f"{where}: outputs.{i}: unknown output '{name}' (known: {', '.join(outputs)})")
        elif name not in settings:
            validate(outputs[name].Params, {}, where, found, ("outputs", i, "system.yaml", name))

    if found or not cam:
        return None, found
    if warnings is not None:
        given = {a.model: model_outputs(root / "weight" / a.model) for a in cam.attributes}
        warnings += [f"{where}: rules.{rule}.{key}: no model looks at {', '.join(missing)} for the attribute '{name}', so it stays unknown there"
                     for rule, key, name, missing in uncovered(cam, specs, given)]
        warnings += [f"{where}: fixed.{name}: no rule or model uses it" for name in unused(cam, specs)]
    used_models = [{"model": a.model, "on": a.on} for a in cam.attributes]
    return Camera(cam.id, cam.enabled, source, cam.decode, cam.model, cam.conf, cam.zones, cam.lines, specs, cam.outputs, used_models, fixed, softmax), []


def load(root=REPO, env=None, check_models=True, rules_dir=REPO / "rules", outputs_dir=REPO / "outputs"):
    """-> Config; a bad camera is left out and reported in .problems, a bad system.yaml raises ConfigError"""
    root, env = Path(root).resolve(), os.environ if env is None else env
    rules, problems = plugins.load(rules_dir, "Rule")
    outputs, broken = plugins.load(outputs_dir, "Output")
    problems += broken
    try:
        system, settings = load_system(root, env, outputs)
    except ConfigError as e:
        raise ConfigError(problems + e.problems) from None
    cameras, warnings = {}, []
    for path in sorted((root / "cameras").glob("*.yaml")):
        cam, found = load_camera(path, root, env, rules, outputs, settings, check_models, warnings)
        problems += found
        if cam:
            cameras[cam.id] = cam
            if cam.enabled and system.tracker == "steady":
                warnings += [f"cameras/{cam.id}.yaml: rules.{r.id}: counts over a line with `tracker: steady` of system.yaml; `fast` misses fewer crossings"
                             for r in cam.rules if r.type == "line_count"]
    for cam in cameras.values():
        for name in cam.outputs:
            if name not in settings:
                settings[name] = outputs[name].Params()
    return Config(root, system, cameras, problems, rules, {n: (outputs[n], p) for n, p in settings.items()}, warnings)
