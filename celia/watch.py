"""Applies threshold edits of cameras/*.yaml to a running block. Anything else in a valid file needs a restart, which poll() tells its caller."""
import logging, os

from .config import ConfigError, load

log = logging.getLogger("celia")
CAMERA = ("enabled", "source", "decode", "model", "zones", "lines", "outputs", "attributes", "fixed", "softmax")
RULE = ("type", "classes", "cooldown", "lost", "schedule", "moving", "min_move", "only")


def write_floor(path, cameras):
    """the lowest conf of the running cameras, which the box parser reads while running"""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(f"{min(c.conf for c in cameras)}\n")
    os.replace(tmp, path)


def changed_beyond_thresholds(old, new):
    found = [name for name in CAMERA if getattr(old, name) != getattr(new, name)]
    before, after = {r.id: r for r in old.rules}, {r.id: r for r in new.rules}
    if before.keys() != after.keys():
        return found + ["rules added or removed"]
    for i, a in before.items():
        b = after[i]
        found += [f"rules.{i}.{name}" for name in RULE if getattr(a, name) != getattr(b, name)]
        if a.params.model_dump(exclude={"score"}) != b.params.model_dump(exclude={"score"}):
            found.append(f"rules.{i} parameters")
    return found


def apply(block, old, new):
    """-> the thresholds that changed"""
    rules, done = {r.id: r for r in new.rules}, []

    def camera():
        if new.conf != old.conf:
            done.append(f"conf {old.conf:g} -> {new.conf:g}")
            block.set_threshold(old.id, None, "conf", new.conf)

    def per_rule():
        for spec in old.rules:
            for name, was, value in (("conf", spec.conf, rules[spec.id].conf),
                                     ("score", getattr(spec.params, "score", None), getattr(rules[spec.id].params, "score", None))):
                if was != value:
                    done.append(f"rules.{spec.id}.{name} {was} -> {value}")
                    block.set_threshold(old.id, spec.id, name, value)

    for step in (camera, per_rule) if new.conf < old.conf else (per_rule, camera):
        step()
    return done


class Watcher:
    def __init__(self, config, block, floor=None, check_models=True):
        self.root, self.block, self.floor, self.check_models = config.root, block, floor, check_models
        self.seen = self.stamps()

    def stamps(self):
        found = {}
        for path in (self.root / "cameras").glob("*.yaml"):
            try:
                stat = path.stat()
                found[path.stem] = stat.st_mtime_ns, stat.st_size
            except FileNotFoundError:
                pass
        return found

    def poll(self):
        """-> True when a valid change needs a restart: a camera added, removed or disabled, or anything but a threshold changed. An
        invalid file keeps the running values. Never raises."""
        try:
            return self.look()
        except Exception:
            log.exception("cameras/ could not be checked for changes, keeping the running values")
            return False

    def look(self):
        now = self.stamps()
        changed = sorted(i for i in now.keys() | self.seen.keys() if now.get(i) != self.seen.get(i))
        self.seen = now
        if not changed:
            return False
        try:
            new = load(self.root, check_models=self.check_models)
        except ConfigError as e:
            log.warning("cameras changed but the config cannot be read, keeping the running values: %s", e)
            return False
        restart = False
        for name in changed:
            try:
                restart |= self.change(name, self.block.cameras.get(name), new, name in now)
            except Exception:
                log.exception("cameras/%s.yaml could not be applied", name)
        return restart

    def change(self, name, old, new, there):
        """-> whether this one file needs a restart; thresholds are applied here"""
        found = new.cameras.get(name)
        if there and not found:
            log.warning("cameras/%s.yaml is invalid, keeping the running values: %s", name,
                        "; ".join(p for p in new.problems if p.startswith(f"cameras/{name}.yaml")))
        elif not old:
            if found and found.enabled:
                log.warning("cameras/%s.yaml is a camera that is not running: a restart adds it", name)
                return True
        elif not there:
            log.warning("cameras/%s.yaml is gone: a restart removes the camera", name)
            return True
        elif other := changed_beyond_thresholds(old, found):
            log.warning("cameras/%s.yaml changes %s, which needs a restart: keeping all running values until then", name, ", ".join(other))
            return True
        elif done := apply(self.block, old, found):
            log.warning("cameras/%s.yaml applied: %s", name, ", ".join(done))
            if self.floor:
                write_floor(self.floor, self.block.cameras.values())
        return False
