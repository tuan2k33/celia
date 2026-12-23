"""Writes cameras/<id>.yaml for a program: checked like `check` does it, then moved into place in one step, so whoever watches the folder
never reads half a file or a bad one."""
import os, re, tempfile
from pathlib import Path

import yaml

from . import plugins
from .config import REPO, load_camera, load_system, read_yaml

ID = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,99}")


class Cameras:
    def __init__(self, root=REPO, env=None, check_models=True):
        """raises ConfigError on a bad system.yaml, against which no camera can be checked"""
        self.root, self.env = Path(root).resolve(), os.environ if env is None else env
        self.folder, self.check_models = self.root / "cameras", check_models
        self.folder.mkdir(exist_ok=True)
        self.rules, _ = plugins.load(REPO / "rules", "Rule")
        self.outputs, _ = plugins.load(REPO / "outputs", "Output")
        _, self.settings = load_system(self.root, self.env, self.outputs)

    def path(self, name):
        return self.folder / f"{name}.yaml"

    def read(self, name):
        """-> the file as written, ${...} not expanded; None without a readable one"""
        return read_yaml(self.path(name), name, []) if self.path(name).is_file() else None

    def write(self, data):
        """-> problems, empty when cameras/<id>.yaml now says `data`; an unchanged file is not touched"""
        name = data.get("id") if isinstance(data, dict) else None
        if not isinstance(name, str) or not ID.fullmatch(name):
            return ["-: id: must be letters, digits, - _ . and not start with a dot"]
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=200)
        with tempfile.TemporaryDirectory(prefix=".incoming-", dir=self.folder) as folder:
            new = Path(folder) / f"{name}.yaml"
            new.write_text(text, encoding="utf-8")
            found = load_camera(new, self.root, self.env, self.rules, self.outputs, self.settings, self.check_models)[1]
            if not found and not (self.path(name).is_file() and self.path(name).read_text(encoding="utf-8") == text):
                os.replace(new, self.path(name))
        return found
