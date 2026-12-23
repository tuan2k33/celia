import os, sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["no_proxy"] = "127.0.0.1,localhost"

ENV = {"CAM_USER": "made-up-user", "CAM_PASS": "made-up-s3cret"}


def camera(name="cam-1", **changes):
    data = {"id": name, "source": "rtsp://${CAM_USER}:${CAM_PASS}@192.0.2.10/s", "model": "toy",
            "zones": {"door": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]}, "lines": {"gate": [[0.2, 0.5], [0.8, 0.5]]},
            "rules": [{"id": "wait", "type": "dwell", "zone": "door", "classes": ["person"], "seconds": 1},
                      {"id": "count", "type": "line_count", "line": "gate"}],
            "outputs": ["jsonl"]}
    return {**data, **changes}


class Site:
    def __init__(self, root):
        self.root = root
        (root / "cameras").mkdir()
        (root / "weight/toy").mkdir(parents=True)
        for name, text in (("labels.txt", "person\ntruck\n"), ("model.json", '{"batch": 4, "size": [384, 640]}'), ("model.engine", "")):
            (root / "weight/toy" / name).write_text(text)
        self.system()

    def system(self, **changes):
        data = {"infer_fps": 5, "width": 1280, "height": 720, "outbox": {"retry_min": 0.02, "retry_max": 0.05}, **changes}
        (self.root / "system.yaml").write_text(yaml.safe_dump(data))

    def add(self, name="cam-1", **changes):
        (self.root / f"cameras/{name}.yaml").write_text(yaml.safe_dump(camera(name, **changes)))


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)
