"""One JSON event per line, appended to `path` (relative to the folder of system.yaml). A line that would take the file past `max_mb` goes to
a new file, the old one becoming <path>.1 in place of the one before."""
import json, os

from pydantic import Field

from celia import plugins


class Params(plugins.Params):
    path: str = "output/events.jsonl"
    max_mb: float = Field(200, gt=0)


class Output:
    def __init__(self, params, root):
        self.path, self.max_bytes = root / params.path, params.max_mb * 1e6
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def send(self, event):
        line = (json.dumps(event, ensure_ascii=False) + "\n").encode()
        size = self.path.stat().st_size if self.path.exists() else 0
        if size and size + len(line) > self.max_bytes:
            os.replace(self.path, self.path.with_name(self.path.name + ".1"))
        with self.path.open("ab") as f:
            f.write(line)
