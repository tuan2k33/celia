"""Check system.yaml and cameras/*.yaml, or run them.
    python -m celia check [--root DIR] [--no-model]
    source deepstream/env.sh && python -m celia run [--root DIR] [--record] [--restart-on-change]
check exits 1 when something is wrong; --no-model skips weight/<model>/ (a machine without the engine). run leaves a bad camera out."""
import argparse, sys

from .config import REPO, ConfigError, load
from .feed import plan

ap = argparse.ArgumentParser(prog="python -m celia")
ap.add_argument("command", choices=["check", "run"])
ap.add_argument("--root", default=REPO)
ap.add_argument("--no-model", action="store_true")
ap.add_argument("--record", action="store_true", help="run: also write every frame's tracks to output/tracks.jsonl")
ap.add_argument("--restart-on-change", action="store_true", help="run: exit with code 3 when cameras/ changes in a way that needs a restart")
a = ap.parse_args()
try:
    config = load(a.root, check_models=not a.no_model)
except ConfigError as e:
    sys.exit(str(e))
for problem in config.problems:
    print(problem, file=sys.stderr)
for warning in config.warnings:
    print("warning:", warning, file=sys.stderr)
if a.command == "run":
    from .pipeline import run

    sys.exit(run(config, record=a.record, restart_on_change=a.restart_on_change))
if not a.no_model and any(c.enabled for c in config.cameras.values()):
    for problem in plan(config)[3]:
        config.problems.append(problem)
        print(problem, file=sys.stderr)
print("cameras: " + (", ".join(c.id + ("" if c.enabled else " (disabled)") for c in config.cameras.values()) or "none"))
sys.exit(bool(config.problems))
