"""Recorded videos as cameras: one cameras/<name of the video>.yaml per file, everything else taken from a template camera file.
    python -m celia.jobs TEMPLATE.yaml VIDEO... [--list FILE_WITH_ONE_PATH_PER_LINE] [--root DIR] [--no-model]
The template is a camera file whose `id` and `source` do not matter. A camera file of another source is never overwritten: the new one
gets -2, -3, ... instead."""
import argparse, re, sys
from pathlib import Path

from .camfile import Cameras
from .config import REPO, ConfigError, read_yaml


def name_for(video, source, cameras, taken):
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", video.stem).strip("-.")[:90] or "video"
    name, n = stem, 1
    while name in taken or cameras.path(name).is_file() and (cameras.read(name) or {}).get("source") != source:
        n += 1
        name = f"{stem}-{n}"
    return name


def make(cameras, template, videos):
    """-> {camera id: video}, problems"""
    made, problems = {}, []
    for video in dict.fromkeys(Path(v).resolve() for v in videos):
        if not video.is_file():
            problems.append(f"{video}: no such file")
            continue
        source = video.as_uri()
        name = name_for(video, source, cameras, made)
        found = cameras.write({**template, "id": name, "enabled": True, "source": source})
        problems += found
        if not found:
            made[name] = video
    return made, problems


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m celia.jobs")
    ap.add_argument("template", type=Path)
    ap.add_argument("videos", nargs="*", type=Path)
    ap.add_argument("--list", type=Path)
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args(argv)
    found = []
    template = read_yaml(a.template, str(a.template), found)
    try:
        videos = a.videos + ([Path(s.strip()) for s in a.list.read_text(encoding="utf-8").splitlines() if s.strip()] if a.list else [])
        cameras = Cameras(a.root, check_models=not a.no_model) if template else None
    except (OSError, ConfigError) as e:
        sys.exit(str(e))
    if not template:
        sys.exit("\n".join(found))
    if not videos:
        sys.exit("no video given")
    made, problems = make(cameras, template, videos)
    for problem in problems:
        print(problem, file=sys.stderr)
    for name, video in made.items():
        print(f"cameras/{name}.yaml: {video}")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(main())
