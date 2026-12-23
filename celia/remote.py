"""cameras/*.yaml from a remote config API: GET <url> returns a JSON list of cameras, each with the keys of a camera file.
    python -m celia.remote http://config.example/cameras [--every 60] [--key-env CONFIG_API_KEY] [--root DIR] [--no-model]
A camera is checked before it replaces its file; a bad one keeps the old file. One that this program wrote and that is gone from the list is
disabled, not deleted; files it never wrote are left alone. Nothing changes when the API cannot be read. ${...} in a source that comes from
the API may only name variables starting with CAM_, so that the server cannot have any other secret of this machine sent to an address of
its choosing."""
import argparse, json, logging, os, sys, time, urllib.request

from .camfile import Cameras
from .config import REPO, VAR, ConfigError

log = logging.getLogger("celia")
LIMIT = 10_000_000
ALLOWED = "CAM_"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *_):
        return None


def fetch(url, header=None, key=None, timeout=10):
    """-> the list of cameras; raises OSError or ValueError"""
    if not url.startswith(("http://", "https://")):
        raise ValueError("the url must be http:// or https://")
    request = urllib.request.Request(url, headers={header: key} if key else {})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
        body = response.read(LIMIT + 1)
    if len(body) > LIMIT:
        raise ValueError("the answer is too large")
    found = json.loads(body)
    if not isinstance(found, list):
        raise ValueError("the answer is not a list of cameras")
    return found


def apply(cameras, entries):
    """-> problems"""
    manifest = cameras.root / "output/remote_cameras.json"
    manifest.parent.mkdir(exist_ok=True)
    managed = set(json.loads(manifest.read_text())) if manifest.is_file() else set()
    names = [e.get("id") if isinstance(e, dict) and isinstance(e.get("id"), str) else None for e in entries]
    problems = []
    for i, (name, entry) in enumerate(zip(names, entries)):
        if name is None:
            problems.append(f"entry {i}: id: missing")
            continue
        if names.count(name) > 1:
            problems.append(f"entry {i}: id: '{name}' is listed twice")
            continue
        source = entry.get("source")
        other = [v for v in VAR.findall(source) if not v.startswith(ALLOWED)] if isinstance(source, str) else []
        if other:
            problems.append(f"cameras/{name}.yaml: source: a remote camera may only use ${{{ALLOWED}...}}, not {', '.join(other)}")
            continue
        found = cameras.write(entry)
        problems += found
        if not found:
            managed.add(name)
    if None not in names:
        for name in sorted(managed - set(names)):
            data = cameras.read(name)
            if data is None:
                managed.discard(name)
            elif data.get("enabled", True) is not False:
                found = cameras.write({**data, "enabled": False})
                problems += found
                if not found:
                    log.info("camera %s is gone from the list: disabled", name)
    new = manifest.with_name(".remote.json.new")
    new.write_text(json.dumps(sorted(managed)))
    os.replace(new, manifest)
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m celia.remote")
    ap.add_argument("url")
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--every", type=float, help="poll every so many seconds instead of once")
    ap.add_argument("--header", default="X-Api-Key")
    ap.add_argument("--key-env", default="CONFIG_API_KEY", help="environment variable holding the value of --header")
    ap.add_argument("--no-model", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(format="%(message)s", level=logging.INFO)
    said = None
    while True:
        try:
            problems = apply(Cameras(a.root, check_models=not a.no_model), fetch(a.url, a.header, os.environ.get(a.key_env)))
        except ConfigError as e:
            problems = e.problems
        except (OSError, ValueError) as e:
            problems = [f"nothing changed: {type(e).__name__} {getattr(e, 'code', '') or e}"]
        if problems != said:
            for problem in problems:
                print(problem, file=sys.stderr, flush=True)
        said = problems
        if not a.every:
            return bool(problems)
        time.sleep(a.every)


if __name__ == "__main__":
    sys.exit(main())
