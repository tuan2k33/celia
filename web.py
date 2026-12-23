"""Web UI for the pipeline: the graph of its elements, the live picture, cameras plugged in and out, the score threshold, counting lines and zones.
    source deepstream/env.sh && .venv/bin/python web.py [config.txt] [--port 8000] [--host 127.0.0.1]
Runs app.py --live as a child process and writes what the page changes to the config file. app.py applies the threshold, classes, lines and zones while
running; a change of the cameras restarts it (a few seconds, the backgrounds and counts start again). The child's output goes to output/app.log.
The page has no login: keep --host on 127.0.0.1 unless the network is trusted (the config holds the camera URLs)."""
import argparse, configparser, json, signal, socket, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("config", nargs="?", default=str(HERE / "config.txt"))
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--live", type=int, default=8601, help="local TCP port app.py serves MJPEG on")
a = ap.parse_args()
LOG, STATUS = HERE / "output/app.log", HERE / "output/status.json"
LOG.parent.mkdir(exist_ok=True)
lock, child, started = threading.Lock(), None, 0


def read_config():
    cfg = configparser.ConfigParser(inline_comment_prefixes="#")
    cfg.read(a.config)
    urls = cfg.get("sources", "urls").split()
    cam = lambda i, kind: {k[5:]: [float(v) for v in cfg[f"cam{i}"][k].split(",")] for k in (cfg[f"cam{i}"] if cfg.has_section(f"cam{i}") else []) if k.startswith(kind + ".")}
    return {"urls": urls, "enabled": [cfg.getboolean(f"cam{i}", "enabled", fallback=True) for i in range(len(urls))],
            "model": cfg.get("model", "dir"), "conf": cfg.getfloat("model", "conf"),
            "classes": [c.strip() for c in cfg.get("count", "classes", fallback="").split(",") if c.strip()],
            "lines": [cam(i, "line") for i in range(len(urls))], "zones": [cam(i, "zone") for i in range(len(urls))], "pipeline": dict(cfg["pipeline"])}


def write_config(c):
    text = f"""# Read by app.py; web.py rewrites this file. [model] conf, [count] classes and the [camN] lines and zones can be edited while the pipeline runs.
[sources]
urls =
{chr(10).join('    ' + u for u in c['urls'])}

[model]
dir = {c['model']}
conf = {c['conf']:g}

[count]
classes = {', '.join(c['classes'])}

# line.<name> = x1, y1, x2, y2 in [pipeline] width x height pixels. <name> counts the objects that cross it towards the right-hand side
# of the arrow from point 1 to point 2, <name>-back the other way. zone.<name> = x1, y1, x2, y2, x3, y3, ... counts the objects inside.
"""
    for i in range(len(c["urls"])):
        text += f"[cam{i}]\nenabled = {int(c['enabled'][i])}\n"
        for kind, shapes in (("line", c["lines"][i]), ("zone", c["zones"][i])):
            text += "".join(f"{kind}.{name} = {', '.join(f'{v:g}' for v in points)}\n" for name, points in shapes.items())
        text += "\n"
    text += "[pipeline]\n" + "".join(f"{k} = {v}\n" for k, v in c["pipeline"].items())
    Path(a.config).write_text(text)


def check(c):
    n = len(c["urls"])
    names = (HERE / c["model"] / "labels.txt").read_text().split("\n")[:-1]
    batch = json.loads((HERE / c["model"] / "model.json").read_text())["batch"]
    assert all(isinstance(u, str) and u.split("://")[0] in ("rtsp", "rtspt", "file") and " " not in u for u in c["urls"]), "a source must be rtsp://, rtspt:// or file:// and hold no space"
    assert len(c["enabled"]) == len(c["lines"]) == len(c["zones"]) == n, "one entry per source"
    assert 0 < sum(map(bool, c["enabled"])) <= batch, f"plug in 1 to {batch} cameras (the engine's batch, export.py --batch)"
    assert 0 < float(c["conf"]) < 1, "conf must be between 0 and 1"
    assert all(k in names for k in c["classes"]), f"unknown class: {[k for k in c['classes'] if k not in names]}"
    for kind, size, cams in (("line", lambda p: len(p) == 4, c["lines"]), ("zone", lambda p: len(p) >= 6 and len(p) % 2 == 0, c["zones"])):
        for shapes in cams:
            for name, points in shapes.items():
                assert name and all(ch.isalnum() or ch in "_" for ch in name), f"{kind} name {name!r}: letters, digits and _ only"
                assert size(points) and all(isinstance(v, (int, float)) for v in points), f"{kind} {name}: wrong number of points"


def stop_child():
    global child
    if child and child.poll() is None:
        child.send_signal(signal.SIGTERM)
        try:
            child.wait(15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
    child = None


def start_child():
    global child, started
    stop_child()
    STATUS.unlink(missing_ok=True)
    started = time.time()
    child = subprocess.Popen([sys.executable, str(HERE / "app.py"), a.config, "--live", str(a.live)], stdout=LOG.open("w"), stderr=subprocess.STDOUT, cwd=HERE)


def revive():
    """A pipeline that ran for a while and ended by itself (the sources closed) is started again; one that dies at once is left for the log to explain."""
    while True:
        time.sleep(3)
        with lock:
            if child and child.poll() is not None and time.time() - started > 30:
                start_child()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.send((HERE / "web/index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            c = read_config()
            status = json.loads(STATUS.read_text()) if STATUS.exists() else None
            if status and time.time() - status["time"] > 5:
                status = None
            self.send({"config": c, "status": status, "running": bool(child and child.poll() is None), "log": LOG.read_text(errors="replace").splitlines()[-25:] if LOG.exists() else [],
                       "names": (HERE / c["model"] / "labels.txt").read_text().split("\n")[:-1], "batch": json.loads((HERE / c["model"] / "model.json").read_text())["batch"]})
        elif self.path.startswith("/stream"):
            self.stream()
        else:
            self.send({"error": "not found"}, code=404)

    def stream(self):
        try:
            s = socket.create_connection(("127.0.0.1", a.live), timeout=5)
        except OSError:
            return self.send({"error": "the pipeline is not serving video"}, code=503)
        with s:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            data, started = b"", False
            try:
                while chunk := s.recv(65536):
                    if not started:  # a client joins in the middle of a picture: drop everything before the next boundary
                        data += chunk
                        if (at := data.find(b"--frame")) < 0:
                            continue
                        chunk, started = data[at:], True
                    self.wfile.write(chunk)
            except OSError:
                pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            with lock:
                if self.path == "/api/config":
                    old = read_config()
                    new = {**old, **{k: body[k] for k in ("urls", "enabled", "conf", "classes", "lines", "zones") if k in body}}
                    check(new)
                    write_config(new)
                    restart = (new["urls"], new["enabled"]) != (old["urls"], old["enabled"])
                    if restart:
                        start_child()
                    self.send({"ok": True, "restarted": restart})
                elif self.path == "/api/restart":
                    start_child()
                    self.send({"ok": True})
                elif self.path == "/api/stop":
                    stop_child()
                    self.send({"ok": True})
                else:
                    self.send({"error": "not found"}, code=404)
        except (AssertionError, KeyError, ValueError, TypeError) as e:
            self.send({"error": str(e)}, code=400)


check(read_config())
start_child()
threading.Thread(target=revive, daemon=True).start()
server = ThreadingHTTPServer((a.host, a.port), Handler)
server.daemon_threads = True
signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
print(f"http://{a.host}:{a.port}  (pipeline log: {LOG})", flush=True)
try:
    server.serve_forever()
except KeyboardInterrupt:
    pass
finally:
    stop_child()
