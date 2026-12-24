# celia

RTSP cameras through one DeepStream 9.2 pipeline: a YOLO26 detector that carries a learned background per camera inside `nvinfer`, NvSORT, `nvdsanalytics` line and zone counts that can be edited while it runs, and a web UI to watch and edit it.

```
4 x RTSP -> nvstreammux -> nvinfer (YOLO26 + background, one engine) -> nvtracker -> nvdsanalytics -> tiler -> OSD -> H264 mp4, or MJPEG to the web UI
```

## Setup

Needs an NVIDIA GPU, TensorRT 11 with `trtexec`, CUDA 13, GStreamer 1.x, `uv`, and a `.venv` with torch, ultralytics, onnx, tensorrt, opencv, pydantic and pyyaml (and pytest for the tests). No sudo.

```bash
bash deepstream/setup.sh                      # once: about two minutes after the 1.4 GB SDK download
.venv/bin/python export.py weight/yolo26n.pt  # once: weight/yolo26n-motion/{model.onnx, model.engine, labels.txt}
source deepstream/env.sh                      # in every shell that runs the pipeline; export again after a TensorRT upgrade, an engine does not load in another version
.venv/bin/python app.py                       # reads config.txt, writes an mp4; or web.py, below
```

Without cameras, serve H264 files as RTSP first (system Python, it uses `libgstrtspserver`):

```bash
python3 test/rtsp_serve.py data/celia/cam0.mp4 data/celia/cam1.mp4 data/celia/cam2.mp4 data/celia/cam3.mp4
```

## Web UI

```bash
source deepstream/env.sh && .venv/bin/python web.py        # http://127.0.0.1:8000
```

`web.py` runs `app.py --live` as a child process and shows:

- **the pipeline as a graph**, left to right: one block per source, then every element with its main setting; click a block for its properties;
- **the sources**: frames per second and objects per camera, *Unplug* / *Plug in*, remove, add a URL;
- **the live picture** (the tiled output with boxes, lines and zones, every tile at full pipeline size, MJPEG at the camera frame rate), all cameras or one;
- **the score threshold**, the classes counted, and, on one camera, *Draw line* and *Draw zone* with the running counts next to them. Click a line or zone to select it: drag a handle to move a point, drag the shape to move it, Delete (key or button) or the × in the list removes it.

The page writes `config.txt`. The threshold, classes, lines and zones are applied while running; plugging a camera in or out, adding or removing one restarts the pipeline (about 15 s here; the backgrounds and counts start again). When every source has ended the pipeline stops; `web.py` starts it again if it had run for more than 30 s. There is no login: `--host` stays on 127.0.0.1 unless the network is trusted.

## Camera contract: `python -m celia run`

The next version of the app is configured by files instead of `config.txt`. **`app.py` and `web.py` still read `config.txt`** and do not use it.

```bash
.venv/bin/python export.py weight/yolo26n.pt --plain        # once: weight/yolo26n/, the detector without the background
source deepstream/env.sh && .venv/bin/python -m celia run   # until every file has ended; with a stream, until Ctrl+C
```

`--record` also writes every frame's tracks to `output/tracks.jsonl` (about 200 MB kept at most).

```
nvurisrcbin x N -> videorate -> nvstreammux -> nvinfer -> nvtracker -> [[nvdspreprocess ->] nvinfer] per second model -> fakesink
                                                               |                                                        |
                                        probe: adds fixed objects              one read-only probe -> queue -> rule thread -> outbox
```

```
system.yaml + cameras/*.yaml -> rules/<type>.py per camera -> SQLite outbox -> outputs/<name>.py
```

```bash
.venv/bin/python -m celia.schema           # JSON schema of every setting, for a form
.venv/bin/python -m celia check            # reports file: field: message, exit 1 on problems; --no-model without weight/
.venv/bin/python -m pytest test -q         # no GPU, camera or DeepStream
```

**Add a camera:** copy `cameras/example.yaml` to `cameras/<id>.yaml`, set `id` to the file name and `enabled: true`, run the check. These files are not committed (only `example.yaml` is). A camera with a problem is left out and the others load; a problem in `system.yaml` stops everything.

- `source` is `rtsp://`, `rtspt://` or `file:///`. Never write a password: use `${CAM_USER}` / `${CAM_PASS}`, read from the environment (`set -a && . ./.env && set +a`). `${...}` works in `source` and in the settings of `outputs` in `system.yaml`, nowhere else.
- `zones` (3 points or more) and `lines` (2 points) are 0..1 of the frame. Rules test the bottom centre of a box.
- Every rule takes `id`, `type`, and:
  - `classes` (empty = all), `conf` (not below the camera's);
  - `lost`: seconds a track may be missing and still count as there (default 2, as long as the tracker keeps its id);
  - `cooldown`: seconds during which the same rule gives no further event for the same track (default 0);
  - `schedule: {from: "22:00", to: "06:00", days: [mon, ...]}`, local time of the frame, may pass midnight;
  - `moving: true`: skip objects that have not moved `min_move` (0.02 of the frame) since they appeared, such as posters;
  - `while: {class, zone, attribute, is, score}`: only as long as such an object is there, with that attribute if one is named.
- `fixed: {gate: {class: gate, box: [x1, y1, x2, y2]}}` names a thing that does not move. It reaches the second models like a detection, and the rules that name its class.
- `attributes: [{model: vehicletype, on: [car, truck]}]` runs a second model on objects of those classes; see below.

Ready examples of typical uses: `test/examples/` (`python -m celia check --root test/examples --no-model`).

| Rule | Keys | Event |
|---|---|---|
| `dwell` | `zone`, `seconds` (5) | once when a track has been in the zone that long; again only after it has left (or been lost longer than `lost`) and stayed again |
| `line_count` | `line`, `margin` (0.01) | each crossing of the segment, `in` towards the right-hand side of the arrow from point 1 to point 2, with the totals in `data`; a track has to get `margin` away from the line to change side. `cooldown` drops events, not counts |
| `presence` | `zone`, `min`, `max`, `seconds` (5), `gap` (2) | at least `min` / at most `max` objects for `seconds`, over breaks of up to `gap` |
| `ratio` | `zone`, `attribute`, `max_per_one`, `seconds` (600), `gap` (5), `score` | more than `max_per_one` objects lacking the attribute for each one having it |
| `meeting` | `zone`, `min` (2), `seconds` (300), `gap` (30), `grace` (10), `punctual`, `report: valid\|invalid` | when it is over, with who came late and who left early |
| `attribute` | `zone`, `attribute`, `is` (true), `score` (0.5), `seconds` (2), `gap` (2), `share` (0.7), `given` | once when a track has had (or lacked) the attribute for `seconds` |
| `count` | `zone`, `every` (3600), `zeros`, `forget` (60) | every `every` seconds, how many new tracks appeared |

`presence` and `ratio` take `when: end` (default), `start` or `both`: `start` reports as soon as it has lasted `seconds`, without an `end`; `data.phase` tells them apart and both share the same `start`. With `end`, a long one is split at `max_seconds` (3600). A live camera that goes silent closes what it left open, marked `data.open`.

A live camera without a frame for 30 s gives an event of rule `camera` with `data.state: down`, to that camera's outputs, and `up` when frames return; one that is down from the start too.

**Events** are `{"v": 1, "id", "camera", "rule", "type", "time", "t", "zone", "line", "objects", "data", "media", "start", "end", "site"}` (`start` and `end` for what lasted, `site` from `system.yaml`; `evidence` below); `id` is a UUIDv7, so it sorts by time. They are stored in the outbox first and delivered at least once, in order per output, retried until taken: the receiver drops repeats by `id`. The exception is a rejection (webhook: 4xx but 408 and 429): after `outbox.max_rejects` tries (5) the event is marked failed, logged with its id, kept `keep` seconds, and delivery goes on. `jsonl` appends to a file (past `max_mb`, 200, it rotates to `.1`); `webhook` POSTs JSON and takes only 2xx as delivered. The outbox is kept under `outbox.max_mb` (500); events it had no room for are counted as `lost` in the run summary.

**Second models.** `export.py model.onnx --classifier labels.txt` makes `weight/<name>/` from a classifier that takes one image and gives probabilities; line *i* of `labels.txt` names output *i*. A pair `no_helmet;helmet` becomes the attribute `helmet` with its probability, anything else (`sedan;suv;...`) a choice, of which the best label is kept. When every camera asks for a model with the same classes, `nvinfer` crops by itself: a track is classified again every half second (or once it has grown) and keeps its last result in between. Otherwise `nvdspreprocess` makes the crops, per camera, on every kept frame. Objects smaller than 16 pixels are not classified. Both ways cut the same crops (on one camera, classifying every frame, 3335 of 3335 labels agree); with the half second in between, 83% agree, because a result from a smaller, earlier view is kept.

**Evidence.** `media: {}` in `system.yaml` (`dir`, `max_mb` 1000, `chunk` 30, `longest` 600, `clip`, `snapshot`) gives every event of a rule a snapshot with its boxes at once, and later a video of the whole thing, made with the system's `ffmpeg`.

- Every RTSP camera with a rule is recorded all the time, without re-encoding, as chunks of `chunk` seconds in `<dir>/.raw` (a video file needs no recording). Chunks end on a fixed grid of the stream's own time stamps (PTS): at the first key frame in the next `chunk` seconds of it. One may be shorter or longer by up to the distance of two key frames, and that does not add up; the first is usually short. Set the camera to plain H.264 with a key frame (I-frame interval, GOP) every 2 seconds, 50 at 25 frames per second, or every second for `decode: keyframe`, and turn off H.264+, H.265+ or Smart Codec, which stretch it. Chunks are kept once per camera and deleted when no rule needs them.
- Each rule has one yes or no per chunk: yes when what it reports was going on in it. A video is a run of yes with one no on each side; a single no between two yes stays inside, two in a row end it. Past `longest` seconds it is cut and goes on as the next `part`. While a rule has something open and undecided (a person not yet there long enough) its chunks wait, 10 minutes at most. `count` gets no video.
- When the video is made, about `chunk` seconds or more after the thing is over, a second event goes to the same outputs: the same fields, `type: "evidence"`, `rule` as the events', `start` and `end` of the video, `media` its path, and `data` = `{"events": [{"id", "offset"}], "part", "seconds", "boxes"}`, `offset` being where in the video each event happened. `boxes` is a JSON-lines file next to the video: `t` (seconds in the video), `track_id`, `class`, `score`, `box`, `attributes`, one line per tracked object per frame.
- The snapshot of a live camera is read from the chunk still being written, so it appears a couple of seconds after the event.
- Recording needs the patched smart record library that `deepstream/setup.sh` builds; `run` refuses to record with the SDK's, which can abort the process between two files (`double free`) and leaves seconds out between them.
- Videos, snapshots and boxes are deleted oldest first past `max_mb`.

**Add a rule:** one file `rules/<type>.py`, nothing else changes.

```python
from celia import plugins, rule


class Params(plugins.Params):
    zone: str
    size: int = 3


class Rule(rule.Rule):
    def update(self, t, tracks):
        here = [k for k in tracks if rule.inside(rule.anchor(k.box), self.zones[self.params.zone])]
        return [rule.Hit(here, {"count": len(here)})] if len(here) >= self.params.size else []
```

`t` is the time of the frame in seconds (never the clock), `tracks` are `(track_id, cls, score, box, attributes, held)`; `held` marks a lost track still within `lost`, with its last box. Keep state per `track_id` and drop the ids that are no longer passed in. A rule may define `finish(cut)` for what is open when the video ends. An output is likewise one file `outputs/<name>.py` with `Params` and `Output(params, root).send(event)`, which raises when the event was not taken.

### Tools

```bash
.venv/bin/python -m celia.replay output/tracks.jsonl          # the rules on recorded tracks, no video or GPU: try a rule in seconds
.venv/bin/python -m celia.jobs TEMPLATE.yaml video.mp4 ...    # one camera file per recorded video, from a template
.venv/bin/python -m celia.remote http://config/cameras --every 60   # camera files from a config API
```

A camera from the API may use only `${CAM_...}` variables in its source.

### Running

- `infer_fps` frames per second of each source are kept (`videorate`), whatever its frame rate; a source slower than that keeps its own rate. It must be a whole number, and for a model with a background equal to the rate it was exported for.
- The enabled cameras share one model, at most its batch of them.
- 10 is the default. `tracker` in `system.yaml` picks the NvSORT settings for the whole machine (`app.py` keeps its own file). `steady`, the default, has the SDK's thresholds and keeps an id longer, for rules that need one object for long (`dwell`, `meeting`, `attribute`). `fast` misses fewer crossings, for `line_count`: velocity noise 0.0017 to 0.0068, least IoU 0.22 to 0.05, least total score 0.25 to 0.1. Both keep an unseen object 2 s, written in frames from `infer_fps` into `output/tracker.yml`. `check` warns about a `line_count` with `steady`.
- `decode: keyframe` decodes key frames only, so `infer_fps` is then an upper bound.
- `nvinfer` runs at the lowest `conf` of the cameras; each camera's own is applied by the probe, after the tracker, so a camera with a higher `conf` still tracks the weaker boxes of another's level.
- While running, an edit of `conf`, of a rule's `conf` or of a rule's `score` in a camera file is applied within a second or so. Any other change, or a file that no longer passes the check, is logged and the running values stay.
- `run` exits 0 when its files have ended or on Ctrl+C / SIGTERM; 1 when frames stop coming (no camera at all for 120 s; files: 10 s, or 90 s before the first) or the pipeline or the rule thread ends by itself; 3, only with `--restart-on-change`, when `cameras/` changed in a way that needs a restart. `deploy/celia.service` is an example unit: set `User` and `WorkingDirectory`, put `CAM_USER` and the like in `/etc/celia.env`.
- `rtspt://` is RTSP over TCP. A stream that stops is reconnected after 10 s; its `t` keeps counting.
- A camera that cannot start (bad file, dead address) does not stop the others. A run with only files that stalls before they have all ended exits 1.
- When the rules fall behind, a file waits and a stream drops its oldest frames, with a warning.
- A RTSP pipeline with reconnect does not stop inside Service Maker; after Ctrl+C the events are flushed and the process leaves without waiting for it.
- Events of a webhook that was down arrive after the next retry, up to `retry_max` seconds (60) after it is back.

### Measured

RTX 3050 Ti Laptop 4 GB, WSL2, 2026-12-23, YOLO26n without background, the sample clips of the DeepStream SDK.

The count on a line depends on `infer_fps` more than on anything else. A road with cars coming towards the camera, first 16 s: 17 clear crossings by hand, all `in`.

| `infer_fps` | `in` | `out` (all false) |
|---|---|---|
| 5 | 5 | 7 |
| 10 | 16 | 2 |
| 15 | 19 (the 17 and cars at the frame's edge) | 1 |
| 30 | 19 | 0 |

At 5 the tracker loses fast objects and hands their id to the next one. On a clip of running people, 0 of 3 crossings were counted at 5, 2 at 10, 3 at 15 and 30. That was with the SDK's tracker thresholds. At 10 fps, road clip, `in`/`out` over 48 s against 62 crossings at 30 fps; crowd: the same road at 1080p, about 8 objects a frame:

| `tracker` | first 16 s (17 by hand) | 48 s | 3 running people | new ids a minute | median life of an id |
|---|---|---|---|---|---|
| `steady` | 18/2 | 53/4 | 2 | 217 | 2.5 s |
| `fast` | 17/0 | 55/0 | 3 | 236 | 1.3 s |

The `steady` row was measured keeping an unseen object 3 s, not the 2 s it has now. With `fast`, some ids moved from one vehicle to another. 15 fps gives 59/1 with `steady` and 61/0 with `fast`. All of this was measured on a few vehicle clips only. A walking person was counted at every rate.

- The same clip as a file and over RTSP (loopback, TCP), `infer_fps = 15`: 61 and 61 events, all matched, times identical.
- Webhook down for 70 s: 154 of 154 events delivered, in order.
- Zones and lines in the rules against the same plus `nvdsanalytics`, 4 x the road clip at 30 fps, 4 alternating runs each: 484 (478-497) and 480 (474-490) frames per second in total; CPU time 33.3 and 34.1 s; probe 132 and 268 us per frame when it also reads the per-object results. The rule geometry itself takes 27 us per frame at 8 tracks.

- Second model: an untrained ResNet18 with three yes/no heads, so only the plumbing is checked: on 2799 crops the engine (FP16) and PyTorch agree within 0.0024, and a crop cut independently from the video within 0.0022.
- One rule written twice, "an SUV stays in a zone for 2 s", on the road clip with NVIDIA's VehicleTypes: a program with its own probe and rule classes (about 130 lines of Python and three DeepStream config files) and an 11-line camera file gave, both classifying every frame, events for the same 11 tracks, 10 at the same frame and one a frame apart. One car was not detected for 1.5 s, which is why `lost` defaults to 2.
- Second model on 4 x the road clip (VehicleTypes on cars, trucks and buses), 3 runs each, means. `secondary-reinfer-interval` has no effect behind `nvdspreprocess`; its group `interval` skips whole batches and leaves those frames without a result, so it is not used.

| Crops by | frames/s, flat out | CPU s, flat out | at 4 x 15 fps: GPU use | CPU s | power | VRAM |
|---|---|---|---|---|---|---|
| `nvdspreprocess`, every frame | 229 | 28.9 | 33% | 33.5 | 10.8 W | 590 MiB |
| `nvinfer`, again every 0.5 s | 251 | 26.6 | 27% | 29.1 | 9.7 W | 505 MiB |
| `nvdspreprocess`, `interval` 7 | 274 | 24.7 | 26% | 30.8 | 8.6 W | 576 MiB |
- `model: yolo26n-motion` on two cameras at `infer_fps = 5` ran and gave the same two events on the walking clip as the plain model; its counts were not compared further.

- Soak: 4 local RTSP streams at 15 fps, VehicleTypes on, 27 minutes, one run (with an earlier version of `media`): 97432 frames, none dropped, 2160 events, none left unsent; 108 threads and 73-81 open files throughout; VRAM 465 MiB, about 500 from minute 23; half a CPU core.
- Capacity: 16 local RTSP streams of 720p30 H264 kept 15 frames per second each, with the detector alone (CPU 1.6 cores, GPU 36%, decoder 55%) and with VehicleTypes (1.7 cores, 34%, 35%), no `media`, one 30 s window each, detector engine built with `--batch 16`. More streams were not tried.

Not run: real cameras, `decode: keyframe`, runs over half an hour.

## What `deepstream/setup.sh` does

DeepStream 9.2 is released for TensorRT 10.16 and Python 3.12 and installed as root. The script unpacks the SDK into `~/.dev/deepstream` (`DS_HOME`) and leaves it untouched; what it rebuilds goes to `deepstream/lib`, which `env.sh` puts in front of the SDK's own libraries and plugins.

| Step | Why |
|---|---|
| `shim/` symlinks | what the SDK's `install.sh` does as root: NVIDIA's `libv4l2` for the hardware decoder and encoder, and the TensorRT 10 library names the closed tracker was linked with |
| `libnvds_infer.so`, `libnvds_inferlogger.so` rebuilt (`patch_nvdsinfer.py`) | both hold TensorRT C++ objects, whose layout changed in TensorRT 11; the patch fences off the build-an-engine-from-a-model code that TensorRT 11 removed |
| `libnvds_infer.so` and the `nvinfer` plugin patched (`patch_state.py`) | a state per camera, see below |
| `pyservicemaker` rebuilt (`patch_pyservicemaker.py`) | the SDK only ships a Python 3.12 wheel; pybind11 3 is the first that supports 3.14 |
| `libnvdsgst_smartrecord.so` rebuilt (`patch_smartrecord.py`) | the SDK's keeps the user data once for all files, so two files can free it twice and abort the process, and each new file needs a stop and a start, which loses up to a key frame interval between them |
| `libnvdsparse_yolo.so` | reads the engine's `detections` output |

## The engine and its state

`export.py` joins YOLO26 (FP16, NMS-free) and a background model with no trained weights into one engine:

| Tensor | Shape | |
|---|---|---|
| `image` in | `[B,3,384,640]` float32 | filled by `nvinfer` (RGB, 0..1, letterboxed; stretched when `model.json` has `"resize": "stretch"`) |
| `state` in | `[B,8,192,320]` float32 | the memory of the camera in that row: background RGB, its weight, candidate RGB, candidate count |
| `detections` out | `[B,300,6]` | x1 y1 x2 y2 score class |
| `state_out` out | like `state` | the memory after this frame |
| `mask` out | `[B,1,192,320]` float16 | 1 = differs from the background |

A pixel that keeps matching the background raises its weight; something new must stay longer than that weight to replace it. A box whose centre is on the mask gets `--boost` (0.5) added to the logit of its score, which helps on blurred or small video and changes little on clear video.

The engine is a pure function, so the memory has to come back in on the next frame, for the right camera. Stock `nvinfer` cannot do that: it fills a second input once, when the context loads, and `nvstreammux` does not keep camera *b* in batch row *b*. `patch_state.py` changes two places:

- the `nvinfer` plugin hands the pad index of every batch row to the library;
- the library keeps one GPU buffer per pad index, copies it into `state` before the engine runs and `state_out` back after, on the same CUDA stream as the inference. `state_out` is not copied to the host.

It acts only on engines that have both tensors; other engines run as before. The background is updated on every inference, so `infer_interval` is also how often it learns; `export.py --rate` must be the resulting inferences per second (25 fps with `infer_interval = 4` is 5).

## D-FINE

`export.py --dfine` builds a detector without the background from [D-FINE-seg](https://github.com/ArgoHA/D-FINE-seg) detection weights, laid out like `--plain`. It needs its own environment (not the one with `ultralytics`):

```bash
uv venv ~/.dev/venvs/celia-dfine
uv pip install --python ~/.dev/venvs/celia-dfine/bin/python dfine-seg==0.9.3 onnx torch torchvision \
    --index https://download.pytorch.org/whl/cu134 --index-strategy unsafe-best-match
~/.dev/venvs/celia-dfine/bin/python export.py weight/dfine_n_coco.pt --dfine   # weight/dfine-n/, a few minutes; the weights are downloaded when missing
```

A camera then takes `model: dfine-n`. `--batch` (4) is as above; `--size` is 640 640 for D-FINE, the size it was trained at (384 640 for the others).

Three switches trade accuracy for speed or make up for the size; each is off by default. `--queries` (300) is the number of boxes the decoder works on: N at 640x640 stretched gives 45.3 / 45.2 / 44.5 with 300 / 200 / 100, and 30.5 / 29.4 / 28.2 on images with 30 objects or more. `--layers` (3) drops decoder layers: 44.2 with 2, 42.5 with 1. `--pixel-anchors` gives the anchors the size in pixels they had at 640: 35.7 instead of 31.1 at 384x640 letterboxed. `--relu` turns the backbone's scaled and shifted relu into a plain one: at 640x640, batch 4, 5.95 ms instead of 6.28 with the same mAP (45.3; both timed without the extra output below), but batch rows differ more (largest gap 0.33).

- The network is FP16; boxes, scores and classes are put together in FP32. Engine alone, batch 4, 384x640: N 4.4 ms (timed without the extra output below), YOLO26n 2.75 ms.
- TensorRT 11.5 rounds differently in each batch row in FP16, so one image can give slightly other scores in another row: N at 640x640, 300 images, boxes from 0.25 up, mean gap 0.001, largest 0.06. FP16 engine of N at 640x640 stretched: mAP50-95 45.3 on the first 1000 images of COCO val2017, as with PyTorch.
- TensorRT 11.5 can build an FP16 engine that gives NaN at one batch size only (seen: N at 480x480 and, with `--relu`, at 384x640, both at batch 1). The NaN starts in a fused kernel of the encoder's first FPN block while every value there is small. `export.py` makes the output of that block a second output of the engine, which nothing reads: N at 640x640 gives no NaN at batches 1 to 4 on 300 images, and at 480x480, batch 4, it costs no measurable time (4.5 ms). This works by changing what TensorRT fuses, not by a known cause, so `export.py` also runs the engine at batch 1 and `--batch` and removes it if it gives NaN or inf.
- The D-FINE weights were trained on images stretched to 640x640, so `export.py --dfine` writes `"resize": "stretch"` to `model.json` and `nvinfer` stretches the frames for that model (`--resize letterbox` for the other way; a model without the field is letterboxed). mAP50-95 of N on the first 1000 images of COCO val2017: 31.8 at 384x640 stretched and 31.1 letterboxed, 45.3 at 640x640 stretched and 43.3 letterboxed; YOLO26n 39.0 at 384x640 and 42.4 at 640x640, both letterboxed. Letterboxed to `--size 384 640`, the boxes of D-FINE came out about 12% too short.
- Its scores run lower than YOLO26's: on a road clip, N at `conf` 0.5 tracks about as many objects as YOLO26n at 0.25 (8.0 and 7.8 a frame); at 0.25 it tracks 33.

## config.txt

| Field | Meaning | Edit while running |
|---|---|---|
| `[sources] urls` | one source per line: `rtsp://`, `rtspt://` (RTSP over TCP) or `file:///abs/path.mp4` | no |
| `[model] dir` | folder made by `export.py` | no |
| `[model] conf` | score threshold. Read by the parser from `output/conf.txt`, so `nvinfer` is not reloaded and the backgrounds stay | yes |
| `[count] classes` | class names the lines count | yes |
| `[camN] enabled` | 0 = unplugged: the slot keeps its number, lines and zones | no (`web.py` restarts the pipeline) |
| `[camN] zone.<name> = x1, y1, x2, y2, x3, y3, ...` | a polygon in `[pipeline]` pixels; counts the objects inside it on each frame | yes |
| `[camN] line.<name> = x1, y1, x2, y2` | a line in `[pipeline]` pixels. `<name>` counts crossings towards the right-hand side of the arrow from point 1 to point 2, `<name>-back` the other way | yes |
| `[pipeline] width`, `height` | every source is scaled to this | no |
| `infer_interval` | infer every N+1 frames, the tracker fills the rest | no |
| `run_seconds` | 0 = until Ctrl+C | no |
| `output_file` | default: a timestamped file in `output/` | no |

After an edit of the classes, lines or zones the counts start again from zero (`nvdsanalytics` rebuilds its context). Do not commit a config that holds camera credentials.

## Measured

RTX 3050 Ti Laptop 4 GB, WSL2, 2026-11-14, four different 1280x720 25 fps traffic clips served over `rtspt://`, YOLO26n, `infer_interval = 4`, 40 s:

- engine alone (`trtexec`), 4 cameras per call: 4.1 ms;
- pipeline: 4392 frames in 1099 batches, 24.3 frames per camera per second including start-up, output 1280x720 H264 with all 1099 frames;
- each camera kept its own background: the saved masks (`--masks`) follow each camera's own road, foreground 4-19% of the frame after the first inference (100% on the first, when the background is empty);
- line counts in 40 s: `road` 41 / 45 / 26 / 40, `road-back` 63 / 55 / 34 / 36 for cam0..3. Not compared with a hand count;
- editing a line and the classes at second 22 was applied without a restart.

- web UI, driven through its API and looked at in headless Chromium: threshold 0.25 -> 0.7 -> 0.25 moved the objects per camera from 8-14 to 3-5 and back without a reload; a zone added while running counted at once; unplugging cam1 restarted the pipeline with cam0, cam2, cam3 keeping their own lines; a fifth camera was refused (the engine's batch is 4). Right after a start the pipeline works through the frames that queued up while the engine loaded at 70-100 frames per camera per second, then settles at 25.

- `test/ui.py` (headless Chromium, real mouse events): draw a line, drag one end, drag the whole line, draw a zone, delete with the Delete key, the Delete button and the x in the list.

Not run: real cameras, more than 4 sources, sources added or removed while running, a comparison of the detections with and without the background on this pipeline.

## License

The code in this repository is under the [Apache License 2.0](LICENSE). It contains no model weights; models come under their own licenses. The example model, YOLO26, and the `ultralytics` package that `export.py` uses to export it are AGPL-3.0 (or Ultralytics' commercial license), and those terms apply to whoever uses them. D-FINE-seg and its COCO detection weights are Apache-2.0. `python -m celia run` itself loads only the exported engine, not the package. DeepStream, TensorRT and CUDA are NVIDIA's and come under their own licenses; `deepstream/setup.sh` patches your local copy of the DeepStream sources and redistributes none of them. The tracker settings in `deepstream/` are changed from the SDK's, Copyright NVIDIA, Apache-2.0.

## AI Disclosure

Written with Claude Code (Anthropic) under the author's direction; the author decides the design and reviews the results.
