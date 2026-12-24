# Sprint

## Goal

Run unattended on a real camera: from RTSP to events with a snapshot and an evidence video.

## Done when

1. One real camera runs for several hours with 30 s chunks: no crash, no frame missing between chunks, memory and disk level.
2. The camera is unplugged and plugged in again: `down` and `up` events, the open video is closed, recording goes on.
3. A stop always ends within a few seconds.
4. The model is settled with a licence that suits a public repository.

## Doing

Works on 4 local RTSP cameras with 5 s chunks, 161 s at most (2026-12-23): 0 frames missing between chunks, every event in exactly one video, 202 tests pass. The queue of an evidence video equals `N?(?:Y+N)+` on 3000 random strings.

## Next

1. A real camera, plain H.264 with a key frame every 2 seconds.
2. Pick the detector: D-FINE N and S export (`export.py --dfine`, README), the default is still YOLO26n. Branch `dfine-fp16` (not merged) makes the whole network FP16 and adds `--queries`, `--layers`, `--pixel-anchors`, `--relu`; `git merge dfine-fp16` takes it.
3. Models for helmet, phone and role; the examples are tested on made-up tracks only.
4. Web: `web.py` edits `cameras/*.yaml`, with forms from the rule schema and a list of events; `app.py` and `config.txt` go away.
5. H264 live view instead of MJPEG.
6. Prompt to config: a language model fills in the parameters of an existing rule, checked by the same schema and shown before it is switched on. It writes no code and is not used while the pipeline runs.

## Stuck

- One stop in about nine did not finish within 20 s (four cameras, with the test suite running at the same time). Tried again with one and two interrupts, SIGTERM and through `timeout`: always 2 to 3 s. No stack was taken.
- Chunk times follow the machine's clock only when they differ by 1 s. If a camera's clock drifts that far, a video may be split in two; not seen, not tested.
- YOLO26 (Ultralytics) is AGPL-3.0: for testing only until the model is settled.
- `dfine-fp16` was kept off main because one of its FP16 engines (N at 480x480) gave NaN at batch 1, against the rule for committing it; 384x640 and 640x640 gave none, and its `export.py` removes an engine that does. The engines now in `weight/dfine-*` were built by the branch.
- D-FINE-N does not reach YOLO26n's 2.75 ms (384x640, batch 4) without training: it takes 4.4 ms, backbone and encoder about 63% of the layer time, and `--relu` gains only 0.2 ms.
