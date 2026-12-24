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
2. Pick the detector: D-FINE N (640x640 stretched, fully FP16) is an option beside YOLO26n, which stays the default. Boxes and track IDs of D-FINE N looked fine to the user on `road.mp4` (2026-12-24). A faster cut, `--layers 2 --queries 100`: 5.36 ms and 43.8 mAP against 6.20 ms and 45.3 (batch 4, first 1000 val images), weaker on crowds (26.7 against 30.5), not run in celia yet. Still open: a real camera, long runs, and D-FINE with a second-stage classifier.
3. Models for helmet, phone and role; the examples are tested on made-up tracks only.
4. Web: `web.py` edits `cameras/*.yaml`, with forms from the rule schema and a list of events; `app.py` and `config.txt` go away.
5. H264 live view instead of MJPEG.
6. Prompt to config: a language model fills in the parameters of an existing rule, checked by the same schema and shown before it is switched on. It writes no code and is not used while the pipeline runs.

## Stuck

- One stop in about nine did not finish within 20 s (four cameras, with the test suite running at the same time). Tried again with one and two interrupts, SIGTERM and through `timeout`: always 2 to 3 s. No stack was taken.
- Chunk times follow the machine's clock only when they differ by 1 s. If a camera's clock drifts that far, a video may be split in two; not seen, not tested.
- YOLO26 (Ultralytics) is AGPL-3.0: for testing only until the model is settled.
- D-FINE in FP16 gave NaN at batch 1 in some engines (N at 480x480), first seen in the encoder block `fpn_blocks.0`. It is not overflow; the failing engines have a layout copy after `cv2.1` that the clean ones lack (a correlation, the cause is not proven). Marking the output of that block as an extra engine output clears it, but each build can differ, so the NaN check in `export.py` must stay. Checked for N at 480x480 and 640x640 only.
- D-FINE-N does not reach YOLO26n's 2.75 ms (384x640, batch 4) without training: it takes 4.4 ms, backbone and encoder about 63% of the layer time, and `--relu` gains only 0.2 ms.
