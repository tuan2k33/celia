@README.md

## Rules

- The shared DeepStream SDK in `~/.dev/deepstream` is also used by other projects: never modify it. Rebuilt libraries and plugins go to `deepstream/lib`.
- The background state stays inside `nvinfer` (`deepstream/patch_state.py`), not in a probe-side motion step.
- The web UI is built from a plan agreed on first: plan, then build.

## Lessons

- The background learns on every inference: `export.py --rate` must equal camera fps / (`infer_interval` + 1).
- Test with four visibly different clips (crops / flips of one video), so that a state mixed up between cameras shows.
