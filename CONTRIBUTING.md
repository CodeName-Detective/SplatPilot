# Contributing to SplatPilot

SplatPilot is released as a research code base and is not under active
development. Bug reports and focused pull requests are still welcome.

## Reporting issues

Please open a GitHub issue with:

- what you ran (the exact command) and what happened (full error output);
- your environment: GPU, driver, CUDA toolkit, Python, PyTorch and the
  `gsplat`, `tinycudann` and `simple-knn` versions (`python -m pip freeze`);
- for rendering problems, the output of `splatpilot inspect <renderer_asset>`.

Do not attach KITScenes data, renderer assets or screenshots of dataset images to
issues unless the dataset terms allow it. Link to them instead.

## Pull requests

- Keep changes small and explain the motivation.
- Run the unit tests (`python -m pytest -q tests/unit`). They need no GPU or data.
- Do not change training math, Gaussian transforms, EMD, ego compositing,
  checkpoint semantics or the renderer-asset format without an equivalence check
  against existing assets. Existing assets must keep loading.
- New dataset support belongs in a plugin under `splatpilot/datasets/`, not in
  the core or backend modules.
- Keep third-party license headers intact, and list new third-party code in `NOTICE`.

## GPU checks

Opt-in checks that need a GPU and a renderer asset live in `tests/gpu/`:

```bash
python tests/gpu/check_camera_rig_runtime.py <renderer_asset>
python tests/gpu/check_actor_runtime.py <renderer_asset> --actor 2
python tests/gpu/check_web_drive.py <renderer_asset>
```
