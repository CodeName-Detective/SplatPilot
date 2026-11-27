# Quickstart

The three common workflows. They assume the [installation](installation.md) is done.

## Workflow A: drive an existing scene

1. **Get a renderer asset.** Download one from the GitHub release if one is
   available (see the README section *Example scene asset*), or build one
   (workflow B). Unpack it anywhere:

   ```bash
   mkdir -p RENDERER_BUILDS/kitscenes
   tar -xf splatpilot_scene_<scene_id>.tar -C RENDERER_BUILDS/kitscenes
   # -> RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset/manifest.json
   ```

2. **Check it.**

   ```bash
   splatpilot inspect RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset
   ```

3. **Register it.** Assets under `./RENDERER_BUILDS` are found automatically. For
   any other location: `export SPLATPILOT_ASSET_ROOTS=/path/to/assets` or
   `--asset-root /path/to/assets`.

4. **Start the simulator** and open <http://127.0.0.1:8765/>. On a remote
   server, run `ssh -N -L 8765:127.0.0.1:8765 <user>@<server>` on your computer first.

   ```bash
   splatpilot web --gpu 0 --view cockpit
   ```

5. Pick the scene, press **Load**, wait for the first frame, then drive with
   `W` `A` `S` `D`. `R` returns to the start. See
   [interactive-driving.md](interactive-driving.md).

Render the recorded trajectory of all six cameras to a video:

```bash
splatpilot render-video --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset --output scene.mp4
```

## Workflow B: reconstruct a new scene

```bash
export KITSCENES_ROOT=/data/kitscenes
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 \
    --actor-extraction-config improved --gpu 0 --dry-run      # inspect the plan
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 \
    --actor-extraction-config improved --gpu 0                # about 1.5 h on an A40
splatpilot inspect RENDERER_BUILDS/kitscenes/<sequence_id>_f000_049/renderer_asset
```

The test-view metrics are in
`RENDERER_BUILDS/kitscenes/<scene_id>/intermediate/world/results.json`. Details:
[reconstruction.md](reconstruction.md).

## Workflow C: render views and manipulate an actor

```bash
splatpilot inspect <renderer_asset>                       # lists the actor ids
python scripts/render_actor_counterfactual.py --asset <renderer_asset> \
    --actor 2 --offset 2.0 --camera front_camera --output actor2_counterfactual.mp4
python scripts/render_lateral_sweep.py --asset <renderer_asset> --max-offset 3 --output sweep.mp4
python scripts/evaluate_lateral_shift.py --asset <renderer_asset> --out eval/lateral
```

For your own poses, use the Python API in [actor-control.md](actor-control.md).
