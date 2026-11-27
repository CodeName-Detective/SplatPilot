# Rendering and controlling actors

Every dynamic vehicle in a SplatPilot scene is its own Gaussian model with its
own world pose. By default it follows its recorded trajectory, interpolated
between recorded frames. You can replace that pose for any actor, at any
timestamp, through the public render API. The static world, the other actors,
the camera and the actor's learned EMD motion correction are unchanged, and the
actor is not duplicated: nothing is left at its recorded position.

## Python API

```python
import numpy as np
from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest
from splatpilot.runtime import WorldRenderer

asset = RendererAsset.load("RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset")
renderer = WorldRenderer.from_asset(asset)          # device="cuda" by default
rig = asset.camera_rig

t = asset.timestamps[25]                             # scene time in seconds
camera = "front_camera"
frame = asset.recorded_frame(camera, t)              # intrinsics and image size of that camera

# ego pose: the recorded one, shifted 1 m to the right in the vehicle frame (+X right, +Y down, +Z forward)
world_from_ego = rig.recorded_world_from_ego(asset.frames, t)
shift = np.eye(4); shift[0, 3] = 1.0
world_from_camera = rig.world_from_camera(world_from_ego @ shift, camera)

# actor override: actor "2" moved 2 m along its own lateral axis (object-local +X)
recorded = asset.recorded_actor_poses(t)             # {actor_id: 4x4 world_from_actor}
local = np.eye(4); local[0, 3] = 2.0
overrides = {"2": np.asarray(recorded["2"]) @ local}

result = renderer.render(RenderRequest(
    timestamp=t, camera_name=camera, world_from_camera=world_from_camera,
    camera_intrinsics=frame.intrinsics, width=frame.width, height=frame.height,
    actor_poses=overrides,
))
rgb = result.rgb      # torch tensor [3, H, W] in 0..1, recording vehicle composited
depth = result.depth  # expected depth along the camera z axis
```

Rules:

- `actor_poses` maps actor ids (strings, as listed by `splatpilot inspect`) to
  4×4 world-from-actor matrices. Unknown ids raise an error. Actors you don't
  list keep their recorded pose.
- Recorded poses are interpolated between recorded samples (linear translation,
  rotation slerp). If `recorded_actor_poses(t)` does not contain an actor, a
  supplied pose still places it.
- Actor frames are object-local, with X lateral, Y along the vehicle and Z
  vertical (box extents of about 1.6 × 3–4.5 × 1.5 m). The `meta_data.json`
  `verts` entry holds each actor's box corners in that frame.
- `timestamp` drives the EMD motion correction and the recorded poses of the
  other actors. Keep it consistent with the ego pose when you compose sequences.

## Counterfactual video

```bash
python scripts/render_actor_counterfactual.py \
  --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
  --actor 2 --offset 2.0 --camera front_camera --output actor2_counterfactual.mp4
```

The script renders the recorded trajectory and the counterfactual one side by
side. The counterfactual shifts the actor by `--offset` metres along its own
lateral axis, ramped in with a smoothstep over the first half of the clip
(`--ramp-fraction`, 0 = constant shift). It also prints how many pixels the
override changed per frame. Choose an actor that is visible in the chosen
camera. An actor behind the recording vehicle does not change a front-camera
render.

## Lateral sweep of the ego vehicle

```bash
python scripts/render_lateral_sweep.py --asset <renderer_asset> --max-offset 6 --output sweep.mp4 \
    [--evaluation eval/lateral/<scene_id>.json]
```

This keeps the scene time fixed and slides the ego vehicle from the recorded
path to `+max`, back, to `-max` and back. Differences between frames therefore
come only from the viewpoint. With an evaluation file, every frame also shows
the evaluated usable range at that timestamp.

## Known limits

- An actor is reconstructed only from the sides the cameras saw. Rotating it
  far from its recorded heading, or viewing it from an unseen side, shows
  missing or blurred surfaces.
- Moving an actor reveals what was behind it. The static world was trained with
  the actor present, so that region can be under-reconstructed.
- There is no collision handling between actors, the ego vehicle and the scenery.
- Actor lighting and shadows are baked in. A moved actor keeps its recorded
  shading, and its recorded shadow (if reconstructed into the ground) stays in place.
