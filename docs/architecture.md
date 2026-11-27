# Architecture

SplatPilot has two halves that share only one file format. The build half turns
a raw recording into a renderer asset. The runtime half loads that asset and
renders any camera pose with any actor poses.

```text
 BUILD (resumable, offline)                                   RUNTIME (loads renderer_asset/ only)
 ─────────────────────────                                    ───────────────────────────────────
 raw KITScenes window                                         RendererAsset.load(path)
   │  datasets/kitscenes/preprocessing  (prepare)                │   manifest, camera rig, recorded frames,
   │    images ↓8, SegFormer semantics, actor extraction,        │   actor poses, ego PCA
   │    static + ground LiDAR clouds                             ▼
   ▼                                                          WorldRenderer.from_asset(asset)
 datasets/kitscenes/pca.py  (pca)  recording-vehicle PCA         │   backends/hugsim: static + ground Gaussians,
   ▼                                                             │   one EMD actor model per dynamic vehicle
 backends/hugsim/native/train_ground.py (ground, 30K)            ▼
   ▼                                                          render(RenderRequest(timestamp, camera_name,
 backends/hugsim/native/train.py  (world, HUGSIM+EMD, 30K)              world_from_camera, intrinsics,
   ▼                                                                    actor_poses))
 backends/hugsim/training/export.py + assets/package.py          │   gsplat rasterization → RGB, depth, semantics
   ▼                                                             │   + recording-vehicle PCA composite
 renderer_asset/  ───────────────────────────────────────────▶  ▼
                                                              clients: render-video · drive (OpenCV) ·
                                                              web simulator · lateral-shift evaluation ·
                                                              actor counterfactual · your own code
```

## Packages

| Package | Responsibility |
|---|---|
| `splatpilot.core` | backend-independent types: `RenderRequest`, `RenderResult`, actor-pose override rules |
| `splatpilot.assets` | renderer-asset manifest (format, version), loader and validation, packaging |
| `splatpilot.runtime` | `WorldRenderer` facade, `CameraRig` (vehicle frame, six `ego_from_camera` transforms), PCA ego layer |
| `splatpilot.backends.hugsim` | HUGSIM+EMD backend. The top-level modules are the inference-only runtime (`renderer.py`, `models.py`, `rasterizer.py`); `native/` is the training code; `training/` holds configuration, checkpoints and export |
| `splatpilot.datasets` | dataset-plugin interface and registry; `kitscenes/` holds conversion, semantics, actor extraction, ego masks and PCA |
| `splatpilot.build` | `SceneBuilder`: stage planning, resume decisions, checkpoint validation, export; shared CLI arguments |
| `splatpilot.interactive` | vehicle kinematics, scene clock, keyboard controls, multi-camera compositing, OpenCV client |
| `splatpilot.web` | asset discovery, drive sessions (one render thread per scene), FastAPI server, static browser client |
| `splatpilot.evaluation` | lateral-shift robustness diagnostics |
| `splatpilot.configs` | packaged training defaults and actor-extraction presets |

## Coordinate conventions

- **World**: the HUGSIM world frame of the scene. The origin is the first front-camera pose of the window.
- **Vehicle (ego) frame** (`camera_rig.json`): +X right, +Y down, +Z forward,
  origin at the centroid of the six camera centres.
  `world_from_camera = world_from_ego @ ego_from_camera`.
- **Camera**: OpenCV pinhole (+X right, +Y down, +Z along the optical axis).
  The intrinsics are those of the downsampled images.
- **Actor**: object-local frame with X lateral, Y along the vehicle and Z
  vertical. `world_from_actor` places it.

## Runtime rendering path

For one `RenderRequest`:

1. Resolve actor poses: recorded poses at `timestamp`, replaced by any
   `actor_poses` overrides (unknown ids are rejected).
2. Static and ground Gaussians are evaluated once. Each actor's Gaussians are
   transformed by its world pose and its EMD correction for `timestamp`.
3. One gsplat rasterization of all Gaussians gives RGB, expected depth and
   semantics.
4. The recording vehicle is composited from the per-camera PCA appearance model
   with a feathered canonical mask. It is attached to the camera, never part of
   the world.

The runtime never imports the training code and never reads checkpoints.

## Why actors are separate models

A static Gaussian scene cannot represent a car that drives through it. Without
separate actors the car would be smeared along its path, or burned into the
background. HUGSIM keeps each tracked vehicle as its own Gaussian model in its
own object frame and places it by its tracked pose. EMD (Explicit Motion
Decomposition) adds a small learned per-timestamp motion correction on top of
that pose, which absorbs tracking error. Because the pose is an input, it can be
replaced by any other pose: this is what makes counterfactual actor control and
closed-loop use possible.

## Why the recording vehicle is not in the world

Each camera sees parts of the recording vehicle (bonnet, roof, sensor housing)
at a fixed image position. If those pixels supervised the world, the vehicle
would be baked into the scene as a floating object that follows no pose.
SplatPilot masks them out of ground and world training with canonical
per-camera masks. At render time it restores their appearance from a small
per-camera PCA model.

## Training state vs runtime asset

Training checkpoints hold optimizer state and are large (a world checkpoint is
about 2.6 GB). The renderer asset is inference-only (0.25–1.0 GB), has relative
paths and a versioned manifest, and is the only thing the runtime reads.
`checkpoint_N.pth` means iteration N is complete, and resuming continues at N+1.

## Dataset plugins

`splatpilot.datasets.base.DatasetAdapter` defines what the builder needs from a
dataset: resolve and validate a scene, prepare it in the HUGSIM format, provide
ego masks and PCA assets. KITScenes is the only plugin. Dataset-specific logic
stays inside `datasets/kitscenes/`.
