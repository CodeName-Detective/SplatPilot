# Scene assets

SplatPilot separates **training state** from the **runtime scene asset**. The
renderer, the web simulator, the interactive client and all scripts that render
load only a `renderer_asset/` directory. They never read training checkpoints,
the source dataset or any absolute path.

## What is what

| Term | What it is | Where it lives | Used by |
|---|---|---|---|
| Source dataset | Raw KITScenes recording: camera images, calibration, poses, top LiDAR, SeamSeg predictions | your dataset root (`KITSCENES_ROOT`), never copied into SplatPilot | `splatpilot build` |
| Prepared scene | HUGSIM-format conversion: downsampled images, SegFormer semantics, extracted actors, static and ground LiDAR clouds | `RENDERER_BUILDS/<dataset>/<scene>/intermediate/prepared_scene/` | training |
| Training checkpoints | Full resumable optimizer state (ground 30K; world 7K / 15K / 30K) | `RENDERER_BUILDS/<dataset>/<scene>/checkpoints/` | resuming a build |
| **Renderer asset** | Self-contained runtime representation | `RENDERER_BUILDS/<dataset>/<scene>/renderer_asset/` | everything that renders |

## Renderer asset contents

```text
renderer_asset/
├── manifest.json        format, backend, dataset + scene id, training iterations, ego layer, actor ids
├── cfg.yaml             model settings the runtime needs (SH degree, affine colour, EMD sizes, background)
├── camera_rig.json      vehicle frame (+X right, +Y down, +Z forward, origin = camera centroid) and the
│                        six fixed ego_from_camera transforms; initial ego pose and time
├── meta_data.json       recorded frames: per camera and timestamp the image name, intrinsics, size,
│                        world_from_camera and the recorded actor poses (dynamics); actor box vertices (verts)
├── scene.pth            static scenery Gaussians (about 1.1 M, ~600–720 MB) with their appearance model
├── ground_param.pkl     ground model parameters (the ground Gaussians themselves are stored in scene.pth)
├── dynamic_<i>.pth      one file per dynamic actor: actor Gaussians + EMD motion-refinement parameters (~6.5 MB)
└── ego/pca/             appearance of the recording vehicle per camera (rank-16 PCA, ~11 MB) + timestamps
```

Typical size: 0.25–1.0 GB per scene. All paths in `manifest.json` and
`cfg.yaml` are relative to the asset, so a copied or moved asset keeps working.

- **Static scenery** (`scene.pth`): Gaussians of everything that does not move,
  including parked vehicles that were not extracted as actors.
- **Ground** (`ground_param.pkl` + ground Gaussians): the road and sidewalk
  surface, trained first in a separate stage with the recording vehicle masked out.
- **Dynamic actors** (`dynamic_<i>.pth`): each moving vehicle is its own Gaussian
  model in its own object frame. At render time it is placed by a world pose
  (recorded, or supplied by you), refined by its learned EMD motion correction,
  and composited with the static world in one rasterization.
- **Recording vehicle** (`ego/pca/`): the bonnet and sensor housing seen by each
  camera are not part of the Gaussian world. They are restored per camera from
  a small PCA appearance model and composited with a feathered mask.

## Validating an asset

```bash
splatpilot inspect RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset
```

The loader checks the manifest format and version, the backend, the presence
of every listed file and the iteration recorded in each checkpoint file, and
fails with an explicit error otherwise.

## Registering an asset with the web simulator

The simulator scans asset roots up to three levels deep for `manifest.json`
files. Any of these makes a scene appear in the dropdown:

1. Put (or symlink) it at `RENDERER_BUILDS/<dataset>/<scene_id>/renderer_asset`
   inside the repository or inside the directory you start the server from.
2. Point `SPLATPILOT_ASSET_ROOTS` at the directory that holds your assets:
   `export SPLATPILOT_ASSET_ROOTS=/data/splatpilot_assets`.
3. Pass `--asset-root /data/splatpilot_assets` (repeatable) to `splatpilot web`.

Press **Rescan** on the page after adding assets while the server runs. Invalid
manifests are listed with the reason instead of stopping the server.

## Obtaining assets

SplatPilot assets are fitted to KITScenes images and LiDAR, so they are
derived material under the dataset's CC BY-NC 4.0 license and terms
(non-commercial, attribution required). Assets are published only as
GitHub Release downloads when they are available. The
[README](../README.md#example-scene-asset) says whether one is currently
available. Otherwise, build them from KITScenes data you obtained yourself with
`splatpilot build` (see [reconstruction.md](reconstruction.md)). If you
redistribute assets, keep the attribution and the non-commercial terms.

## Packaging an existing HUGSIM export

If you trained with the HUGSIM+EMD trainer outside the builder, package the
exported model directory and the scene's PCA ego assets into a renderer asset:

```bash
python scripts/package_hugsim_export.py \
  --source-export <hugsim_export_dir> \
  --pca-assets <prepared_scene>/ego_pca \
  --output RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
  --scene-id <scene_id>
```

The packager refuses to overwrite an existing asset. When the builder exports
an asset itself, it also scans the result and refuses assets that would contain
absolute machine paths (build root, source data, home directory).
