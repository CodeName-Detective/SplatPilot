# Reconstructing a scene

`splatpilot build` turns one 50-frame window of a raw KITScenes recording into a
portable [renderer asset](scene-assets.md). The build is resumable and never
writes to the dataset.

## 1. Get the data

KITScenes-Multimodal is distributed on Hugging Face
(<https://huggingface.co/datasets/KIT-MRT/KITScenes-Multimodal>, gated access,
CC BY-NC 4.0 plus dataset terms). Download the sequences you need yourself. The
builder accepts either layout:

```text
<root>/<sequence_id>/...                 flat sample layout
<root>/data/<split>/<sequence_id>/...    official layout
```

A sequence directory needs `calibration/calib.json`, `poses.txt`,
`timestamp.reference.txt`, the six ring-camera image folders, `lidar_top/` and,
for automatic actor extraction, the dataset-supplied
`processed/seamseg_instances/`.

The **scene id** selects the frame window: `<sequence_id>_f<start>_<end>`
(inclusive, e.g. `..._f000_049` for the first 50 frames). Choose a window in
which the recording vehicle actually moves. A vehicle waiting at a light gives no
camera parallax and cannot be reconstructed for driving.

## 2. Plan, then build

```bash
export KITSCENES_ROOT=/data/kitscenes            # or pass --source-root
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 --gpu 0 --dry-run
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 --gpu 0
```

`--dry-run` prints the stage plan (run / skip / resume / blocked) without doing
anything. `python scripts/build_scene.py` accepts the same arguments.

### Stages

| Stage | What it does | Output |
|---|---|---|
| `prepare` | Converts the window to the HUGSIM format: images downsampled 8× (front 732×388, ring cameras 438×284), SegFormer Cityscapes semantics, automatic dynamic-actor extraction from SeamSeg instances and the top LiDAR, static LiDAR cloud with vehicles removed, ground cloud and ground plane | `intermediate/prepared_scene/` |
| `pca` | Rank-16 per-camera PCA appearance model of the recording vehicle, from the frames of this scene | `intermediate/ego/pca/` |
| `ground` | Ground Gaussians (road and sidewalk), 30K iterations, recording vehicle masked out of the supervision | `checkpoints/ground/ground_chkpnt30000.pth` |
| `world` | HUGSIM+EMD: static scenery Gaussians plus one Gaussian model per dynamic actor with EMD motion refinement, 30K iterations, ego pixels excluded from supervision | `checkpoints/world/checkpoint_{7000,15000,30000}.pth` |
| `export` | Writes the inference-only renderer asset and validates it | `renderer_asset/` |

`--until <stage>` stops after a stage, and `--gpu` selects the GPU for the
training stages.

### Build layout and resuming

```text
RENDERER_BUILDS/kitscenes/<scene_id>/
├── checkpoints/ground/    ground 30K checkpoint
├── checkpoints/world/     full world checkpoints at 7K, 15K and 30K
├── logs/
├── intermediate/          prepared scene, PCA assets, training run directory (results.json)
└── renderer_asset/        the portable runtime asset
```

`checkpoint_N.pth` means iteration N is complete, and resuming starts at N+1.
World checkpoints hold everything needed for an exact resume: static and ground
Gaussians, optimizer state, EMD actor state and optimizers, RNG states, camera
order and training horizon. When you re-run the same command:

- a valid ground 30K checkpoint skips the ground stage;
- a valid world 7K or 15K checkpoint resumes from it, and a valid 30K checkpoint skips training;
- a valid renderer asset makes the command a no-op (`--rebuild-asset` replaces it explicitly);
- invalid checkpoint files block the build instead of being overwritten.

`--force-stage <stage>` retries an incomplete stage but never overwrites a valid
final checkpoint. Preparation is idempotent too. It records its inputs and
settings and reports itself invalid if they change.

The 7K and 15K checkpoints are only needed to resume an interrupted run. Delete
them after a successful build to save about 4 GB per scene.

## 3. Actors

Dynamic actors are extracted automatically from the dataset's SeamSeg instance
predictions and the top LiDAR: 2D instance tracks, LiDAR association, 3D boxes,
tracking, motion classification and selection of training-ready actors.

```bash
--actor-extraction-config improved   # recommended for new scenes (see below)
--actors instances_info.json         # use your own actor annotations instead
--no-actors                          # build an explicitly static scene
```

The default keeps the original extraction settings. The `improved` preset
(`splatpilot/configs/actor_extraction/improved.json`) recovers many moving
vehicles the original settings miss:

| Problem in the original settings | Change in `improved` |
|---|---|
| A car seen head-on or from behind shows only one face (about 1.9 × 1.0 × 1.1 m), and the 2.5 m length floor rejected it | box completion to the track's own plausible size, or a 3.4 × 1.5 × 1.3 m car prior, anchored on the visible face |
| Tracks were linked per camera in 2D, so fast or stop-and-go vehicles fragmented | constant-velocity tracking in the world frame across both cameras, with a speed-scaled gate so parked cars are never chained |
| "Moving" was judged from 2D tracklets that can chain different vehicles | LiDAR motion test: a box is static when at least 60 % of its points coincide (0.3 m) with the scan 5 frames earlier or later |
| Slow traffic creeping 1–5 m in 5 s was rejected by a 5 m displacement rule | training-ready = at least 4 LiDAR-moving observations (1 m minimum displacement) |
| The rear camera sees the recording vehicle's own roof, labelled "car" | detections at least 50 % inside the canonical ego mask are dropped before tracking |
| only cars | cars, trucks, buses, caravans, trailers and other vehicles |

On the three reference scenes the improved extraction recovers the validated
actors and finds additional real movers (Scene 1: 5 → 9, Scene 3b: 6 → 18).
23 of the published scenes were built with this preset (two of them, `88eb87cc` and `cae6cee2`,
additionally with `{"candidate": {"min_observations": 4}}`); Scenes 1–3 use the original settings.

SeamSeg predictions: `--seamseg-source existing` (default) uses only the
dataset-supplied predictions. `generate` / `auto` enable an experimental
in-repository SeamSeg producer for clips without them. It approximates, but
does not reproduce, the dataset predictions, and it needs the user-supplied
`seamseg_r50_vistas` weights (`--seamseg-weights`, CC BY-NC-SA 4.0).

### Experimental: physical actor layer

`--experimental-physical-actors` trains a different actor representation. It
builds one persistent actor per physical LiDAR chain, applies motion-aware
removal of static and transient vehicles from the static cloud, and trains with
two-render gradient routing: static Gaussians never learn from actor pixels,
and actors learn only from semantically supported actor pixels. It uses
`splatpilot/configs/hugsim_physical_routing.yaml`. It has been run end to end on
one scene but **was not used for any published result**. Treat it as research
code.

## 4. Training configuration

`splatpilot/configs/hugsim_default.yaml` holds the training defaults. They are
identical to the validated HUGSIM+EMD configuration, which a unit test checks
against a reference copy in `tests/fixtures/`:

- 30K iterations, densification until 15K, SH degree 3, affine colour correction, semantic loss;
- EMD: 4-dim Gaussian embedding, 32-dim temporal embedding with 30–150 entries, coarse-to-fine until 20K;
- the recording vehicle is masked out of RGB and semantic supervision, with loss rescaling.

There is no per-scene YAML to write. The builder generates the effective
configuration for each scene.

## 5. Evaluate

The world stage writes `intermediate/world/results.json`. It holds L1, PSNR,
SSIM and LPIPS on the held-out test views, which are every 5th timestep from
timestep 9 (9 timesteps × 6 cameras = 54 views), and on the training views, at
the 15K and 30K milestones. These metrics compare renders with real images
along the recorded trajectory only. For viewpoints away from it, see the
[lateral-shift evaluation](lateral-shift-evaluation.md).

```bash
splatpilot render-video --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset --output scene.mp4
python scripts/evaluate_lateral_shift.py --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
    --points RENDERER_BUILDS/kitscenes/<scene_id>/intermediate/prepared_scene/points3d.ply --out eval/lateral
```

## 6. Cost

Measured on one A40, one scene at a time, over 17 uninterrupted builds:

| Stage | Median | Range |
|---|---|---|
| ground | 27 min | 17–30 min |
| world (7K + resume to 30K) | 57 min | 31–199 min, about 30 min + 4–5 min per actor |
| export + full render + video | 4 min | 3–5 min |
| whole pipeline | 1.5 h | 0.9 h (no actors) – 3.9 h (37 actors) |

Disk: about 7 GB of training state per scene before deleting the 7K/15K
checkpoints, 3.1–3.9 GB after, plus the 0.25–1.0 GB renderer asset.
Preparation time (SegFormer on the GPU, LiDAR processing on the CPU) comes on top.
