# Lateral-shift robustness evaluation

SplatPilot renders camera viewpoints away from the recorded trajectory, but the
reconstruction only saw the scene from the path the recording vehicle drove.
This evaluation measures, for every published scene, **how far the ego vehicle
can move sideways before the renders become unacceptable**, using the same
procedure and thresholds for every scene.

Tool: [`scripts/evaluate_lateral_shift.py`](../scripts/evaluate_lateral_shift.py)
(method in `splatpilot/evaluation/lateral_shift.py`). Every number below was
produced by it from the published renderer assets.

## What is (and is not) measured

There is **no ground-truth image** for a camera that never drove the shifted
path. Reference-based image metrics (PSNR, SSIM, LPIPS) therefore exist only
along the recorded trajectory (see the scene metrics in the README). **They are
not reported for shifted viewpoints.** Each shifted render is judged with
no-reference and geometric diagnostics instead:

| Diagnostic | What it measures | Reference |
|---|---|---|
| warp consistency (dB) | The on-path render is lifted to 3D with its own rendered depth, re-projected into the shifted camera, and compared where it is still visible. Floaters, smears and wrong geometry lower it. | the scene's own on-path render (consistency, not accuracy) |
| relative sharpness | Laplacian variance relative to the on-path render. Below 0.6 means smeared; above 1.3 means dominated by floaters or speckle. | on-path render |
| holes | fraction of pixels with accumulated opacity below 0.5 | none |
| depth error | median relative error of the rendered depth against the scene's static LiDAR point cloud, projected occlusion-aware into the shifted camera with recorded actors masked | LiDAR (geometric) |

## Acceptance rule (fixed before these results were reviewed)

A shifted render is **acceptable** when all of the following hold:

- warp consistency ≥ 24 dB;
- holes ≤ 1 %;
- 0.6 ≤ relative sharpness ≤ 1.3;
- depth error ≤ max(10 %, 2 × the on-path depth error). This criterion applies
  only where the LiDAR reference is trustworthy, that is, where the on-path
  depth error at that timestamp is at most 10 %. In scenes with many unmodelled
  movers the aggregated LiDAR cloud is streaked and unusable as a reference.

The thresholds were set by visual inspection of two calibration scenes (Scene 04
`88eb87cc` and Scene 05 `dfd0a29e`), before the evaluation of the other scenes,
and were not changed afterwards. The rule is automatic. It does **not** catch
every artifact a person would notice. Near-field smear on the road edge is
sometimes still rated acceptable (see the strip images), so treat the limits as
upper bounds of "looks reasonable", not guarantees.

## Sampling protocol

- **Scenes**: all 26 published scenes.
- **Timestamps**: three per scene at 10 %, 50 % and 90 % of the clip, the same
  for every scene and not hand-picked.
- **Cameras**: all six (front, front-left, front-right, left, right, back).
- **Shifts**: 0, ±0.5, ±1, ±1.5, ±2, ±2.5, ±3, ±4, ±5, ±6 m along the ego
  vehicle's own lateral axis (+X right in the vehicle frame). Camera
  orientation, intrinsics, scene time and the recorded actor poses are unchanged.
- **Limits**: the usable limit on one side is the largest shift for which that
  shift **and every smaller one** are acceptable. **Strict** means at every
  sampled timestamp, and **typical** is the median over timestamps.

The tested range is ±6 m. A limit of 6 m means "acceptable everywhere we
tested", not "acceptable beyond 6 m".

## Results

<!-- BEGIN LATERAL_TABLE -->
| Scene | Actors | Lighting | Tested | Front usable left (strict / typical) | Front usable right (strict / typical) | First unacceptable shift | All six cameras, worst (left / right) | Main failure mode |
|---|---|---|---|---|---|---|---|---|
| Scene 01 · `c34c778f_f000_049` | 5 | daylight | ±6 m | 2 / 4 m | 1.5 / 3 m | 2 m | 0 / 0 m | inconsistent geometry |
| Scene 02 · `142f1419_f000_049` | 6 | daylight | ±6 m | 6 / 6 m | 1 / 1.5 m | 1.5 m | 0.5 / 0.5 m | floaters / speckle |
| Scene 03 · `97dabcaa_f000_049` ¹ | 6 | daylight | ±6 m | 0 / 0 m | 0 / 0 m | 0.5 m | 0 / 0 m | floaters / speckle |
| Scene 04 · `88eb87cc_f000_049` | 22 | daylight | ±6 m | 0.5 / 1 m | 1 / 1 m | 1 m | 0 / 0 m | floaters / speckle |
| Scene 05 · `dfd0a29e_f000_049` | 2 | daylight | ±6 m | 2 / 2.5 m | 1.5 / 2 m | 2 m | 1 / 0.5 m | inconsistent geometry |
| Scene 06 · `cae6cee2_f000_049` | 20 | daylight | ±6 m | 3 / 6 m | 6 / 6 m | 4 m | 1 / 1 m | depth error vs LiDAR |
| Scene 07 · `ed483615_f000_049` | 16 | daylight | ±6 m | 5 / 5 m | 2 / 3 m | 2.5 m | 0.5 / 0 m | inconsistent geometry |
| Scene 08 · `2fdbc831_f000_049` | 2 | daylight | ±6 m | 2.5 / 3 m | 1 / 2 m | 1.5 m | 0.5 / 0.5 m | floaters / speckle |
| Scene 09 · `43051003_f000_049` | 4 | daylight | ±6 m | 0.5 / 6 m | 3 / 3 m | 1 m | 0.5 / 1.5 m | depth error vs LiDAR |
| Scene 10 · `88fa0276_f000_049` | 3 | daylight | ±6 m | 0.5 / 2.5 m | 2 / 2.5 m | 1 m | 0.5 / 1.5 m | floaters / speckle |
| Scene 11 · `a79920fb_f000_049` | 4 | daylight | ±6 m | 2 / 2 m | 1.5 / 2.5 m | 2 m | 1.5 / 1 m | inconsistent geometry |
| Scene 12 · `9b25d1ae_f050_099` | 1 | daylight | ±6 m | 6 / 6 m | 4 / 5 m | 5 m | 3 / 0.5 m | inconsistent geometry |
| Scene 13 · `129e38d8_f140_189` | 7 | daylight | ±6 m | 2.5 / 4 m | 3 / 6 m | 3 m | 1.5 / 2.5 m | inconsistent geometry |
| Scene 14 · `8c73bd14_f080_129` | 19 | daylight | ±6 m | 2 / 4 m | 1.5 / 6 m | 2 m | 1.5 / 1.5 m | floaters / speckle |
| Scene 15 · `714e42ee_f350_399` | 22 | daylight | ±6 m | 2.5 / 2.5 m | 3 / 6 m | 3 m | 1 / 0.5 m | inconsistent geometry |
| Scene 16 · `7c9c73da_f130_179` | 0 | daylight | ±6 m | 3 / 4 m | 2.5 / 3 m | 3 m | 2 / 1 m | near-field smear |
| Scene 17 · `0a91c894_f500_549` | 3 | daylight | ±6 m | 1.5 / 1.5 m | 1.5 / 1.5 m | 2 m | 1.5 / 1 m | inconsistent geometry |
| Scene 18 · `efbc5ca2_f140_189` | 7 | daylight | ±6 m | 2 / 3 m | 3 / 6 m | 2.5 m | 1 / 0 m | depth error vs LiDAR |
| Scene 19 · `fe9a7691_f000_049` | 1 | night / low light | ±6 m | 2.5 / 5 m | 1.5 / 3 m | 2 m | 0 / 0 m | near-field smear |
| Scene 20 · `dcb9022b_f000_049` | 6 | night / low light | ±6 m | 1 / 2.5 m | 1.5 / 4 m | 1.5 m | 0.5 / 0 m | inconsistent geometry |
| Scene 21 · `6cca7ef2_f000_049` | 0 | night / low light | ±6 m | 1 / 1.5 m | 1 / 2.5 m | 1.5 m | 0 / 0 m | near-field smear |
| Scene 22 · `ae7727db_f000_049` | 0 | night / low light | ±6 m | 1.5 / 2.5 m | 1 / 1 m | 1.5 m | 0 / 0.5 m | floaters / speckle |
| Scene 23 · `bd362c34_f190_239` | 1 | night / low light | ±6 m | 0.5 / 1 m | 0.5 / 1 m | 1 m | 0 / 0 m | floaters / speckle |
| Scene 24 · `5aaa3555_f080_129` | 9 | night / low light | ±6 m | 3 / 3 m | 1.5 / 5 m | 2 m | 0 / 1 m | inconsistent geometry |
| Scene 25 · `d0270ccd_f000_049` | 37 | daylight | ±6 m | 0 / 0.5 m | 0.5 / 0.5 m | 0.5 m | 0 / 0 m | floaters / speckle |
| Scene 26 · `13bc569c_f050_099` | 22 | daylight | ±6 m | 4 / 5 m | 2 / 3 m | 2.5 m | 0 / 0 m | floaters / speckle |
<!-- END LATERAL_TABLE -->

<!-- BEGIN LATERAL_SUMMARY -->
Median over all 26 scenes (front camera): left 2 m strict / 3 m typical, right 1.5 m strict / 3 m typical. Daylight scenes only (20): left 2 / 3.5 m, right 1.75 / 3 m.
<!-- END LATERAL_SUMMARY -->

¹ Scene 03 (`97dabcaa`): the recorded (unshifted) front-camera render already
has 2.3 % low-opacity pixels, mostly where the recording vehicle was masked out
during training. That exceeds the absolute 1 % hole threshold, so the
pre-defined rule rates every front-camera shift, including 0 m, as not
acceptable. This is a limitation of the rule, not evidence that the scene
breaks at 0.5 m. A post-hoc variant that counts holes relative to the recorded
render gives 1.5 m left and 1 m right (strict). It is reported here for
transparency and is not used anywhere else. Scene 03 is also the scene with the
least ego motion (6.8 m over the clip), so it has very little parallax.

"First unacceptable shift" is the smallest shift (either side, any sampled
timestamp) where the front camera failed. Below it, every probe passed.

### By camera direction

Median over scenes of the usable limits per camera:

<!-- BEGIN CAMERA_TABLE -->
| Camera | Median usable left (typical) | Median usable right (typical) | Median strict left / right |
|---|---|---|---|
| front | 3 m | 3 m | 2 / 1.5 m |
| front-left | 2.5 m | 4 m | 1.5 / 2.75 m |
| front-right | 4 m | 2.75 m | 2.5 / 1.5 m |
| left | 3 m | 4 m | 2 / 3 m |
| right | 4 m | 3 m | 2 / 1.25 m |
| back | 2 m | 2.5 m | 1.5 / 1.5 m |
<!-- END CAMERA_TABLE -->

Per scene and camera (strict, left / right, in metres):

<!-- BEGIN PER_CAMERA_FULL -->
| Scene | front | front-left | front-right | left | right | back |
|---|---|---|---|---|---|---|
| 01 `c34c778f_f000_049` | 2 / 1.5 | 0 / 0 | 2 / 5 | 1 / 3 | 0.5 / 5 | 1 / 1.5 |
| 02 `142f1419_f000_049` | 6 / 1 | 4 / 6 | 6 / 1.5 | 2 / 6 | 6 / 2 | 0.5 / 0.5 |
| 03 `97dabcaa_f000_049` | 0 / 0 | 1 / 0 | 2 / 0.5 | 5 / 2.5 | 2 / 2.5 | 1 / 1 |
| 04 `88eb87cc_f000_049` | 0.5 / 1 | 1.5 / 1 | 1 / 0 | 2 / 1 | 0 / 0 | 2 / 4 |
| 05 `dfd0a29e_f000_049` | 2 / 1.5 | 3 / 3 | 3 / 1 | 2 / 3 | 1 / 0.5 | 1 / 1.5 |
| 06 `cae6cee2_f000_049` | 3 / 6 | 1.5 / 2.5 | 5 / 2.5 | 1 / 3 | 4 / 1 | 2.5 / 4 |
| 07 `ed483615_f000_049` | 5 / 2 | 3 / 5 | 0.5 / 0 | 2 / 2 | 0.5 / 0 | 0.5 / 1 |
| 08 `2fdbc831_f000_049` | 2.5 / 1 | 0.5 / 2.5 | 4 / 1.5 | 2 / 0.5 | 3 / 2.5 | 1.5 / 1 |
| 09 `43051003_f000_049` | 0.5 / 3 | 1.5 / 4 | 4 / 1.5 | 0.5 / 3 | 3 / 1.5 | 1 / 2.5 |
| 10 `88fa0276_f000_049` | 0.5 / 2 | 1.5 / 5 | 6 / 3 | 6 / 5 | 6 / 6 | 1.5 / 1.5 |
| 11 `a79920fb_f000_049` | 2 / 1.5 | 2.5 / 4 | 1.5 / 1.5 | 2 / 4 | 1.5 / 1 | 2 / 2 |
| 12 `9b25d1ae_f050_099` | 6 / 4 | 6 / 4 | 4 / 3 | 3 / 2.5 | 3 / 0.5 | 3 / 0.5 |
| 13 `129e38d8_f140_189` | 2.5 / 3 | 2 / 6 | 2.5 / 2.5 | 1.5 / 3 | 6 / 3 | 3 / 4 |
| 14 `8c73bd14_f080_129` | 2 / 1.5 | 2 / 2.5 | 2.5 / 3 | 1.5 / 6 | 3 / 3 | 3 / 6 |
| 15 `714e42ee_f350_399` | 2.5 / 3 | 2.5 / 3 | 3 / 4 | 1 / 3 | 3 / 6 | 2.5 / 0.5 |
| 16 `7c9c73da_f130_179` | 3 / 2.5 | 2 / 2 | 4 / 1.5 | 2 / 4 | 5 / 3 | 3 / 1 |
| 17 `0a91c894_f500_549` | 1.5 / 1.5 | 1.5 / 3 | 1.5 / 1.5 | 1.5 / 3 | 1.5 / 1 | 2 / 2 |
| 18 `efbc5ca2_f140_189` | 2 / 3 | 1 / 3 | 3 / 5 | 3 / 6 | 4 / 0 | 2.5 / 6 |
| 19 `fe9a7691_f000_049` | 2.5 / 1.5 | 1.5 / 1 | 0.5 / 2 | 2 / 0.5 | 0 / 0 | 1.5 / 2.5 |
| 20 `dcb9022b_f000_049` | 1 / 1.5 | 1 / 1.5 | 2.5 / 4 | 3 / 0 | 1 / 3 | 0.5 / 1 |
| 21 `6cca7ef2_f000_049` | 1 / 1 | 1 / 3 | 0 / 0 | 1 / 2 | 2 / 0.5 | 1 / 1 |
| 22 `ae7727db_f000_049` | 1.5 / 1 | 2 / 0.5 | 0 / 2.5 | 3 / 0.5 | 0.5 / 1.5 | 0.5 / 3 |
| 23 `bd362c34_f190_239` | 0.5 / 0.5 | 2.5 / 0.5 | 0.5 / 0.5 | 2.5 / 1 | 0 / 0 | 2 / 1.5 |
| 24 `5aaa3555_f080_129` | 3 / 1.5 | 0.5 / 2 | 3 / 4 | 0 / 1 | 2.5 / 2 | 0.5 / 2.5 |
| 25 `d0270ccd_f000_049` | 0 / 0.5 | 1.5 / 0 | 0 / 0 | 2 / 5 | 2 / 0.5 | 0 / 0 |
| 26 `13bc569c_f050_099` | 4 / 2 | 2 / 3 | 2 / 0 | 0 / 0 | 0 / 0 | 1.5 / 2.5 |
<!-- END PER_CAMERA_FULL -->

### By timestamp

The usable range often changes along the clip. In 22 of 26 scenes the
front-camera limit at the three sampled timestamps differs by 2 m or more on at
least one side, which is why the strict value (worst sampled time) can be far
below the typical one.

<!-- BEGIN PER_TIME_FULL -->
| Scene | sampled times (s) | front usable left per time (m) | front usable right per time (m) |
|---|---|---|---|
| 01 `c34c778f_f000_049` | 0.5, 2.4, 4.4 | 2, 4, 5 | 1.5, 3, 6 |
| 02 `142f1419_f000_049` | 0.5, 2.4, 4.4 | 6, 6, 6 | 2, 1, 1.5 |
| 03 `97dabcaa_f000_049` | 0.5, 2.4, 4.4 | 0, 0, 2 | 0, 0, 1 |
| 04 `88eb87cc_f000_049` | 0.5, 2.4, 4.4 | 1.5, 0.5, 1 | 4, 1, 1 |
| 05 `dfd0a29e_f000_049` | 0.5, 2.4, 4.4 | 2.5, 2, 3 | 2, 1.5, 2.5 |
| 06 `cae6cee2_f000_049` | 0.5, 2.4, 4.4 | 6, 3, 6 | 6, 6, 6 |
| 07 `ed483615_f000_049` | 0.5, 2.4, 4.4 | 5, 5, 6 | 3, 2, 5 |
| 08 `2fdbc831_f000_049` | 0.5, 2.4, 4.4 | 2.5, 3, 5 | 1, 2, 2.5 |
| 09 `43051003_f000_049` | 0.5, 2.4, 4.4 | 6, 6, 0.5 | 3, 6, 3 |
| 10 `88fa0276_f000_049` | 0.5, 2.4, 4.4 | 4, 2.5, 0.5 | 4, 2.5, 2 |
| 11 `a79920fb_f000_049` | 0.5, 2.4, 4.4 | 2, 3, 2 | 2.5, 1.5, 6 |
| 12 `9b25d1ae_f050_099` | 0.5, 2.4, 4.4 | 6, 6, 6 | 4, 5, 6 |
| 13 `129e38d8_f140_189` | 0.5, 2.4, 4.4 | 2.5, 4, 6 | 6, 3, 6 |
| 14 `8c73bd14_f080_129` | 0.5, 2.4, 4.4 | 6, 4, 2 | 6, 6, 1.5 |
| 15 `714e42ee_f350_399` | 0.5, 2.4, 4.4 | 3, 2.5, 2.5 | 6, 3, 6 |
| 16 `7c9c73da_f130_179` | 0.5, 2.4, 4.4 | 4, 6, 3 | 3, 4, 2.5 |
| 17 `0a91c894_f500_549` | 0.5, 2.4, 4.4 | 1.5, 2.5, 1.5 | 1.5, 2, 1.5 |
| 18 `efbc5ca2_f140_189` | 0.5, 2.4, 4.4 | 2, 3, 5 | 6, 6, 3 |
| 19 `fe9a7691_f000_049` | 0.5, 2.4, 4.4 | 5, 6, 2.5 | 3, 1.5, 4 |
| 20 `dcb9022b_f000_049` | 0.5, 2.4, 4.4 | 2.5, 3, 1 | 4, 5, 1.5 |
| 21 `6cca7ef2_f000_049` | 0.5, 2.4, 4.4 | 1.5, 1, 1.5 | 1, 3, 2.5 |
| 22 `ae7727db_f000_049` | 0.5, 2.4, 4.4 | 2.5, 1.5, 3 | 6, 1, 1 |
| 23 `bd362c34_f190_239` | 0.5, 2.4, 4.4 | 0.5, 6, 1 | 1, 2, 0.5 |
| 24 `5aaa3555_f080_129` | 0.5, 2.4, 4.4 | 6, 3, 3 | 6, 5, 1.5 |
| 25 `d0270ccd_f000_049` | 0.5, 2.4, 4.4 | 0, 0.5, 0.5 | 0.5, 0.5, 1 |
| 26 `13bc569c_f050_099` | 0.5, 2.4, 4.4 | 4, 5, 6 | 3, 3, 2 |
<!-- END PER_TIME_FULL -->

## Reading

- **Typical safe range.** In 13 of the 20 daylight scenes the front camera is
  acceptable at ±1.5 m (half a lane) on both sides at every sampled time; in 15
  of 20 at ±1 m. ±3 m on both sides holds at the median sampled time in 10 of
  20. A universal limit cannot be given: the range depends on the scene.
- **Layout matters more than actor count or lighting.** Wide intersections and
  multi-lane roads with open sidewalks (Scene 06 `cae6cee2`, Scene 12
  `9b25d1ae`, Scene 13 `129e38d8`) stay acceptable 3–6 m to either side. Dense
  streets with parked cars, poles and façades close to the lane (Scene 04
  `88eb87cc` with 22 actors, Scene 25 `d0270ccd` with 37 actors and heavy
  traffic) fail at 0.5–1 m.
- **Left vs right.** By the typical front-camera limit, 11 scenes tolerate more
  to the left, 8 more to the right and 7 are symmetric. The asymmetry follows
  the layout: the side with nearby parked cars or buildings fails first. There
  is no systematic preference for one side.
- **Camera direction.** The back camera has the smallest ranges. Side-facing
  cameras tolerate shifts *away* from the side they face better than shifts
  toward it. Moving backwards along the viewing direction keeps the observed
  content in view. Moving toward it approaches near geometry and reveals
  surfaces that were never seen.
- **Failure modes** at the limit:
  - floaters and speckle in regions seen only at grazing angles;
  - inconsistent geometry, such as stretched façades and road markings that no
    longer line up;
  - near-field smear of the road surface;
  - renders from inside parked cars, trees or poles when the shifted camera
    enters geometry. That is a missing collision check, not a rendering defect.
- **Dynamic actors** (qualitative, from the strips and sweep videos) keep their appearance under small shifts. Seen from a
  shifted camera they show sides that were never observed, which looks blurred.
  The lateral-shift diagnostics include actors in the warp and sharpness
  checks, but mask them in the LiDAR depth check.
- **Night scenes** (19–24) show a similar range, but all their renders are soft.
  They are not recommended for driving.

## Visual evidence

- `media/lateral/<scene>_lateral_front_0-3m.jpg`: front camera, recorded view and
  1, 2, 3 m right (top row) and left (bottom row) at the middle sampled timestamp,
  each labelled with the evaluation verdict of that exact probe.
- `media/lateral/<scene>_lateral_2m_6cam.jpg`: all six cameras with a 2 m right shift.
- Lateral sweep videos (release assets): the scene time is fixed, and the ego
  vehicle slides 0 → +6 → 0 → −6 → 0 m in 0.25 m steps. The overlay shows the
  evaluated range at that time.
- `sheets/<scene>_front.png` and `<scene>_cameras.png` (produced by the tool):
  every probed shift with its diagnostics.

## Reproducing

```bash
python scripts/evaluate_lateral_shift.py \
  --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
  --points RENDERER_BUILDS/kitscenes/<scene_id>/intermediate/prepared_scene/points3d.ply \
  --out eval/lateral
python scripts/evaluate_lateral_shift.py --out eval/lateral --summary eval/lateral/summary.md
```

`--points` is optional. Without it, the depth criterion is skipped and the
other three still apply. On an A40 a scene takes about 2–4 minutes for 3
timestamps × 6 cameras × 19 shifts.
