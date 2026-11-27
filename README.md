<div align="center">

# SplatPilot

### Interactive Driving Through Reconstructed Gaussian Worlds

**Powered by HUGSIM + EMD (Explicit Motion Decomposition)**

<img src="media/hero/scene06_cae6cee2_gt_vs_render_3cam.gif" width="100%" alt="Recorded camera images (top) and SplatPilot renders (bottom) of a reconstructed KITScenes intersection">

*Top: recorded KITScenes images. Bottom: SplatPilot renders of the reconstructed scene (Scene 06, 20 dynamic actors).*

[Reconstruction video](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_gt_vs_render_6cam.mp4) ·
[Interactive driving video](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_web_drive_front.mp4) ·
[Scene gallery](#reconstructed-scene-gallery) ·
[Lateral-shift robustness](#novel-view-rendering-and-lateral-shift-robustness) ·
[Install](docs/installation.md)

</div>

> **Research code, non-commercial.** SplatPilot builds on code under the Inria
> Gaussian-Splatting License (non-commercial) and all scenes and media are derived
> from the KITScenes dataset (CC BY-NC 4.0). See [License](#license).

## Overview

SplatPilot reconstructs real driving scenes as 3D Gaussian splats and lets you
drive through them. From one recorded drive (six surround cameras, LiDAR, ego
poses) it builds a scene you can render from **any camera pose**. Every moving
vehicle in it is a separate object that you can **replay, move or replace**.

- **Gaussian splatting** represents the static world (road, buildings,
  vegetation, parked cars) as about a million 3D Gaussians optimized to
  reproduce the recorded images. Rendering a new viewpoint is a fast
  rasterization: tens of milliseconds per camera on an A40.
- **Dynamic actors are reconstructed separately.** A car that drives through
  the scene cannot be part of a static model: it would smear along its path.
  Following [HUGSIM](https://github.com/hyzhou404/HUGSIM), each tracked vehicle
  is its own Gaussian model in its own object frame, placed by a world pose.
  [EMD](https://github.com/qingpowuwu/emd) adds a learned per-timestamp motion
  correction that absorbs tracking error. Because the pose is an input, you can
  give an actor a different trajectory (counterfactual control).
- **The ego vehicle is free.** The renderer takes an arbitrary ego pose and
  renders all six cameras rigidly attached to it. The recording vehicle's own
  bonnet and sensor housing are composited per camera. They are never baked
  into the world.
- **A browser simulator** loads a reconstructed scene on a GPU server and
  streams the rendered cameras to your browser while you drive with WASD. You
  can choose the scene and camera views, and see telemetry.

SplatPilot targets the [KITScenes](https://kitscenes.com) dataset. 26
reconstructed scenes are shown below, all with measured quality.

## Features

- **3D Gaussian Splatting reconstruction** of 50-frame KITScenes windows:
  static scenery, a separately trained ground, and dynamic actors.
- **Dynamic actors powered by HUGSIM + EMD**, with automatic actor extraction from
  SeamSeg instances and LiDAR, plus an `improved` preset that recovers many
  more moving vehicles.
- **Multi-camera rendering** of the six surround cameras from any ego pose.
- **Interactive WASD driving** in the browser (`splatpilot web`) or a desktop window (`splatpilot drive`).
- **Scene selection** through a web dropdown over any number of registered assets.
- **Counterfactual actor control** through a generic `actor_poses` override in the render API.
- **Portable runtime assets** (0.25–1 GB) that load without training state,
  the dataset or absolute paths, and a **resumable build pipeline** with full
  checkpoints.
- **Lateral-shift robustness evaluation** that reports per scene and camera how
  far you can leave the recorded path.

## Demonstrations

### 1. Multi-camera scene reconstruction

<img src="media/hero/scene06_cae6cee2_gt_vs_render_6cam.jpg" width="100%" alt="Six cameras, recorded images over SplatPilot renders">

All six cameras at one timestamp: recorded images (top row) and renders (bottom
row). Each scene has a full six-camera video, linked in the [gallery](#reconstructed-scene-gallery).

### 2. Dynamic actor control

<img src="media/actor_control/scene01_c34c778f_actor2_counterfactual_2m.gif" width="100%" alt="Actor 2 on its recorded trajectory (left) and shifted 2 m sideways (right)">

Scene 01, actor 2: recorded trajectory (left) and a counterfactual trajectory
shifted 2 m along the actor's own lateral axis (right), ramped in over the first
half of the clip. The learned actor, its EMD motion correction, the other actors
and the static world are unchanged, and no copy remains at the original position.
[Video](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene01_c34c778f_f000_049_actor2_counterfactual_2m_front.mp4) ·
more: [Scene 02](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene02_142f1419_f000_049_actor2_counterfactual_2m_front.mp4),
[Scene 03](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene03_97dabcaa_f000_049_actor2_counterfactual_2m_front.mp4) ·
how: [docs/actor-control.md](docs/actor-control.md)

### 3. Interactive driving

<table><tr>
<td width="50%"><img src="media/demos/interactive_driving_scene06_front.gif" width="100%" alt="Driving through Scene 06 with the web simulator"></td>
<td width="50%"><img src="media/demos/interactive_driving_scene06_cockpit_view.jpg" width="100%" alt="Front + strip view of the web simulator"></td>
</tr></table>

These are frames streamed by `splatpilot web` while it is driven over its WebSocket
interface with W, A, D and S, at the real-time rate. The status bar shows the keys
held, the speed and the render time. The right image is the *Front + strip* view
(front camera plus the five other cameras). Videos:
[front camera](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_web_drive_front.mp4) ·
[front + strip](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_web_drive_cockpit.mp4) ·
[what happens when you leave the reconstructed area](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_leaving_reconstructed_area.mp4).

### 4. Additional reconstructed scenes

All 26 scenes are in the [gallery](#reconstructed-scene-gallery) below.

## Reconstructed Scene Gallery

Every published scene, each a 50-frame (5 s) window of a KITScenes recording.
Previews show the **front camera, recorded image over render**, along the
recorded trajectory. Click a preview for the full six-camera video.

- **Metrics**: PSNR, SSIM and LPIPS on held-out test views (every 5th timestep
  from timestep 9, all six cameras, 54 images per scene) at 30K iterations.
- **Usable lateral shift**: the strict front-camera limit from the
  [lateral-shift evaluation](#novel-view-rendering-and-lateral-shift-robustness).
- **Night scenes**: the high PSNR of the night scenes (Scenes 19–24) reflects
  low image contrast, not better reconstruction. Their renders are soft.

<!-- BEGIN GALLERY -->
<table>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene01_c34c778f_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene01_c34c778f_f000_049_front_gt_vs_render.gif" width="100%" alt="c34c778f_f000_049 ground truth over render"></a><br><b>Scene 01</b> · <code>c34c778f_f000_049</code><br>5 dynamic actors · daylight · val split<br>test PSNR 22.52 · SSIM 0.800 · LPIPS 0.110<br>usable lateral shift (front, all sampled times): 2 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene01_c34c778f_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene01_c34c778f_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene01_c34c778f_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene02_142f1419_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene02_142f1419_f000_049_front_gt_vs_render.gif" width="100%" alt="142f1419_f000_049 ground truth over render"></a><br><b>Scene 02</b> · <code>142f1419_f000_049</code><br>6 dynamic actors · daylight · val split<br>test PSNR 27.82 · SSIM 0.864 · LPIPS 0.119<br>usable lateral shift (front, all sampled times): 6 m left / 1 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene02_142f1419_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene02_142f1419_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene02_142f1419_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene03_97dabcaa_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene03_97dabcaa_f000_049_front_gt_vs_render.gif" width="100%" alt="97dabcaa_f000_049 ground truth over render"></a><br><b>Scene 03</b> · <code>97dabcaa_f000_049</code><br>6 dynamic actors · daylight · val split<br>test PSNR 24.02 · SSIM 0.868 · LPIPS 0.088<br>usable lateral shift (front, all sampled times): 0 m left / 0 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene03_97dabcaa_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene03_97dabcaa_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene03_97dabcaa_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene04_88eb87cc_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene04_88eb87cc_f000_049_front_gt_vs_render.gif" width="100%" alt="88eb87cc_f000_049 ground truth over render"></a><br><b>Scene 04</b> · <code>88eb87cc_f000_049</code><br>22 dynamic actors · daylight · train split<br>test PSNR 25.63 · SSIM 0.884 · LPIPS 0.088<br>usable lateral shift (front, all sampled times): 0.5 m left / 1 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene04_88eb87cc_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene04_88eb87cc_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene04_88eb87cc_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene05_dfd0a29e_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene05_dfd0a29e_f000_049_front_gt_vs_render.gif" width="100%" alt="dfd0a29e_f000_049 ground truth over render"></a><br><b>Scene 05</b> · <code>dfd0a29e_f000_049</code><br>2 dynamic actors · daylight · train split<br>test PSNR 25.56 · SSIM 0.883 · LPIPS 0.089<br>usable lateral shift (front, all sampled times): 2 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene05_dfd0a29e_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene05_dfd0a29e_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene05_dfd0a29e_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene06_cae6cee2_f000_049_front_gt_vs_render.gif" width="100%" alt="cae6cee2_f000_049 ground truth over render"></a><br><b>Scene 06</b> · <code>cae6cee2_f000_049</code><br>20 dynamic actors · daylight · train split<br>test PSNR 24.93 · SSIM 0.840 · LPIPS 0.093<br>usable lateral shift (front, all sampled times): 3 m left / 6 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene06_cae6cee2_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene07_ed483615_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene07_ed483615_f000_049_front_gt_vs_render.gif" width="100%" alt="ed483615_f000_049 ground truth over render"></a><br><b>Scene 07</b> · <code>ed483615_f000_049</code><br>16 dynamic actors · daylight · val split<br>test PSNR 24.39 · SSIM 0.861 · LPIPS 0.087<br>usable lateral shift (front, all sampled times): 5 m left / 2 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene07_ed483615_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene07_ed483615_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene07_ed483615_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene08_2fdbc831_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene08_2fdbc831_f000_049_front_gt_vs_render.gif" width="100%" alt="2fdbc831_f000_049 ground truth over render"></a><br><b>Scene 08</b> · <code>2fdbc831_f000_049</code><br>2 dynamic actors · daylight · train split<br>test PSNR 24.54 · SSIM 0.857 · LPIPS 0.120<br>usable lateral shift (front, all sampled times): 2.5 m left / 1 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene08_2fdbc831_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene08_2fdbc831_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene08_2fdbc831_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene09_43051003_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene09_43051003_f000_049_front_gt_vs_render.gif" width="100%" alt="43051003_f000_049 ground truth over render"></a><br><b>Scene 09</b> · <code>43051003_f000_049</code><br>4 dynamic actors · daylight · train split<br>test PSNR 23.24 · SSIM 0.770 · LPIPS 0.135<br>usable lateral shift (front, all sampled times): 0.5 m left / 3 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene09_43051003_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene09_43051003_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene09_43051003_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene10_88fa0276_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene10_88fa0276_f000_049_front_gt_vs_render.gif" width="100%" alt="88fa0276_f000_049 ground truth over render"></a><br><b>Scene 10</b> · <code>88fa0276_f000_049</code><br>3 dynamic actors · daylight · train split<br>test PSNR 25.26 · SSIM 0.761 · LPIPS 0.134<br>usable lateral shift (front, all sampled times): 0.5 m left / 2 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene10_88fa0276_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene10_88fa0276_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene10_88fa0276_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene11_a79920fb_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene11_a79920fb_f000_049_front_gt_vs_render.gif" width="100%" alt="a79920fb_f000_049 ground truth over render"></a><br><b>Scene 11</b> · <code>a79920fb_f000_049</code><br>4 dynamic actors · daylight · train split<br>test PSNR 23.81 · SSIM 0.870 · LPIPS 0.113<br>usable lateral shift (front, all sampled times): 2 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene11_a79920fb_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene11_a79920fb_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene11_a79920fb_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene12_9b25d1ae_f050_099_gt_vs_render_6cam.mp4"><img src="media/gallery/scene12_9b25d1ae_f050_099_front_gt_vs_render.gif" width="100%" alt="9b25d1ae_f050_099 ground truth over render"></a><br><b>Scene 12</b> · <code>9b25d1ae_f050_099</code><br>1 dynamic actors · daylight · train split<br>test PSNR 25.54 · SSIM 0.880 · LPIPS 0.087<br>usable lateral shift (front, all sampled times): 6 m left / 4 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene12_9b25d1ae_f050_099_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene12_9b25d1ae_f050_099_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene12_9b25d1ae_f050_099_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene13_129e38d8_f140_189_gt_vs_render_6cam.mp4"><img src="media/gallery/scene13_129e38d8_f140_189_front_gt_vs_render.gif" width="100%" alt="129e38d8_f140_189 ground truth over render"></a><br><b>Scene 13</b> · <code>129e38d8_f140_189</code><br>7 dynamic actors · daylight · train split<br>test PSNR 25.32 · SSIM 0.865 · LPIPS 0.098<br>usable lateral shift (front, all sampled times): 2.5 m left / 3 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene13_129e38d8_f140_189_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene13_129e38d8_f140_189_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene13_129e38d8_f140_189_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene14_8c73bd14_f080_129_gt_vs_render_6cam.mp4"><img src="media/gallery/scene14_8c73bd14_f080_129_front_gt_vs_render.gif" width="100%" alt="8c73bd14_f080_129 ground truth over render"></a><br><b>Scene 14</b> · <code>8c73bd14_f080_129</code><br>19 dynamic actors · daylight · train split<br>test PSNR 25.02 · SSIM 0.801 · LPIPS 0.129<br>usable lateral shift (front, all sampled times): 2 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene14_8c73bd14_f080_129_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene14_8c73bd14_f080_129_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene14_8c73bd14_f080_129_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene15_714e42ee_f350_399_gt_vs_render_6cam.mp4"><img src="media/gallery/scene15_714e42ee_f350_399_front_gt_vs_render.gif" width="100%" alt="714e42ee_f350_399 ground truth over render"></a><br><b>Scene 15</b> · <code>714e42ee_f350_399</code><br>22 dynamic actors · daylight · train split<br>test PSNR 24.76 · SSIM 0.796 · LPIPS 0.151<br>usable lateral shift (front, all sampled times): 2.5 m left / 3 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene15_714e42ee_f350_399_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene15_714e42ee_f350_399_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene15_714e42ee_f350_399_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene16_7c9c73da_f130_179_gt_vs_render_6cam.mp4"><img src="media/gallery/scene16_7c9c73da_f130_179_front_gt_vs_render.gif" width="100%" alt="7c9c73da_f130_179 ground truth over render"></a><br><b>Scene 16</b> · <code>7c9c73da_f130_179</code><br>0 dynamic actors · daylight · train split<br>test PSNR 25.59 · SSIM 0.869 · LPIPS 0.102<br>usable lateral shift (front, all sampled times): 3 m left / 2.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene16_7c9c73da_f130_179_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene16_7c9c73da_f130_179_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene16_7c9c73da_f130_179_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene17_0a91c894_f500_549_gt_vs_render_6cam.mp4"><img src="media/gallery/scene17_0a91c894_f500_549_front_gt_vs_render.gif" width="100%" alt="0a91c894_f500_549 ground truth over render"></a><br><b>Scene 17</b> · <code>0a91c894_f500_549</code><br>3 dynamic actors · daylight · train split<br>test PSNR 25.10 · SSIM 0.867 · LPIPS 0.082<br>usable lateral shift (front, all sampled times): 1.5 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene17_0a91c894_f500_549_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene17_0a91c894_f500_549_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene17_0a91c894_f500_549_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene18_efbc5ca2_f140_189_gt_vs_render_6cam.mp4"><img src="media/gallery/scene18_efbc5ca2_f140_189_front_gt_vs_render.gif" width="100%" alt="efbc5ca2_f140_189 ground truth over render"></a><br><b>Scene 18</b> · <code>efbc5ca2_f140_189</code><br>7 dynamic actors · daylight · train split<br>test PSNR 24.57 · SSIM 0.825 · LPIPS 0.136<br>usable lateral shift (front, all sampled times): 2 m left / 3 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene18_efbc5ca2_f140_189_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene18_efbc5ca2_f140_189_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene18_efbc5ca2_f140_189_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene19_fe9a7691_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene19_fe9a7691_f000_049_front_gt_vs_render.gif" width="100%" alt="fe9a7691_f000_049 ground truth over render"></a><br><b>Scene 19</b> · <code>fe9a7691_f000_049</code><br>1 dynamic actors · night / low light · train split<br>test PSNR 31.57 · SSIM 0.912 · LPIPS 0.138<br>usable lateral shift (front, all sampled times): 2.5 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene19_fe9a7691_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene19_fe9a7691_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene19_fe9a7691_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene20_dcb9022b_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene20_dcb9022b_f000_049_front_gt_vs_render.gif" width="100%" alt="dcb9022b_f000_049 ground truth over render"></a><br><b>Scene 20</b> · <code>dcb9022b_f000_049</code><br>6 dynamic actors · night / low light · train split<br>test PSNR 26.33 · SSIM 0.841 · LPIPS 0.138<br>usable lateral shift (front, all sampled times): 1 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene20_dcb9022b_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene20_dcb9022b_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene20_dcb9022b_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene21_6cca7ef2_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene21_6cca7ef2_f000_049_front_gt_vs_render.gif" width="100%" alt="6cca7ef2_f000_049 ground truth over render"></a><br><b>Scene 21</b> · <code>6cca7ef2_f000_049</code><br>0 dynamic actors · night / low light · train split<br>test PSNR 33.48 · SSIM 0.913 · LPIPS 0.127<br>usable lateral shift (front, all sampled times): 1 m left / 1 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene21_6cca7ef2_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene21_6cca7ef2_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene21_6cca7ef2_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene22_ae7727db_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene22_ae7727db_f000_049_front_gt_vs_render.gif" width="100%" alt="ae7727db_f000_049 ground truth over render"></a><br><b>Scene 22</b> · <code>ae7727db_f000_049</code><br>0 dynamic actors · night / low light · train split<br>test PSNR 34.18 · SSIM 0.917 · LPIPS 0.120<br>usable lateral shift (front, all sampled times): 1.5 m left / 1 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene22_ae7727db_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene22_ae7727db_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene22_ae7727db_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene23_bd362c34_f190_239_gt_vs_render_6cam.mp4"><img src="media/gallery/scene23_bd362c34_f190_239_front_gt_vs_render.gif" width="100%" alt="bd362c34_f190_239 ground truth over render"></a><br><b>Scene 23</b> · <code>bd362c34_f190_239</code><br>1 dynamic actors · night / low light · train split<br>test PSNR 29.51 · SSIM 0.873 · LPIPS 0.136<br>usable lateral shift (front, all sampled times): 0.5 m left / 0.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene23_bd362c34_f190_239_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene23_bd362c34_f190_239_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene23_bd362c34_f190_239_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene24_5aaa3555_f080_129_gt_vs_render_6cam.mp4"><img src="media/gallery/scene24_5aaa3555_f080_129_front_gt_vs_render.gif" width="100%" alt="5aaa3555_f080_129 ground truth over render"></a><br><b>Scene 24</b> · <code>5aaa3555_f080_129</code><br>9 dynamic actors · night / low light · val split<br>test PSNR 24.92 · SSIM 0.819 · LPIPS 0.148<br>usable lateral shift (front, all sampled times): 3 m left / 1.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene24_5aaa3555_f080_129_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene24_5aaa3555_f080_129_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene24_5aaa3555_f080_129_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
<tr>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene25_d0270ccd_f000_049_gt_vs_render_6cam.mp4"><img src="media/gallery/scene25_d0270ccd_f000_049_front_gt_vs_render.gif" width="100%" alt="d0270ccd_f000_049 ground truth over render"></a><br><b>Scene 25</b> · <code>d0270ccd_f000_049</code><br>37 dynamic actors · daylight · train split<br>test PSNR 26.36 · SSIM 0.858 · LPIPS 0.111<br>usable lateral shift (front, all sampled times): 0 m left / 0.5 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene25_d0270ccd_f000_049_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene25_d0270ccd_f000_049_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene25_d0270ccd_f000_049_lateral_front_0-3m.jpg">0–3 m strip</a></td>
<td align="center" valign="top" width="33%"><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene26_13bc569c_f050_099_gt_vs_render_6cam.mp4"><img src="media/gallery/scene26_13bc569c_f050_099_front_gt_vs_render.gif" width="100%" alt="13bc569c_f050_099 ground truth over render"></a><br><b>Scene 26</b> · <code>13bc569c_f050_099</code><br>22 dynamic actors · daylight · train split<br>test PSNR 22.57 · SSIM 0.839 · LPIPS 0.124<br>usable lateral shift (front, all sampled times): 4 m left / 2 m right<br><a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene26_13bc569c_f050_099_gt_vs_render_6cam.mp4">6-camera video</a> · <a href="https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene26_13bc569c_f050_099_lateral_sweep_front.mp4">lateral sweep</a> · <a href="media/lateral/scene26_13bc569c_f050_099_lateral_front_0-3m.jpg">0–3 m strip</a></td>
</tr>
</table>
<!-- END GALLERY -->

Scenes 01–03 use the original actor-extraction settings. Scenes 04–26 come from a
stratified sample of the whole KITScenes train/val library. They cover scenes
accepted by the original extraction, scenes recovered by the improved extraction,
re-windowed recordings and, for comparison, night and heavy-traffic scenes that
are not recommended for driving.

## Novel-View Rendering and Lateral-Shift Robustness

SplatPilot renders viewpoints away from the recorded trajectory, for example
when you drive into another lane. Quality then depends on how much of the scene
the recording vehicle saw from its single pass and on the scene geometry. We
measured, for every scene, how far the ego vehicle can shift sideways before the
renders become unacceptable.

<table><tr>
<td width="50%"><img src="media/lateral/scene06_cae6cee2_f000_049_lateral_front_0-3m.jpg" width="100%" alt="Scene 06 lateral strip"><br><sub><b>Scene 06</b>, open intersection: acceptable up to ±3 m and beyond.</sub></td>
<td width="50%"><img src="media/lateral/scene04_88eb87cc_f000_049_lateral_front_0-3m.jpg" width="100%" alt="Scene 04 lateral strip"><br><sub><b>Scene 04</b>, dense street with parked cars: fails beyond 0.5–1 m.</sub></td>
</tr></table>

<sub>Top rows: 0, 1, 2, 3 m to the right. Bottom rows: 0, 1, 2, 3 m to the left.
Front camera, same scene time. Each label is the automatic verdict for that exact render.</sub>

<table><tr>
<td width="50%"><img src="media/lateral_sweeps/scene06_cae6cee2_f000_049_lateral_sweep_front.gif" width="100%" alt="Scene 06 lateral sweep"></td>
<td width="50%"><img src="media/lateral_sweeps/scene04_88eb87cc_f000_049_lateral_sweep_front.gif" width="100%" alt="Scene 04 lateral sweep"></td>
</tr></table>

<sub>Lateral sweeps with the scene time fixed: the ego vehicle slides 0 → +6 → 0 → −6 → 0 m, so all changes come from the viewpoint.</sub>

**Method.** No ground truth exists for shifted viewpoints, so PSNR, SSIM and
LPIPS are **not** used there. Each shifted render is checked with no-reference
and geometric diagnostics:

- consistency with the on-path render after re-projection through the rendered depth (≥ 24 dB);
- sharpness relative to the on-path render (0.6–1.3);
- unreconstructed pixels (≤ 1 %);
- where trustworthy, depth error against the scene's static LiDAR.

Sampling is the same everywhere: three timestamps per scene (10 / 50 / 90 % of
the clip), all six cameras, shifts up to ±6 m. The rule was fixed before the
results were reviewed. **Strict** is the largest shift acceptable, together with
every smaller one, at all sampled times. **Typical** is the median over the
sampled times. Full method, per-camera and per-time results:
[docs/lateral-shift-evaluation.md](docs/lateral-shift-evaluation.md).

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

¹ The recorded front view of Scene 03 already exceeds the hole threshold (masked
recording-vehicle region), so the rule rejects every shift there. See the
evaluation document.

**What this means**

- About **±1.5 m (half a lane)** is acceptable at all sampled times in 13 of the
  20 daylight scenes, and ±1 m in 15 of 20. Open intersections and multi-lane
  roads tolerate 3–6 m. Dense streets with parked cars close to the lane fail
  at 0.5–1 m. There is no universal limit, and the tested maximum (6 m) is not
  a usable maximum.
- **Left and right differ by scene**: 11 scenes tolerate more to the left, 8
  more to the right and 7 are symmetric. The side with nearby parked cars or
  façades fails first.
- **The limit changes along the clip.** In 22 of 26 scenes the three sampled
  times differ by 2 m or more, so use the strict value for planning.
- **Typical failure modes**:
  - floaters and speckle;
  - inconsistent geometry (stretched façades, misaligned road markings);
  - near-field road smear;
  - renders from inside parked cars or trees once the shifted camera enters
    geometry. There is no collision check.
- The automatic rule can rate visible near-field smear as acceptable. Look at
  the strips and sweeps before relying on a scene for a specific manoeuvre.

## Architecture

```text
 KITScenes recording (6 cameras, LiDAR, poses, SeamSeg instances)
        │
        ▼
 Scene preparation      images ↓8 · SegFormer semantics · actor extraction (SeamSeg + LiDAR)
        │               · static and ground LiDAR clouds · recording-vehicle PCA
        ▼
 HUGSIM + EMD training  ground Gaussians (30K) → static Gaussians + one EMD actor model
        │               per vehicle (30K), recording vehicle masked out, resumable checkpoints
        ▼
 Renderer asset         manifest · static/ground Gaussians · dynamic_<i>.pth · camera rig
        │               · recorded frames and actor poses · ego PCA      (portable, 0.25–1 GB)
        ▼
 WorldRenderer          render(timestamp, camera pose, intrinsics, actor_poses)
        │               → gsplat rasterization + recording-vehicle composite
        ▼
 Clients                web simulator (WASD, views, telemetry) · desktop drive · render-video
                        · actor counterfactuals · lateral-shift evaluation · your code
        ▲
        └── keys → vehicle kinematics + scene clock → new ego pose / actor poses → next render
```

Details: [docs/architecture.md](docs/architecture.md).

## Installation

Linux, NVIDIA GPU, Python 3.11, PyTorch 2.4.1 with CUDA 12.4 (validated on an A40).

```bash
git clone https://github.com/CodeName-Detective/SplatPilot.git && cd SplatPilot
uv venv --seed --python 3.11 .venv && source .venv/bin/activate      # or conda
export CUDA_HOME=/usr/local/cuda-12.4 TORCH_CUDA_ARCH_LIST="8.6" CC=gcc-11 CXX=g++-11
bash scripts/install_cuda_dependencies.sh     # PyTorch, HUGSIM's gsplat fork, tiny-cuda-nn, simple-knn (pinned)
python -m pip install -e ".[web,test,kitscenes]"
python -m pytest -q tests/unit
```

The renderer needs **HUGSIM's fork of gsplat**, not upstream gsplat. The script
installs it. See [docs/installation.md](docs/installation.md) for details and
[docs/troubleshooting.md](docs/troubleshooting.md) for common problems.

## Quick Start

```bash
splatpilot inspect  RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset          # validate an asset
splatpilot render-video --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset --output scene.mp4
splatpilot web --gpu 0 --view cockpit                                              # then open http://127.0.0.1:8765
```

```python
from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest
from splatpilot.runtime import WorldRenderer

asset = RendererAsset.load("RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset")
renderer = WorldRenderer.from_asset(asset)
t = asset.timestamps[0]
rgb = renderer.render(RenderRequest(timestamp=t, camera_name="front_camera")).rgb   # recorded camera pose
```

Three end-to-end workflows (use an existing asset, reconstruct a new scene,
manipulate actors): [docs/quickstart.md](docs/quickstart.md).

## Interactive Driving

```bash
splatpilot web --gpu 0 --view cockpit       # assets: ./RENDERER_BUILDS, $SPLATPILOT_ASSET_ROOTS or --asset-root
ssh -N -L 8765:127.0.0.1:8765 <user>@<gpu-server>   # from your computer, if the GPU is remote
```

Open <http://127.0.0.1:8765/>, choose a scene, press **Load** and wait for the
first frame (status *ready*). Then:

| Key | Action |
|---|---|
| `W` / `S` | accelerate / brake and reverse |
| `A` / `D` | steer |
| `1`–`6`, `9`, `0` | single camera · front + strip · all six |
| `Space` | pause / resume |
| `R` | back to the recorded start (waits for a key) |

The recorded actors keep driving on the scene clock while you move the ego
vehicle. There is no collision handling. Full guide, options and HTTP/WebSocket
API: [docs/interactive-driving.md](docs/interactive-driving.md).

## Reconstructing Your Own Scene

```bash
export KITSCENES_ROOT=/data/kitscenes        # KITScenes-Multimodal, downloaded by you
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 \
    --actor-extraction-config improved --gpu 0 --dry-run      # show the stage plan
splatpilot build --dataset kitscenes --scene <sequence_id>_f000_049 \
    --actor-extraction-config improved --gpu 0
```

The stages are prepare → recording-vehicle PCA → ground (30K) → HUGSIM+EMD world
(30K, checkpoints at 7K/15K/30K) → export. Builds resume from the last valid
checkpoint and never overwrite valid state. Test-view metrics are written to
`intermediate/world/results.json`. Median cost on an A40 is 1.5 h per scene. See
[docs/reconstruction.md](docs/reconstruction.md) and
[docs/scene-assets.md](docs/scene-assets.md).

## Project Structure

```text
SplatPilot/
├── splatpilot/
│   ├── core/            backend-independent types (RenderRequest, actor overrides)
│   ├── assets/          renderer-asset manifest, loader, validation, packaging
│   ├── runtime/         WorldRenderer, camera rig, recording-vehicle PCA layer
│   ├── backends/hugsim/ HUGSIM+EMD: inference runtime, native/ training code, training/ config + export
│   ├── datasets/        dataset-plugin interface; kitscenes/ conversion, semantics, actor extraction, ego masks
│   ├── build/           resumable SceneBuilder and the build CLI
│   ├── interactive/     vehicle kinematics, scene clock, desktop client
│   ├── web/             SplatPilot Interactive Driving Simulator (FastAPI server + browser client)
│   ├── evaluation/      lateral-shift diagnostics
│   └── configs/         training defaults, actor-extraction presets
├── scripts/             build, render, drive, web, evaluation, counterfactual and sweep entry points
├── tests/unit/          CPU-only test suite;  tests/gpu/  opt-in GPU checks
├── docs/                installation, quickstart, reconstruction, assets, driving, actors, evaluation, architecture
├── media/               README media (GIF previews, stills, lateral strips) + manifest.json
└── third_party/licenses/ upstream license texts (see NOTICE)
```

## Requirements and Performance

| | Validated |
|---|---|
| OS / GPU | Linux (Ubuntu), NVIDIA A40 48 GB |
| Software | Python 3.11.10, PyTorch 2.4.1 + CUDA 12.4, GCC 11 for the extensions |
| GPU memory | about 2–3 GB to render a scene (more with six cameras); 7.2 GB peak to train a 6-actor scene |
| Disk | renderer asset 0.25–1 GB; training state about 7 GB per scene (3.1–3.9 GB after deleting the 7K/15K checkpoints) |

Measured frame rates of the web simulator on one A40 (other GPUs on the host
busy with unrelated jobs). Stream FPS is what the browser receives:

| Scene | Dynamic actors | Front camera | Front + strip | All six cameras |
|---|---|---|---|---|
| Scene 01 `c34c778f` | 5 | 19.7 FPS (44 ms render) | 7.4 FPS | 3.4 FPS (284 ms render) |
| Scene 06 `cae6cee2` | 20 | 9.2 FPS (100 ms render) | 3.7 FPS | 1.9 FPS (603 ms render) |

Render time grows with the number of dynamic actors, because each actor is its own model.

Reconstruction on one A40: median 1.5 h per scene (0.9 h with no actors to 3.9 h
with 37 actors), measured over 17 uninterrupted builds.

## Known Limitations

- **Single-pass coverage.** Each scene is reconstructed from one 5 s drive.
  Quality is high along that path and degrades with lateral distance (see the
  robustness section). Leaving the reconstructed area entirely gives noise and
  empty space
  ([video](https://github.com/CodeName-Detective/SplatPilot/releases/download/v0.1.0/splatpilot_scene06_cae6cee2_f000_049_leaving_reconstructed_area.mp4)).
- **No physics or collisions.** The ego vehicle and actors pass through each
  other and through scenery. Kinematics are planar.
- **Actors.**
  - Actors are seen only from the sides the cameras saw.
  - Moved actors keep their recorded shading.
  - Vehicles the extraction missed are absorbed into the static world and smear.
  - Pedestrians and cyclists are not separate actors.
  - The extraction depends on the dataset's SeamSeg predictions.
- **Short scenes.** Scenes are 50 frames. The scene clock loops, clamps or stops at the end.
- **Night scenes** reconstruct poorly (soft renders) and **near-stationary
  recordings** (little ego motion) give almost no parallax.
- **Rendering speed** is interactive but not real-time for six cameras in
  scenes with many actors.
- **One dataset.** Only KITScenes has a dataset plugin.
- **Experimental code paths.** These are not used for any published result:
  - the physical actor layer (`--experimental-physical-actors`);
  - the in-repository SeamSeg producer (`--seamseg-source generate`).

## Example Scene Asset

No pre-built scene assets are attached to v0.1.0. They are fitted to KITScenes
images and LiDAR, and the KITScenes terms do not explicitly address the
redistribution of trained scene representations. To use SplatPilot, build
assets from KITScenes data you obtained yourself (see
[Reconstructing Your Own Scene](#reconstructing-your-own-scene)) and register
them as described in [docs/scene-assets.md](docs/scene-assets.md).

## Acknowledgments and Citations

SplatPilot builds directly on:

- **HUGSIM**: Zhou et al., *HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving*, arXiv:2412.01718, 2024. <https://github.com/hyzhou404/HUGSIM> (MIT).
- **EMD**: Wei et al., *EMD: Explicit Motion Modeling for High-Quality Street Gaussian Splatting*, ICCV 2025. <https://github.com/qingpowuwu/emd> (Apache-2.0).
- **3D Gaussian Splatting**: Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, ACM TOG 42(4), 2023. <https://github.com/graphdeco-inria/gaussian-splatting>.
- **gsplat** (HUGSIM fork) and **tiny-cuda-nn** for rasterization and neural fields.
- **SeamSeg** (Porzi et al., CVPR 2019) and **SegFormer** (Xie et al., 2021) for instance and semantic segmentation.
- **KITScenes**: Schwarzkopf et al., *The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset*, arXiv:2606.02956, 2026. <https://kitscenes.com>.

```bibtex
@article{zhou2024hugsim,
  title   = {HUGSIM: A Real-Time, Photo-Realistic and Closed-Loop Simulator for Autonomous Driving},
  author  = {Zhou, Hongyu and Lin, Longzhong and Wang, Jiabao and Lu, Yichong and Bai, Dongfeng and Liu, Bingbing and Wang, Yue and Geiger, Andreas and Liao, Yiyi},
  journal = {arXiv preprint arXiv:2412.01718},
  year    = {2024}
}
@inproceedings{wei2025emd,
  title     = {EMD: Explicit Motion Modeling for High-Quality Street Gaussian Splatting},
  author    = {Wei, Xiaobao and Wuwu, Qingpo and Zhao, Zhongyu and Wu, Zhuangzhe and Huang, Nan and Lu, Ming and Ma, Ningning and Zhang, Shanghang},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2025}
}
@article{kerbl3Dgaussians,
  title   = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
  author  = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
  journal = {ACM Transactions on Graphics},
  volume  = {42},
  number  = {4},
  year    = {2023}
}
@misc{schwarzkopf2026kitscenes,
  title         = {The Road Ahead in Autonomous Driving: The KITScenes Multimodal Dataset},
  author        = {Richard Schwarzkopf and Fabian Immel and Alexander Blumberg and Jonas Merkert and Nils Rack and Kaiwen Wang and Fabian Konstantinidis and Julian Truetsch and Carlos Fernandez and Annika B{\"a}tz and Kevin R{\"o}sch and Marlon Steiner and Willi Poh and Yinzhe Shen and Royden Wagner and Felix Hauser and Dominik Strutz and Jaime Villa and Gleb Stepanov and Holger Caesar and {\"O}mer {\c{S}}ahin Ta{\c{s}} and Frank Bieder and Jan-Hendrik Pauls and Christoph Stiller},
  year          = {2026},
  eprint        = {2606.02956},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

To cite SplatPilot itself, use [CITATION.cff](CITATION.cff).

## License

- **Code**: MIT ([LICENSE](LICENSE)) for SplatPilot's own code and the
  HUGSIM-derived code, **except**:
  - the files with the Inria header, which are under the Gaussian-Splatting
    License and **non-commercial** (they are used by the training backend; the
    runtime renderer and the simulator do not import them);
  - the EMD-derived code, which is under Apache-2.0;
  - the SeamSeg port, which is under BSD-3-Clause.

  The full list and the upstream license texts are in [NOTICE](NOTICE) and
  [third_party/licenses/](third_party/licenses/).
- **Media and scene data**: everything in `media/`, the release videos and the
  canonical ego masks is derived from **KITScenes** and licensed **CC BY-NC 4.0**,
  with the KITScenes terms (<https://kitscenes.com>). Faces and licence plates
  were anonymized by the dataset providers. Removal requests:
  info@mrt.kit.edu.
- **Not included**: the KITScenes data itself, the SegFormer weights (NVIDIA
  research license, downloaded on first use) and the SeamSeg weights
  (CC BY-NC-SA 4.0, user-supplied).
