#!/usr/bin/env python3
"""Sweep the ego vehicle sideways at a FIXED scene time and render one camera: 0 -> +max -> 0 -> -max -> 0 metres.

Scene time, actor poses, camera intrinsics and camera orientation stay fixed, so every change between frames comes from
the viewpoint change alone.  The shift is along the ego vehicle's own lateral axis (+X right in the CameraRig vehicle
frame).  With ``--evaluation <scene_id>.json`` from scripts/evaluate_lateral_shift.py, each frame also shows the
evaluated usable limits for this camera at the nearest evaluated timestamp, and the shift readout turns orange beyond
them.  The overlay reports the evaluation; it does not re-judge the image.

Example:
  python scripts/render_lateral_sweep.py --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
      --max-offset 6 --output lateral_sweep.mp4 [--evaluation eval/lateral/<scene_id>.json]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np


def sweep_offsets(max_offset: float, step: float) -> list[float]:
    up = list(np.arange(0.0, max_offset + 1e-9, step))
    path = up + up[-2::-1] + [-x for x in up[1:]] + [-x for x in up[-2::-1]]
    return [round(float(x), 3) for x in path]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asset", required=True)
    parser.add_argument("--camera", default="front_camera")
    parser.add_argument("--timestamp", type=float, help="scene time in seconds (default: the middle sampled time of --evaluation, else the middle of the clip)")
    parser.add_argument("--max-offset", type=float, default=6.0)
    parser.add_argument("--step", type=float, default=0.25)
    parser.add_argument("--evaluation", type=Path, help="lateral-shift evaluation JSON of the same scene (optional)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=12.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import cv2

    from splatpilot.assets import RendererAsset
    from splatpilot.core.types import RenderRequest
    from splatpilot.runtime import WorldRenderer

    asset = RendererAsset.load(args.asset)
    renderer = WorldRenderer.from_asset(asset, device=args.device)
    rig = asset.camera_rig
    times = list(asset.timestamps)
    data = json.loads(args.evaluation.read_text()) if args.evaluation else None
    if args.timestamp is not None:
        wanted = args.timestamp
    elif data is not None:
        wanted = data["timestamps"][len(data["timestamps"]) // 2]   # the evaluation's middle sampled time
    else:
        wanted = times[len(times) // 2]
    t = min(times, key=lambda v: abs(v - wanted))
    limits = None
    if data is not None:
        t_eval = min(data["timestamps"], key=lambda v: abs(v - t))
        index = data["timestamps"].index(t_eval)
        cam = data["limits"].get(args.camera)
        if cam:
            limits = (cam["left_m"]["per_timestamp"][index], cam["right_m"]["per_timestamp"][index], t_eval)
    base = rig.recorded_world_from_ego(asset.frames, t)
    frame = asset.recorded_frame(args.camera, t)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name(args.output.stem + "_raw.mp4")
    writer = None
    for offset in sweep_offsets(args.max_offset, args.step):
        shift = np.eye(4)
        shift[0, 3] = offset
        result = renderer.render(RenderRequest(
            timestamp=t, camera_name=args.camera, world_from_camera=rig.world_from_camera(base @ shift, args.camera),
            camera_intrinsics=frame.intrinsics, width=frame.width, height=frame.height,
        ))
        image = cv2.cvtColor((result.rgb.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8),
                             cv2.COLOR_RGB2BGR)
        side = "right" if offset > 0 else "left" if offset < 0 else "recorded path"
        colour = (255, 255, 255)
        lines = [f"{asset.manifest.dataset.scene_id[:8]}  {args.camera}  scene time fixed at t={t:.1f}s",
                 f"lateral shift {offset:+.2f} m ({side})"]
        if limits is not None:
            left, right, t_eval = limits
            within = (-left - 1e-9) <= offset <= (right + 1e-9)
            colour = (120, 230, 120) if within else (60, 160, 255)
            lines.append(f"evaluated usable range at t={t_eval:.1f}s: {left:g} m left / {right:g} m right")
        bar = 20 * len(lines) + 8
        cv2.rectangle(image, (0, 0), (image.shape[1], bar), (0, 0, 0), -1)
        for i, text in enumerate(lines):
            cv2.putText(image, text, (8, 19 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        colour if i == 1 else (255, 255, 255), 1, cv2.LINE_AA)
        if writer is None:
            writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (image.shape[1], image.shape[0]))
            if not writer.isOpened():
                raise RuntimeError(f"cannot open video writer for {raw}")
        writer.write(image)
    writer.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        "-map_metadata", "-1", "-movflags", "+faststart", str(args.output)], check=True)
        raw.unlink()
    else:
        raw.replace(args.output)
    print(f"wrote {args.output} (t={t:.2f}s, shifts ±{args.max_offset:g} m in {args.step:g} m steps)")


if __name__ == "__main__":
    main()
