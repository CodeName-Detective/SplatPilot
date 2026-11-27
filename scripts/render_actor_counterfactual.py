#!/usr/bin/env python3
"""Render a dynamic actor on its recorded trajectory and on a counterfactual one, side by side.

The counterfactual pose is the recorded pose of the chosen actor composed with a translation along the actor's own
lateral axis (object-local +X), ramped in with a smoothstep so the actor drifts sideways instead of jumping.  The
override goes through the public ``RenderRequest.actor_poses`` interface: the learned actor Gaussians, its EMD motion
correction, the static world, the other actors and the camera are unchanged.  Nothing is duplicated, so the actor
leaves no copy at its recorded position.

Example:
  python scripts/render_actor_counterfactual.py --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset \
      --actor 2 --offset 2.0 --camera front_camera --output actor2_counterfactual.mp4
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def counterfactual_pose(recorded_pose, offset_m: float) -> np.ndarray:
    """Recorded world-from-actor pose shifted by ``offset_m`` along the actor's own lateral (+X) axis."""
    local = np.eye(4)
    local[0, 3] = offset_m
    return np.asarray(recorded_pose, dtype=np.float64) @ local


def _bgr(rgb) -> np.ndarray:
    import cv2

    image = (rgb.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _label(image: np.ndarray, text: str, colour=(255, 255, 255)) -> np.ndarray:
    import cv2

    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asset", required=True)
    parser.add_argument("--actor", required=True, help="actor id as listed by `splatpilot inspect`")
    parser.add_argument("--offset", type=float, default=2.0, help="lateral shift in metres (actor-local +X)")
    parser.add_argument("--ramp-fraction", type=float, default=0.5,
                        help="share of the clip over which the shift ramps in (0 = constant shift)")
    parser.add_argument("--camera", default="front_camera")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import cv2

    from splatpilot.assets import RendererAsset
    from splatpilot.core.types import RenderRequest
    from splatpilot.runtime import WorldRenderer

    asset = RendererAsset.load(args.asset)
    if args.actor not in asset.actor_ids:
        parser.error(f"unknown actor {args.actor!r}; this asset has {', '.join(asset.actor_ids) or 'no actors'}")
    renderer = WorldRenderer.from_asset(asset, device=args.device)
    times = sorted({f.timestamp for f in asset.frames if f.camera_name == args.camera})
    t0, t1 = times[0], times[-1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = args.output.with_name(args.output.stem + "_raw.mp4")
    writer = None
    changed = []
    for t in times:
        frame = asset.recorded_frame(args.camera, t)
        common = dict(timestamp=t, camera_name=args.camera, world_from_camera=frame.world_from_camera,
                      camera_intrinsics=frame.intrinsics, width=frame.width, height=frame.height)
        recorded = renderer.render(RenderRequest(**common)).rgb
        poses = asset.recorded_actor_poses(t)
        weight = 1.0 if args.ramp_fraction <= 0 else smoothstep((t - t0) / max(args.ramp_fraction * (t1 - t0), 1e-6))
        shift = args.offset * weight
        if args.actor in poses:
            override = {args.actor: counterfactual_pose(poses[args.actor], shift)}
            counter = renderer.render(RenderRequest(actor_poses=override, **common)).rgb
        else:
            counter = recorded
        changed.append(int(((recorded - counter).abs().amax(dim=0) > 1e-3).sum().item()))
        left = _label(_bgr(recorded), f"recorded trajectory | actor {args.actor} | t={t:.1f}s")
        right = _label(_bgr(counter), f"counterfactual | actor {args.actor} shifted {shift:+.2f} m (actor-local lateral)",
                       (120, 220, 255))
        image = np.hstack([left, right])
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
    print(f"wrote {args.output}: {len(times)} frames; pixels changed by the override per frame: "
          f"min {min(changed)}, max {max(changed)}")


if __name__ == "__main__":
    main()
