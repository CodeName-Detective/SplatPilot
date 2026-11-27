#!/usr/bin/env python3
"""Opt-in GPU check for scene-time actor motion and generic override precedence."""

from __future__ import annotations

import argparse
import numpy as np

from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest
from splatpilot.runtime import WorldRenderer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("asset")
    parser.add_argument("--actor", default="2")
    args = parser.parse_args()
    asset = RendererAsset.load(args.asset)
    renderer = WorldRenderer.from_asset(asset)
    frame = min((item for item in asset.frames if item.camera_name == "front_camera"), key=lambda item: item.timestamp)
    common = dict(
        timestamp=frame.timestamp, camera_name=frame.camera_name,
        world_from_camera=frame.world_from_camera, camera_intrinsics=frame.intrinsics,
        width=frame.width, height=frame.height,
    )
    recorded = renderer.render(RenderRequest(**common)).rgb
    pose = np.asarray(asset.recorded_actor_poses(frame.timestamp)[args.actor]).copy()
    pose[0, 3] += 2.0
    overridden = renderer.render(RenderRequest(actor_poses={args.actor: pose}, **common)).rgb
    difference = (recorded - overridden).abs()
    start, end = asset.timestamps[0], asset.timestamps[min(10, len(asset.timestamps) - 1)]
    first = np.asarray(asset.recorded_actor_poses(start)[args.actor])[:3, 3]
    second = np.asarray(asset.recorded_actor_poses(end)[args.actor])[:3, 3]
    print(f"actor={args.actor} trajectory_displacement={np.linalg.norm(second - first):.6f}")
    print(f"override_max_abs_diff={difference.max().item():.9g} changed_values={int((difference != 0).sum().item())}")


if __name__ == "__main__":
    main()
