#!/usr/bin/env python3
"""Opt-in GPU check: every camera of the packaged rig renders from the recorded ego pose (not collected by the unit suite)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest
from splatpilot.runtime import WorldRenderer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", nargs="+", type=Path)
    args = parser.parse_args()
    for asset_path in args.assets:
        asset = RendererAsset.load(asset_path)
        renderer = WorldRenderer.from_asset(asset)
        rig = asset.camera_rig
        print(f"scene={asset.manifest.dataset.scene_id} ego_origin={rig.initial_world_from_ego[:3, 3].tolist()}")
        for camera_name in sorted(rig.ego_from_camera):
            frame = min(
                (item for item in asset.frames if item.camera_name == camera_name),
                key=lambda item: abs(item.timestamp - rig.initial_time),
            )
            common = dict(
                timestamp=rig.initial_time, camera_name=camera_name,
                camera_intrinsics=frame.intrinsics, width=frame.width, height=frame.height,
            )
            recorded = renderer.render(RenderRequest(world_from_camera=frame.world_from_camera, **common)).rgb
            composed_pose = rig.world_from_camera(rig.initial_world_from_ego, camera_name)
            composed = renderer.render(RenderRequest(world_from_camera=composed_pose, **common)).rgb
            difference = (recorded - composed).abs()
            print(
                f"  {camera_name}: max_abs_diff={difference.max().item():.9g} "
                f"changed_values={int((difference != 0).sum().item())}"
            )


if __name__ == "__main__":
    main()
