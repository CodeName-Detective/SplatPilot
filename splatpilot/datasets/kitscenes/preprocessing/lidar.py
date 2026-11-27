"""Static non-ground LiDAR point cloud (validated ``build_lidar_cloud.py``).

For every selected timestep the ``lidar_top`` scan is moved from the base
frame into the raw world, dynamic points are cut out (union of the exact
measured SeamSeg clusters, the measured inventory boxes and the bounded
interpolated boxes, boxes with a 0.15 m margin; see ``removal.py``), points
are normalized into the HUGSIM world, colored from the best
viewing converted camera, and only points whose semantic label is neither
road (0) nor sidewalk (1) are kept.  A fixed-seed subsample of about
``total // timesteps`` points per frame is written to ``points3d.ply``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .actors import removal_boxes_by_frame
from .metadata import group_frames_by_raw_index
from .projection import assign_best_view
from .raw import RawScene, store_ply
from .removal import accumulate, dynamic_removal_mask, empty_breakdown

DEFAULT_TOTAL_POINTS = 1_500_000
DEFAULT_SEED = 0


def build_static_point_cloud(
    raw: RawScene,
    scene_root: str | Path,
    meta: dict,
    instances: dict,
    *,
    total: int = DEFAULT_TOTAL_POINTS,
    seed: int = DEFAULT_SEED,
    output_name: str = "points3d.ply",
    progress: Callable[[str], None] | None = None,
    cluster_rows: dict[int, np.ndarray] | None = None,
    semantic_rows: dict[int, np.ndarray] | None = None,
) -> dict:
    """``cluster_rows`` / ``semantic_rows`` map a raw frame to the LiDAR rows of its measured dynamic clusters and of
    its six-camera SegFormer vehicle clusters (optional removal-only layers)."""
    scene_root = Path(scene_root)
    frame_entries = group_frames_by_raw_index(meta["frames"])
    raw_frames = sorted(frame_entries)
    if raw_frames[0] != raw.frame_indices[0]:
        raise RuntimeError("metadata frames do not start at the selected raw frame")
    T_world_to_hugsim = raw.world_to_hugsim()
    boxes = removal_boxes_by_frame(instances, raw_frames)
    rng = np.random.default_rng(seed)
    sample_per_frame = max(1, total // len(raw_frames))

    output_points, output_colors = [], []
    stats = {
        "raw": 0, "dynamic_removed": 0, "not_visible": 0, "ground_removed": 0,
        "retained_before_sample": 0, "sampled": 0, "removal": empty_breakdown(),
    }
    for raw_index in raw_frames:
        # base-frame scan: the lidar_top extrinsic is applied explicitly (identity in validated Scene 1)
        xyz_base = raw.lidar_points_base(raw_index).astype(np.float32)
        stats["raw"] += len(xyz_base)
        T_ego_world = raw.ego_pose(raw_index)
        xyz_world = (T_ego_world[:3, :3] @ xyz_base.T).T + T_ego_world[:3, 3]

        removed, breakdown = dynamic_removal_mask(
            xyz_world, boxes[raw_index], None if cluster_rows is None else cluster_rows.get(raw_index),
            None if semantic_rows is None else semantic_rows.get(raw_index),
        )
        accumulate(stats["removal"], breakdown)
        keep = ~removed
        stats["dynamic_removed"] += int(removed.sum())
        xyz_world = xyz_world[keep]
        xyz_h = (T_world_to_hugsim[:3, :3] @ xyz_world.T).T + T_world_to_hugsim[:3, 3]

        best_color, best_semantic, seen = assign_best_view(xyz_h, frame_entries[raw_index], scene_root)
        stats["not_visible"] += int((~seen).sum())
        # HUGSIM points3d.ply excludes semantic 0 (road) and 1 (sidewalk); those
        # are reserved for the separate ground model.
        static_non_ground = seen & (best_semantic > 1) & (best_semantic < 19)
        stats["ground_removed"] += int((seen & (best_semantic <= 1)).sum())
        xyz_keep = xyz_h[static_non_ground]
        rgb_keep = best_color[static_non_ground]
        stats["retained_before_sample"] += len(xyz_keep)
        if len(xyz_keep) > sample_per_frame:
            choice = rng.choice(len(xyz_keep), size=sample_per_frame, replace=False)
            xyz_keep = xyz_keep[choice]
            rgb_keep = rgb_keep[choice]
        output_points.append(xyz_keep.astype(np.float32))
        output_colors.append(rgb_keep.astype(np.uint8))
        stats["sampled"] += len(xyz_keep)
        if progress is not None:
            progress(f"lidar frame {raw_index}: {len(xyz_keep)} points")

    xyz = np.concatenate(output_points, axis=0)
    rgb = np.concatenate(output_colors, axis=0)
    if len(xyz) == 0:
        raise RuntimeError("static point cloud is empty; check semantics and camera projection")
    output_path = scene_root / output_name
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    store_ply(temporary, xyz, rgb)
    temporary.replace(output_path)
    stats["output_points"] = int(len(xyz))
    stats["xyz_min"] = xyz.min(axis=0).tolist()
    stats["xyz_max"] = xyz.max(axis=0).tolist()
    return stats
