"""Ground point cloud and ``ground_param.pkl`` (validated ``build_ground_cloud.py``).

Real road/sidewalk (semantic 0/1) LiDAR points are collected per timestep in
the HUGSIM world.  A single front-camera height is fitted by least squares
(``y = a*x + b*z + c`` in the synchronized front-camera frame, using points
3-30 m ahead, within 8 m laterally and 0.2-5 m below the camera, at most
5000 samples per frame); every timestep's ground points are then flattened to
exactly that height in their own front-camera frame.  ``ground_param.pkl``
stores ``(front_camera_poses[N,4,4], height, high_level_commands)`` where the
commands follow HUGSIM's 20-step lateral forecast rule (0 right, 1 left, 2
forward, 2.5 m threshold).
"""

from __future__ import annotations

import os
import pickle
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
FORECAST_STEPS = 20
LATERAL_THRESHOLD = 2.5


def high_level_commands(front_cam_poses: np.ndarray) -> list[int]:
    commands: list[int] = []
    for i, cam_pose in enumerate(front_cam_poses):
        j = min(i + FORECAST_STEPS, len(front_cam_poses) - 1)
        forecast_in_current = np.linalg.inv(cam_pose) @ front_cam_poses[j]
        lateral = forecast_in_current[0, 3]
        if lateral > LATERAL_THRESHOLD:
            commands.append(0)
        elif lateral < -LATERAL_THRESHOLD:
            commands.append(1)
        else:
            commands.append(2)
    return commands


def build_ground(
    raw: RawScene,
    scene_root: str | Path,
    meta: dict,
    instances: dict,
    *,
    total: int = DEFAULT_TOTAL_POINTS,
    seed: int = DEFAULT_SEED,
    progress: Callable[[str], None] | None = None,
    cluster_rows: dict[int, np.ndarray] | None = None,
    semantic_rows: dict[int, np.ndarray] | None = None,
) -> dict:
    """``cluster_rows`` / ``semantic_rows`` map a raw frame to the LiDAR rows of its measured dynamic clusters and of
    its six-camera SegFormer vehicle clusters (optional removal-only layers)."""
    scene_root = Path(scene_root)
    rng = np.random.default_rng(seed)
    frame_entries = group_frames_by_raw_index(meta["frames"])
    raw_frames = sorted(frame_entries)
    if raw_frames[0] != raw.frame_indices[0]:
        raise RuntimeError("metadata frames do not start at the selected raw frame")
    T_world_to_hugsim = raw.world_to_hugsim()
    boxes = removal_boxes_by_frame(instances, raw_frames)
    sample_per_frame = max(1, total // len(raw_frames))

    ground_by_frame, color_by_frame, front_cam_poses, height_samples = [], [], [], []
    stats = {"raw": 0, "dynamic_removed": 0, "not_visible": 0, "ground_candidates": 0, "sampled": 0, "removal": empty_breakdown()}

    for raw_index in raw_frames:
        entries = frame_entries[raw_index]
        front_entries = [e for e in entries if Path(e["rgb_path"]).parent.name == "front_camera"]
        if len(front_entries) != 1:
            raise RuntimeError(f"Frame {raw_index}: expected one front camera")
        T_front_h = np.asarray(front_entries[0]["camtoworld"], dtype=np.float64)
        front_cam_poses.append(T_front_h)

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

        best_color, best_semantic, seen = assign_best_view(xyz_h, entries, scene_root)
        stats["not_visible"] += int((~seen).sum())
        ground_mask = seen & (best_semantic <= 1)
        ground_h = xyz_h[ground_mask]
        ground_rgb = best_color[ground_mask]
        stats["ground_candidates"] += len(ground_h)

        T_h_front = np.linalg.inv(T_front_h)
        ground_front = (T_h_front[:3, :3] @ ground_h.T).T + T_h_front[:3, 3]
        calibration_mask = (
            (ground_front[:, 2] > 3.0) & (ground_front[:, 2] < 30.0)
            & (np.abs(ground_front[:, 0]) < 8.0)
            & (ground_front[:, 1] > 0.2) & (ground_front[:, 1] < 5.0)
        )
        calibration_points = ground_front[calibration_mask]
        if len(calibration_points) > 5000:
            choice = rng.choice(len(calibration_points), size=5000, replace=False)
            calibration_points = calibration_points[choice]
        if len(calibration_points):
            height_samples.append(calibration_points)

        if len(ground_h) > sample_per_frame:
            choice = rng.choice(len(ground_h), size=sample_per_frame, replace=False)
            ground_h = ground_h[choice]
            ground_rgb = ground_rgb[choice]
        ground_by_frame.append(ground_h.astype(np.float64))
        color_by_frame.append(ground_rgb.astype(np.uint8))
        if progress is not None:
            progress(f"ground frame {raw_index}: {len(ground_h)} points")

    if not height_samples:
        raise RuntimeError("No suitable ground points for camera-height fit")
    calibration_points = np.concatenate(height_samples, axis=0)
    A = np.column_stack([
        calibration_points[:, 0], calibration_points[:, 2],
        np.ones(len(calibration_points), dtype=np.float64),
    ])
    y = calibration_points[:, 1]
    coeff, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    slope_x, slope_z, front_cam_height = coeff
    residual = y - A @ coeff
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    if not (0.5 < front_cam_height < 4.0):
        raise RuntimeError(f"Implausible front camera height: {front_cam_height:.4f} m")

    flattened_points, flattened_colors = [], []
    for points_h, colors, T_front_h in zip(ground_by_frame, color_by_frame, front_cam_poses):
        T_h_front = np.linalg.inv(T_front_h)
        local = (T_h_front[:3, :3] @ points_h.T).T + T_h_front[:3, 3]
        local[:, 1] = front_cam_height
        flattened = (T_front_h[:3, :3] @ local.T).T + T_front_h[:3, 3]
        flattened_points.append(flattened.astype(np.float32))
        flattened_colors.append(colors)
        stats["sampled"] += len(flattened)
    xyz = np.concatenate(flattened_points, axis=0)
    rgb = np.concatenate(flattened_colors, axis=0)
    if len(xyz) == 0:
        raise RuntimeError("ground point cloud is empty; check semantics and camera projection")

    ground_path = scene_root / "ground_points3d.ply"
    temporary = ground_path.with_name(f".{ground_path.name}.tmp")
    store_ply(temporary, xyz, rgb)
    temporary.replace(ground_path)

    front_cam_poses = np.stack(front_cam_poses, axis=0)
    commands = high_level_commands(front_cam_poses)
    ground_param_path = scene_root / "ground_param.pkl"
    temporary = ground_param_path.with_name(f".{ground_param_path.name}.tmp")
    with open(temporary, "wb") as handle:
        pickle.dump((front_cam_poses, float(front_cam_height), commands), handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, ground_param_path)

    unique, counts = np.unique(commands, return_counts=True)
    stats.update({
        "front_camera_height": float(front_cam_height),
        "plane": [float(slope_x), float(slope_z), float(front_cam_height)],
        "fit_rmse": rmse,
        "fit_samples": int(len(calibration_points)),
        "output_points": int(len(xyz)),
        "xyz_min": xyz.min(axis=0).tolist(),
        "xyz_max": xyz.max(axis=0).tolist(),
        "high_level_commands": {int(k): int(v) for k, v in zip(unique.tolist(), counts.tolist())},
    })
    return stats
