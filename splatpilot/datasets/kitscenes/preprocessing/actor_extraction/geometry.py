"""Rigid transforms, projections and the established world0 convention.

Established (numerically verified on all 897 historical observations)::

    center_world0 = inv(T_ego_world[0]) @ T_ego_world[frame] @ center_base
    R_world0_actor = inv(R_ego_world[0]) @ R_ego_world[frame] @ Rz(yaw_base)
    T_raw_world_actor = T_ego_world[0] @ T_world0_actor
"""

from __future__ import annotations

import numpy as np


def rotation_z(yaw: float) -> np.ndarray:
    cos, sin = np.cos(yaw), np.sin(yaw)
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def yaw_from_rotation(rotation: np.ndarray) -> float:
    return float(np.arctan2(rotation[1, 0], rotation[0, 0]))


def pose_from_center_yaw(center, yaw: float) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = rotation_z(float(yaw))
    pose[:3, 3] = np.asarray(center, dtype=np.float64)
    return pose


def world0_from_frame(T_ego_world_0: np.ndarray, T_ego_world_frame: np.ndarray) -> np.ndarray:
    """Transform taking base-frame coordinates at ``frame`` into the frame-0 base frame (world0)."""
    return np.linalg.inv(np.asarray(T_ego_world_0, dtype=np.float64)) @ np.asarray(T_ego_world_frame, dtype=np.float64)


def transform_point(T: np.ndarray, point) -> np.ndarray:
    point = np.asarray(point, dtype=np.float64)
    return T[:3, :3] @ point + T[:3, 3]


def transform_yaw(T: np.ndarray, yaw: float) -> float:
    return yaw_from_rotation(np.asarray(T, dtype=np.float64)[:3, :3] @ rotation_z(yaw))


def raw_world_from_world0(T_ego_world_0: np.ndarray, T_world0_actor: np.ndarray) -> np.ndarray:
    return np.asarray(T_ego_world_0, dtype=np.float64) @ np.asarray(T_world0_actor, dtype=np.float64)


def intrinsic_matrix(camera_calibration: dict) -> np.ndarray:
    intr = camera_calibration["intrinsics"]
    focal = float(intr["focal_length"])
    return np.array([
        [focal, 0.0, float(intr["principal_point_u"])],
        [0.0, focal, float(intr["principal_point_v"])],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def lidar_to_base(points_lidar: np.ndarray, T_lidar_to_base: np.ndarray) -> np.ndarray:
    """Apply the LiDAR extrinsic explicitly (identity for KITScenes ``lidar_top``, never assumed)."""
    T = np.asarray(T_lidar_to_base, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError("T_lidar_to_base must be 4x4")
    return (T[:3, :3] @ np.asarray(points_lidar, dtype=np.float64).T).T + T[:3, 3]


def project_to_camera(points_base: np.ndarray, T_cam_to_base: np.ndarray, K: np.ndarray, *, min_depth: float):
    """Return ``(pixel_uv float, depth, in_front)`` for base-frame points."""
    T_base_to_cam = np.linalg.inv(np.asarray(T_cam_to_base, dtype=np.float64))
    points_cam = (T_base_to_cam[:3, :3] @ np.asarray(points_base, dtype=np.float64).T).T + T_base_to_cam[:3, 3]
    depth = points_cam[:, 2]
    in_front = depth > float(min_depth)
    uv = np.full((len(points_cam), 2), np.nan)
    if in_front.any():
        projected = (np.asarray(K, dtype=np.float64) @ points_cam[in_front].T).T
        uv[in_front] = projected[:, :2] / projected[:, 2:3]
    return uv, depth, in_front


def points_in_mask(uv: np.ndarray, in_front: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Boolean selector: the unrounded pixel lies in ``[0, W) x [0, H)`` and the rounded pixel is masked.

    The float bound check matters at the image border (897/897 historical mask
    counts reproduced; rounding first admits 5 extra points in Scene 1).
    """
    height, width = mask.shape
    selected = np.zeros(len(uv), dtype=bool)
    idx = np.where(in_front)[0]
    if not len(idx):
        return selected
    fu, fv = uv[idx, 0], uv[idx, 1]
    inside = (fu >= 0) & (fu < width) & (fv >= 0) & (fv < height)
    u = np.clip(np.round(fu[inside]).astype(np.int64), 0, width - 1)
    v = np.clip(np.round(fv[inside]).astype(np.int64), 0, height - 1)
    hit = np.zeros(len(idx), dtype=bool)
    hit[inside] = mask[v, u]
    selected[idx] = hit
    return selected
