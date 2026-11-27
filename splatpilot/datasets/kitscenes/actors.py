from __future__ import annotations


def lateral_pose_offset(world_from_actor, offset_m: float):
    """Offset a KITScenes actor along object-local X, expressed in world space."""
    import numpy as np

    pose = np.asarray(world_from_actor, dtype=np.float32).copy()
    if pose.shape != (4, 4):
        raise ValueError(f"actor pose must be 4x4, got {pose.shape}")
    lateral = pose[:3, 0]
    norm = float(np.linalg.norm(lateral))
    if norm < 1e-8:
        raise ValueError("actor pose has a degenerate lateral axis")
    pose[:3, 3] += float(offset_m) * lateral / norm
    return pose
