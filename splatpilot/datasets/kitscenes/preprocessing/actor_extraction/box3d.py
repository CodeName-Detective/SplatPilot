"""3D box estimation from the selected cluster (exact on every reproduced Scene 1 cluster).

* yaw: direction of the principal axis of the mean-centred xy coordinates
  (eigenvector of the largest eigenvalue of the xy scatter matrix);
* length/width: extent between the 2nd and 98th percentile of the points
  projected on the principal / orthogonal axis;
* height: 2nd..98th percentile extent of z;
* centre: midpoints of those percentile intervals, rotated back to the base frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Box3DConfig


@dataclass(frozen=True)
class Box3D:
    center: np.ndarray   # base frame, (3,)
    size: np.ndarray     # [length, width, height]
    yaw: float           # radians about base z
    axis_ratio: float = 0.0        # lambda_min / lambda_max of the horizontal scatter (1 = isotropic)
    orientation_ambiguous: bool = False  # axis_ratio >= Box3DConfig.ambiguous_axis_ratio


def principal_yaw(xy: np.ndarray) -> float:
    """Orientation of the principal xy axis, canonicalized to ``[0, pi)``.

    The eigenvector sign returned by LAPACK is arbitrary and platform
    dependent; a cuboid is symmetric under a 180-degree turn, so the axis is
    flipped to point into the upper half plane (``y > 0``, or ``x > 0`` when
    ``y == 0``).  Historical Scene 1 yaws carry LAPACK's sign, which is why
    yaw is compared modulo pi in the regression (see the spec).
    """
    return principal_axis(xy)[0]


def principal_axis(xy: np.ndarray) -> tuple[float, float]:
    """``(yaw in [0, pi), lambda_min / lambda_max)`` of the horizontal scatter matrix."""
    centered = xy - xy.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, 1]
    if axis[1] < 0 or (axis[1] == 0 and axis[0] < 0):
        axis = -axis
    yaw = float(np.arctan2(axis[1], axis[0]))
    ratio = float(values[0] / values[1]) if values[1] > 0 else 1.0
    return (yaw if yaw < np.pi else yaw - np.pi), ratio


def continuous_yaws(yaws, *, period: float = np.pi) -> np.ndarray:
    """Unwrap a yaw sequence so consecutive values never jump by more than ``period / 2``.

    Used where orientation continuity along a trajectory matters (pose
    interpolation and export); the per-observation values stay canonical.
    """
    values = np.asarray(yaws, dtype=np.float64).copy()
    for index in range(1, len(values)):
        delta = values[index] - values[index - 1]
        values[index] -= period * np.round(delta / period)
    return values


def estimate_box(points: np.ndarray, config: Box3DConfig) -> Box3D:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("box estimation needs at least two 3D points")
    xy = points[:, :2]
    mean = xy.mean(axis=0)
    yaw, ratio = principal_axis(xy)
    cos, sin = np.cos(yaw), np.sin(yaw)
    R = np.array([[cos, sin], [-sin, cos]])      # world xy -> box-aligned xy
    local = (R @ (xy - mean).T).T
    lo, hi = config.percentile_low, config.percentile_high
    l0, l1 = np.percentile(local[:, 0], [lo, hi])
    w0, w1 = np.percentile(local[:, 1], [lo, hi])
    z0, z1 = np.percentile(points[:, 2], [lo, hi])
    center_xy = mean + R.T @ np.array([(l0 + l1) / 2.0, (w0 + w1) / 2.0])
    center = np.array([center_xy[0], center_xy[1], (z0 + z1) / 2.0])
    size = np.array([l1 - l0, w1 - w0, z1 - z0])
    # Near-isotropic horizontal scatter makes the PCA heading geometrically undefined; the box is
    # still estimated exactly as before, but flagged so downstream consumers can treat its heading
    # as low confidence (no historical Scene 1 cluster exceeds a ratio of 0.90).
    return Box3D(center, size, yaw, ratio, bool(ratio >= config.ambiguous_axis_ratio))


def is_plausible(size, config: Box3DConfig) -> bool:
    length, width, height = (float(v) for v in size)
    return (
        config.plausible_length[0] <= length <= config.plausible_length[1]
        and config.plausible_width[0] <= width <= config.plausible_width[1]
        and config.plausible_height[0] <= height <= config.plausible_height[1]
    )
