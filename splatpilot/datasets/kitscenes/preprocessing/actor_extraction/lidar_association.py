"""LiDAR-to-instance association and object cluster selection.

Exact part: top-LiDAR points are moved into the base frame with the LiDAR
extrinsic, projected through the camera calibration (pinhole, ``depth > 0.1``),
their pixel coordinates rounded, and tested against the SeamSeg mask
(``mask_points`` matches Scene 1 for every observation checked).

Cluster selection: one-dimensional DBSCAN over the camera depths of the
in-mask points (``eps`` 0.4 m, ``min_samples`` 10, neighbourhood count includes
the point itself), keeping the largest cluster.  Together with the unrounded
pixel bound this reproduces 897 / 897 historical Scene 1 observations; the
labelling matches scikit-learn's (border points shared by two clusters join
the cluster expanded first).  Rejected alternatives are listed in
``docs/reconstruction.md``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ClusterConfig, LidarAssociationConfig
from .geometry import intrinsic_matrix, points_in_mask, project_to_camera


@dataclass(frozen=True)
class Association:
    mask_indices: np.ndarray      # indices into the base-frame point array
    depths: np.ndarray            # camera depth of those points


def associate_mask(points_base: np.ndarray, mask: np.ndarray, camera_calibration: dict, config: LidarAssociationConfig) -> Association:
    uv, depth, in_front = project_to_camera(
        points_base, np.asarray(camera_calibration["T_to_reference"], dtype=np.float64),
        intrinsic_matrix(camera_calibration), min_depth=config.min_depth,
    )
    selected = points_in_mask(uv, in_front, mask)
    indices = np.where(selected)[0]
    return Association(indices, depth[indices])


def dbscan_1d(values: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """DBSCAN on scalar values; returns labels (-1 = noise) identical to scikit-learn's.

    A point is a core point when at least ``min_samples`` values (itself
    included) lie within ``eps`` (inclusive).  Core points whose sorted
    neighbours are within ``eps`` form one cluster; clusters are numbered in
    order of their smallest point index, which is the order scikit-learn's
    depth-first expansion creates them.  A non-core point within ``eps`` of a
    core point joins the cluster that the expansion reaches first, i.e. among
    the clusters with a core point within ``eps`` the one with the smallest
    point index.  Verified equal to the depth-first reference on all Scene 1
    neighbourhoods.
    """
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    lower = np.searchsorted(sorted_values, sorted_values - eps, side="left")
    upper = np.searchsorted(sorted_values, sorted_values + eps, side="right")
    core = (upper - lower) >= min_samples
    core_positions = np.where(core)[0]
    if not len(core_positions):
        return labels
    # contiguous core components in sorted order
    breaks = np.diff(sorted_values[core_positions]) > eps
    component = np.concatenate([[0], np.cumsum(breaks)])
    n_components = int(component[-1]) + 1
    min_index = np.full(n_components, n, dtype=np.int64)
    np.minimum.at(min_index, component, order[core_positions])
    label_of_component = np.empty(n_components, dtype=np.int64)
    label_of_component[np.argsort(min_index, kind="stable")] = np.arange(n_components)
    sorted_labels = np.full(n, -1, dtype=np.int64)
    sorted_labels[core_positions] = label_of_component[component]
    # border points: candidate clusters are those of the nearest core point on each side
    border = np.where(~core)[0]
    if len(border):
        core_values = sorted_values[core_positions]
        right = np.searchsorted(core_values, sorted_values[border], side="left")
        left = right - 1
        best_label = np.full(len(border), -1, dtype=np.int64)
        best_min = np.full(len(border), n, dtype=np.int64)
        for side in (left, right):
            valid = (side >= 0) & (side < len(core_positions))
            idx = np.where(valid)[0]
            near = core_positions[side[idx]]
            within = np.abs(sorted_values[near] - sorted_values[border[idx]]) <= eps
            idx, near = idx[within], near[within]
            comp = component[np.searchsorted(core_positions, near)]
            better = min_index[comp] < best_min[idx]
            best_min[idx[better]] = min_index[comp[better]]
            best_label[idx[better]] = label_of_component[comp[better]]
        sorted_labels[border] = best_label
    labels[order] = sorted_labels
    return labels


def select_cluster(depths: np.ndarray, config: ClusterConfig) -> np.ndarray:
    """Return indices (into ``depths``) of the selected object cluster (empty when none)."""
    if config.method != "dbscan_depth":
        raise ValueError(f"unknown cluster method {config.method!r}")
    labels = dbscan_1d(depths, config.eps, config.min_samples)
    valid = labels >= 0
    if not valid.any():
        return np.zeros(0, dtype=np.int64)
    ids, counts = np.unique(labels[valid], return_counts=True)
    largest = ids[np.argmax(counts)]
    return np.where(labels == largest)[0]
