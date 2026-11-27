"""LiDAR motion filter for training-ready candidates.

A candidate's observations are *static* when their measured LiDAR cluster
points (world0) coincide with the full scan ``baseline`` frames earlier or
later: at least ``static_min_overlap`` of the points have a neighbour within
``radius`` in the better of the two scans (max over the two sides, so an
occlusion on one side is not motion).  A training candidate with fewer than
``min_moving_observations`` non-static observations is a parked vehicle (or a
chain of parked vehicles that tracking turned into a "moving" object) and is
demoted from training with reason ``lidar_static``; it stays in the inventory
for static removal.  A stop-and-go vehicle keeps its moving phase.  Validated per observation on the
reference scenes: stationary and parked vehicles 0.99–1.0 static, a car at
0.5 m/frame 0.13–0.55, a car at 1.2 m/frame 0.00–0.17.

The test is physical and independent of SeamSeg tracking; it never reads
pixels.  Disabled by default (legacy behaviour byte-exact).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.spatial import cKDTree

from .config import MotionFilterConfig

LIDAR_STATIC_REASON = "lidar_static"


def static_overlap(points: np.ndarray, trees: list, radius: float) -> float:
    """Fraction of ``points`` with a neighbour within ``radius`` in the best of ``trees``; 1.0 without trees (no evidence)."""
    best = 0.0
    points = np.asarray(points, dtype=np.float64)
    if not trees or len(points) == 0:
        return 1.0
    for tree in trees:
        distance, _ = tree.query(points, k=1, distance_upper_bound=radius)
        best = max(best, float(np.isfinite(distance).mean()))
    return best


class ScanIndex:
    """KD-trees of full scans in world0, built lazily and kept for a sliding window of frames."""

    def __init__(self, scan_world0: Callable[[int], np.ndarray | None]):
        self._scan = scan_world0
        self._trees: dict[int, cKDTree | None] = {}

    def tree(self, frame: int) -> cKDTree | None:
        if frame not in self._trees:
            points = self._scan(frame)
            self._trees[frame] = None if points is None or len(points) == 0 else cKDTree(np.asarray(points, dtype=np.float64))
        return self._trees[frame]

    def drop_before(self, frame: int) -> None:
        for old in [f for f in self._trees if f < frame]:
            self._trees.pop(old)


def observation_static_scores(cluster_world0_of: Callable[[dict], np.ndarray], observations: list[dict], scans: ScanIndex,
                              config: MotionFilterConfig) -> dict[tuple, float]:
    """(frame, camera, seamseg_id) -> static overlap score, computed frame by frame (scans dropped once out of the window)."""
    scores: dict[tuple, float] = {}
    by_frame: dict[int, list[dict]] = {}
    for o in observations:
        by_frame.setdefault(int(o["frame"]), []).append(o)
    for frame in sorted(by_frame):
        trees = [t for t in (scans.tree(frame - config.baseline), scans.tree(frame + config.baseline)) if t is not None]
        for o in by_frame[frame]:
            scores[(o["frame"], o["camera"], o["seamseg_id"])] = static_overlap(cluster_world0_of(o), trees, config.radius)
        scans.drop_before(frame - config.baseline)
    return scores


def candidate_motion(candidate: dict, scores: dict[tuple, float], config: MotionFilterConfig) -> tuple[float | None, int]:
    """``(static fraction over scored observations or None, number of LiDAR-moving observations)``."""
    values = [scores[k] for k in ((o["frame"], o["camera"], o["seamseg_id"]) for o in candidate["observations"]) if k in scores]
    if not values:
        return None, 0
    static = [v >= config.static_min_overlap for v in values]
    return float(np.mean(static)), int(len(static) - sum(static))


def apply_motion_filter(candidates: list[dict], scores: dict[tuple, float], config: MotionFilterConfig) -> dict:
    """Annotate every candidate with ``lidar_static_fraction`` / ``lidar_moving_observations``; demote training-ready candidates
    with fewer than ``min_moving_observations`` moving observations. Returns counts."""
    demoted = 0
    for candidate in candidates:
        fraction, moving = candidate_motion(candidate, scores, config)
        candidate["lidar_static_fraction"] = fraction
        candidate["lidar_moving_observations"] = moving
        if candidate.get("training_ready") and fraction is not None and moving < config.min_moving_observations:
            candidate["training_ready"] = False
            candidate["training_rejection_reason"] = LIDAR_STATIC_REASON
            demoted += 1
    return {"demoted": demoted, "scored": sum(c["lidar_static_fraction"] is not None for c in candidates)}
