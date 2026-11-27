"""3D tracklets (exact): every 2D track with at least one 3D observation.

Fields: ``camera, track_id, n_3d, first_frame, last_frame, n_plausible,
plausible_fraction, median_size (per-axis median over all observations),
observations, motion_median/motion_p90/motion_max`` (statistics of consecutive
world0 step lengths divided by the frame gap; ``None`` with one observation).
"""

from __future__ import annotations

import numpy as np

from .tracking_2d import Track2D


def motion_statistics(observations: list[dict]) -> dict:
    if len(observations) < 2:
        return {"motion_median": None, "motion_p90": None, "motion_max": None}
    centers = np.array([o["center_world0"] for o in observations], dtype=np.float64)
    frames = np.array([o["frame"] for o in observations], dtype=np.float64)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.diff(frames)
    return {
        "motion_median": float(np.median(steps)),
        "motion_p90": float(np.percentile(steps, 90)),
        "motion_max": float(steps.max()),
    }


def order_tracklets(tracklets: list[dict], observation_order: dict[tuple, int]) -> list[dict]:
    """Historical order: by the position of each tracklet's first 3D observation in the
    (frame, camera, seamseg_id)-sorted observation list, then a stable sort by descending ``n_3d``."""
    def first_position(t: dict) -> int:
        return min(observation_order[(o["frame"], o["camera"], o["seamseg_id"])] for o in t["observations"])
    base = sorted(tracklets, key=first_position)
    return sorted(base, key=lambda t: -t["n_3d"])


def build_tracklets(tracks: list[Track2D], by_track_frame: dict[tuple[int, int], dict]) -> list[dict]:
    tracklets = []
    for track in tracks:
        observations = [
            by_track_frame[(track.track_id, det.frame)]
            for det in track.observations if (track.track_id, det.frame) in by_track_frame
        ]
        if not observations:
            continue
        sizes = np.array([o["size"] for o in observations], dtype=np.float64)
        n_plausible = int(sum(o["plausible"] for o in observations))
        tracklets.append({
            "camera": track.camera,
            "track_id": track.track_id,
            "n_3d": len(observations),
            "first_frame": observations[0]["frame"],
            "last_frame": observations[-1]["frame"],
            "n_plausible": n_plausible,
            "plausible_fraction": n_plausible / len(observations),
            "median_size": np.median(sizes, axis=0).tolist(),
            "observations": observations,
            **motion_statistics(observations),
        })
    return tracklets
