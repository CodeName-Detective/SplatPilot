"""Segment linking (score, mutual-best and candidate gate exact; acceptance threshold inferred).

For an ordered same-camera pair A -> B (B starts after A ends)::

    v_A = per-axis median of per-frame steps over the last 7 observations of A
    v_B = same over the first 7 observations of B
    forward_error  = |last_A + v_A * gap - first_B|
    backward_error = |first_B - v_B * gap - last_A|
    score = 0.5 * forward + 0.5 * backward + 0.75 * |v_A - v_B| + 0.02 * gap

Candidates: both segments have >= 3 observations, 1 <= gap <= 15, score < 2.0.
Mutual best: A's lowest-score successor is B and B's lowest-score predecessor
is A.  Mutual links with score < ``accept_score`` are merged into components.
"""

from __future__ import annotations

import numpy as np

from .config import LinkConfig


def step_velocity(observations: list[dict], *, tail: bool, window: int) -> np.ndarray | None:
    if len(observations) < 2:
        return None
    selected = observations[-window:] if tail else observations[:window]
    centers = np.array([o["center_world0"] for o in selected], dtype=np.float64)
    frames = np.array([o["frame"] for o in selected], dtype=np.float64)
    return np.median(np.diff(centers, axis=0) / np.diff(frames)[:, None], axis=0)


def score_pair(A: dict, B: dict, config: LinkConfig) -> dict | None:
    if A["camera"] != B["camera"]:
        return None
    gap = B["observations"][0]["frame"] - A["observations"][-1]["frame"]
    if gap < 1 or gap > config.max_gap:
        return None
    if A["n_obs"] < config.min_observations or B["n_obs"] < config.min_observations:
        return None
    vA = step_velocity(A["observations"], tail=True, window=config.velocity_window)
    vB = step_velocity(B["observations"], tail=False, window=config.velocity_window)
    if vA is None or vB is None:
        return None
    last_A = np.asarray(A["observations"][-1]["center_world0"], dtype=np.float64)
    first_B = np.asarray(B["observations"][0]["center_world0"], dtype=np.float64)
    forward = float(np.linalg.norm(last_A + vA * gap - first_B))
    backward = float(np.linalg.norm(first_B - vB * gap - last_A))
    velocity_difference = float(np.linalg.norm(vA - vB))
    score = (
        config.forward_weight * forward + config.backward_weight * backward
        + config.velocity_weight * velocity_difference + config.gap_weight * gap
    )
    if score >= config.max_candidate_score:
        return None
    return {
        "A": A["segment_id"], "B": B["segment_id"],
        "relation": "same_source_track" if A["source_track_id"] == B["source_track_id"] else "same_camera_new_track",
        "camera_A": A["camera"], "camera_B": B["camera"],
        "track_A": A["source_track_id"], "track_B": B["source_track_id"],
        "frames_A": [A["first_frame"], A["last_frame"]], "frames_B": [B["first_frame"], B["last_frame"]],
        "n_A": A["n_obs"], "n_B": B["n_obs"], "gap": int(gap),
        "direct_distance": float(np.linalg.norm(first_B - last_A)),
        "speed_A": float(np.linalg.norm(vA)), "speed_B": float(np.linalg.norm(vB)),
        "velocity_difference": velocity_difference,
        "forward_error": forward, "backward_error": backward, "score": float(score),
    }


def link_candidates(segments: list[dict], config: LinkConfig) -> list[dict]:
    candidates = []
    for A in segments:
        for B in segments:
            if A is B:
                continue
            record = score_pair(A, B, config)
            if record is not None:
                candidates.append(record)
    candidates.sort(key=lambda c: c["score"])
    return candidates


def mutual_best(candidates: list[dict]) -> list[dict]:
    best_successor: dict[int, dict] = {}
    best_predecessor: dict[int, dict] = {}
    for c in candidates:
        if c["A"] not in best_successor or c["score"] < best_successor[c["A"]]["score"]:
            best_successor[c["A"]] = c
        if c["B"] not in best_predecessor or c["score"] < best_predecessor[c["B"]]["score"]:
            best_predecessor[c["B"]] = c
    # Historical order: mutual links keep the ascending-score order of ``candidates``.
    return [c for c in candidates if best_successor.get(c["A"]) is c and best_predecessor.get(c["B"]) is c]


def connected_components(segment_ids: list[int], links: list[dict], config: LinkConfig) -> list[list[int]]:
    """Union-find over accepted mutual links; components are sorted lists of segment ids."""
    parent = {sid: sid for sid in segment_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for link in links:
        if link["score"] < config.accept_score:
            ra, rb = find(link["A"]), find(link["B"])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = {}
    for sid in segment_ids:
        groups.setdefault(find(sid), []).append(sid)
    return [sorted(group) for group in groups.values()]
