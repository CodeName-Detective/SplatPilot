"""Final actor selection and export to the ``instances_info.json`` contract.

Selection policy (INFERRED POLICY, not proven historically): candidates with
``ready_for_poc`` and ``displacement_m > 5.0`` become training actors; their
``poc_actor_id`` values are remapped contiguously in ascending order
(Scene 1: 0, 1, 2, 5, 9 -> 0, 1, 2, 3, 4).  Each observation becomes one
``obj_to_world`` pose in the raw KITScenes world frame::

    T_raw_world_actor = T_ego_world[0] @ [Rz(yaw_world0) | center_world0]

with ``box_size = stable_size`` (``[length, width, height]``).
"""

from __future__ import annotations

import numpy as np

from .box3d import continuous_yaws
from collections import Counter

from .config import SelectionConfig, class_name as vehicle_class_name
from .geometry import pose_from_center_yaw, raw_world_from_world0

HEADING_MIN_TRAVEL = 1.0  # metres of net travel required before the heading is aligned with motion


def select_actors(candidates: list[dict], config: SelectionConfig) -> list[dict]:
    """Training-ready candidates (``training_ready`` when annotated, else the raw policy)."""
    selected = [
        c for c in candidates
        if c.get("training_ready", (c["ready_for_poc"] or not config.require_ready) and c["displacement_m"] > config.min_displacement)
    ]
    selected.sort(key=lambda c: (c["poc_actor_id"] if c["poc_actor_id"] is not None else 10**9, -c["n_obs"]))
    return selected


def export_yaws(observations: list[dict], heading: str = "historical") -> np.ndarray:
    """Deterministic actor heading for export.

    Per-observation yaws are canonical in ``[0, pi)`` (box symmetry), so the
    sequence is first unwrapped for continuity (no 180-degree jumps between
    frames) and then, when the actor travels at least ``HEADING_MIN_TRAVEL``
    metres, flipped as a whole according to ``heading``: ``"historical"``
    points the box +x axis against the net travel direction (this reproduces
    all validated Scene 1 actor yaws exactly), ``"forward"`` along it.
    Stationary actors keep the unwrapped canonical yaw.
    """
    if heading not in ("historical", "forward"):
        raise ValueError(f"unknown heading convention {heading!r}")
    yaws = continuous_yaws([o["yaw_world0"] for o in observations], period=np.pi)
    centers = np.array([o["center_world0"] for o in observations], dtype=np.float64)
    travel = centers[-1] - centers[0]
    if np.linalg.norm(travel[:2]) >= HEADING_MIN_TRAVEL:
        headings = np.stack([np.cos(yaws), np.sin(yaws)], axis=1)
        alignment = float((headings @ travel[:2]).sum())
        wants_forward = heading == "forward"
        if (alignment < 0.0) == wants_forward:
            yaws = yaws + np.pi
    return yaws


def export_instances(selected: list[dict], T_ego_world_0: np.ndarray, config: SelectionConfig) -> tuple[dict, list[dict]]:
    """Return ``(instances_info mapping, id mapping records)``."""
    instances: dict = {}
    mapping = []
    for actor_id, candidate in enumerate(selected):
        frames, poses, sizes = [], [], []
        yaws = export_yaws(candidate["observations"], config.heading)
        for o, yaw in zip(candidate["observations"], yaws):
            T_world0 = pose_from_center_yaw(o["center_world0"], yaw)
            frames.append(int(o["frame"]))
            poses.append(raw_world_from_world0(T_ego_world_0, T_world0).tolist())
            sizes.append([float(v) for v in candidate["stable_size"]])
        classes = Counter(int(o.get("class", 58)) for o in candidate["observations"])
        name = vehicle_class_name(classes.most_common(1)[0][0]) if classes else config.class_name
        instances[str(actor_id)] = {
            "id": actor_id,
            "class_name": name if name != "car" else config.class_name,
            "frame_annotations": {"frame_idx": frames, "obj_to_world": poses, "box_size": sizes},
        }
        mapping.append({
            "actor_id": actor_id, "poc_actor_id": candidate["poc_actor_id"],
            "component_segments": candidate["component_segments"], "n_obs": candidate["n_obs"],
            "displacement_m": candidate["displacement_m"], "stable_size": candidate["stable_size"],
        })
    return instances, mapping
