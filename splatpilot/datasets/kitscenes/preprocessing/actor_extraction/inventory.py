"""Actor inventory versus training-ready actors, and gap filling for static removal.

Two different questions are answered from the same candidate list:

* **Actor inventory** (``actor_inventory``): which candidates are real
  vehicles whose LiDAR points must be removed from the static world cloud.
  Stopped, slow, short-observed or intermittently observed cars belong here
  as long as there is enough evidence (plausible car-sized boxes on several
  frames).  Policy: ``InventoryConfig`` (inferred; no historical artifact
  encodes it).
* **Training-ready actors** (``training_ready``): the stricter subset that
  becomes HUGSIM dynamic actors.  Policy: the reconstructed
  ``ready_for_poc and displacement_m > 5 m`` rule (``SelectionConfig``,
  INFERRED POLICY, configurable).

Every candidate records ``rejection_reason`` for the inventory decision and
``training_rejection_reason`` for the training decision.

For static removal only, bounded gaps between measured poses of an inventory
actor are filled by interpolation (translation linear, yaw interpolated on the
unwrapped continuous sequence, box = stable size).  Each removal box carries a
provenance of ``measured`` or ``interpolated_for_static_removal``; interpolated
boxes never become training observations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .box3d import continuous_yaws
from .config import InventoryConfig, SelectionConfig
from .geometry import pose_from_center_yaw, raw_world_from_world0

MEASURED = "measured"
INTERPOLATED = "interpolated_for_static_removal"


def inventory_decision(candidate: dict, config: InventoryConfig) -> str | None:
    """Return ``None`` when the candidate enters the inventory, else the rejection reason."""
    if candidate["stable_size"] is None:
        return "no_plausible_box"
    if candidate["n_plausible"] < config.min_plausible_observations:
        return "too_few_plausible_observations"
    if candidate["n_obs"] < config.min_observations:
        return "too_few_observations"
    return None


def training_decision(candidate: dict, config: SelectionConfig) -> str | None:
    if config.require_ready and not candidate["ready_for_poc"]:
        return "not_ready_for_poc"
    if candidate["displacement_m"] <= config.min_displacement:
        return "displacement_below_training_threshold"
    return None


def annotate_candidates(candidates: list[dict], inventory: InventoryConfig, selection: SelectionConfig) -> None:
    for candidate in candidates:
        reason = inventory_decision(candidate, inventory)
        candidate["actor_inventory"] = reason is None
        candidate["rejection_reason"] = reason
        training_reason = None if reason is None else "not_in_inventory"
        if training_reason is None:
            training_reason = training_decision(candidate, selection)
        candidate["training_ready"] = training_reason is None
        candidate["training_rejection_reason"] = training_reason


@dataclass(frozen=True)
class RemovalBox:
    frame: int
    center_world0: np.ndarray
    yaw_world0: float
    size: np.ndarray
    provenance: str


def _measured_by_frame(observations: Iterable[dict]) -> dict[int, list[dict]]:
    by_frame: dict[int, list[dict]] = {}
    for o in observations:
        by_frame.setdefault(int(o["frame"]), []).append(o)
    return by_frame


def removal_boxes(candidate: dict, config: InventoryConfig) -> list[RemovalBox]:
    """Measured boxes on observed frames plus interpolated boxes in bounded internal gaps.

    A frame observed by several cameras contributes one box per observation
    (each measured pose is a valid removal region).  Gaps longer than
    ``max_interpolation_gap`` frames are left open.
    """
    size = np.asarray(candidate["stable_size"], dtype=np.float64)
    by_frame = _measured_by_frame(candidate["observations"])
    frames = sorted(by_frame)
    boxes: list[RemovalBox] = []
    for frame in frames:
        for o in by_frame[frame]:
            boxes.append(RemovalBox(frame, np.asarray(o["center_world0"], dtype=np.float64), float(o["yaw_world0"]), size, MEASURED))
    if not config.interpolate_gaps:
        return boxes
    # one representative pose per observed frame (first observation) for interpolation anchors
    anchors = [(frame, by_frame[frame][0]) for frame in frames]
    yaws = continuous_yaws([o["yaw_world0"] for _, o in anchors], period=np.pi)
    for (f0, o0), (f1, o1), y0, y1 in zip(anchors, anchors[1:], yaws, yaws[1:]):
        gap = f1 - f0
        if gap <= 1 or gap > config.max_interpolation_gap + 1:
            continue
        c0 = np.asarray(o0["center_world0"], dtype=np.float64)
        c1 = np.asarray(o1["center_world0"], dtype=np.float64)
        for frame in range(f0 + 1, f1):
            t = (frame - f0) / gap
            boxes.append(RemovalBox(frame, (1 - t) * c0 + t * c1, float((1 - t) * y0 + t * y1), size, INTERPOLATED))
    boxes.sort(key=lambda box: (box.frame, box.provenance != MEASURED))
    return boxes


def export_removal_boxes(candidates: list[dict], T_ego_world_0: np.ndarray, config: InventoryConfig) -> dict:
    """``instances_info``-compatible mapping of every inventory actor with provenance per box."""
    instances: dict = {}
    for index, candidate in enumerate(c for c in candidates if c.get("actor_inventory")):
        boxes = removal_boxes(candidate, config)
        instances[str(index)] = {
            "id": index,
            "class_name": "car",
            "poc_actor_id": candidate.get("poc_actor_id"),
            "training_ready": bool(candidate.get("training_ready")),
            "component_segments": list(candidate["component_segments"]),
            "frame_annotations": {
                "frame_idx": [box.frame for box in boxes],
                "obj_to_world": [
                    raw_world_from_world0(T_ego_world_0, pose_from_center_yaw(box.center_world0, box.yaw_world0)).tolist()
                    for box in boxes
                ],
                "box_size": [box.size.tolist() for box in boxes],
                "provenance": [box.provenance for box in boxes],
            },
        }
    return instances
