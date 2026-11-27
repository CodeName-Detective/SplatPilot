"""Dynamic actor injection (validated ``inject_actors.py`` behavior).

Input contract: an ``instances_info.json`` mapping (the annotation layout the
validated ``inject_actors.py`` consumed)::

    {
      "<key>": {
        "id": <int or str>,
        "class_name": "car",            # optional, informational
        "frame_annotations": {
          "frame_idx":    [raw frame index, ...],
          "obj_to_world": [4x4 KITScenes-world pose (row-major nested lists), ...],
          "box_size":     [[length, width, height], ...]
        }
      }, ...
    }

``obj_to_world`` is expressed in the raw KITScenes world frame of ``poses.txt``
with the KITScenes actor-local convention (x = length/forward, y = width,
z = height).  Sizes are ``[length, width, height]``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .metadata import raw_frame_index
from .raw import RawScene

# KITScenes actor-local: X = length/forward, Y = width/lateral, Z = height/up.
# HUGSIM/PandaSet canonical vehicle: X = width/lateral, Y = length/forward, Z = up.
# This proper rotation maps HUGSIM-local coordinates into KITScenes actor-local
# coordinates.
KITSCENES_FROM_HUGSIM_OBJECT = np.array([
    [0.0, 1.0, 0.0, 0.0],
    [-1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)


def make_box_vertices(size) -> np.ndarray:
    """Centered canonical cuboid for ``size = [x extent, y extent, z extent]``."""
    length, width, height = map(float, size)
    x, y, z = length / 2.0, width / 2.0, height / 2.0
    return np.array([
        [x, y, z], [x, y, -z], [x, -y, z], [x, -y, -z],
        [-x, y, -z], [-x, y, z], [-x, -y, -z], [-x, -y, z],
    ], dtype=np.float64)


def load_actor_annotations(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        instances = json.load(handle)
    validate_actor_annotations(instances, origin=str(path))
    return instances


def validate_actor_annotations(instances: dict, *, origin: str = "actor annotations") -> None:
    if not isinstance(instances, dict):
        raise ValueError(f"{origin}: expected a mapping of actors")
    seen_ids: set[str] = set()
    for key, actor in instances.items():
        if not isinstance(actor, dict) or "id" not in actor or "frame_annotations" not in actor:
            raise ValueError(f"{origin}: actor {key!r} must define 'id' and 'frame_annotations'")
        actor_id = str(actor["id"])
        if actor_id in seen_ids:
            raise ValueError(f"{origin}: duplicate actor id {actor_id}")
        seen_ids.add(actor_id)
        annotations = actor["frame_annotations"]
        for field_name in ("frame_idx", "obj_to_world", "box_size"):
            if field_name not in annotations:
                raise ValueError(f"{origin}: actor {actor_id} lacks frame_annotations.{field_name}")
        if not (
            len(annotations["frame_idx"]) == len(annotations["obj_to_world"]) == len(annotations["box_size"])
        ):
            raise ValueError(f"{origin}: actor {actor_id}: inconsistent annotation lengths")
        for pose in annotations["obj_to_world"]:
            if np.asarray(pose, dtype=np.float64).shape != (4, 4):
                raise ValueError(f"{origin}: actor {actor_id}: obj_to_world entries must be 4x4")
        for size in annotations["box_size"]:
            if np.asarray(size, dtype=np.float64).shape != (3,):
                raise ValueError(f"{origin}: actor {actor_id}: box_size entries must be [length, width, height]")
        provenance = annotations.get("provenance")
        if provenance is not None and len(provenance) != len(annotations["frame_idx"]):
            raise ValueError(f"{origin}: actor {actor_id}: provenance length differs from frame_idx")


def actors_by_frame(instances: dict, frame_indices) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Per raw frame ``(T_obj_world, size_lwh)`` boxes used to cut dynamic LiDAR points."""
    table: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {int(index): [] for index in frame_indices}
    for actor in instances.values():
        annotations = actor["frame_annotations"]
        for frame_index, pose, size in zip(
            annotations["frame_idx"], annotations["obj_to_world"], annotations["box_size"]
        ):
            frame_index = int(frame_index)
            if frame_index not in table:
                continue
            table[frame_index].append((
                np.asarray(pose, dtype=np.float64),
                np.asarray(size, dtype=np.float64),
            ))
    return table


def removal_boxes_by_frame(instances: dict, frame_indices) -> dict[int, list[tuple[np.ndarray, np.ndarray, str]]]:
    """Per raw frame ``(T_obj_world, size_lwh, provenance)``; provenance defaults to ``"measured"``."""
    table: dict[int, list[tuple[np.ndarray, np.ndarray, str]]] = {int(index): [] for index in frame_indices}
    for actor in instances.values():
        annotations = actor["frame_annotations"]
        provenance = annotations.get("provenance") or ["measured"] * len(annotations["frame_idx"])
        for frame_index, pose, size, origin in zip(annotations["frame_idx"], annotations["obj_to_world"], annotations["box_size"], provenance):
            frame_index = int(frame_index)
            if frame_index not in table:
                continue
            table[frame_index].append((np.asarray(pose, dtype=np.float64), np.asarray(size, dtype=np.float64), str(origin)))
    return table


@dataclass
class ActorSummary:
    actors_used: int = 0
    actor_observations: int = 0
    details: list[dict] = field(default_factory=list)


def inject_actors(meta: dict, raw: RawScene, instances: dict) -> ActorSummary:
    """Populate ``meta['verts']`` and per-frame ``dynamics`` in place.

    Sizes use the per-actor median of the KITScenes ``[length, width, height]``
    boxes, re-ordered to HUGSIM's ``[width, length, height]`` template
    convention, and every observed pose becomes
    ``T_world_to_hugsim @ T_obj_world @ KITSCENES_FROM_HUGSIM_OBJECT``.
    """
    raw_frame_to_meta_indices: dict[int, list[int]] = {}
    for meta_index, frame in enumerate(meta["frames"]):
        raw_frame_to_meta_indices.setdefault(raw_frame_index(frame), []).append(meta_index)
    if not raw_frame_to_meta_indices:
        raise RuntimeError("No frames in HUGSIM metadata")
    for frame_index, indices in raw_frame_to_meta_indices.items():
        if len(indices) != 6:
            raise RuntimeError(f"Raw frame {frame_index} has {len(indices)} camera entries instead of 6")
    if sorted(raw_frame_to_meta_indices)[0] != raw.frame_indices[0]:
        raise RuntimeError("metadata frames do not start at the selected raw frame")
    T_world_to_hugsim = raw.world_to_hugsim()

    for frame in meta["frames"]:
        frame["dynamics"] = {}
    meta["verts"] = {}
    summary = ActorSummary()

    for actor in instances.values():
        actor_id = str(actor["id"])
        annotations = actor["frame_annotations"]
        selected = []
        for frame_index, pose, box_size in zip(
            annotations["frame_idx"], annotations["obj_to_world"], annotations["box_size"]
        ):
            frame_index = int(frame_index)
            if frame_index not in raw_frame_to_meta_indices:
                continue
            selected.append((
                frame_index,
                np.asarray(pose, dtype=np.float64),
                np.asarray(box_size, dtype=np.float64),
            ))
        if not selected:
            continue
        sizes = np.stack([item[2] for item in selected])
        source_size = np.median(sizes, axis=0)
        canonical_size = np.array([source_size[1], source_size[0], source_size[2]], dtype=np.float64)
        meta["verts"][actor_id] = make_box_vertices(canonical_size).tolist()
        for frame_index, T_obj_world, _ in selected:
            T_obj_hugsim = T_world_to_hugsim @ T_obj_world @ KITSCENES_FROM_HUGSIM_OBJECT
            for meta_index in raw_frame_to_meta_indices[frame_index]:
                meta["frames"][meta_index]["dynamics"][actor_id] = T_obj_hugsim.tolist()
            summary.actor_observations += 1
        summary.actors_used += 1
        summary.details.append({
            "actor_id": actor_id,
            "class_name": actor.get("class_name", "unknown"),
            "observations": len(selected),
            "source_lwh": source_size.tolist(),
            "hugsim_wlh": canonical_size.tolist(),
        })
    return summary
