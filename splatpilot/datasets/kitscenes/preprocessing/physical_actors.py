"""Production physical actors: frozen chain -> actor handoff applied to the physical association layer.

Artifacts (``physical_actors/``)::

    actors.json      one candidate per physical chain: persistent id, motion class, geometry, completion, yaw summary
    states.npz       per actor: frames, world0 centres, yaws, provenance codes, position sigma
    geometry.json    stable rigid dimensions with confidence and source per actor
    provenance.json  algorithm version, handoff configuration, input identities, generation hint

``physical_actor_annotations.json`` (``instances_info`` contract) is generated from the DYNAMIC, non-duplicate actors:
one pose per supported frame (measured, fused, interpolated, backfilled, stationary_hold), stable ``box_size``.  The
historical ``actor_annotations.json`` is preserved next to it for provenance and comparisons.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .actor_extraction.experimental.chain_actors import (
    BACKFILLED, FUSED, INTERPOLATED, MEASURED_ANCHOR, MEASURED_SUPPORT, STATIONARY_HOLD, ChainActorBuilder, HandoffConfig,
)
from .actor_extraction.geometry import pose_from_center_yaw, raw_world_from_world0, world0_from_frame
from .metadata import write_json_atomic
from .raw import RawScene

PHYSICAL_ACTORS_DIRNAME = "physical_actors"
PHYSICAL_ACTORS_VERSION = "handoff-1.0"
PHYSICAL_ANNOTATIONS_NAME = "physical_actor_annotations.json"
ACTORS_NAME = "actors.json"
STATES_NAME = "states.npz"
GEOMETRY_NAME = "geometry.json"
PROVENANCE_NAME = "provenance.json"
PROVENANCE_CODES = {MEASURED_ANCHOR: 0, MEASURED_SUPPORT: 1, FUSED: 2, INTERPOLATED: 3, BACKFILLED: 4, STATIONARY_HOLD: 5}


def _code(provenance: str) -> int:
    base = provenance.split("+")[0]
    return PROVENANCE_CODES.get(base, 6) + (10 if provenance.endswith("+recentred") else 0)


def build_physical_actors(raw: RawScene, extraction_dir: str | Path, chains_report: dict, out_dir: str | Path, *,
                          semantic_points_by_frame: dict[int, np.ndarray] | None = None, generation_hint: str | None = None,
                          input_identity: dict | None = None) -> tuple[list[dict], dict]:
    """Run the frozen handoff; returns ``(actors, summary)`` and writes the artifacts."""
    extraction_dir = Path(extraction_dir); out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    T0 = raw.ego_pose(raw.frame_indices[0])
    ego_heading = {}
    for f in raw.frame_indices:
        R = world0_from_frame(T0, raw.ego_pose(f))[:3, :3]; ego_heading[f] = float(np.arctan2(R[1, 0], R[0, 0]))
    image_size_of = {cam: (int(cal["resolution"]["height"]), int(cal["resolution"]["width"])) for cam, cal in raw.calibration.items() if isinstance(cal, dict) and "resolution" in cal}
    builder = ChainActorBuilder(extraction_dir, chains_report, image_size_of, HandoffConfig())
    actors = builder.build(ego_heading, range(raw.frame_indices[0], raw.frame_indices[-1] + 1))
    if semantic_points_by_frame:
        for actor in actors:
            if actor["motion"]["state"] == "dynamic":
                builder.refine_geometry_with_semantic_footprint(actor, semantic_points_by_frame)
    for actor in actors:
        actor["persistent_actor_id"] = actor["actor_candidate_id"]       # "chain<N>": one id per physical vehicle
        actor["hugsim_actor"] = actor["motion"]["state"] == "dynamic" and actor["duplicate_of"] is None
    # ---- states.npz
    arrays = {}
    for actor in actors:
        aid = actor["persistent_actor_id"]; states = actor["states"]
        arrays[f"{aid}__frames"] = np.array([s["frame"] for s in states], np.int32)
        arrays[f"{aid}__center_world0"] = np.array([s["center"] for s in states], np.float32).reshape(-1, 3)
        arrays[f"{aid}__yaw_world0"] = np.array([s["yaw"] for s in states], np.float32)
        arrays[f"{aid}__provenance"] = np.array([_code(s["provenance"]) for s in states], np.int8)
        arrays[f"{aid}__position_sigma"] = np.array([s["position_sigma_m"] for s in states], np.float32)
    temporary = out_dir / f".{STATES_NAME}.tmp"
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(out_dir / STATES_NAME)
    slim = []
    for actor in actors:
        entry = {k: v for k, v in actor.items() if k != "states"}
        entry["states_summary"] = {"frames": actor["frame_range"], "count": actor["pose_frames"], "provenance_counts": actor["provenance_counts"]}
        slim.append(entry)
    write_json_atomic(out_dir / ACTORS_NAME, {"version": PHYSICAL_ACTORS_VERSION, "provenance_codes": PROVENANCE_CODES, "recentred_offset": 10, "actors": slim})
    write_json_atomic(out_dir / GEOMETRY_NAME, {"version": PHYSICAL_ACTORS_VERSION, "geometry": {a["persistent_actor_id"]: a["geometry"] for a in actors}})
    provenance = {"version": PHYSICAL_ACTORS_VERSION, "handoff_config": asdict(HandoffConfig()), "association_version": chains_report.get("algorithm", {}).get("version"),
                  "input_identity": input_identity or {}, "prepare_generation_hint": generation_hint,
                  "semantic_footprint_refinement": bool(semantic_points_by_frame)}
    write_json_atomic(out_dir / PROVENANCE_NAME, provenance)
    dynamic = [a for a in actors if a["hugsim_actor"]]
    summary = {
        "version": PHYSICAL_ACTORS_VERSION, "physical_chains": len(actors), "dynamic_actors": len(dynamic), "static_chains": sum(a["motion"]["state"] == "static" for a in actors),
        "duplicate_fragments": sum(a["duplicate_of"] is not None for a in actors), "insufficient_evidence": sum(a["motion"]["evidence"] == "insufficient" for a in actors),
        "subcategories": {s: sum(a["motion"]["subcategory"] == s for a in actors) for s in sorted({a["motion"]["subcategory"] for a in actors})},
        "pose_frames": sum(a["pose_frames"] for a in dynamic), "measured_frames": sum(a["measured_frames"] for a in dynamic),
        "geometry_confidence": {c: sum(a["geometry"]["confidence"] == c for a in dynamic) for c in ("high", "medium", "low", "prior")},
    }
    return actors, summary


def export_physical_annotations(actors: list[dict], raw: RawScene) -> dict:
    """``instances_info`` mapping of the dynamic, non-duplicate physical actors (one pose per supported frame)."""
    T0 = raw.ego_pose(raw.frame_indices[0])
    instances: dict = {}
    for actor in actors:
        if not actor.get("hugsim_actor"):
            continue
        g = actor["geometry"]; frames, poses, sizes, provenance = [], [], [], []
        for s in actor["states"]:
            T_world0 = pose_from_center_yaw(s["center"], s["yaw"])
            frames.append(int(s["frame"])); poses.append(raw_world_from_world0(T0, T_world0).tolist())
            sizes.append([float(g["length"]), float(g["width"]), float(g["height"])]); provenance.append(s["provenance"])
        instances[actor["persistent_actor_id"]] = {
            "id": actor["persistent_actor_id"], "class_name": "car", "physical_chain_id": actor["chain_id"],
            "motion": {"state": actor["motion"]["state"], "subcategory": actor["motion"]["subcategory"], "evidence": actor["motion"]["evidence"]},
            "geometry_confidence": g["confidence"], "geometry_source": g["source"], "historical_actors": actor["historical_actors"], "historical_candidates": actor["historical_candidates"],
            "frame_annotations": {"frame_idx": frames, "obj_to_world": poses, "box_size": sizes, "provenance": provenance},
        }
    return instances


def load_physical_actors(directory: str | Path) -> tuple[dict, dict]:
    directory = Path(directory)
    with open(directory / ACTORS_NAME, encoding="utf-8") as handle:
        actors = json.load(handle)
    if actors.get("version") != PHYSICAL_ACTORS_VERSION:
        raise ValueError(f"{directory}: unsupported physical actors version {actors.get('version')!r}")
    with np.load(directory / STATES_NAME) as data:
        states = {key: data[key] for key in data.files}
    return actors, states


def actor_states_from_arrays(actors_payload: dict, states: dict) -> list[dict]:
    """Rebuild the per-actor state lists (frame, center, yaw, provenance code) from ``actors.json`` + ``states.npz``."""
    out = []
    for actor in actors_payload["actors"]:
        aid = actor["persistent_actor_id"]
        frames = states[f"{aid}__frames"]; centers = states[f"{aid}__center_world0"]; yaws = states[f"{aid}__yaw_world0"]; prov = states[f"{aid}__provenance"]
        out.append({**actor, "states": [{"frame": int(f), "center": c.tolist(), "yaw": float(y), "provenance_code": int(p)} for f, c, y, p in zip(frames, centers, yaws, prov)]})
    return out
