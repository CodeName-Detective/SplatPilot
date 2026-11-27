"""EXPERIMENTAL physical association V2: observation-quality roles, anchor-only cannot-links and a
world-space occupancy path for stationary / queued vehicles.  Offline only; production untouched.

Roles (association layer only; static removal is unaffected):

* ``REMOVAL_ONLY``: the cluster proves dynamic LiDAR but is too weak or degenerate to define identity.
  It never seeds a chain, never creates a cannot-link and carries no size/yaw evidence.
* ``ASSOCIATION_SUPPORT``: may attach to an existing chain when the motion or occupancy evidence supports
  it; cannot create hard negative constraints on its own.
* ``IDENTITY_ANCHOR``: trustworthy enough to seed a chain and to create cannot-links; a subset
  (``strong_geometry``) additionally provides size evidence.

Criteria (general measurement quality, see :func:`classify_role` for the reasoning behind each).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..evidence import iter_clusters
from .physical_chains import (
    FRAME_DT, CannotLink, CannotLinkIndex, ObservationNode, PhysicalChain, PhysicalChainConfig, _chains_compatible, _group_same_frame,
    motion_regime, pair_cost,
)

REMOVAL_ONLY = "REMOVAL_ONLY"
ASSOCIATION_SUPPORT = "ASSOCIATION_SUPPORT"
IDENTITY_ANCHOR = "IDENTITY_ANCHOR"


@dataclass(frozen=True)
class QualityConfig:
    """Measurement-quality thresholds (physical, not scene-specific)."""

    # A LiDAR return set that does not even resolve the lower part of a car body cannot define identity;
    # a vehicle is at least ~1.2 m tall, so a cluster whose vertical extent stays below half a metre is a
    # ground patch, a mirror, a bumper edge or a mask spill (the Scene 1 sliver: 0.11 m).
    removal_only_max_height_m: float = 0.5
    removal_only_max_points: int = 25          # fewer returns cannot support a box or a centroid (sub-metre spacing at range)
    removal_only_max_extent_m: float = 0.5     # neither horizontal extent reaches half a metre: not a vehicle surface
    anchor_min_points: int = 40                # enough returns for a stable centroid (jitter << 1 m)
    anchor_min_height_m: float = 0.8           # lower bound of the plausible vehicle height range
    anchor_min_extent_m: float = 0.3           # both horizontal extents must be resolved (no line-like clusters)
    anchor_max_depth_m: float = 70.0           # beyond this the top LiDAR returns a handful of points per car
    anchor_border_margin_px: int = 4           # a mask touching the image border is truncated: centroid and size biased
    anchor_temporal_support_frames: int = 1    # the same 2D instance must persist in a neighbouring frame (no one-frame flicker)
    strong_min_points: int = 300
    strong_max_axis_ratio: float = 0.5
    strong_max_depth_m: float = 30.0
    strong_min_nodes: int = 5
    strong_max_length_range_m: float = 0.6     # full range, not IQR: a visibility trend must disqualify the estimate

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OccupancyConfig:
    """Stationary / queued path: persistent world-space occupancy instead of velocity prediction."""

    cell_m: float = 0.25
    centroid_gate_m: float = 2.5               # robust centroids of one parked car from different partial views
    min_overlap_fraction: float = 0.5          # fraction of the smaller footprint's cells covered by the other
    max_temporal_gap_frames: int = 50          # parked cars persist; bounded by the clip length
    footprint_percentile: float = 5.0          # robust BEV extent (5..95 percentile along the principal axes)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QualityInfo:
    role: str
    strong_geometry: bool
    reasons: list[str]
    points: int
    size: list[float] | None
    depth: float
    truncated: bool
    temporal_support: int

    def to_dict(self) -> dict:
        return asdict(self)


def classify_role(node: ObservationNode, *, bbox, resolution, temporal_support: int, config: QualityConfig) -> QualityInfo:
    size = None if node.size is None else [float(v) for v in node.size]
    length, width, height = (size if size is not None else [0.0, 0.0, 0.0])
    reasons: list[str] = []
    height_px, width_px = resolution
    truncated = False
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        m = config.anchor_border_margin_px
        truncated = x0 <= m or y0 <= m or x1 >= width_px - m or y1 >= height_px - m
    # --- removal-only: degenerate or too sparse to define identity
    if node.cluster_points < config.removal_only_max_points:
        reasons.append(f"points {node.cluster_points} < {config.removal_only_max_points}")
    if height < config.removal_only_max_height_m:
        reasons.append(f"height {height:.2f} m < {config.removal_only_max_height_m}")
    if max(length, width) < config.removal_only_max_extent_m:
        reasons.append(f"max horizontal extent {max(length, width):.2f} m < {config.removal_only_max_extent_m}")
    if reasons:
        return QualityInfo(REMOVAL_ONLY, False, reasons, node.cluster_points, size, node.cluster_depth, truncated, temporal_support)
    # --- anchor conditions
    if node.cluster_points < config.anchor_min_points:
        reasons.append(f"points {node.cluster_points} < {config.anchor_min_points}")
    if height < config.anchor_min_height_m:
        reasons.append(f"height {height:.2f} m < {config.anchor_min_height_m}")
    if min(length, width) < config.anchor_min_extent_m:
        reasons.append(f"min horizontal extent {min(length, width):.2f} m < {config.anchor_min_extent_m}")
    if node.cluster_depth > config.anchor_max_depth_m:
        reasons.append(f"depth {node.cluster_depth:.0f} m > {config.anchor_max_depth_m}")
    if truncated:
        reasons.append("mask truncated by the image border")
    if temporal_support < config.anchor_temporal_support_frames:
        reasons.append("no neighbouring-frame detection of the same 2D instance")
    if reasons:
        return QualityInfo(ASSOCIATION_SUPPORT, False, reasons, node.cluster_points, size, node.cluster_depth, truncated, temporal_support)
    ratio = float(node.raw.get("axis_ratio") or 0.0)
    strong = bool(node.plausible and node.cluster_points >= config.strong_min_points and ratio <= config.strong_max_axis_ratio
                  and node.cluster_depth <= config.strong_max_depth_m and not truncated)
    return QualityInfo(IDENTITY_ANCHOR, strong, ["all anchor criteria met"], node.cluster_points, size, node.cluster_depth, truncated, temporal_support)


# ------------------------------------------------------------------------------------- loading
def load_nodes_v2(extraction_dir: str | Path, quality: QualityConfig = QualityConfig()):
    """Nodes with quality roles and their accepted cluster points in world0 (from the measured-cluster evidence)."""
    from .physical_chains import load_observation_nodes

    extraction_dir = Path(extraction_dir)
    nodes = load_observation_nodes(extraction_dir)
    tracks = json.loads((extraction_dir / "car_tracklets_2d.json").read_text())
    source = json.loads((extraction_dir / "seamseg_source.json").read_text())
    resolution = {camera: tuple(v["resolution"]) for camera, v in source["sources"].items()}
    bbox_of, track_frames = {}, {}
    for camera, track_list in tracks.items():
        for t in track_list:
            frames = {o["frame"] for o in t["observations"]}
            for o in t["observations"]:
                bbox_of[(camera, o["frame"], o["local_id"])] = o["bbox"]
                track_frames[(camera, o["frame"], o["local_id"])] = frames
    points = {}
    for record, _, _, _, world0 in iter_clusters(extraction_dir):
        points[(record["frame"], record["camera"], record["seamseg_id"])] = world0
    roles: dict[tuple, QualityInfo] = {}
    for node in nodes:
        frames = track_frames.get((node.camera, node.frame, node.seamseg_id), set())
        support = sum(1 for d in (-1, 1) if node.frame + d in frames)
        roles[node.key] = classify_role(node, bbox=bbox_of.get((node.camera, node.frame, node.seamseg_id)), resolution=resolution.get(node.camera, (10**9, 10**9)),
                                        temporal_support=support, config=quality)
    return nodes, roles, points


# ------------------------------------------------------------------------------ cannot-links v2
def build_cannot_links_v2(nodes, roles, config: PhysicalChainConfig) -> tuple[list[CannotLink], list[dict], int]:
    """Anchor-only cannot-links with quality provenance; also returns the constraints discarded for low quality."""
    from .physical_chains import build_cannot_links

    all_links = build_cannot_links(nodes, config)
    kept, discarded = [], 0
    provenance = []
    for link in all_links:
        qa, qb = roles[link.node_a], roles[link.node_b]
        if qa.role == IDENTITY_ANCHOR and qb.role == IDENTITY_ANCHOR:
            kept.append(link)
            provenance.append({**link.to_dict(), "quality_a": {"role": qa.role, "points": qa.points, "size": qa.size, "depth": round(qa.depth, 1)},
                               "quality_b": {"role": qb.role, "points": qb.points, "size": qb.size, "depth": round(qb.depth, 1)}})
        else:
            discarded += 1
    return kept, provenance, discarded


# ------------------------------------------------------------------------------ occupancy
@dataclass
class Occupancy:
    centroid: np.ndarray            # robust (median) BEV centroid of the accumulated cluster points
    cells: set[tuple[int, int]]     # occupied BEV cells (cell_m grid, world0)
    extent: list[float]             # robust footprint extents along the principal axes (5..95 percentile)
    n_points: int
    n_nodes: int


def chain_occupancy(chain: PhysicalChain, roles, points, config: OccupancyConfig) -> Occupancy | None:
    parts = [points[n.key] for n in chain.nodes if n.key in points and roles[n.key].role != REMOVAL_ONLY]
    if not parts:
        return None
    xy = np.concatenate(parts)[:, :2].astype(np.float64)
    centroid = np.median(xy, axis=0)
    cells = {(int(np.floor(x / config.cell_m)), int(np.floor(y / config.cell_m))) for x, y in xy}
    centered = xy - xy.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    local = centered @ vectors
    lo, hi = np.percentile(local, [config.footprint_percentile, 100 - config.footprint_percentile], axis=0)
    return Occupancy(centroid, cells, sorted((hi - lo).tolist(), reverse=True), int(len(xy)), len(parts))


def occupancy_compatible(a: Occupancy, b: Occupancy, config: OccupancyConfig) -> tuple[bool, dict]:
    distance = float(np.linalg.norm(a.centroid - b.centroid))
    overlap = len(a.cells & b.cells) / max(1, min(len(a.cells), len(b.cells)))
    ok = distance <= config.centroid_gate_m and overlap >= config.min_overlap_fraction
    return ok, {"centroid_distance_m": round(distance, 2), "cell_overlap_fraction": round(overlap, 2), "extent_a": [round(v, 2) for v in a.extent], "extent_b": [round(v, 2) for v in b.extent]}


def strong_geometry(chain: PhysicalChain, roles, quality: QualityConfig) -> dict | None:
    sizes = np.array([n.size for n in chain.nodes if roles[n.key].strong_geometry])
    if len(sizes) < quality.strong_min_nodes:
        return None
    if sizes[:, 0].max() - sizes[:, 0].min() > quality.strong_max_length_range_m:
        return None
    return {"length": float(np.median(sizes[:, 0])), "width": float(np.median(sizes[:, 1])), "n": int(len(sizes)), "length_range": [float(sizes[:, 0].min()), float(sizes[:, 0].max())]}


# ------------------------------------------------------------------------------ association
def associate_v2(nodes, roles, points, config: PhysicalChainConfig = PhysicalChainConfig(), quality: QualityConfig = QualityConfig(),
                 occupancy: OccupancyConfig = OccupancyConfig(), diagnostics: dict | None = None) -> list[PhysicalChain]:
    """Anchor-seeded motion association, then motion merges (moving) and occupancy merges (stationary / queued)."""
    links, provenance, discarded = build_cannot_links_v2(nodes, roles, config)
    cannot = CannotLinkIndex(links)
    unassigned: list[ObservationNode] = []
    by_frame: dict[int, list[ObservationNode]] = {}
    for node in nodes:
        if roles[node.key].role != REMOVAL_ONLY:
            by_frame.setdefault(node.frame, []).append(node)
    chains: list[PhysicalChain] = []
    for frame in sorted(by_frame):
        groups = _group_same_frame(by_frame[frame], config)
        active = [c for c in chains if 0 < frame - c.last_frame <= config.max_gap_frames]
        cost = np.full((len(active), len(groups)), np.inf)
        for i, chain in enumerate(active):
            for j, group in enumerate(groups):
                values = [v for v in (pair_cost(chain, node, config) for node in group) if v is not None]
                if values and not any(cannot.conflicts(chain, PhysicalChain(-1, [n])) for n in group):
                    cost[i, j] = min(values)
        assigned: set[int] = set()
        if active and groups:
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e6))
            for i, j in zip(rows, cols):
                if np.isfinite(cost[i, j]):
                    active[i].nodes.extend(groups[j])
                    assigned.add(j)
        for j, group in enumerate(groups):
            if j in assigned:
                continue
            if any(roles[n.key].role == IDENTITY_ANCHOR for n in group):
                chains.append(PhysicalChain(len(chains), list(group)))
            else:
                unassigned.extend(group)
    for chain in chains:
        chain.nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
    # second chance for unassigned support nodes: attach to a chain that (later) became compatible in time and space
    still_unassigned = []
    for node in sorted(unassigned, key=lambda n: n.frame):
        best = None
        for chain in chains:
            if node.frame in set(chain.frames):
                continue
            temp = PhysicalChain(-1, [node])
            if cannot.conflicts(chain, temp):
                continue
            if _chains_compatible(chain, temp, config):
                distance = float(np.linalg.norm(chain.position(min(chain.frames, key=lambda f: abs(f - node.frame))) - node.center_world0[:2]))
                if best is None or distance < best[0]:
                    best = (distance, chain)
        if best is not None:
            best[1].nodes.append(node)
            best[1].nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
        else:
            still_unassigned.append(node)
    merges: list[dict] = []
    chains = _merge_v2(chains, roles, points, cannot, config, quality, occupancy, merges)
    if diagnostics is not None:
        diagnostics.update({"cannot_links": links, "cannot_link_provenance": provenance, "cannot_links_discarded_low_quality": discarded,
                            "cannot_index": cannot, "unassigned": still_unassigned, "merges": merges})
    return [c for c in chains if len(c.nodes) >= config.min_chain_nodes]


def _merge_v2(chains, roles, points, cannot, config, quality, occupancy, log):
    chains = [PhysicalChain(c.chain_id, list(c.nodes)) for c in chains]
    merged = True
    while merged:
        merged = False
        chains.sort(key=lambda c: (-len(c.nodes), c.chain_id))
        for i in range(len(chains)):
            for j in range(i + 1, len(chains)):
                a, b = chains[i], chains[j]
                conflicts = cannot.conflicts(a, b)
                if conflicts:
                    continue
                ga, gb = strong_geometry(a, roles, quality), strong_geometry(b, roles, quality)
                if ga and gb and (abs(ga["length"] - gb["length"]) > config.geometry_conflict_length_m or abs(ga["width"] - gb["width"]) > config.geometry_conflict_width_m):
                    log.append({"chains": [a.chain_id, b.chain_id], "decision": "refused", "reason": "strong_geometry_conflict", "a": ga, "b": gb})
                    continue
                regimes = (motion_regime(a, config)["regime"], motion_regime(b, config)["regime"])
                reason = None
                if min(b.frames) - max(a.frames) <= config.max_gap_frames and min(a.frames) - max(b.frames) <= config.max_gap_frames:
                    if _chains_compatible(a, b, config) and _chains_compatible(b, a, config):
                        reason = "motion_fragment"
                if reason is None and all(r != "moving" for r in regimes):
                    if min(b.frames) - max(a.frames) <= occupancy.max_temporal_gap_frames and min(a.frames) - max(b.frames) <= occupancy.max_temporal_gap_frames:
                        oa, ob = chain_occupancy(a, roles, points, occupancy), chain_occupancy(b, roles, points, occupancy)
                        if oa and ob:
                            ok, detail = occupancy_compatible(oa, ob, occupancy)
                            if ok:
                                reason = "stationary_occupancy"
                                log.append({"chains": [a.chain_id, b.chain_id], "decision": "merged", "reason": reason, "regimes": regimes, **detail})
                if reason is None:
                    continue
                if reason == "motion_fragment":
                    log.append({"chains": [a.chain_id, b.chain_id], "decision": "merged", "reason": reason, "regimes": regimes})
                a.nodes.extend(b.nodes)
                a.nodes.sort(key=lambda n: (n.frame, n.camera, n.seamseg_id))
                del chains[j]
                merged = True
                break
            if merged:
                break
    for index, chain in enumerate(chains):
        chain.chain_id = index
    return chains


def report_v2(chains, nodes, roles, points, extraction_dir, diagnostics, config: PhysicalChainConfig, quality: QualityConfig, occupancy: OccupancyConfig) -> dict:
    from .physical_chains import chain_report

    base = chain_report(chains, extraction_dir, config, {"cannot_index": diagnostics["cannot_index"], "cannot_links": diagnostics["cannot_links"], "prevented_merges": []})
    role_counts = {REMOVAL_ONLY: 0, ASSOCIATION_SUPPORT: 0, IDENTITY_ANCHOR: 0}
    strong = 0
    for q in roles.values():
        role_counts[q.role] += 1
        strong += q.strong_geometry
    for chain_entry in base["chains"]:
        chain = next(c for c in chains if c.chain_id == chain_entry["chain_id"])
        chain_entry["roles"] = {r: sum(roles[n.key].role == r for n in chain.nodes) for r in role_counts}
        chain_entry["strong_geometry"] = strong_geometry(chain, roles, quality)
        occ = chain_occupancy(chain, roles, points, occupancy)
        chain_entry["occupancy"] = None if occ is None else {"centroid": [round(float(v), 2) for v in occ.centroid], "cells": len(occ.cells), "extent_m": [round(v, 2) for v in occ.extent], "points": occ.n_points}
    base.update({
        "version": "v2", "quality_config": quality.to_dict(), "occupancy_config": occupancy.to_dict(),
        "role_counts": role_counts, "strong_geometry_observations": strong,
        "removal_only_examples": [{"key": list(k), **q.to_dict()} for k, q in roles.items() if q.role == REMOVAL_ONLY][:25],
        "cannot_links_kept": len(diagnostics["cannot_links"]), "cannot_links_discarded_low_quality": diagnostics["cannot_links_discarded_low_quality"],
        "cannot_link_provenance_sample": diagnostics["cannot_link_provenance"][:50],
        "unassigned": [{"key": list(n.key), "track_id": n.track_id, "role": roles[n.key].role, "reasons": roles[n.key].reasons, "center_world0": [round(float(v), 2) for v in n.center_world0]} for n in diagnostics["unassigned"]],
        "merges": diagnostics["merges"],
    })
    return base
