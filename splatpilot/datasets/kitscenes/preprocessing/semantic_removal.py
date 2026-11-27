"""Six-camera SegFormer vehicle-cluster evidence (removal-only layer, validated offline as policy "B1").

Every converted HUGSIM camera already carries a SegFormer Cityscapes class map
(``semantics/<camera>/<frame>.npy``).  The dataset-supplied SeamSeg instances
exist only for two ring cameras, so a vehicle that is beside the ego or only in
a side view leaves its LiDAR returns in the static/ground clouds (Scene 3b
"Arteon": 85.8 % of its footprint survived).  This layer closes that gap using
semantics only:

1. per camera and frame, the vehicle mask (``car``/``truck``/``bus``) is split
   into 8-connected components (pseudo-instances);
2. the raw top-LiDAR scan is projected into the camera exactly like the static
   builder does (``projection.assign_best_view``: depth > 0.1 m, rounded pixel);
3. the depths of the points landing on one component are clustered with the
   existing one-dimensional DBSCAN of the actor extraction (eps 0.4 m,
   min_samples 10, clusters below ``min_cluster_points`` dropped);
4. only the NEAREST cluster of the component is kept: it is the surface the
   camera actually sees, everything behind it (background visible to the LiDAR
   through parallax) is rejected.

The result is REMOVAL-ONLY evidence: raw LiDAR row indices per frame with full
provenance.  It creates no actor identity, no physical chain, no training
actor and no RGB training mask, and it never touches the SeamSeg-based actor
extraction, whose outputs stay byte-identical.

Row basis: the rows of ``RawScene.lidar_points_base(frame)`` (identical to the
measured-cluster evidence).  On disk (``removal_evidence/``):
``segformer_vehicle_clusters.json`` (index) + ``.npz`` (row arrays).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .actor_extraction.config import ClusterConfig, LidarAssociationConfig, SemanticRemovalConfig
from .actor_extraction.lidar_association import dbscan_1d
from .metadata import group_frames_by_raw_index, semantic_path_for, write_json_atomic
from .raw import RawScene

SEGFORMER_VEHICLE_CLUSTER = "segformer_vehicle_cluster"
SEMANTIC_EVIDENCE_DIRNAME = "removal_evidence"
SEMANTIC_EVIDENCE_INDEX_NAME = "segformer_vehicle_clusters.json"
SEMANTIC_EVIDENCE_ARRAYS_NAME = "segformer_vehicle_clusters.npz"
SEMANTIC_EVIDENCE_VERSION = 1
LIDAR_ROW_BASIS = "rows of load_lidar_xyz(lidar_top/<frame>.parquet) after sentinel removal (== RawScene.lidar_points_base(frame) rows)"
MIN_DEPTH = 0.1  # identical to projection.assign_best_view


@dataclass
class SemanticVehicleCluster:
    """The nearest LiDAR depth cluster of one SegFormer vehicle component in one camera and frame."""

    frame: int
    camera: str
    component_id: int
    semantic_classes: dict[int, int]     # {class id: pixel count} of the component
    component_pixels: int
    hit_row_indices: np.ndarray          # int64: every LiDAR row projecting onto the component
    lidar_row_indices: np.ndarray        # int64: rows of the selected (nearest) DBSCAN cluster
    cluster_label: int                   # DBSCAN label of the selected cluster within the component
    n_clusters: int                      # DBSCAN clusters (>= min_cluster_points) found in the component
    depth_min: float
    depth_median: float
    depth_max: float
    rejected_depth_median: float | None  # median depth of the rejected (farther) hits, if any
    provenance: str = SEGFORMER_VEHICLE_CLUSTER
    extra: dict = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(len(self.lidar_row_indices))

    def to_index_record(self, offset_hits: int, offset_cluster: int) -> dict:
        return {
            "frame": int(self.frame), "camera": self.camera, "component_id": int(self.component_id),
            "semantic_classes": {str(int(k)): int(v) for k, v in sorted(self.semantic_classes.items())},
            "component_pixels": int(self.component_pixels),
            "n_hit_points": int(len(self.hit_row_indices)), "n_cluster_points": self.n_points,
            "cluster_label": int(self.cluster_label), "n_clusters": int(self.n_clusters),
            "depth_min": float(self.depth_min), "depth_median": float(self.depth_median), "depth_max": float(self.depth_max),
            "rejected_depth_median": None if self.rejected_depth_median is None else float(self.rejected_depth_median),
            "provenance": self.provenance, "hit_offset": int(offset_hits), "cluster_offset": int(offset_cluster),
        }


def project_to_entry(entry: dict, xyz_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project HUGSIM-frame points into a converted camera entry exactly like ``assign_best_view``.

    Returns ``(u, v, depth, valid)``; ``valid`` requires depth > 0.1 m and a rounded pixel inside the image.
    """
    c2w = np.asarray(entry["camtoworld"], dtype=np.float64)
    w2c = np.linalg.inv(c2w)
    K = np.asarray(entry["intrinsics"], dtype=np.float64)
    xyz_cam = (w2c[:3, :3] @ xyz_h.T).T + w2c[:3, 3]
    depth = xyz_cam[:, 2]
    positive = depth > MIN_DEPTH
    proj = (K[:3, :3] @ xyz_cam.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = proj[:, :2] / proj[:, 2:3]
    u = np.round(uv[:, 0]).astype(np.int64)
    v = np.round(uv[:, 1]).astype(np.int64)
    height, width = int(entry["height"]), int(entry["width"])
    valid = positive & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, depth, valid


def semantic_clusters_for_scan(
    frame: int,
    xyz_h: np.ndarray,
    entries: list[dict],
    semantic_of: Callable[[dict], np.ndarray],
    config: SemanticRemovalConfig,
    association: LidarAssociationConfig,
    cluster: ClusterConfig,
) -> list[SemanticVehicleCluster]:
    """Nearest-cluster vehicle evidence of one scan (HUGSIM frame) over the given camera entries."""
    clusters: list[SemanticVehicleCluster] = []
    vehicle_classes = np.asarray(config.vehicle_classes, dtype=np.int64)
    for entry in entries:
        semantic = np.asarray(semantic_of(entry))
        if semantic.shape != (int(entry["height"]), int(entry["width"])):
            raise ValueError(f"{entry['rgb_path']}: semantic map {semantic.shape} does not match the entry size")
        vehicle = np.isin(semantic, vehicle_classes)
        if not vehicle.any():
            continue
        u, v, depth, valid = project_to_entry(entry, xyz_h)
        rows_valid = np.where(valid)[0]
        if not len(rows_valid):
            continue
        on_vehicle = vehicle[v[rows_valid], u[rows_valid]]
        hit_rows = rows_valid[on_vehicle]
        if not len(hit_rows):
            continue
        _, components = cv2.connectedComponents(vehicle.astype(np.uint8), connectivity=int(config.connectivity))
        component_of_hit = components[v[hit_rows], u[hit_rows]]
        camera = Path(entry["rgb_path"]).parent.name
        for component_id in np.unique(component_of_hit):
            rows = hit_rows[component_of_hit == component_id]
            depths = depth[rows]
            labels = dbscan_1d(depths, cluster.eps, cluster.min_samples)
            ids, counts = np.unique(labels[labels >= 0], return_counts=True)
            keep = ids[counts >= max(association.min_cluster_points, 2)]
            if not len(keep):
                continue
            medians = np.array([np.median(depths[labels == k]) for k in keep])
            order = np.argsort(medians, kind="stable")
            selected_labels = keep[order[:1]] if config.nearest_cluster_only else keep
            selected = np.isin(labels, selected_labels)
            selected_rows = rows[selected]
            rejected = depths[~selected]
            component_mask = components == component_id
            class_ids, class_counts = np.unique(semantic[component_mask], return_counts=True)
            clusters.append(SemanticVehicleCluster(
                frame=int(frame), camera=camera, component_id=int(component_id),
                semantic_classes={int(c): int(n) for c, n in zip(class_ids, class_counts)},
                component_pixels=int(component_mask.sum()),
                hit_row_indices=np.asarray(rows, dtype=np.int64), lidar_row_indices=np.asarray(selected_rows, dtype=np.int64),
                cluster_label=int(selected_labels[0]), n_clusters=int(len(keep)),
                depth_min=float(depths[selected].min()), depth_median=float(np.median(depths[selected])), depth_max=float(depths[selected].max()),
                rejected_depth_median=None if not len(rejected) else float(np.median(rejected)),
            ))
    return clusters


def build_segformer_vehicle_evidence(
    raw: RawScene,
    scene_root: str | Path,
    meta: dict,
    config: SemanticRemovalConfig,
    *,
    association: LidarAssociationConfig,
    cluster: ClusterConfig,
    log: Callable[[str], None] | None = None,
) -> tuple[list[SemanticVehicleCluster], dict]:
    """Six-camera vehicle-cluster evidence for every selected frame; returns ``(clusters, summary)``."""
    scene_root = Path(scene_root)
    frame_entries = group_frames_by_raw_index(meta["frames"])
    raw_frames = sorted(frame_entries)
    if raw_frames[0] != raw.frame_indices[0]:
        raise RuntimeError("metadata frames do not start at the selected raw frame")
    T_world_to_hugsim = raw.world_to_hugsim()
    cache: dict[str, np.ndarray] = {}

    def semantic_of(entry: dict) -> np.ndarray:
        path = str(semantic_path_for(scene_root, entry["rgb_path"]))
        if path not in cache:
            cache[path] = np.load(path)
        return cache[path]

    clusters: list[SemanticVehicleCluster] = []
    rejected_points = 0
    for raw_index in raw_frames:
        xyz_base = raw.lidar_points_base(raw_index)
        T_ego_world = raw.ego_pose(raw_index)
        xyz_world = (T_ego_world[:3, :3] @ xyz_base.T).T + T_ego_world[:3, 3]
        xyz_h = (T_world_to_hugsim[:3, :3] @ xyz_world.T).T + T_world_to_hugsim[:3, 3]
        found = semantic_clusters_for_scan(raw_index, xyz_h, frame_entries[raw_index], semantic_of, config, association, cluster)
        rejected_points += sum(len(c.hit_row_indices) - c.n_points for c in found)
        clusters.extend(found)
        cache.clear()
        if log is not None:
            log(f"[removal_evidence] frame {raw_index}: {len(found)} vehicle clusters, {sum(c.n_points for c in found)} points")
    per_frame_rows = _unique_rows_by_frame(clusters)
    summary = {
        "semantic_cluster_frames": len(per_frame_rows),
        "semantic_cluster_records": len(clusters),
        "semantic_cluster_points": int(sum(len(rows) for rows in per_frame_rows.values())),
        "semantic_rejected_background_points": int(rejected_points),
        "semantic_vehicle_classes": [int(c) for c in config.vehicle_classes],
        "semantic_cameras": sorted({c.camera for c in clusters}),
    }
    return clusters, summary


def _unique_rows_by_frame(clusters: list[SemanticVehicleCluster]) -> dict[int, np.ndarray]:
    rows: dict[int, list[np.ndarray]] = {}
    for record in clusters:
        rows.setdefault(int(record.frame), []).append(np.asarray(record.lidar_row_indices, dtype=np.int64))
    return {frame: np.unique(np.concatenate(parts)) for frame, parts in rows.items()}


def write_semantic_evidence(directory: str | Path, clusters: list[SemanticVehicleCluster], summary: dict | None = None,
                            *, lidar_to_base_identity: bool | None = None) -> dict:
    """Write index + arrays (sorted by frame, camera, component); returns the index payload."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records, hit_parts, cluster_parts = [], [], []
    offset_hits = offset_cluster = 0
    for record in sorted(clusters, key=lambda c: (c.frame, c.camera, c.component_id)):
        records.append(record.to_index_record(offset_hits, offset_cluster))
        hit_parts.append(np.asarray(record.hit_row_indices, dtype=np.int64))
        cluster_parts.append(np.asarray(record.lidar_row_indices, dtype=np.int64))
        offset_hits += len(hit_parts[-1])
        offset_cluster += len(cluster_parts[-1])
    arrays = {
        "hit_indices": np.concatenate(hit_parts) if hit_parts else np.zeros(0, np.int64),
        "cluster_indices": np.concatenate(cluster_parts) if cluster_parts else np.zeros(0, np.int64),
    }
    temporary = directory / f".{SEMANTIC_EVIDENCE_ARRAYS_NAME}.tmp"
    with open(temporary, "wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(directory / SEMANTIC_EVIDENCE_ARRAYS_NAME)
    index = {
        "version": SEMANTIC_EVIDENCE_VERSION, "provenance": SEGFORMER_VEHICLE_CLUSTER, "lidar_row_basis": LIDAR_ROW_BASIS,
        "lidar_to_base_identity": lidar_to_base_identity, "arrays": SEMANTIC_EVIDENCE_ARRAYS_NAME,
        "clusters": len(records), "points": int(arrays["cluster_indices"].shape[0]),
        "summary": dict(summary or {}), "records": records,
    }
    write_json_atomic(directory / SEMANTIC_EVIDENCE_INDEX_NAME, index)
    return index


def load_semantic_evidence(directory: str | Path) -> tuple[dict, dict]:
    """Return ``(index, arrays)`` of a written semantic evidence set (raises when absent or inconsistent)."""
    directory = Path(directory)
    with open(directory / SEMANTIC_EVIDENCE_INDEX_NAME, encoding="utf-8") as handle:
        index = json.load(handle)
    if index.get("version") != SEMANTIC_EVIDENCE_VERSION or index.get("provenance") != SEGFORMER_VEHICLE_CLUSTER:
        raise ValueError(f"{directory}: unsupported semantic evidence {index.get('version')!r}/{index.get('provenance')!r}")
    with np.load(directory / index.get("arrays", SEMANTIC_EVIDENCE_ARRAYS_NAME)) as data:
        arrays = {key: data[key] for key in data.files}
    if arrays["cluster_indices"].shape[0] != index["points"] or len(index["records"]) != index["clusters"]:
        raise ValueError(f"{directory}: semantic evidence index and arrays disagree")
    return index, arrays


def semantic_cluster_rows_by_frame(directory: str | Path) -> dict[int, np.ndarray]:
    """``{frame: sorted unique LiDAR rows of every selected vehicle cluster}`` for static removal."""
    index, arrays = load_semantic_evidence(directory)
    rows: dict[int, list[np.ndarray]] = {}
    indices = arrays["cluster_indices"]
    for record in index["records"]:
        start = record["cluster_offset"]
        rows.setdefault(int(record["frame"]), []).append(indices[start:start + record["n_cluster_points"]])
    return {frame: np.unique(np.concatenate(parts)) for frame, parts in rows.items()}


def iter_semantic_clusters(directory: str | Path):
    """Yield ``(record, hit_rows, cluster_rows)`` for every stored semantic vehicle cluster."""
    index, arrays = load_semantic_evidence(directory)
    for record in index["records"]:
        h0, n_h = record["hit_offset"], record["n_hit_points"]
        c0, n_c = record["cluster_offset"], record["n_cluster_points"]
        yield record, arrays["hit_indices"][h0:h0 + n_h], arrays["cluster_indices"][c0:c0 + n_c]
