"""Measured dynamic-cluster evidence: the exact LiDAR points of every accepted SeamSeg-associated cluster.

Every accepted observation of the actor pipeline (an in-mask depth cluster
with at least ``LidarAssociationConfig.min_cluster_points`` points) is a
first-class :class:`DynamicRemovalEvidence` record, independent of whether
the PCA box fitted to it is plausible or whether the candidate it belongs to
is admitted to the actor inventory.  Static LiDAR construction removes these
points exactly (in addition to the inventory boxes), so a vehicle that is seen
but never receives a plausible box no longer leaks into the background.

Index basis: ``lidar_row_indices`` index the rows of
``load_lidar_xyz(raw.lidar_path(frame))`` (parquet rows after sentinel
removal, before the LiDAR extrinsic), i.e. the arrays returned by
``RawScene.lidar_points_base(frame)``.  ``mask_indices`` are the rows whose
projection falls into the SeamSeg mask; ``lidar_row_indices`` (the selected
cluster) is a subset of them.

On disk (``actor_extraction/``): ``measured_clusters.json`` (portable index,
one record per cluster with counts and depth statistics) and
``measured_clusters.npz`` (concatenated integer/float arrays addressed by the
offsets recorded in the index).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MEASURED_CLUSTER = "measured_cluster"
EVIDENCE_INDEX_NAME = "measured_clusters.json"
EVIDENCE_ARRAYS_NAME = "measured_clusters.npz"
EVIDENCE_VERSION = 1
LIDAR_ROW_BASIS = "rows of load_lidar_xyz(lidar_top/<frame>.parquet) after sentinel removal (== RawScene.lidar_points_base(frame) rows)"


@dataclass
class DynamicRemovalEvidence:
    frame: int
    camera: str
    seamseg_id: int
    track_id: int
    mask_indices: np.ndarray            # int64, in-mask LiDAR rows
    lidar_row_indices: np.ndarray       # int64, selected cluster rows (subset of mask_indices)
    cluster_base: np.ndarray            # float32 (N, 3) base frame
    cluster_world0: np.ndarray          # float32 (N, 3) world0 frame
    depth_min: float
    depth_median: float
    depth_max: float
    box_plausible: bool | None = None   # plausibility of the PCA box fitted to this cluster (informational)
    provenance: str = MEASURED_CLUSTER
    extra: dict = field(default_factory=dict)

    @property
    def n_points(self) -> int:
        return int(len(self.lidar_row_indices))

    def to_index_record(self, offset_mask: int, offset_cluster: int) -> dict:
        return {
            "frame": int(self.frame), "camera": self.camera, "seamseg_id": int(self.seamseg_id), "track_id": int(self.track_id),
            "n_mask_points": int(len(self.mask_indices)), "n_cluster_points": self.n_points,
            "depth_min": float(self.depth_min), "depth_median": float(self.depth_median), "depth_max": float(self.depth_max),
            "box_plausible": self.box_plausible, "provenance": self.provenance,
            "mask_offset": int(offset_mask), "cluster_offset": int(offset_cluster),
        }


def write_evidence(directory: str | Path, clusters: list[DynamicRemovalEvidence], *, lidar_to_base_identity: bool | None = None) -> dict:
    """Write the index + arrays; returns the index payload."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    records = []
    mask_parts, cluster_parts, base_parts, world0_parts = [], [], [], []
    offset_mask = offset_cluster = 0
    for cluster in sorted(clusters, key=lambda c: (c.frame, c.camera, c.seamseg_id)):
        records.append(cluster.to_index_record(offset_mask, offset_cluster))
        mask_parts.append(np.asarray(cluster.mask_indices, dtype=np.int64))
        cluster_parts.append(np.asarray(cluster.lidar_row_indices, dtype=np.int64))
        base_parts.append(np.asarray(cluster.cluster_base, dtype=np.float32).reshape(-1, 3))
        world0_parts.append(np.asarray(cluster.cluster_world0, dtype=np.float32).reshape(-1, 3))
        offset_mask += len(mask_parts[-1])
        offset_cluster += len(cluster_parts[-1])
    arrays = {
        "mask_indices": np.concatenate(mask_parts) if mask_parts else np.zeros(0, np.int64),
        "cluster_indices": np.concatenate(cluster_parts) if cluster_parts else np.zeros(0, np.int64),
        "cluster_base": np.concatenate(base_parts) if base_parts else np.zeros((0, 3), np.float32),
        "cluster_world0": np.concatenate(world0_parts) if world0_parts else np.zeros((0, 3), np.float32),
    }
    temporary = directory / f".{EVIDENCE_ARRAYS_NAME}.tmp"
    with open(temporary, "wb") as handle:
        np.savez(handle, **arrays)
    temporary.replace(directory / EVIDENCE_ARRAYS_NAME)
    index = {
        "version": EVIDENCE_VERSION, "provenance": MEASURED_CLUSTER, "lidar_row_basis": LIDAR_ROW_BASIS,
        "lidar_to_base_identity": lidar_to_base_identity, "arrays": EVIDENCE_ARRAYS_NAME,
        "clusters": len(records), "points": int(arrays["cluster_indices"].shape[0]), "records": records,
    }
    from ..metadata import write_json_atomic

    write_json_atomic(directory / EVIDENCE_INDEX_NAME, index)
    return index


def load_evidence(directory: str | Path) -> tuple[dict, dict]:
    """Return ``(index, arrays)`` of a written evidence set (raises when absent or inconsistent)."""
    directory = Path(directory)
    with open(directory / EVIDENCE_INDEX_NAME, encoding="utf-8") as handle:
        index = json.load(handle)
    if index.get("version") != EVIDENCE_VERSION or index.get("provenance") != MEASURED_CLUSTER:
        raise ValueError(f"{directory}: unsupported measured-cluster evidence {index.get('version')!r}/{index.get('provenance')!r}")
    with np.load(directory / index.get("arrays", EVIDENCE_ARRAYS_NAME)) as data:
        arrays = {key: data[key] for key in data.files}
    if arrays["cluster_indices"].shape[0] != index["points"] or len(index["records"]) != index["clusters"]:
        raise ValueError(f"{directory}: measured-cluster evidence index and arrays disagree")
    return index, arrays


def cluster_rows_by_frame(directory: str | Path) -> dict[int, np.ndarray]:
    """``{frame: sorted unique LiDAR row indices of every accepted cluster}`` for static removal."""
    index, arrays = load_evidence(directory)
    rows: dict[int, list[np.ndarray]] = {}
    indices = arrays["cluster_indices"]
    for record in index["records"]:
        start = record["cluster_offset"]
        rows.setdefault(int(record["frame"]), []).append(indices[start:start + record["n_cluster_points"]])
    return {frame: np.unique(np.concatenate(parts)) for frame, parts in rows.items()}


def iter_clusters(directory: str | Path):
    """Yield ``(record, mask_rows, cluster_rows, cluster_base, cluster_world0)`` for every stored cluster."""
    index, arrays = load_evidence(directory)
    for record in index["records"]:
        m0, n_m = record["mask_offset"], record["n_mask_points"]
        c0, n_c = record["cluster_offset"], record["n_cluster_points"]
        yield record, arrays["mask_indices"][m0:m0 + n_m], arrays["cluster_indices"][c0:c0 + n_c], arrays["cluster_base"][c0:c0 + n_c], arrays["cluster_world0"][c0:c0 + n_c]
