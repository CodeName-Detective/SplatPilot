"""3D observations: one per 2D observation whose mask captured LiDAR points.

Output schema (identical to the historical ``car_3d_observations.json``)::

    frame, camera, seamseg_id, class, score, bbox, mask_points, cluster_points,
    cluster_depth_median, center_base, center_world0, size, yaw_base, yaw_world0, plausible
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .box3d import estimate_box, is_plausible
from .config import ActorExtractionConfig
from .evidence import DynamicRemovalEvidence
from .geometry import transform_point, transform_yaw, world0_from_frame
from .instances import Detection
from .lidar_association import associate_mask, select_cluster
from .tracking_2d import Track2D


def observe(
    detection: Detection,
    points_base: np.ndarray,
    camera_calibration: dict,
    T_world0_from_frame: np.ndarray,
    config: ActorExtractionConfig,
) -> dict | None:
    """Historical observation record (``None`` when no accepted cluster exists)."""
    result = observe_with_evidence(detection, points_base, camera_calibration, T_world0_from_frame, config, track_id=-1)
    return None if result is None else result[0]


def observe_with_evidence(
    detection: Detection,
    points_base: np.ndarray,
    camera_calibration: dict,
    T_world0_from_frame: np.ndarray,
    config: ActorExtractionConfig,
    *,
    track_id: int,
) -> tuple[dict, DynamicRemovalEvidence] | None:
    """Observation record plus the exact cluster evidence behind it."""
    association = associate_mask(points_base, detection.mask(), camera_calibration, config.association)
    if len(association.mask_indices) == 0:
        return None
    cluster_local = select_cluster(association.depths, config.cluster)
    if len(cluster_local) < max(config.association.min_cluster_points, 2):
        return None
    cluster = association.mask_indices[cluster_local]
    cluster_base = points_base[cluster]
    box = estimate_box(cluster_base, config.box)
    plausible = bool(is_plausible(box.size, config.box))
    depths = association.depths[cluster_local]
    T = np.asarray(T_world0_from_frame, dtype=np.float64)
    evidence = DynamicRemovalEvidence(
        frame=detection.frame, camera=detection.camera, seamseg_id=detection.local_id, track_id=int(track_id),
        mask_indices=np.asarray(association.mask_indices, dtype=np.int64), lidar_row_indices=np.asarray(cluster, dtype=np.int64),
        cluster_base=cluster_base.astype(np.float32), cluster_world0=((T[:3, :3] @ cluster_base.T).T + T[:3, 3]).astype(np.float32),
        depth_min=float(depths.min()), depth_median=float(np.median(depths)), depth_max=float(depths.max()), box_plausible=plausible,
    )
    record = {
        "frame": detection.frame,
        "camera": detection.camera,
        "seamseg_id": detection.local_id,
        "class": detection.class_id,
        "score": detection.score,
        "bbox": list(detection.bbox),
        "mask_points": int(len(association.mask_indices)),
        "cluster_points": int(len(cluster)),
        "cluster_depth_median": float(np.median(depths)),
        "center_base": box.center.tolist(),
        "center_world0": transform_point(T_world0_from_frame, box.center).tolist(),
        "size": box.size.tolist(),
        "yaw_base": box.yaw,
        "yaw_world0": transform_yaw(T_world0_from_frame, box.yaw),
        "plausible": plausible,
        # diagnostics added by the reconstruction (not in the historical schema)
        "orientation_axis_ratio": box.axis_ratio,
        "orientation_ambiguous": box.orientation_ambiguous,
    }
    return record, evidence


def observe_tracks(
    tracks: list[Track2D],
    *,
    lidar_points_base: Callable[[int], np.ndarray],
    camera_calibration: dict,
    ego_pose: Callable[[int], np.ndarray],
    first_frame: int,
    config: ActorExtractionConfig,
) -> tuple[list[dict], dict[tuple[int, int], dict]]:
    """Return ``(observations ordered by (frame, camera, seamseg_id), lookup by (track_id, frame))``."""
    observations, by_track_frame, _ = observe_tracks_with_evidence(
        tracks, lidar_points_base=lidar_points_base, camera_calibration=camera_calibration, ego_pose=ego_pose,
        first_frame=first_frame, config=config,
    )
    return observations, by_track_frame


def observe_tracks_with_evidence(
    tracks: list[Track2D],
    *,
    lidar_points_base: Callable[[int], np.ndarray],
    camera_calibration: dict,
    ego_pose: Callable[[int], np.ndarray],
    first_frame: int,
    config: ActorExtractionConfig,
) -> tuple[list[dict], dict[tuple[int, int], dict], list[DynamicRemovalEvidence]]:
    """Like :func:`observe_tracks`, additionally returning one :class:`DynamicRemovalEvidence` per observation."""
    T0 = ego_pose(first_frame)
    by_track_frame: dict[tuple[int, int], dict] = {}
    by_frame: dict[int, list[tuple[Track2D, Detection]]] = {}
    for track in tracks:
        for detection in track.observations:
            by_frame.setdefault(detection.frame, []).append((track, detection))
    results: dict[tuple[int, int], dict] = {}
    evidence: list[DynamicRemovalEvidence] = []
    for frame in sorted(by_frame):
        points = lidar_points_base(frame)
        T_world0 = world0_from_frame(T0, ego_pose(frame))
        for track, detection in by_frame[frame]:
            result = observe_with_evidence(detection, points, camera_calibration, T_world0, config, track_id=track.track_id)
            if result is not None:
                results[(track.track_id, frame)] = result[0]
                evidence.append(result[1])
    for track in tracks:
        for detection in track.observations:
            record = results.get((track.track_id, detection.frame))
            if record is not None:
                by_track_frame[(track.track_id, detection.frame)] = record
    observations = sorted(results.values(), key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]))
    evidence.sort(key=lambda e: (e.frame, e.camera, e.seamseg_id))
    return observations, by_track_frame, evidence
