"""End-to-end actor extraction for one raw KITScenes selection.

Stage artifacts are written as JSON into ``output_dir`` with the historical
file names so every stage can be compared against surviving references::

    seamseg_source.json            producer/category provenance, per-file digests, clip offset
    car_tracklets_2d.json          {camera: [track, ...]}
    car_3d_observations.json       [observation, ...]
    car_tracklets_with_3d.json     [tracklet, ...]
    car_3d_segments.json           [segment, ...]
    car_segment_link_candidates.json  {"all_candidates": [...], "mutual_best": [...]}
    poc_actor_candidates.json      [candidate, ...]
    actor_selection.json           inventory/training decisions with reasons + config
    instances_info.json            training-ready actors (metadata dynamics, HUGSIM actors)
    static_removal_boxes.json      actor inventory boxes incl. interpolated gaps (static LiDAR removal only)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from ..metadata import write_json_atomic
from ..raw import RawScene, file_digest
from .candidates import build_candidates
from .completion import complete_track, plausible_for_class
from .config import VERSION, ActorExtractionConfig, class_name
from .export import export_instances, select_actors
from .inventory import INTERPOLATED, annotate_candidates, export_removal_boxes
from .instances import (
    CAR_CATEGORY, GENERATED_SEAMSEG_DIRNAME, GENERATION_MANIFEST_NAME, GENERATION_STATUS, SEAMSEG_DIRNAME, SEAMSEG_GENERATOR,
    SEAMSEG_PRODUCER, SOURCE_DATASET_SUPPLIED, WEIGHTS_OPTION_HINT, SeamSegGenerationUnavailable, available_cameras,
    generation_requirements, load_frame_instances, resolve_seamseg_source, validate_frame_offsets,
)
from .linking import connected_components, link_candidates, mutual_best
from .motion_filter import ScanIndex, apply_motion_filter, observation_static_scores
from .ego_guard import ego_mask_for_camera, filter_detections
from .evidence import EVIDENCE_ARRAYS_NAME, EVIDENCE_INDEX_NAME, write_evidence
from .geometry import world0_from_frame
from .observations import observe_tracks_with_evidence
from .segments import build_segments
from .tracking_2d import track_camera
from .tracking_3d import track_world_cv
from .tracklets import build_tracklets, order_tracklets

ARTIFACT_NAMES = (
    "seamseg_source.json", "car_tracklets_2d.json", "car_3d_observations.json", "car_tracklets_with_3d.json",
    "car_3d_segments.json", "car_segment_link_candidates.json", "poc_actor_candidates.json",
    "actor_selection.json", "instances_info.json", "static_removal_boxes.json",
    EVIDENCE_INDEX_NAME, EVIDENCE_ARRAYS_NAME,
)


@dataclass
class ExtractionSummary:
    tracks_2d: int
    observations_2d: int
    observations_3d: int
    tracklets: int
    segments: int
    link_candidates: int
    mutual_links: int
    candidates: int
    ready: int
    inventory: int
    interpolated_removal_boxes: int
    actors: int
    seconds: float
    measured_clusters: int = 0
    measured_cluster_points: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def seamseg_generator(
    raw: RawScene, config: ActorExtractionConfig, frames, *, seamseg_weights=None, device: str = "cuda:0",
    log: Callable[[str], None] = print,
) -> Callable[[Path], dict]:
    """Closure that generates the clip's SeamSeg predictions into a directory (used by the source policy).

    Loads the ported network only when called; fails with
    :class:`SeamSegGenerationUnavailable` when weights or dependencies are missing.
    """
    manifest_holder: dict = {}

    def generate(target: Path) -> dict:
        missing = generation_requirements(seamseg_weights)
        if missing:
            raise SeamSegGenerationUnavailable(
                "SeamSeg predictions must be generated but the producer cannot run: " + "; ".join(missing) + f". {WEIGHTS_OPTION_HINT}"
            )
        from ..seamseg import generate_instances, load_seamseg_weights, resolve_weights_path

        weights = load_seamseg_weights(resolve_weights_path(seamseg_weights))
        manifest = generate_instances(raw, target, weights, config.cameras, frames, device=device, log=log)
        manifest_holder["manifest"] = manifest.to_dict()
        return manifest_holder["manifest"]

    generate.manifest_holder = manifest_holder  # type: ignore[attr-defined]
    return generate


def extract_actors(
    raw: RawScene,
    output_dir: str | Path,
    config: ActorExtractionConfig = ActorExtractionConfig(),
    *,
    log: Callable[[str], None] = print,
    seamseg_weights=None,
    device: str = "cuda:0",
) -> tuple[dict, ExtractionSummary]:
    """Run every stage, write artifacts, return ``(instances_info, summary)``.

    ``seamseg_weights`` (path, or ``None`` for the ``SPLATPILOT_SEAMSEG_WEIGHTS``
    environment variable) and ``device`` are only used when the source policy
    has to generate predictions into ``<output_dir>/../preprocessing/seamseg_instances``.
    """
    started = time.perf_counter()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    frames = list(raw.frame_indices)
    first_frame = frames[0]

    # ---- SeamSeg inputs: one consistent source for the whole clip, every selected frame present
    generator = seamseg_generator(raw, config, frames, seamseg_weights=seamseg_weights, device=device, log=log)
    source_dir, seamseg_source = resolve_seamseg_source(
        raw.root, output.parent, config.cameras, frames, mode=config.seamseg_source, generator=generator,
    )
    generation_info = None
    if seamseg_source != SOURCE_DATASET_SUPPLIED:
        manifest = generator.manifest_holder.get("manifest")
        if manifest is None:
            try:
                with open(source_dir / GENERATION_MANIFEST_NAME, encoding="utf-8") as handle:
                    manifest = json.load(handle)
            except (OSError, ValueError):
                manifest = None
        generation_info = {
            "status": GENERATION_STATUS,
            "generator": SEAMSEG_GENERATOR,
            **({k: manifest.get(k) for k in ("generation_id", "producer_version", "weights", "software")} if manifest else {"generation_manifest": "missing"}),
        }
        log(f"[actors] SeamSeg source: GENERATED ({GENERATION_STATUS.upper()}; approximates the historical producer, "
            f"generation {str(generation_info.get('generation_id') or '?')[:8]})")
    else:
        log("[actors] SeamSeg source: dataset-supplied (canonical)")
    missing_images = [str(raw.image_path(camera, frame)) for camera in config.cameras for frame in frames if not raw.image_path(camera, frame).is_file()]
    if missing_images and not config.allow_missing_images:
        raise FileNotFoundError(f"raw images backing the SeamSeg instances are missing, e.g. {missing_images[:3]}")
    if missing_images:
        log(f"[actors] {len(missing_images)} raw images missing; accepted (allow_missing_images: the extraction reads no pixels)")
    class_ids = tuple(int(c) for c in config.vehicle_classes)

    # ---- 2D tracking per camera
    tracks_by_camera = {}
    stems: dict[tuple[str, int], int] = {}
    source: dict = {}
    ego_guard_stats: dict = {}
    for camera in config.cameras:
        resolution = raw.calibration[camera]["resolution"]
        expected = (int(resolution["height"]), int(resolution["width"]))
        ego_mask = ego_mask_for_camera(camera, expected) if config.ego_mask.enabled else None
        detections = {}
        files = {}
        dropped_total: list[dict] = []
        for frame in frames:
            loaded = load_frame_instances(raw.root, camera, frame, class_id=config.car_class_id, expected_size=expected, instances_root=source_dir,
                                          class_ids=class_ids if class_ids != (config.car_class_id,) else None)
            kept, dropped = filter_detections(loaded.detections, ego_mask, config.ego_mask)
            dropped_total.extend(dropped)
            detections[frame] = kept
            stems[(camera, frame)] = loaded.rel_path_stem
            files[str(frame)] = {
                "sha256": file_digest(source_dir / camera / f"{frame:010d}.json"), "rel_path_stem": loaded.rel_path_stem,
                "instances": loaded.instance_count, "class_instances": len(loaded.detections),
                "batch_size": list(loaded.batch_size) if loaded.batch_size else None,
            }
        source[camera] = {"resolution": list(expected), "files": files}
        if config.ego_mask.enabled:
            ego_guard_stats[camera] = {"canonical_mask": ego_mask is not None, "dropped": len(dropped_total), "max_coverage": config.ego_mask.max_coverage, "dropped_detections": dropped_total}
            log(f"[actors] ego-hull guard {camera}: {len(dropped_total)} detections dropped (>= {config.ego_mask.max_coverage:.2f} inside the canonical ego mask)"
                if ego_mask is not None else f"[actors] ego-hull guard {camera}: no canonical ego mask for this camera; not filtered")
        tracks_by_camera[camera] = track_camera(detections, camera, config.tracking)
        log(f"[actors] {camera}: {len(tracks_by_camera[camera])} 2D tracks, "
            f"{sum(len(t.observations) for t in tracks_by_camera[camera])} observations")
    clip_offset = validate_frame_offsets(stems)
    write_json_atomic(output / "seamseg_source.json", {
        "source": seamseg_source, "source_mode": config.seamseg_source,
        "producer": SEAMSEG_PRODUCER, "category": CAR_CATEGORY, "class_id": config.car_class_id,
        **({"class_ids": list(class_ids), "class_names": [class_name(c) for c in class_ids]} if class_ids != (config.car_class_id,) else {}),
        **({"missing_images_accepted": len(missing_images)} if missing_images else {}),
        "directory": str(SEAMSEG_DIRNAME if seamseg_source == SOURCE_DATASET_SUPPLIED else GENERATED_SEAMSEG_DIRNAME),
        "generation": generation_info,
        **({"ego_mask_guard": ego_guard_stats} if ego_guard_stats else {}),
        "cameras": list(config.cameras),
        "frame_range": [frames[0], frames[-1]], "rel_path_clip_offset": clip_offset, "sources": source,
        "note": "instances index the synchronized frame timeline (timestamp.reference.txt); rel_path keeps the original capture number",
    })
    write_json_atomic(output / "car_tracklets_2d.json", {c: [t.to_dict() for t in ts] for c, ts in tracks_by_camera.items()})

    # ---- 3D observations (LiDAR association + box estimation)
    lidar_cache: dict[int, np.ndarray] = {}

    def lidar_points(frame: int) -> np.ndarray:
        if frame not in lidar_cache:
            lidar_cache[frame] = raw.lidar_points_base(frame)
            if len(lidar_cache) > 4:
                lidar_cache.pop(next(iter(lidar_cache)))
        return lidar_cache[frame]

    observations: list[dict] = []
    tracklets: list[dict] = []
    evidence = []
    by_track_frame_all: dict[tuple[str, int, int], dict] = {}   # (camera, 2D track id, frame) -> observation record
    tracklet_inputs = []
    for camera in config.cameras:
        obs, by_track_frame, camera_evidence = observe_tracks_with_evidence(
            tracks_by_camera[camera], lidar_points_base=lidar_points,
            camera_calibration=raw.calibration[camera], ego_pose=raw.ego_pose,
            first_frame=first_frame, config=config,
        )
        observations.extend(obs)
        evidence.extend(camera_evidence)
        by_track_frame_all.update({(camera, track_id, frame): record for (track_id, frame), record in by_track_frame.items()})
        tracklet_inputs.append((camera, by_track_frame))
    # exact measured dynamic clusters: first-class static-removal evidence, independent of box plausibility
    evidence_index = write_evidence(output, evidence, lidar_to_base_identity=bool(np.allclose(raw.lidar_to_base(), np.eye(4))))
    log(f"[actors] measured-cluster evidence: {evidence_index['clusters']} clusters, {evidence_index['points']} LiDAR points")
    # ---- class-aware plausibility for non-car classes, then box completion of single-face clusters (per 2D track)
    if class_ids != (config.car_class_id,):
        for o in observations:
            name = class_name(o.get("class", config.car_class_id))
            if name != "car":
                o["plausible"] = plausible_for_class(o["size"], name, config.box, config.completion)
    completion_stats = None
    if config.completion.enabled:
        cluster_of = {(e.frame, e.camera, e.seamseg_id): e.cluster_base for e in evidence}
        T_cache: dict[int, np.ndarray] = {}

        def T_world0(frame: int) -> np.ndarray:
            if frame not in T_cache:
                T_cache[frame] = world0_from_frame(T0_pose, raw.ego_pose(frame))
            return T_cache[frame]

        T0_pose = raw.ego_pose(first_frame)
        per_track: dict[tuple[str, int], list[dict]] = {}
        for (camera, track_id, frame), record in by_track_frame_all.items():
            per_track.setdefault((camera, track_id), []).append(record)
        completion_stats = {"completed": 0, "skipped": 0, "tracks": len(per_track)}
        for key in sorted(per_track):
            records = sorted(per_track[key], key=lambda o: o["frame"])
            counts = complete_track(records, lambda o: cluster_of[(o["frame"], o["camera"], o["seamseg_id"])], T_world0, config.completion, config.box)
            completion_stats["completed"] += counts["completed"]; completion_stats["skipped"] += counts["skipped"]
        log(f"[actors] box completion: {completion_stats['completed']} observations completed, {completion_stats['skipped']} not completable")
    for camera, by_track_frame in tracklet_inputs:
        tracklets.extend(build_tracklets(tracks_by_camera[camera], by_track_frame))
    observations.sort(key=lambda o: (o["frame"], o["camera"], o["seamseg_id"]))
    tracklets = order_tracklets(
        tracklets, {(o["frame"], o["camera"], o["seamseg_id"]): i for i, o in enumerate(observations)}
    )
    log(f"[actors] 3D observations: {len(observations)}; tracklets: {len(tracklets)}")
    write_json_atomic(output / "car_3d_observations.json", observations)
    write_json_atomic(output / "car_tracklets_with_3d.json", tracklets)

    # ---- segments, links, components, candidates
    if config.tracking3d.mode == "legacy":
        segments = build_segments(tracklets, config.segment)
        write_json_atomic(output / "car_3d_segments.json", segments)
        candidates_links = link_candidates(segments, config.link)
        mutual = mutual_best(candidates_links)
        write_json_atomic(output / "car_segment_link_candidates.json", {"all_candidates": candidates_links, "mutual_best": mutual})
        components = connected_components([s["segment_id"] for s in segments], mutual, config.link)
    elif config.tracking3d.mode == "world_cv":
        track2d = {}
        for camera, ts in tracks_by_camera.items():
            for t in ts:
                for det in t.observations:
                    track2d[(camera, det.frame, det.local_id)] = t.track_id
        segments = track_world_cv(observations, lambda o: track2d[(o["camera"], o["frame"], o["seamseg_id"])], config.tracking3d)
        write_json_atomic(output / "car_3d_segments.json", segments)
        candidates_links, mutual = [], []
        write_json_atomic(output / "car_segment_link_candidates.json", {"all_candidates": [], "mutual_best": [], "mode": "world_cv"})
        components = [[s["segment_id"]] for s in segments]
        log(f"[actors] world_cv tracking: {len(segments)} 3D tracks, {sum(len(s.get('secondary_observations', [])) for s in segments)} secondary observations")
    else:
        raise ValueError(f"unknown tracking3d.mode {config.tracking3d.mode!r}")
    candidates = build_candidates(segments, components, config.candidate)
    annotate_candidates(candidates, config.inventory, config.selection)
    motion_stats = None
    if config.motion_filter.enabled:
        T0_motion = raw.ego_pose(first_frame); T0_inv = np.linalg.inv(np.asarray(T0_motion, dtype=np.float64))
        frame_set = set(frames)

        def scan_world0(frame: int):
            if frame not in frame_set:
                return None
            T = T0_inv @ np.asarray(raw.ego_pose(frame), dtype=np.float64)
            points = raw.lidar_points_base(frame)
            return (T[:3, :3] @ points.T).T + T[:3, 3]

        cluster_world0_of_key = {(e.frame, e.camera, e.seamseg_id): e.cluster_world0 for e in evidence}
        scores = observation_static_scores(lambda o: cluster_world0_of_key[(o["frame"], o["camera"], o["seamseg_id"])], observations,
                                           ScanIndex(scan_world0), config.motion_filter)
        motion_stats = apply_motion_filter(candidates, scores, config.motion_filter)
        log(f"[actors] LiDAR motion filter: {motion_stats['demoted']} training candidates demoted as static ({motion_stats['scored']} candidates scored)")
    write_json_atomic(output / "poc_actor_candidates.json", candidates)
    ready = sum(c["ready_for_poc"] for c in candidates)
    inventory = [c for c in candidates if c["actor_inventory"]]
    log(f"[actors] segments {len(segments)}, link candidates {len(candidates_links)}, mutual {len(mutual)}, "
        f"components {len(candidates)}, ready {ready}, inventory {len(inventory)}")

    # ---- selection and export
    T0 = raw.ego_pose(first_frame)
    selected = select_actors(candidates, config.selection)
    instances, mapping = export_instances(selected, T0, config.selection)
    removal = export_removal_boxes(candidates, T0, config.inventory)
    interpolated = sum(p == INTERPOLATED for actor in removal.values() for p in actor["frame_annotations"]["provenance"])
    write_json_atomic(output / "actor_selection.json", {
        "version": VERSION, "config": config.to_dict(), "selected": mapping,
        "training_policy": "INFERRED POLICY: ready_for_poc and displacement_m > selection.min_displacement",
        "inventory_policy": "INFERRED POLICY: stable_size and n_plausible >= inventory.min_plausible_observations "
                            "and n_obs >= inventory.min_observations; internal gaps <= max_interpolation_gap interpolated for static removal",
        "candidates": [
            {k: c.get(k) for k in ("poc_actor_id", "component_segments", "n_obs", "n_plausible", "displacement_m",
                                   "actor_inventory", "rejection_reason", "training_ready", "training_rejection_reason")
                                  + (("lidar_static_fraction", "lidar_moving_observations") if config.motion_filter.enabled else ())}
            for c in candidates
        ],
        "inventory_count": len(inventory), "training_ready_count": len(instances), "interpolated_removal_boxes": interpolated,
        **({"completion": completion_stats} if completion_stats else {}),
        **({"motion_filter": motion_stats} if motion_stats else {}),
        **({"ego_mask_guard": {c: {k: v for k, v in st.items() if k != "dropped_detections"} for c, st in ego_guard_stats.items()}} if ego_guard_stats else {}),
    })
    write_json_atomic(output / "instances_info.json", instances)
    write_json_atomic(output / "static_removal_boxes.json", removal)
    summary = ExtractionSummary(
        tracks_2d=sum(len(t) for t in tracks_by_camera.values()),
        observations_2d=sum(len(t.observations) for ts in tracks_by_camera.values() for t in ts),
        observations_3d=len(observations), tracklets=len(tracklets), segments=len(segments),
        link_candidates=len(candidates_links), mutual_links=len(mutual), candidates=len(candidates),
        ready=ready, inventory=len(inventory), interpolated_removal_boxes=interpolated,
        actors=len(instances), seconds=time.perf_counter() - started,
        measured_clusters=evidence_index["clusters"], measured_cluster_points=evidence_index["points"],
    )
    log(f"[actors] inventory {len(inventory)} actors ({interpolated} interpolated removal boxes), "
        f"training-ready {len(instances)} in {summary.seconds:.1f}s")
    return instances, summary
