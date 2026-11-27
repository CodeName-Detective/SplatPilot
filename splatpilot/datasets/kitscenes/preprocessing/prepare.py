"""Idempotent, resumable raw-KITScenes -> training-ready scene preparation.

Products are built inside a staging directory and promoted atomically to the
final ``prepared_scene`` location only after the complete trainer contract has
been validated.  A promoted scene is never modified in place: a valid one is
reused, an invalid one blocks until explicitly replaced, and an incomplete
staging directory resumes at the first unfinished stage.

Stage order (traced from the validated scripts' real dependencies)::

    images    raw jpg + poses + calibration  -> images/, static meta_data.json
    semantics converted images               -> semantics/<camera>/<frame>.npy
    actors    actor annotations + metadata   -> meta_data.json dynamics/verts
    removal_evidence  lidar_top + six-camera semantics -> removal_evidence/segformer_vehicle_clusters.json/.npz
    physical_association  historical observations -> physical_association/ (frozen V2 chains, roles, cannot-links)
    physical_actors       chains -> physical_actors/ (handoff: states, geometry, provenance), physical_actor_annotations.json,
                          meta_data.json dynamics/verts from the selected actor representation
    removal_policy        evidence x chain state -> removal_policy/ (motion-aware decisions, per-frame plan)
    masks                 physical actors + transient evidence -> masks/<camera>/<frame>.npz (M_static_exclude, M_actor_supervise)
    lidar     lidar_top + semantics + removal plan -> points3d.ply
    ground    lidar_top + semantics + removal plan -> ground_points3d.ply, ground_param.pkl
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .actor_extraction import ActorExtractionConfig, extract_actors
from .actor_extraction.evidence import EVIDENCE_INDEX_NAME, cluster_rows_by_frame, load_evidence
from .actor_extraction.instances import (
    SEAMSEG_DIRNAME, SEAMSEG_GENERATOR, SEAMSEG_PRODUCER, SOURCE_GENERATED, instance_path, seamseg_source_plan,
)
from .actors import inject_actors, load_actor_annotations
from .ground import DEFAULT_SEED as GROUND_SEED, DEFAULT_TOTAL_POINTS as GROUND_TOTAL, build_ground
from .images import DEFAULT_DOWNSAMPLE, convert_images
from .lidar import DEFAULT_SEED as LIDAR_SEED, DEFAULT_TOTAL_POINTS as LIDAR_TOTAL, build_static_point_cloud
from .metadata import (
    PreparedSceneReport,
    inspect_prepared_scene,
    read_metadata,
    semantic_path_for,
    validate_semantic_map,
    write_json_atomic,
)
from .raw import RawScene, raw_input_fingerprint, validate_raw_scene
from .semantic_removal import (
    SEMANTIC_EVIDENCE_DIRNAME, SEMANTIC_EVIDENCE_INDEX_NAME, build_segformer_vehicle_evidence, load_semantic_evidence,
    semantic_cluster_rows_by_frame, write_semantic_evidence,
)
from .semantics import MODEL_NAME, MODEL_REVISION, SemanticSegmenter, cached_snapshot, extract_semantics
from .physical_association import (
    PHYSICAL_ASSOCIATION_DIRNAME, association_config, load_chains_report, run_physical_association,
)
from .physical_actors import (
    PHYSICAL_ACTORS_DIRNAME, PHYSICAL_ACTORS_VERSION, PHYSICAL_ANNOTATIONS_NAME, actor_states_from_arrays, build_physical_actors,
    export_physical_annotations, load_physical_actors,
)
from .removal_policy import (
    REMOVAL_POLICY_DIRNAME, REMOVAL_POLICY_VERSION, PolicyConfig, apply_removal_policy, load_chain_states, load_plan, write_plan,
)
from .masks import MASK_VERSION, MASKS_DIRNAME, MASKS_MANIFEST_NAME, MaskConfig, build_scene_masks, mask_path_for
from .actor_extraction.experimental.chain_actors import HandoffConfig

STAGES: tuple[str, ...] = (
    "images", "semantics", "actors", "removal_evidence", "physical_association", "physical_actors", "removal_policy", "masks", "lidar", "ground",
)
ACTOR_REPRESENTATIONS = ("physical", "historical")
MANIFEST_NAME = "preparation_manifest.json"
ACTOR_ANNOTATIONS_NAME = "actor_annotations.json"
ACTOR_EXTRACTION_DIRNAME = "actor_extraction"
STATIC_REMOVAL_NAME = "static_removal_boxes.json"
MANIFEST_VERSION = 5  # 5: physical actor layer (association, actors, motion-aware removal policy, routing masks)
ACTOR_MODES = ("extract", "annotations", "none")


@dataclass(frozen=True)
class PreparationSettings:
    downsample: int = DEFAULT_DOWNSAMPLE
    lidar_total: int = LIDAR_TOTAL
    lidar_seed: int = LIDAR_SEED
    ground_total: int = GROUND_TOTAL
    ground_seed: int = GROUND_SEED
    semantic_model: str = MODEL_NAME
    semantic_model_revision: str = MODEL_REVISION  # immutable Hugging Face commit used for processor and model
    actor_extraction: ActorExtractionConfig = ActorExtractionConfig()
    strict_fingerprint: bool = False  # hash every selected image/LiDAR file instead of size + mtime_ns
    require_reference_timeline: bool = True  # timestamp.reference.txt must exist (compatibility flag only)
    allow_unverified_segmenter_revision: bool = False  # test-only bypass of the segmenter revision check
    actor_representation: str = "historical"   # meta_data dynamics/verts: "historical" (validated default) or "physical" (experimental chain -> actor handoff)
    unknown_policy: str = "persistence_keep"  # removal policy for evidence without a physical chain

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("allow_unverified_segmenter_revision", None)
        data["actor_extraction"] = self.actor_extraction.to_dict()
        data["physical_layer"] = {
            "association": association_config(), "actors": {"version": PHYSICAL_ACTORS_VERSION, "handoff": asdict(HandoffConfig())},
            "removal_policy": {"version": REMOVAL_POLICY_VERSION, **asdict(PolicyConfig(unknown_policy=self.unknown_policy))},
            "masks": {"version": MASK_VERSION, **asdict(MaskConfig())},
        }
        data["actor_extraction_sha256"] = hashlib.sha256(
            json.dumps(data["actor_extraction"], sort_keys=True).encode("utf-8")
        ).hexdigest()
        return data


@dataclass(frozen=True)
class PreparationStatus:
    state: str  # "missing" | "staging" | "complete" | "invalid"
    prepared: Path
    staging: Path
    completed_stages: tuple[str, ...] = ()
    detail: str = ""
    generation_id: str | None = None  # of a complete promoted scene; changes with every promotion

    @property
    def complete(self) -> bool:
        return self.state == "complete"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepared_generation_id(prepared: str | Path) -> str | None:
    """Generation id of a promoted prepared scene (``None`` when absent)."""
    manifest = _read_manifest(Path(prepared))
    generation = manifest.get("generation_id") if manifest else None
    return generation if isinstance(generation, str) and generation else None


def _read_manifest(directory: Path) -> dict | None:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def preparation_identity(
    raw: RawScene, settings: PreparationSettings, *, actor_mode: str, actor_annotations: str | Path | None = None,
) -> dict:
    """Everything a prepared scene depends on; any change invalidates a completed preparation.

    Includes the frame selection, all settings (with the actor-extraction
    version and configuration), the actor source, the SHA-256 of explicit
    annotations, and a fingerprint of the raw inputs (calibration, poses,
    per-frame image/LiDAR sizes, SeamSeg instance files when extracting).
    """
    if actor_mode not in ACTOR_MODES:
        raise ValueError(f"unknown actor mode {actor_mode!r}; expected one of {ACTOR_MODES}")
    if not settings.semantic_model_revision:
        raise ValueError("PreparationSettings.semantic_model_revision must pin an immutable model revision")
    if settings.require_reference_timeline and raw.reference_timestamps is None:
        raise RuntimeError(f"{raw.root}: the reference timeline is required but was not loaded")
    return _json_normalized(_raw_identity(raw, settings, actor_mode, actor_annotations))


def _json_normalized(payload: dict) -> dict:
    """Round-trip through JSON so tuples/lists compare equal to what manifests store."""
    return json.loads(json.dumps(payload))


def identities_match(recorded: dict | None, expected: dict | None) -> bool:
    """Strict comparison of a manifest identity with the current one (every field, revision included)."""
    if recorded is None or expected is None:
        return False
    return _json_normalized(recorded) == _json_normalized(expected)


def _raw_identity(raw: RawScene, settings: PreparationSettings, actor_mode: str, actor_annotations) -> dict:
    fingerprint = raw_input_fingerprint(raw, strict=settings.strict_fingerprint)
    if actor_mode == "extract":
        fingerprint["seamseg_sha256"] = {
            camera: {
                str(frame): _sha256(instance_path(raw.root, camera, frame))
                for frame in raw.frame_indices if instance_path(raw.root, camera, frame).is_file()
            }
            for camera in settings.actor_extraction.cameras
        }
    return {
        "scene_id": raw.scene_id,
        "sequence_id": raw.selection.sequence_id,
        "frame_start": raw.frame_indices[0],
        "frame_end": raw.frame_indices[-1],
        "settings": settings.to_dict(),
        "semantic_model_revision": settings.semantic_model_revision,
        # SeamSeg source policy and the recovered producer identity (model family, checkpoint and
        # state-dict digests, inference/export version): a change in any of them, in the selected
        # dataset-supplied files (raw_fingerprint.seamseg_sha256) or in generated contents (staged
        # with the prepared scene) invalidates the preparation.
        "seamseg": _seamseg_identity(raw, settings) if actor_mode == "extract" else None,
        "actor_mode": actor_mode,
        "actor_annotations_sha256": _sha256(Path(actor_annotations)) if actor_annotations is not None else None,
        "raw_fingerprint": fingerprint,
    }


def _seamseg_identity(raw: RawScene, settings: PreparationSettings) -> dict:
    """Source policy and historical producer; plus the generator identity only when the clip will be generated.

    Dataset-supplied clips keep exactly the identity recorded by earlier manifests (no extra keys),
    so their completed preparations stay valid.
    """
    extraction = settings.actor_extraction
    identity = {"source_mode": extraction.seamseg_source, "producer": SEAMSEG_PRODUCER}
    plan = seamseg_source_plan(raw.root, extraction.cameras, raw.frame_indices, mode=extraction.seamseg_source)
    if plan == SOURCE_GENERATED:
        identity["plan"] = plan
        identity["generator"] = SEAMSEG_GENERATOR
    return identity


def preparation_status(
    prepared: str | Path, staging: str | Path, *, check_semantic_content: bool = False, expected_identity: dict | None = None,
) -> PreparationStatus:
    """Classify an on-disk preparation without modifying anything.

    With ``expected_identity`` (the identity of the current raw inputs and
    settings) a completed preparation built from different inputs, a
    different actor source or an older extraction version is reported as
    invalid instead of being silently reused.
    """
    prepared = Path(prepared)
    staging = Path(staging)
    if prepared.exists():
        manifest = _read_manifest(prepared)
        report = inspect_prepared_scene(prepared, check_semantic_content=check_semantic_content)
        completed = tuple(stage for stage in STAGES if manifest and stage in manifest.get("stages", {}))
        if manifest is None or not manifest.get("complete") or manifest.get("version") != MANIFEST_VERSION:
            return PreparationStatus("invalid", prepared, staging, completed, "promoted scene lacks a current complete preparation manifest")
        if not report.valid:
            return PreparationStatus("invalid", prepared, staging, completed, "; ".join(report.problems[:5]))
        if expected_identity is not None and not identities_match(manifest.get("identity"), expected_identity):
            return PreparationStatus(
                "invalid", prepared, staging, completed,
                "prepared scene was built from different raw inputs, settings, actor source or extraction version",
            )
        generation = manifest.get("generation_id")
        if not isinstance(generation, str) or not generation:
            return PreparationStatus("invalid", prepared, staging, completed, "promoted scene lacks a generation id")
        return PreparationStatus(
            "complete", prepared, staging, completed,
            f"{report.timesteps} timesteps, {len(report.actors)} actors, "
            f"{report.static_points:,} static / {report.ground_points:,} ground points (generation {generation[:8]})",
            generation,
        )
    if staging.exists():
        manifest = _read_manifest(staging) or {}
        completed = tuple(stage for stage in STAGES if stage in manifest.get("stages", {}))
        return PreparationStatus(
            "staging", prepared, staging, completed,
            f"incomplete staging directory; finished stages: {', '.join(completed) or 'none'}",
        )
    return PreparationStatus("missing", prepared, staging, (), "no preparation exists")


def _stage_products_present(stage: str, staging: Path, manifest: dict) -> bool:
    """Validate a manifest-completed stage's products by content, not just existence."""
    try:
        if stage == "images":
            meta = read_metadata(staging)
            return bool(meta.get("frames")) and all((staging / f["rgb_path"]).is_file() for f in meta["frames"])
        if stage == "semantics":
            meta = read_metadata(staging)
            for frame in meta["frames"]:
                path = semantic_path_for(staging, frame["rgb_path"])
                validate_semantic_map(np.load(path), int(frame["height"]), int(frame["width"]))
            return True
        if stage == "actors":
            meta = read_metadata(staging)
            if "verts" not in meta or any("dynamics" not in f for f in meta["frames"]):
                return False
            mode = manifest.get("identity", {}).get("actor_mode")
            if mode == "none":
                return True
            load_actor_annotations(staging / ACTOR_ANNOTATIONS_NAME)
            if mode == "extract":
                load_actor_annotations(staging / ACTOR_EXTRACTION_DIRNAME / STATIC_REMOVAL_NAME)
                load_evidence(staging / ACTOR_EXTRACTION_DIRNAME)
                return (staging / ACTOR_EXTRACTION_DIRNAME / "actor_selection.json").is_file()
            return True
        if stage == "removal_evidence":
            payload = manifest.get("stages", {}).get(stage, {})
            if payload.get("semantic_cluster_source", "none") == "none":
                return True
            load_semantic_evidence(staging / SEMANTIC_EVIDENCE_DIRNAME)
            return True
        if stage in ("physical_association", "physical_actors", "removal_policy", "masks"):
            payload = manifest.get("stages", {}).get(stage, {})
            if payload.get("source", "none") == "none":
                return True
            if stage == "physical_association":
                load_chains_report(staging / PHYSICAL_ASSOCIATION_DIRNAME)
            elif stage == "physical_actors":
                load_physical_actors(staging / PHYSICAL_ACTORS_DIRNAME)
                load_actor_annotations(staging / PHYSICAL_ANNOTATIONS_NAME)
                if read_metadata(staging).get("actor_representation") != manifest.get("identity", {}).get("settings", {}).get("actor_representation"):
                    return False
            elif stage == "removal_policy":
                load_plan(staging / REMOVAL_POLICY_DIRNAME)
            else:
                meta = read_metadata(staging)
                if not (staging / MASKS_DIRNAME / MASKS_MANIFEST_NAME).is_file():
                    return False
                return all(mask_path_for(staging, f["rgb_path"]).is_file() for f in meta["frames"])
            return True
        if stage == "lidar":
            return _ply_count(staging / "points3d.ply") > 0
        if stage == "ground":
            with open(staging / "ground_param.pkl", "rb") as handle:
                pickle.load(handle)
            return _ply_count(staging / "ground_points3d.ply") > 0
    except Exception:  # noqa: BLE001 - any unreadable product means the stage must rerun
        return False
    raise ValueError(stage)


def _static_removal_instances(staging: Path, actor_mode: str) -> tuple[dict, str]:
    """Boxes used to cut dynamic points out of the static/ground clouds.

    Automatic extraction supplies the full actor inventory (including
    interpolated gap boxes) from ``actor_extraction/static_removal_boxes.json``;
    explicit annotations are used as given; static scenes remove nothing.
    """
    if actor_mode == "extract":
        path = staging / ACTOR_EXTRACTION_DIRNAME / STATIC_REMOVAL_NAME
        return load_actor_annotations(path), str(Path(ACTOR_EXTRACTION_DIRNAME) / STATIC_REMOVAL_NAME)
    if actor_mode == "annotations":
        return load_actor_annotations(staging / ACTOR_ANNOTATIONS_NAME), ACTOR_ANNOTATIONS_NAME
    return {}, "none"


def _measured_cluster_rows(staging: Path, actor_mode: str, settings: PreparationSettings) -> tuple[dict | None, str]:
    """Exact measured dynamic-cluster rows per frame (evidence layer 1), or ``None`` when not applicable."""
    if actor_mode != "extract" or not settings.actor_extraction.static_removal.measured_clusters:
        return None, "none"
    rows = cluster_rows_by_frame(staging / ACTOR_EXTRACTION_DIRNAME)
    return rows, str(Path(ACTOR_EXTRACTION_DIRNAME) / EVIDENCE_INDEX_NAME)


def _semantic_cluster_rows(staging: Path, actor_mode: str, settings: PreparationSettings) -> tuple[dict | None, str]:
    """Six-camera SegFormer vehicle-cluster rows per frame (evidence layer 2), or ``None`` when not applicable."""
    if actor_mode == "none" or not settings.actor_extraction.static_removal.segformer_vehicle_clusters:
        return None, "none"
    rows = semantic_cluster_rows_by_frame(staging / SEMANTIC_EVIDENCE_DIRNAME)
    return rows, str(Path(SEMANTIC_EVIDENCE_DIRNAME) / SEMANTIC_EVIDENCE_INDEX_NAME)


def _semantic_points_world0(raw: RawScene, staging: Path, settings: PreparationSettings) -> dict[int, np.ndarray] | None:
    """world0 xyz of the six-camera vehicle clusters per frame (geometry refinement input of the handoff)."""
    if not settings.actor_extraction.static_removal.segformer_vehicle_clusters:
        return None
    rows = semantic_cluster_rows_by_frame(staging / SEMANTIC_EVIDENCE_DIRNAME)
    T0i = np.linalg.inv(raw.ego_pose(raw.frame_indices[0]))
    out = {}
    for frame, frame_rows in rows.items():
        T = raw.ego_pose(frame); base = raw.lidar_points_base(frame)[frame_rows]
        world = (T[:3, :3] @ base.T).T + T[:3, 3]
        out[frame] = (T0i[:3, :3] @ world.T).T + T0i[:3, 3]
    return out


def _rows_to_hugsim_points(raw: RawScene, rows_by_frame: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    T_w2h = raw.world_to_hugsim()
    out = {}
    for frame, rows in rows_by_frame.items():
        if not len(rows):
            continue
        T = raw.ego_pose(frame); base = raw.lidar_points_base(frame)[np.asarray(rows, dtype=np.int64)]
        world = (T[:3, :3] @ base.T).T + T[:3, 3]
        out[frame] = (T_w2h[:3, :3] @ world.T).T + T_w2h[:3, 3]
    return out


def _actors_with_states(actors_payload: dict, state_arrays: dict) -> list[dict]:
    """Physical actors with their state lists in the form the policy and mask builders consume."""
    codes = {v: k for k, v in actors_payload["provenance_codes"].items()}
    actors = actor_states_from_arrays(actors_payload, state_arrays)
    for actor in actors:
        for state in actor["states"]:
            code = state["provenance_code"]
            state["provenance"] = codes.get(code % 10, "measured_anchor") + ("+recentred" if code >= 10 else "")
    return actors


def _active_box_actors(staging: Path) -> set[str]:
    with open(staging / REMOVAL_POLICY_DIRNAME / "removal_policy.json", encoding="utf-8") as handle:
        decisions = json.load(handle)["decisions"]
    return {str(d["actor_id"]) for d in decisions if d.get("kind") == "inventory_box_actor" and d.get("decision") == "remove"}


def _ply_count(path: Path) -> int:
    from plyfile import PlyData

    return int(PlyData.read(str(path))["vertex"].count)


def prepare_scene(
    raw: RawScene,
    *,
    prepared: str | Path,
    staging: str | Path,
    actor_mode: str = "extract",
    actor_annotations: str | Path | None = None,
    segmenter_factory: Callable[[], SemanticSegmenter],
    settings: PreparationSettings = PreparationSettings(),
    replace_existing: bool = False,
    log: Callable[[str], None] = print,
    seamseg_weights: str | Path | None = None,
    device: str = "cuda:0",
) -> PreparedSceneReport:
    """Prepare ``raw`` into ``prepared``; returns the validated report.

    ``seamseg_weights`` and ``device`` are used only when the actor extraction
    has to generate SeamSeg predictions (see ``actor_extraction.seamseg_source``);
    the weights location is a runtime setting and never part of the identity.

    ``actor_mode`` selects the dynamic-actor source: ``"extract"`` runs the
    reconstructed SeamSeg/LiDAR actor extraction (default), ``"annotations"``
    consumes an explicit ``instances_info.json`` (``actor_annotations``), and
    ``"none"`` builds an explicitly static scene.  ``replace_existing``
    rebuilds from scratch in staging and swaps the previous prepared scene
    aside atomically.
    """
    prepared = Path(prepared)
    staging = Path(staging)
    if actor_mode not in ACTOR_MODES:
        raise ValueError(f"unknown actor mode {actor_mode!r}; expected one of {ACTOR_MODES}")
    if settings.actor_representation not in ACTOR_REPRESENTATIONS:
        raise ValueError(f"unknown actor representation {settings.actor_representation!r}; expected one of {ACTOR_REPRESENTATIONS}")
    actors_path = Path(actor_annotations) if actor_annotations is not None else None
    if actor_mode == "annotations":
        if actors_path is None:
            raise ValueError("actor_mode='annotations' requires actor_annotations")
        instances = load_actor_annotations(actors_path)
    else:
        actors_path = None
        instances = {}
    # The identity is computed here, unconditionally, so a promoted scene is only reused when it
    # was built from exactly these inputs and settings (callers cannot bypass this check).
    identity = preparation_identity(raw, settings, actor_mode=actor_mode, actor_annotations=actors_path)
    status = preparation_status(prepared, staging, expected_identity=identity)
    # note: allow_unverified_segmenter_revision is deliberately excluded from the identity by
    # to_dict() so a test bypass cannot make a production preparation look different
    if status.complete and not replace_existing:
        log(f"prepared scene already valid: {prepared}")
        return inspect_prepared_scene(prepared)
    if status.state == "invalid" and not replace_existing:
        raise RuntimeError(
            f"prepared scene {prepared} is invalid ({status.detail}); rebuild it explicitly with "
            f"replace_existing / --force-stage prepare"
        )
    validate_raw_scene(raw)

    if replace_existing and staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(staging)
    if manifest is None or manifest.get("version") != MANIFEST_VERSION:
        manifest = {"version": MANIFEST_VERSION, "identity": identity, "stages": {}, "complete": False}
    elif not identities_match(manifest.get("identity"), identity):
        raise RuntimeError(
            f"staging directory {staging} was started for different inputs "
            f"({manifest.get('identity')} != {identity}); remove it or rebuild with --force-stage prepare"
        )

    def finish(stage: str, payload: dict) -> None:
        manifest["stages"][stage] = {"completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **payload}
        write_json_atomic(staging / MANIFEST_NAME, manifest)

    def done(stage: str) -> bool:
        if stage in manifest["stages"] and _stage_products_present(stage, staging, manifest):
            log(f"[prepare] {stage}: already complete")
            return True
        manifest["stages"].pop(stage, None)
        return False

    if not done("images"):
        log(f"[prepare] images: converting {len(raw.frame_indices)} frames x 6 cameras (downsample {settings.downsample})")
        meta = convert_images(raw, staging, downsample=settings.downsample)
        finish("images", {"frames": len(meta["frames"]), "timesteps": len(raw.frame_indices)})
    meta = read_metadata(staging)

    if not done("semantics"):
        log(f"[prepare] semantics: {settings.semantic_model}")
        segmenter = segmenter_factory()
        loaded_revision = getattr(segmenter, "model_revision", None)
        if loaded_revision != settings.semantic_model_revision and not settings.allow_unverified_segmenter_revision:
            raise RuntimeError(
                f"the semantic segmenter reports model revision {loaded_revision!r} but the preparation is pinned to "
                f"{settings.semantic_model_revision!r}; production requires an exact match "
                "(PreparationSettings.allow_unverified_segmenter_revision is a test-only bypass)"
            )
        summary = extract_semantics(staging, meta, segmenter)
        finish("semantics", {
            "model": settings.semantic_model, "model_revision": settings.semantic_model_revision,
            "loaded_revision": getattr(segmenter, "model_revision", None),
            "written": summary.written, "skipped": summary.skipped,
            "regenerated": summary.regenerated,
            "class_distribution_percent": {str(k): round(v, 4) for k, v in summary.distribution().items()},
        })

    if not done("actors"):
        extraction_payload: dict = {}
        if actor_mode == "annotations":
            shutil.copyfile(actors_path, staging / ACTOR_ANNOTATIONS_NAME)
        elif actor_mode == "extract":
            log("[prepare] actors: extracting dynamic actors from SeamSeg instances and top LiDAR")
            extraction_dir = staging / ACTOR_EXTRACTION_DIRNAME
            if extraction_dir.exists():
                shutil.rmtree(extraction_dir)
            instances, extraction_summary = extract_actors(
                raw, extraction_dir, settings.actor_extraction, log=log, seamseg_weights=seamseg_weights, device=device,
            )
            shutil.copyfile(extraction_dir / "instances_info.json", staging / ACTOR_ANNOTATIONS_NAME)
            extraction_payload = {"extraction": extraction_summary.to_dict(), "extraction_version": settings.actor_extraction.to_dict()["version"]}
        summary = inject_actors(meta, raw, instances)
        write_json_atomic(staging / "meta_data.json", meta)
        log(f"[prepare] actors: {summary.actors_used} actors, {summary.actor_observations} observations")
        finish("actors", {
            "mode": actor_mode, "source": str(actors_path) if actors_path else None, "actors": summary.actors_used,
            "observations": summary.actor_observations, "details": summary.details, **extraction_payload,
        })
    meta = read_metadata(staging)

    if not done("removal_evidence"):
        static_removal = settings.actor_extraction.static_removal
        if actor_mode != "none" and static_removal.segformer_vehicle_clusters:
            log("[prepare] removal_evidence: six-camera SegFormer vehicle clusters (removal-only layer)")
            evidence_dir = staging / SEMANTIC_EVIDENCE_DIRNAME
            if evidence_dir.exists():
                shutil.rmtree(evidence_dir)
            clusters, semantic_summary = build_segformer_vehicle_evidence(
                raw, staging, meta, static_removal.semantic,
                association=settings.actor_extraction.association, cluster=settings.actor_extraction.cluster,
            )
            lidar_identity = bool(np.allclose(raw.lidar_to_base(), np.eye(4)))
            write_semantic_evidence(evidence_dir, clusters, semantic_summary, lidar_to_base_identity=lidar_identity)
            log(f"[prepare] removal_evidence: {semantic_summary['semantic_cluster_records']} vehicle clusters, "
                f"{semantic_summary['semantic_cluster_points']} LiDAR points over {semantic_summary['semantic_cluster_frames']} frames")
            finish("removal_evidence", {
                "semantic_cluster_source": str(Path(SEMANTIC_EVIDENCE_DIRNAME) / SEMANTIC_EVIDENCE_INDEX_NAME), **semantic_summary,
            })
        else:
            finish("removal_evidence", {"semantic_cluster_source": "none"})

    physical = actor_mode == "extract"
    extraction_dir = staging / ACTOR_EXTRACTION_DIRNAME
    if not done("physical_association"):
        if physical:
            log("[prepare] physical_association: frozen Physical Association V2 on the historical observations")
            summary = run_physical_association(extraction_dir, staging / PHYSICAL_ASSOCIATION_DIRNAME)
            log(f"[prepare] physical_association: {summary['nodes']} nodes -> {summary['chains']} chains, roles {summary['role_counts']}, "
                f"cannot-links {summary['cannot_links_kept']}, unassigned {summary['unassigned']}")
            finish("physical_association", {"source": str(Path(PHYSICAL_ASSOCIATION_DIRNAME) / "chains.json"), **summary})
        else:
            finish("physical_association", {"source": "none"})

    if not done("physical_actors"):
        if physical:
            log("[prepare] physical_actors: chain -> actor handoff")
            chains_report = load_chains_report(staging / PHYSICAL_ASSOCIATION_DIRNAME)
            semantic_points = _semantic_points_world0(raw, staging, settings)
            actors, summary = build_physical_actors(
                raw, extraction_dir, chains_report, staging / PHYSICAL_ACTORS_DIRNAME, semantic_points_by_frame=semantic_points,
                input_identity=chains_report.get("input_identity"),
            )
            physical_instances = export_physical_annotations(actors, raw)
            write_json_atomic(staging / PHYSICAL_ANNOTATIONS_NAME, physical_instances)
            representation = settings.actor_representation
            if representation == "physical":
                inject_summary = inject_actors(meta, raw, physical_instances)
            else:
                inject_summary = inject_actors(meta, raw, load_actor_annotations(staging / ACTOR_ANNOTATIONS_NAME))
            meta["actor_representation"] = representation
            meta["actor_annotation_files"] = {"historical": ACTOR_ANNOTATIONS_NAME, "physical": PHYSICAL_ANNOTATIONS_NAME}
            write_json_atomic(staging / "meta_data.json", meta)
            log(f"[prepare] physical_actors: {summary['physical_chains']} chains -> {summary['dynamic_actors']} dynamic actors "
                f"({summary['static_chains']} static, {summary['duplicate_fragments']} duplicate fragments); "
                f"meta_data uses the {representation} representation ({inject_summary.actors_used} actors, {inject_summary.actor_observations} poses)")
            finish("physical_actors", {"source": str(Path(PHYSICAL_ACTORS_DIRNAME) / "actors.json"), "representation": representation,
                                       "meta_actors": inject_summary.actors_used, "meta_poses": inject_summary.actor_observations,
                                       "physical_annotations": PHYSICAL_ANNOTATIONS_NAME, "historical_annotations": ACTOR_ANNOTATIONS_NAME, **summary})
        else:
            meta["actor_representation"] = "historical"
            write_json_atomic(staging / "meta_data.json", meta)
            finish("physical_actors", {"source": "none", "representation": "historical"})
    meta = read_metadata(staging)

    if not done("removal_policy"):
        if physical:
            log(f"[prepare] removal_policy: motion-aware removal (unknown policy {settings.unknown_policy})")
            chains_report = load_chains_report(staging / PHYSICAL_ASSOCIATION_DIRNAME)
            actors_payload, state_arrays = load_physical_actors(staging / PHYSICAL_ACTORS_DIRNAME)
            chain_states = load_chain_states(chains_report, {"actors": _actors_with_states(actors_payload, state_arrays)})
            result = apply_removal_policy(raw, extraction_dir, staging / SEMANTIC_EVIDENCE_DIRNAME, chain_states, PolicyConfig(unknown_policy=settings.unknown_policy))
            write_plan(staging / REMOVAL_POLICY_DIRNAME, result)
            summary = result["summary"]
            log(f"[prepare] removal_policy: {summary['decisions_by_class']}")
            finish("removal_policy", {"source": str(Path(REMOVAL_POLICY_DIRNAME) / "removal_policy.json"), **summary})
        else:
            finish("removal_policy", {"source": "none"})

    if not done("masks"):
        if physical:
            log("[prepare] masks: M_static_exclude / M_actor_supervise for every camera view")
            actors_payload, state_arrays = load_physical_actors(staging / PHYSICAL_ACTORS_DIRNAME)
            plan = load_plan(staging / REMOVAL_POLICY_DIRNAME)
            transient_h = _rows_to_hugsim_points(raw, plan["transient_rows"])
            manifest_payload = build_scene_masks(staging, meta, raw, _actors_with_states(actors_payload, state_arrays), transient_h)
            log(f"[prepare] masks: {manifest_payload['stats']}")
            finish("masks", {"source": str(Path(MASKS_DIRNAME) / MASKS_MANIFEST_NAME), "stats": manifest_payload["stats"], "actors": manifest_payload["actors"]})
        else:
            finish("masks", {"source": "none"})

    removal, removal_source = _static_removal_instances(staging, actor_mode)
    cluster_rows, cluster_source = _measured_cluster_rows(staging, actor_mode, settings)
    semantic_rows, semantic_source = _semantic_cluster_rows(staging, actor_mode, settings)
    policy_summary = None
    if physical:
        plan = load_plan(staging / REMOVAL_POLICY_DIRNAME)
        policy_summary = plan["summary"]
        removal = {aid: actor for aid, actor in removal.items() if aid in _active_box_actors(staging)}
        cluster_rows = plan["measured_rows"] if cluster_rows is not None else None
        semantic_rows = plan["semantic_rows"] if semantic_rows is not None else None
        removal_source = str(Path(REMOVAL_POLICY_DIRNAME) / "removal_policy.json") + f" (boxes of known_dynamic / transient unknown actors from {removal_source})"
    removal_summary = {
        "removal_policy": None if policy_summary is None else {k: policy_summary[k] for k in ("version", "config", "decisions_by_class", "boxes", "unknown_records", "unknown_persistent", "transient_rows_removed", "measured_rows_removed", "semantic_rows_removed")},
        "static_removal_source": removal_source,
        "measured_cluster_source": cluster_source,
        "measured_cluster_frames": 0 if cluster_rows is None else len(cluster_rows),
        "measured_cluster_points": 0 if cluster_rows is None else int(sum(len(v) for v in cluster_rows.values())),
        "semantic_cluster_source": semantic_source,
        "semantic_cluster_frames": 0 if semantic_rows is None else len(semantic_rows),
        "semantic_cluster_points": 0 if semantic_rows is None else int(sum(len(v) for v in semantic_rows.values())),
        "static_removal_actors": len(removal),
        "static_removal_boxes": sum(len(a["frame_annotations"]["frame_idx"]) for a in removal.values()),
        "static_removal_interpolated_boxes": sum(
            p == "interpolated_for_static_removal"
            for a in removal.values() for p in a["frame_annotations"].get("provenance", [])
        ),
    }

    if not done("lidar"):
        log(f"[prepare] lidar: building static point cloud ({removal_summary['static_removal_actors']} inventory actors, "
            f"{removal_summary['measured_cluster_points']} measured-cluster and "
            f"{removal_summary['semantic_cluster_points']} SegFormer vehicle-cluster points removed)")
        stats = build_static_point_cloud(
            raw, staging, meta, removal, total=settings.lidar_total, seed=settings.lidar_seed, cluster_rows=cluster_rows,
            semantic_rows=semantic_rows,
        )
        finish("lidar", {**stats, **removal_summary})

    if not done("ground"):
        log("[prepare] ground: building ground cloud and ground parameters")
        stats = build_ground(raw, staging, meta, removal, total=settings.ground_total, seed=settings.ground_seed, cluster_rows=cluster_rows,
                             semantic_rows=semantic_rows)
        finish("ground", {**stats, **removal_summary})

    report = inspect_prepared_scene(staging, check_semantic_content=True)
    if not report.valid:
        raise RuntimeError("staged preparation failed validation:\n  " + "\n  ".join(report.problems[:15]))
    manifest["complete"] = True
    # A fresh generation id for every promotion: forcing PREPARE with identical inputs yields the
    # same logical identity but a new generation, so PCA generated from the old one is stale.
    manifest["generation_id"] = uuid.uuid4().hex
    manifest["semantic_model_cached_snapshot"] = cached_snapshot(settings.semantic_model, settings.semantic_model_revision)
    manifest["validated"] = {
        "timesteps": report.timesteps, "frames": report.frames, "actors": list(report.actors),
        "static_points": report.static_points, "ground_points": report.ground_points,
        "front_camera_height": report.front_camera_height,
    }
    write_json_atomic(staging / MANIFEST_NAME, manifest)

    if prepared.exists():
        if not replace_existing:
            raise RuntimeError(f"refusing to replace {prepared} without replace_existing")
        # Recoverable two-step promotion (not an atomic exchange): the previous generation is
        # moved aside under a collision-proof name, then the validated staging directory takes
        # its place.  A crash between the two renames leaves both directories intact.
        previous = prepared_generation_id(prepared) or uuid.uuid4().hex
        retired = prepared.with_name(f"{prepared.name}.replaced-{previous}")
        os.rename(prepared, retired)
        log(f"[prepare] previous prepared scene moved to {retired}")
    os.rename(staging, prepared)
    log(f"[prepare] promoted {staging.name} -> {prepared}")
    return inspect_prepared_scene(prepared)
