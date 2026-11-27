from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Mapping

from splatpilot.core.types import PreparedScene

from .ego import canonical_ego_masks, canonical_ego_training_masks
from .pca import build_pca_ego_assets, validate_pca_ego_assets
from .preprocessing import (
    PreparationSettings,
    PreparationStatus,
    inspect_prepared_scene,
    load_raw_scene,
    load_segformer,
    parse_scene_id,
    preparation_identity,
    preparation_status,
    prepare_scene,
    validate_prepared_scene,
    validate_raw_scene,
)
from .preprocessing.actor_extraction.instances import (
    SEAMSEG_SOURCE_MODES, SOURCE_GENERATED, WEIGHTS_OPTION_HINT, SeamSegGenerationUnavailable, generation_requirements,
    resolve_seamseg_source, seamseg_source_plan,
)
from .preprocessing.raw import resolve_sequence_dir

class KITScenesAdapter:
    """KITScenes dataset plugin.

    ``source_root`` is the raw KITScenes root containing one directory per
    sequence (``<root>/<sequence_id>/{calibration,poses.txt,camera_*,lidar_top}``).
    Scene identifiers select a frame range, e.g. ``<sequence_id>_f000_049``.

    Dynamic actors are extracted automatically from the dataset's SeamSeg
    instance predictions and the top LiDAR (``preprocessing.actor_extraction``).
    ``actor_annotations`` overrides that with an explicit ``instances_info.json``
    and ``allow_no_actors`` builds an explicitly static scene.

    ``prepared_scene`` is a development-only override that bypasses raw
    preparation and consumes an already prepared HUGSIM-format scene.

    ``seamseg_source`` selects the SeamSeg source policy (``existing`` by
    default: dataset-supplied predictions only; ``generate``: the EXPERIMENTAL
    in-repository producer; ``auto``: dataset-supplied when complete, else
    generated).  ``seamseg_weights`` locates the user-supplied
    ``seamseg_r50_vistas`` archive (or the ``SPLATPILOT_SEAMSEG_WEIGHTS``
    environment variable when ``None``); it is needed only when predictions
    are generated and never becomes part of any manifest.
    """

    name = "kitscenes"

    def __init__(
        self,
        source_root: str | Path | None = None,
        *,
        actor_annotations: str | Path | None = None,
        allow_no_actors: bool = False,
        prepared_scene: str | Path | None = None,
        settings: PreparationSettings | None = None,
        segmenter_factory: Callable[[str], object] | None = None,
        seamseg_weights: str | Path | None = None,
        seamseg_source: str | None = None,
    ) -> None:
        self.source_root = Path(source_root).expanduser() if source_root else None
        self.seamseg_weights = Path(seamseg_weights).expanduser() if seamseg_weights else None
        if seamseg_source is not None:
            if seamseg_source not in SEAMSEG_SOURCE_MODES:
                raise ValueError(f"unknown SeamSeg source mode {seamseg_source!r}; expected one of {SEAMSEG_SOURCE_MODES}")
            base = settings or PreparationSettings()
            settings = replace(base, actor_extraction=replace(base.actor_extraction, seamseg_source=seamseg_source))
        self.actor_annotations = Path(actor_annotations).expanduser() if actor_annotations else None
        self.allow_no_actors = bool(allow_no_actors)
        self.prepared_scene_override = Path(prepared_scene).expanduser() if prepared_scene else None
        self.settings = settings or PreparationSettings()
        self._segmenter_factory = segmenter_factory or (
            lambda device: load_segformer(device, self.settings.semantic_model, self.settings.semantic_model_revision)
        )

    # ------------------------------------------------------------------ scenes
    def resolve_scene(self, scene_id: str) -> Path:
        if self.prepared_scene_override is not None:
            if not self.prepared_scene_override.is_dir():
                raise FileNotFoundError(f"prepared scene override does not exist: {self.prepared_scene_override}")
            return self.prepared_scene_override
        return resolve_sequence_dir(self._require_source_root(), parse_scene_id(scene_id))

    def _load_raw(self, scene_id: str):
        return load_raw_scene(
            self._require_source_root(), scene_id, require_reference_timeline=self.settings.require_reference_timeline,
        )

    def _require_source_root(self) -> Path:
        if self.source_root is None:
            raise RuntimeError(
                "KITScenes source_root (raw dataset root) is required to resolve scenes; "
                "pass --source-root or set KITSCENES_ROOT"
            )
        return self.source_root

    def validate_scene(self, scene_id: str) -> None:
        if self.prepared_scene_override is not None:
            validate_prepared_scene(self.prepared_scene_override, check_semantic_content=False)
            return
        raw = self._load_raw(scene_id)
        validate_raw_scene(raw)
        self.resolve_actor_annotations(scene_id)
        if self.actor_mode == "extract":
            # One consistent SeamSeg source must be obtainable for the clip: the dataset-supplied files, or
            # generation (weights + optional dependencies) when the policy will have to generate.  Generated
            # predictions are staged inside the prepared scene later, nothing is written here.
            extraction = self.settings.actor_extraction
            plan = seamseg_source_plan(raw.root, extraction.cameras, raw.frame_indices, mode=extraction.seamseg_source)
            if plan == SOURCE_GENERATED:
                missing = generation_requirements(self.seamseg_weights)
                if missing:
                    raise SeamSegGenerationUnavailable(
                        f"scene {scene_id} needs generated SeamSeg predictions (source mode {extraction.seamseg_source!r}) "
                        "but the producer cannot run: " + "; ".join(missing) + f". {WEIGHTS_OPTION_HINT}"
                    )
            else:
                resolve_seamseg_source(raw.root, None, extraction.cameras, raw.frame_indices, mode=extraction.seamseg_source)

    @property
    def actor_mode(self) -> str:
        if self.actor_annotations is not None:
            return "annotations"
        return "none" if self.allow_no_actors else "extract"

    def resolve_actor_annotations(self, scene_id: str) -> Path | None:
        if self.actor_annotations is not None:
            if not self.actor_annotations.is_file():
                raise FileNotFoundError(f"actor annotations file does not exist: {self.actor_annotations}")
            return self.actor_annotations
        return None

    # ------------------------------------------------------------- preparation
    def preparation_status(self, scene_id: str, prepared: Path, staging: Path) -> PreparationStatus:
        if self.prepared_scene_override is not None:
            override = self.prepared_scene_override
            report = inspect_prepared_scene(override, check_semantic_content=False)
            if not report.valid:
                return PreparationStatus("invalid", override, staging, (), "; ".join(report.problems[:5]))
            return PreparationStatus(
                "complete", override, staging, (), "externally prepared scene (development override)"
            )
        # The identity of the current raw inputs is required; failures propagate instead of
        # silently downgrading to a structural check of the prepared scene.
        raw = self._load_raw(scene_id)
        expected = preparation_identity(
            raw, self.settings, actor_mode=self.actor_mode, actor_annotations=self.resolve_actor_annotations(scene_id),
        )
        return preparation_status(prepared, staging, expected_identity=expected)

    def prepare_scene(
        self,
        scene_id: str,
        prepared: Path,
        staging: Path,
        *,
        device: str = "cuda:0",
        replace_existing: bool = False,
        log: Callable[[str], None] = print,
    ) -> PreparedScene:
        if self.prepared_scene_override is not None:
            raise RuntimeError("prepare_scene is not applicable with a prepared_scene override")
        raw = self._load_raw(scene_id)
        actors = self.resolve_actor_annotations(scene_id)
        report = prepare_scene(
            raw,
            prepared=prepared,
            staging=staging,
            actor_mode=self.actor_mode,
            actor_annotations=actors,
            segmenter_factory=lambda: self._segmenter_factory(device),
            settings=self.settings,
            replace_existing=replace_existing,
            log=log,
            seamseg_weights=self.seamseg_weights,
            device=device,
        )
        return PreparedScene(
            scene_id=scene_id,
            source_path=report.root,
            metadata={
                "timesteps": report.timesteps,
                "frames": report.frames,
                "actors": list(report.actors),
                "static_points": report.static_points,
                "ground_points": report.ground_points,
                "front_camera_height": report.front_camera_height,
            },
        )

    def validate_prepared_scene(self, scene_path: Path) -> None:
        validate_prepared_scene(scene_path, check_semantic_content=False)

    # ------------------------------------------------------------------- ego
    def canonical_ego_masks(self) -> Mapping[str, Path]:
        return canonical_ego_masks()

    def canonical_ego_training_masks(self) -> Mapping[str, Path]:
        return canonical_ego_training_masks()

    def build_ego_assets(self, scene_path: Path, output_path: Path) -> Path:
        return build_pca_ego_assets(scene_path, output_path, self.canonical_ego_masks())

    def validate_ego_assets(self, output_path: Path) -> None:
        validate_pca_ego_assets(output_path)
