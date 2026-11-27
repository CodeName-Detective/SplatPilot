"""Raw KITScenes -> HUGSIM training-ready scene preparation."""

from .metadata import PreparedSceneReport, inspect_prepared_scene, validate_prepared_scene
from .prepare import (
    MANIFEST_NAME,
    STAGES,
    PreparationSettings,
    PreparationStatus,
    identities_match,
    preparation_identity,
    preparation_status,
    prepare_scene,
    prepared_generation_id,
)
from .raw import RawScene, SceneSelection, load_raw_scene, parse_scene_id, validate_raw_scene
from .semantics import MODEL_NAME, MODEL_REVISION, SemanticModelError, load_segformer

__all__ = [
    "MANIFEST_NAME",
    "MODEL_NAME",
    "MODEL_REVISION",
    "STAGES",
    "PreparationSettings",
    "PreparationStatus",
    "PreparedSceneReport",
    "RawScene",
    "SceneSelection",
    "SemanticModelError",
    "inspect_prepared_scene",
    "load_raw_scene",
    "load_segformer",
    "parse_scene_id",
    "identities_match",
    "preparation_identity",
    "preparation_status",
    "prepare_scene",
    "prepared_generation_id",
    "validate_prepared_scene",
    "validate_raw_scene",
]
