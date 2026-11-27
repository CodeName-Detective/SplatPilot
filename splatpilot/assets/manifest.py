from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

FORMAT_NAME = "autonomous_world_renderer"
FORMAT_VERSION = 1


class ManifestError(ValueError):
    """Raised when a renderer manifest is malformed or unsupported."""


def _object(value: object, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ManifestError(f"manifest field {field!r} must be an object")
    return value


def _string(data: Mapping[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value:
        raise ManifestError(f"manifest field {field!r} must be a non-empty string")
    return value


@dataclass(frozen=True)
class BackendSpec:
    name: str
    version: int = 1


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    scene_id: str


@dataclass(frozen=True)
class TrainingSpec:
    ground_iteration: int
    world_iteration: int


@dataclass(frozen=True)
class EgoLayerSpec:
    type: str
    path: str
    rank: int = 16
    feather_px: float = 4.0


@dataclass(frozen=True)
class DynamicActorsSpec:
    actor_ids: tuple[str, ...]
    pose_overrides_supported: bool = True

    @property
    def count(self) -> int:
        return len(self.actor_ids)


@dataclass(frozen=True)
class CameraRigSpec:
    path: str = "camera_rig.json"
    frame: str = "vehicle_centroid_x_right_y_down_z_forward"


@dataclass(frozen=True)
class AssetManifest:
    backend: BackendSpec
    dataset: DatasetSpec
    training: TrainingSpec
    ego_layer: EgoLayerSpec
    dynamic_actors: DynamicActorsSpec
    camera_rig: CameraRigSpec = CameraRigSpec()
    format: str = FORMAT_NAME
    format_version: int = FORMAT_VERSION

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AssetManifest":
        if raw.get("format") != FORMAT_NAME:
            raise ManifestError(f"unsupported renderer asset format: {raw.get('format')!r}")
        if raw.get("format_version") != FORMAT_VERSION:
            raise ManifestError(f"unsupported renderer asset version: {raw.get('format_version')!r}")

        backend = _object(raw.get("backend"), "backend")
        dataset = _object(raw.get("dataset"), "dataset")
        training = _object(raw.get("training"), "training")
        ego = _object(raw.get("ego_layer"), "ego_layer")
        actors = _object(raw.get("dynamic_actors"), "dynamic_actors")
        rig = _object(raw.get("camera_rig", {"path": "camera_rig.json"}), "camera_rig")
        actor_ids = actors.get("actor_ids")
        if not isinstance(actor_ids, list) or not all(isinstance(v, (str, int)) for v in actor_ids):
            raise ManifestError("manifest dynamic_actors.actor_ids must be a list of IDs")

        manifest = cls(
            backend=BackendSpec(_string(backend, "name"), int(backend.get("version", 1))),
            dataset=DatasetSpec(_string(dataset, "name"), _string(dataset, "scene_id")),
            training=TrainingSpec(int(training["ground_iteration"]), int(training["world_iteration"])),
            ego_layer=EgoLayerSpec(
                _string(ego, "type"), _string(ego, "path"),
                int(ego.get("rank", 16)), float(ego.get("feather_px", 4.0)),
            ),
            dynamic_actors=DynamicActorsSpec(
                tuple(str(v) for v in actor_ids), bool(actors.get("pose_overrides_supported", True)),
            ),
            camera_rig=CameraRigSpec(
                _string(rig, "path"), str(rig.get("frame", "vehicle_centroid_x_right_y_down_z_forward")),
            ),
        )
        manifest.validate()
        return manifest

    @classmethod
    def load(cls, path: str | Path) -> "AssetManifest":
        manifest_path = Path(path)
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid JSON in {manifest_path}: {exc}") from exc
        return cls.from_dict(_object(raw, "root"))

    def validate(self) -> None:
        if self.format != FORMAT_NAME or self.format_version != FORMAT_VERSION:
            raise ManifestError(f"unsupported renderer asset format: {self.format!r} v{self.format_version}")
        if self.backend.name != "hugsim_emd" or self.backend.version != 1:
            raise ManifestError(f"unsupported backend: {self.backend.name!r} v{self.backend.version}")
        if self.training.world_iteration < 0 or self.training.ground_iteration < 0:
            raise ManifestError("training iterations must be non-negative")
        if self.ego_layer.type != "pca" or self.ego_layer.rank <= 0 or self.ego_layer.feather_px < 0:
            raise ManifestError("unsupported or invalid ego layer configuration")
        ego_path = Path(self.ego_layer.path)
        if ego_path.is_absolute() or ".." in ego_path.parts:
            raise ManifestError("ego layer path must be asset-relative")
        if len(set(self.dynamic_actors.actor_ids)) != len(self.dynamic_actors.actor_ids):
            raise ManifestError("dynamic actor IDs must be unique")
        rig_path = Path(self.camera_rig.path)
        if rig_path.is_absolute() or ".." in rig_path.parts:
            raise ManifestError("camera rig path must be asset-relative")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["dynamic_actors"]["actor_ids"] = list(self.dynamic_actors.actor_ids)
        result["dynamic_actors"]["count"] = self.dynamic_actors.count
        return result

    def write_atomic(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix=f".{output.name}.", dir=output.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(self.to_dict(), handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
