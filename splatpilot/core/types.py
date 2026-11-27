from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class CameraSpec:
    name: str
    width: int
    height: int
    intrinsics: Any
    camera_to_ego: Any


@dataclass(frozen=True)
class ActorPose:
    actor_id: str
    world_from_actor: Any


@dataclass(frozen=True)
class RenderRequest:
    timestamp: float
    camera_name: str
    world_from_camera: Any | None = None
    camera_intrinsics: Any | None = None
    width: int | None = None
    height: int | None = None
    actor_poses: Mapping[str, Any] | None = None


@dataclass
class RenderResult:
    rgb: Any
    depth: Any | None = None
    semantic: Any | None = None
    optical_flow: Any | None = None


@dataclass(frozen=True)
class PreparedScene:
    scene_id: str
    source_path: Path
    metadata: Mapping[str, Any]
