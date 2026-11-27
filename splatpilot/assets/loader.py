from __future__ import annotations

import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .manifest import AssetManifest


class AssetValidationError(ValueError):
    """Raised when an asset is incomplete or internally inconsistent."""


Matrix4 = tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class RecordedFrame:
    camera_name: str
    image_name: str
    timestamp: float
    width: int
    height: int
    intrinsics: Matrix4
    world_from_camera: Matrix4
    actor_poses: Mapping[str, Matrix4]


def _matrix(value: object, field: str) -> Matrix4:
    if not isinstance(value, list) or len(value) != 4 or any(not isinstance(row, list) or len(row) != 4 for row in value):
        raise AssetValidationError(f"{field} must be a 4x4 matrix")
    return tuple(tuple(float(cell) for cell in row) for row in value)


def camera_name_from_path(rgb_path: str) -> str:
    parts = Path(rgb_path).parts
    if len(parts) < 2:
        raise AssetValidationError(f"cannot derive camera name from rgb_path={rgb_path!r}")
    return parts[-2]


class RendererAsset:
    REQUIRED_FILES = ("scene.pth", "cfg.yaml", "ground_param.pkl", "meta_data.json")

    def __init__(self, root: Path, manifest: AssetManifest, metadata: Mapping[str, Any]) -> None:
        self.root = root
        self.manifest = manifest
        self.metadata = metadata
        raw_frames = metadata.get("frames")
        if not isinstance(raw_frames, list) or not raw_frames:
            raise AssetValidationError("meta_data.json must contain a non-empty frames list")
        self._frames = self._parse_frames(raw_frames)
        self._timestamps = tuple(sorted({frame.timestamp for frame in self._frames}))
        self._frames_by_key = {
            (frame.camera_name, frame.timestamp): frame for frame in self._frames
        }
        by_camera: dict[str, list[RecordedFrame]] = {}
        for frame in self._frames:
            by_camera.setdefault(frame.camera_name, []).append(frame)
        self._frames_by_camera = {
            name: tuple(sorted(frames, key=lambda frame: frame.timestamp))
            for name, frames in by_camera.items()
        }
        self._camera_timestamps = {
            name: tuple(frame.timestamp for frame in frames)
            for name, frames in self._frames_by_camera.items()
        }
        samples: dict[float, Mapping[str, Matrix4]] = {}
        for frame in self._frames:
            samples.setdefault(frame.timestamp, frame.actor_poses)
        self._actor_samples_by_timestamp = MappingProxyType(samples)
        actor_timestamps: dict[str, list[float]] = {}
        actor_poses: dict[str, list[Matrix4]] = {}
        for timestamp in self._timestamps:
            for actor_id, pose in samples[timestamp].items():
                actor_timestamps.setdefault(actor_id, []).append(timestamp)
                actor_poses.setdefault(actor_id, []).append(pose)
        self._actor_timestamps = {
            actor_id: np.asarray(values, dtype=np.float64)
            for actor_id, values in actor_timestamps.items()
        }
        self._actor_pose_arrays = {
            actor_id: np.asarray(actor_poses[actor_id], dtype=np.float64)
            for actor_id in actor_timestamps
        }
        for values in (*self._actor_timestamps.values(), *self._actor_pose_arrays.values()):
            values.setflags(write=False)

    @staticmethod
    def _parse_frames(raw_frames: list[object]) -> tuple[RecordedFrame, ...]:
        result = []
        for index, raw in enumerate(raw_frames):
            if not isinstance(raw, Mapping):
                raise AssetValidationError(f"frames[{index}] must be an object")
            rgb_path = str(raw["rgb_path"])
            camera_name = camera_name_from_path(rgb_path)
            actor_poses = MappingProxyType({
                str(actor_id): _matrix(matrix, f"frames[{index}].dynamics[{actor_id!r}]")
                for actor_id, matrix in raw.get("dynamics", {}).items()
            })
            result.append(RecordedFrame(
                camera_name=camera_name,
                image_name=f"{camera_name}_{Path(rgb_path).stem}",
                timestamp=float(raw["timestamp"]), width=int(raw["width"]), height=int(raw["height"]),
                intrinsics=_matrix(raw["intrinsics"], f"frames[{index}].intrinsics"),
                world_from_camera=_matrix(raw["camtoworld"], f"frames[{index}].camtoworld"),
                actor_poses=actor_poses,
            ))
        return tuple(result)

    @classmethod
    def load(cls, path: str | Path) -> "RendererAsset":
        root = Path(path).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"renderer asset directory not found: {root}")
        manifest = AssetManifest.load(root / "manifest.json")
        metadata_path = root / "meta_data.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"renderer asset metadata not found: {metadata_path}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, Mapping):
            raise AssetValidationError("meta_data.json root must be an object")
        asset = cls(root, manifest, metadata)
        asset.validate()
        return asset

    def path(self, relative: str | Path) -> Path:
        candidate = (self.root / relative).resolve()
        if candidate != self.root and self.root not in candidate.parents:
            raise AssetValidationError(f"asset-relative path escapes asset root: {relative}")
        return candidate

    @property
    def camera_rig(self):
        from splatpilot.runtime.rig import CameraRig

        rig_path = self.path(self.manifest.camera_rig.path)
        return CameraRig.load(rig_path) if rig_path.is_file() else CameraRig.derive(self.frames)

    @property
    def timestamps(self) -> tuple[float, ...]:
        return self._timestamps

    def recorded_frame(self, camera_name: str, timestamp: float) -> RecordedFrame:
        target = float(timestamp)
        exact = self._frames_by_key.get((camera_name, target))
        if exact is not None:
            return exact
        try:
            frames = self._frames_by_camera[camera_name]
            times = self._camera_timestamps[camera_name]
        except KeyError as exc:
            raise ValueError(f"unknown camera: {camera_name}") from exc
        index = bisect_left(times, target)
        if index == 0:
            return frames[0]
        if index == len(times):
            return frames[-1]
        before, after = times[index - 1], times[index]
        return frames[index] if abs(after - target) < abs(target - before) else frames[index - 1]

    def recorded_actor_poses(self, timestamp: float) -> Mapping[str, Matrix4]:
        """Interpolate recorded actor transforms, clamping outside the sequence."""
        times = self._timestamps
        target = min(max(float(timestamp), times[0]), times[-1])
        samples = self._actor_samples_by_timestamp
        if target in samples:
            return samples[target]
        result: dict[str, Matrix4] = {}
        for actor_id, actor_times in self._actor_timestamps.items():
            poses = self._actor_pose_arrays[actor_id]
            upper_index = int(np.searchsorted(actor_times, target, side="right"))
            if upper_index == 0:
                pose = poses[0]
            elif upper_index == len(actor_times):
                pose = poses[-1]
            else:
                lower_time = float(actor_times[upper_index - 1])
                upper_time = float(actor_times[upper_index])
                ratio = (target - lower_time) / (upper_time - lower_time)
                first, second = poses[upper_index - 1], poses[upper_index]
                pose = np.eye(4, dtype=np.float64)
                pose[:3, 3] = first[:3, 3] * (1.0 - ratio) + second[:3, 3] * ratio
                rotations = Rotation.from_matrix([first[:3, :3], second[:3, :3]])
                pose[:3, :3] = Slerp([lower_time, upper_time], rotations)([target]).as_matrix()[0]
            result[actor_id] = tuple(tuple(float(cell) for cell in row) for row in pose)
        return result

    @property
    def actor_ids(self) -> tuple[str, ...]:
        return self.manifest.dynamic_actors.actor_ids

    @property
    def frames(self) -> tuple[RecordedFrame, ...]:
        return self._frames

    @property
    def camera_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._frames_by_camera))

    def validate(self) -> None:
        self.manifest.validate()
        for filename in self.REQUIRED_FILES:
            if not (self.root / filename).is_file():
                raise FileNotFoundError(f"renderer asset missing required file: {self.root / filename}")
        for actor_id in self.actor_ids:
            actor_path = self.root / f"dynamic_{actor_id}.pth"
            if not actor_path.is_file():
                raise FileNotFoundError(f"renderer asset missing dynamic actor: {actor_path}")

        metadata_actor_ids = {str(value) for value in self.metadata.get("verts", {})}
        if metadata_actor_ids != set(self.actor_ids):
            raise AssetValidationError(
                f"actor IDs differ between manifest and metadata: {set(self.actor_ids)} != {metadata_actor_ids}"
            )
        ego_root = self.path(self.manifest.ego_layer.path)
        if not (ego_root / "timestamps.npy").is_file():
            raise FileNotFoundError(f"renderer asset missing ego timestamps: {ego_root / 'timestamps.npy'}")
        for camera in self.camera_names:
            filename = f"{camera}_pca_rank{self.manifest.ego_layer.rank}.npz"
            if not (ego_root / filename).is_file():
                raise FileNotFoundError(f"renderer asset missing PCA camera model: {ego_root / filename}")
        rig_path = self.path(self.manifest.camera_rig.path)
        if rig_path.is_file():
            rig = self.camera_rig
            if set(rig.ego_from_camera) != set(self.camera_names):
                raise AssetValidationError("camera_rig.json cameras differ from packaged metadata")
