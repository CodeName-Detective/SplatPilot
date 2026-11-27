from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

Matrix = np.ndarray
RIG_FORMAT = "autonomous_world_renderer_camera_rig"
RIG_VERSION = 1


def _unit(vector: Matrix, label: str) -> Matrix:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-9:
        raise ValueError(f"cannot derive ego {label} axis from packaged camera poses")
    return vector / norm


@dataclass(frozen=True)
class CameraRig:
    """Vehicle-centered rig with +X right, +Y down, and +Z forward."""

    initial_time: float
    initial_world_from_ego: Matrix
    ego_from_camera: Mapping[str, Matrix]

    @classmethod
    def derive(cls, frames: Sequence[object], timestamp: float | None = None) -> "CameraRig":
        timestamps = sorted({float(frame.timestamp) for frame in frames})
        if not timestamps:
            raise ValueError("cannot derive a camera rig from an empty asset")
        selected = timestamps[0] if timestamp is None else min(timestamps, key=lambda t: abs(t - float(timestamp)))
        synchronized = {frame.camera_name: frame for frame in frames if float(frame.timestamp) == selected}
        required = {"front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera"}
        missing = required - set(synchronized)
        if missing:
            raise ValueError(f"rig timestamp {selected} is missing cameras: {sorted(missing)}")
        poses = {name: np.asarray(frame.world_from_camera, dtype=np.float64) for name, frame in synchronized.items()}
        origin = np.mean([pose[:3, 3] for pose in poses.values()], axis=0)
        forward = _unit(poses["front_camera"][:3, 2] - poses["back_camera"][:3, 2], "forward")
        down_hint = np.mean([pose[:3, 1] for pose in poses.values()], axis=0)
        down = _unit(down_hint - forward * np.dot(down_hint, forward), "down")
        right = _unit(np.cross(down, forward), "right")
        down = _unit(np.cross(forward, right), "down")
        world_from_ego = np.eye(4, dtype=np.float64)
        world_from_ego[:3, :3] = np.column_stack((right, down, forward))
        world_from_ego[:3, 3] = origin
        ego_from_world = np.linalg.inv(world_from_ego)
        return cls(float(selected), world_from_ego, {name: ego_from_world @ pose for name, pose in poses.items()})

    @classmethod
    def from_asset(cls, asset, **_: object) -> "CameraRig":
        """Load packaged calibration, deriving it for format-v1 legacy assets."""
        return asset.camera_rig if hasattr(asset, "camera_rig") else cls.derive(asset.frames)

    @property
    def timestamp(self) -> float:
        return self.initial_time

    @classmethod
    def load(cls, path: str | Path) -> "CameraRig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("format") != RIG_FORMAT or raw.get("format_version") != RIG_VERSION:
            raise ValueError(f"unsupported camera rig format: {raw.get('format')!r} v{raw.get('format_version')!r}")
        return cls(float(raw["initial_time"]), np.asarray(raw["initial_world_from_ego"], dtype=np.float64), {name: np.asarray(value, dtype=np.float64) for name, value in raw["ego_from_camera"].items()})

    def write(self, path: str | Path) -> None:
        payload = {
            "format": RIG_FORMAT, "format_version": RIG_VERSION,
            "coordinate_frame": {"x": "right", "y": "down", "z": "forward", "origin": "camera_centroid"},
            "initial_time": self.initial_time,
            "initial_world_from_ego": self.initial_world_from_ego.tolist(),
            "ego_from_camera": {name: value.tolist() for name, value in sorted(self.ego_from_camera.items())},
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def world_from_camera(self, world_from_ego: Matrix, camera_name: str) -> Matrix:
        try:
            extrinsic = self.ego_from_camera[camera_name]
        except KeyError as exc:
            raise ValueError(f"camera {camera_name!r} is not present in the packaged rig") from exc
        return np.asarray(world_from_ego, dtype=np.float64) @ extrinsic

    def recorded_world_from_ego(self, frames: Sequence[object], timestamp: float) -> Matrix:
        if abs(float(timestamp) - self.initial_time) < 1e-12:
            return self.initial_world_from_ego.copy()
        available_times = sorted({float(frame.timestamp) for frame in frames})
        selected = min(available_times, key=lambda value: abs(value - float(timestamp)))
        candidates = [
            np.asarray(frame.world_from_camera, dtype=np.float64)
            @ np.linalg.inv(self.ego_from_camera[frame.camera_name])
            for frame in frames
            if float(frame.timestamp) == selected and frame.camera_name in self.ego_from_camera
        ]
        if not candidates:
            raise ValueError(f"recorded ego trajectory has no rig cameras at {selected}")
        rotation_mean = np.mean([pose[:3, :3] for pose in candidates], axis=0)
        left, _, right = np.linalg.svd(rotation_mean)
        rotation = left @ right
        if np.linalg.det(rotation) < 0:
            left[:, -1] *= -1
            rotation = left @ right
        result = np.eye(4, dtype=np.float64)
        result[:3, :3] = rotation
        result[:3, 3] = np.mean([pose[:3, 3] for pose in candidates], axis=0)
        return result
