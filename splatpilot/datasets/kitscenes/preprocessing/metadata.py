"""HUGSIM ``meta_data.json`` construction, grouping and validation helpers."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .raw import CAMERAS

CAMERA_NAMES: tuple[str, ...] = tuple(name for name, _ in CAMERAS)
CAMERAS_PER_TIMESTEP = len(CAMERAS)
NUM_SEMANTIC_CLASSES = 19


def write_json_atomic(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def read_metadata(scene_root: str | Path) -> dict:
    with open(Path(scene_root) / "meta_data.json", encoding="utf-8") as handle:
        return json.load(handle)


def raw_frame_index(frame: dict) -> int:
    return int(Path(frame["rgb_path"]).stem)


def camera_name(frame: dict) -> str:
    return Path(frame["rgb_path"]).parent.name


def group_frames_by_raw_index(frames: list[dict]) -> dict[int, list[dict]]:
    """Group six camera entries per raw timestep, validating completeness."""
    grouped: dict[int, list[dict]] = {}
    for frame in frames:
        grouped.setdefault(raw_frame_index(frame), []).append(frame)
    for index, entries in grouped.items():
        if len(entries) != CAMERAS_PER_TIMESTEP:
            raise RuntimeError(
                f"Frame {index}: expected {CAMERAS_PER_TIMESTEP} cameras, got {len(entries)}"
            )
    return grouped


def semantic_path_for(scene_root: str | Path, rgb_path: str) -> Path:
    """``images/<camera>/<frame>.jpg`` -> ``semantics/<camera>/<frame>.npy``."""
    relative = Path(rgb_path)
    return Path(scene_root) / "semantics" / relative.parent.name / f"{relative.stem}.npy"


def validate_semantic_map(mask: np.ndarray, height: int, width: int, *, origin: str = "semantic map") -> None:
    if mask.dtype != np.uint8:
        raise ValueError(f"{origin}: expected uint8 semantic map, got {mask.dtype}")
    if mask.shape != (height, width):
        raise ValueError(f"{origin}: unexpected semantic shape {mask.shape}, expected {(height, width)}")
    if mask.size and (int(mask.min()) < 0 or int(mask.max()) >= NUM_SEMANTIC_CLASSES):
        raise ValueError(
            f"{origin}: invalid semantic IDs {int(mask.min())}..{int(mask.max())}, expected 0..{NUM_SEMANTIC_CLASSES - 1}"
        )


REQUIRED_FILES = ("meta_data.json", "points3d.ply", "ground_points3d.ply", "ground_param.pkl")


@dataclass
class PreparedSceneReport:
    root: Path
    timesteps: int = 0
    frames: int = 0
    actors: tuple[str, ...] = ()
    static_points: int = 0
    ground_points: int = 0
    front_camera_height: float = 0.0
    problems: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.problems


def inspect_prepared_scene(scene_root: str | Path, *, check_semantic_content: bool = True) -> PreparedSceneReport:
    """Validate the complete trainer input contract of a prepared scene.

    This only reads.  Every problem is collected so callers can report an
    incomplete preparation precisely instead of failing at the first file.
    """
    root = Path(scene_root)
    report = PreparedSceneReport(root=root)
    problems = report.problems
    if not root.is_dir():
        problems.append(f"prepared scene directory does not exist: {root}")
        return report
    for name in REQUIRED_FILES:
        if not (root / name).is_file():
            problems.append(f"missing {name}")
    if "missing meta_data.json" in problems:
        return report
    try:
        meta = read_metadata(root)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        problems.append(f"unreadable meta_data.json: {exc}")
        return report

    frames = meta.get("frames")
    if not isinstance(frames, list) or not frames:
        problems.append("meta_data.json has no frames")
        return report
    if meta.get("camera_model") != "OPENCV":
        problems.append(f"unexpected camera_model {meta.get('camera_model')!r}")
    report.frames = len(frames)
    if len(frames) % CAMERAS_PER_TIMESTEP:
        problems.append(f"frame count {len(frames)} is not a multiple of {CAMERAS_PER_TIMESTEP}")
    try:
        grouped = group_frames_by_raw_index(frames)
    except RuntimeError as exc:
        problems.append(str(exc))
        grouped = {}
    report.timesteps = len(grouped)

    verts = meta.get("verts", {})
    if not isinstance(verts, dict):
        problems.append("meta_data.json verts must be a mapping")
        verts = {}
    report.actors = tuple(sorted(verts))
    for actor_id, vertices in verts.items():
        if np.asarray(vertices, dtype=np.float64).shape != (8, 3):
            problems.append(f"actor {actor_id}: verts must be 8x3")

    previous_timestamp = None
    for position, frame in enumerate(frames):
        expected_camera = CAMERA_NAMES[position % CAMERAS_PER_TIMESTEP]
        if camera_name(frame) != expected_camera:
            problems.append(f"frame {position}: expected camera {expected_camera}, got {camera_name(frame)}")
        for key in ("rgb_path", "camtoworld", "intrinsics", "width", "height", "timestamp", "dynamics"):
            if key not in frame:
                problems.append(f"frame {position}: missing {key}")
        if "camtoworld" in frame and np.asarray(frame["camtoworld"], dtype=np.float64).shape != (4, 4):
            problems.append(f"frame {position}: camtoworld must be 4x4")
        if "intrinsics" in frame and np.asarray(frame["intrinsics"], dtype=np.float64).shape != (4, 4):
            problems.append(f"frame {position}: intrinsics must be 4x4")
        if position % CAMERAS_PER_TIMESTEP == 0 and "timestamp" in frame:
            timestamp = float(frame["timestamp"])
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                problems.append(f"frame {position}: timestamps are not strictly increasing")
            previous_timestamp = timestamp
        rgb = root / frame.get("rgb_path", "")
        if not rgb.is_file():
            problems.append(f"frame {position}: missing image {frame.get('rgb_path')}")
        semantic = semantic_path_for(root, frame.get("rgb_path", ""))
        if not semantic.is_file():
            problems.append(f"frame {position}: missing semantics {semantic.relative_to(root)}")
        elif check_semantic_content:
            try:
                validate_semantic_map(
                    np.load(semantic), int(frame["height"]), int(frame["width"]),
                    origin=str(semantic.relative_to(root)),
                )
            except Exception as exc:  # noqa: BLE001
                problems.append(str(exc))
        for actor_id in frame.get("dynamics", {}):
            if actor_id not in verts:
                problems.append(f"frame {position}: dynamics reference unknown actor {actor_id}")
        if len(problems) > 200:
            problems.append("... too many problems, stopping")
            return report

    for name, attribute in (("points3d.ply", "static_points"), ("ground_points3d.ply", "ground_points")):
        path = root / name
        if path.is_file():
            try:
                from plyfile import PlyData

                count = PlyData.read(str(path))["vertex"].count
                setattr(report, attribute, int(count))
                if count == 0:
                    problems.append(f"{name} is empty")
            except Exception as exc:  # noqa: BLE001
                problems.append(f"unreadable {name}: {exc}")
    ground_param = root / "ground_param.pkl"
    if ground_param.is_file():
        try:
            with open(ground_param, "rb") as handle:
                poses, height, commands = pickle.load(handle)
            poses = np.asarray(poses, dtype=np.float64)
            report.front_camera_height = float(height)
            if poses.shape != (report.timesteps, 4, 4):
                problems.append(f"ground_param.pkl front poses shape {poses.shape} != ({report.timesteps}, 4, 4)")
            if len(commands) != report.timesteps:
                problems.append(f"ground_param.pkl has {len(commands)} commands for {report.timesteps} timesteps")
            if not (0.5 < float(height) < 4.0):
                problems.append(f"ground_param.pkl camera height {float(height):.4f} m is implausible")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"unreadable ground_param.pkl: {exc}")
    return report


def validate_prepared_scene(scene_root: str | Path, **kwargs: Any) -> PreparedSceneReport:
    report = inspect_prepared_scene(scene_root, **kwargs)
    if not report.valid:
        preview = "\n  ".join(report.problems[:15])
        raise RuntimeError(f"prepared scene {report.root} is invalid:\n  {preview}")
    return report
