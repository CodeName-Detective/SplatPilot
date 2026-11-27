"""Raw KITScenes readers and the validated HUGSIM world normalization.

Everything in this module is a direct port of the reading and coordinate
conventions shared by the validated ``load.py``, ``build_lidar_cloud.py``,
``build_ground_cloud.py`` and ``inject_actors.py`` preparation scripts.  The
raw dataset is only ever read.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# HUGSIM camera name -> raw KITScenes sensor folder, in the validated order.
# The order matters: the trainer groups six consecutive metadata entries into
# one synchronized timestep.
CAMERAS: tuple[tuple[str, str], ...] = (
    ("front_camera", "camera_base_front_center"),
    ("front_left_camera", "camera_ring_front_left"),
    ("front_right_camera", "camera_ring_front_right"),
    ("back_camera", "camera_ring_rear"),
    ("left_camera", "camera_ring_rear_left"),
    ("right_camera", "camera_ring_rear_right"),
)
FRONT_CAMERA = "camera_base_front_center"
LIDAR_TOP = "lidar_top"
CALIBRATION_REFERENCE = "base_frame"
POSES_FILENAME = "poses.txt"
CALIBRATION_PATH = Path("calibration") / "calib.json"

_SCENE_ID_PATTERN = re.compile(r"^(?P<sequence>.+?)_f(?P<start>\d+)_(?P<end>\d+)$")


@dataclass(frozen=True)
class SceneSelection:
    """A KITScenes sequence plus an inclusive frame range.

    ``<sequence>_f<start>_<end>`` selects ``start..end`` inclusive, matching the
    validated scene identifiers such as ``..._f000_049`` (50 frames).  A bare
    sequence identifier selects every available frame.
    """

    scene_id: str
    sequence_id: str
    start: int
    end: int | None

    def frame_indices(self, available: int) -> tuple[int, ...]:
        """Selected frame indices; a requested range outside the sequence is an error, never truncated."""
        if available <= 0:
            raise ValueError(f"{self.scene_id}: the sequence has no frames")
        end_exclusive = available if self.end is None else self.end + 1
        if self.start < 0 or self.end is not None and self.end >= available or self.start >= end_exclusive:
            raise ValueError(
                f"{self.scene_id}: requested frames {self.start}..{end_exclusive - 1} but the sequence "
                f"only has frames 0..{available - 1}"
            )
        return tuple(range(self.start, end_exclusive))


def parse_scene_id(scene_id: str) -> SceneSelection:
    scene_id = scene_id.strip()
    if not scene_id or "/" in scene_id or scene_id in {".", ".."}:
        raise ValueError(f"invalid KITScenes scene id: {scene_id!r}")
    match = _SCENE_ID_PATTERN.match(scene_id)
    if match is None:
        return SceneSelection(scene_id, scene_id, 0, None)
    start = int(match.group("start"))
    end = int(match.group("end"))
    if end < start:
        raise ValueError(f"{scene_id}: frame range end {end} precedes start {start}")
    return SceneSelection(scene_id, match.group("sequence"), start, end)


def quat_xyzw_to_matrix(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


TIMESTAMP_REFERENCE_FILENAME = "timestamp.reference.txt"
SYNCHRONIZATION_TOLERANCE_S = 1e-3  # |poses.txt timestamp - timestamp.reference.txt| per frame (reference is rounded to 0.1 ms)


def load_reference_timestamps(path: str | Path) -> np.ndarray:
    """Read ``timestamp.reference.txt`` (one synchronized frame timestamp in seconds per line)."""
    values = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            try:
                values.append(float(fields[0]))
            except ValueError as exc:
                raise RuntimeError(f"Unexpected {TIMESTAMP_REFERENCE_FILENAME} row: {line}") from exc
    if not values:
        raise RuntimeError(f"no timestamps found in {path}")
    return np.asarray(values, dtype=np.float64)


def validate_timeline(pose_timestamps: np.ndarray, reference_timestamps: np.ndarray | None, *, origin: str) -> None:
    """Require finite, strictly increasing pose timestamps that agree with the reference file."""
    poses = np.asarray(pose_timestamps, dtype=np.float64)
    if not np.all(np.isfinite(poses)):
        raise RuntimeError(f"{origin}: poses.txt contains non-finite timestamps")
    if len(poses) > 1 and not np.all(np.diff(poses) > 0):
        raise RuntimeError(f"{origin}: poses.txt timestamps are not strictly increasing")
    if reference_timestamps is None:
        return
    reference = np.asarray(reference_timestamps, dtype=np.float64)
    if not np.all(np.isfinite(reference)):
        raise RuntimeError(f"{origin}: {TIMESTAMP_REFERENCE_FILENAME} contains non-finite timestamps")
    if len(reference) > 1 and not np.all(np.diff(reference) > 0):
        raise RuntimeError(f"{origin}: {TIMESTAMP_REFERENCE_FILENAME} timestamps are not strictly increasing")
    if len(reference) != len(poses):
        raise RuntimeError(
            f"{origin}: {TIMESTAMP_REFERENCE_FILENAME} has {len(reference)} frames but poses.txt has {len(poses)}"
        )
    deviation = np.abs(reference - poses)
    if deviation.max() > SYNCHRONIZATION_TOLERANCE_S:
        worst = int(np.argmax(deviation))
        raise RuntimeError(
            f"{origin}: frame {worst} pose timestamp {poses[worst]:.6f} and reference timestamp "
            f"{reference[worst]:.6f} differ by more than {SYNCHRONIZATION_TOLERANCE_S} s"
        )


def load_poses(path: str | Path) -> list[tuple[float, np.ndarray]]:
    """Read ``poses.txt`` rows of ``timestamp tx ty tz qx qy qz qw``.

    Row ``i`` is the base-frame-to-world pose of raw frame ``i``.
    """
    poses: list[tuple[float, np.ndarray]] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values = [float(item) for item in line.split()]
            if len(values) != 8:
                raise RuntimeError(f"Unexpected poses.txt row: {line}")
            timestamp, tx, ty, tz, qx, qy, qz, qw = values
            if not all(np.isfinite(values)):
                raise RuntimeError(f"Non-finite values in poses.txt row: {line}")
            if np.linalg.norm([qx, qy, qz, qw]) < 1e-9:
                raise RuntimeError(f"Degenerate quaternion in poses.txt row: {line}")
            pose = np.eye(4, dtype=np.float64)
            pose[:3, :3] = quat_xyzw_to_matrix(qx, qy, qz, qw)
            pose[:3, 3] = [tx, ty, tz]
            poses.append((timestamp, pose))
    if not poses:
        raise RuntimeError(f"no poses found in {path}")
    return poses


def load_calibration(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        calibration = json.load(handle)
    if calibration.get("reference") != CALIBRATION_REFERENCE:
        raise RuntimeError(
            f"Expected calibration reference {CALIBRATION_REFERENCE!r}, got {calibration.get('reference')!r}"
        )
    for _, kitscenes_name in CAMERAS:
        if kitscenes_name not in calibration:
            raise KeyError(f"{kitscenes_name} missing from calibration")
        entry = calibration[kitscenes_name]
        for key in ("T_to_reference", "intrinsics", "resolution"):
            if key not in entry:
                raise KeyError(f"{kitscenes_name}: calibration entry lacks {key!r}")
        matrix = np.asarray(entry["T_to_reference"], dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"{kitscenes_name}: T_to_reference must be 4x4, got {matrix.shape}")
    return calibration


def make_intrinsic_matrix(camera_cfg: dict, downsample: int) -> np.ndarray:
    intrinsics = camera_cfg["intrinsics"]
    focal = float(intrinsics["focal_length"]) / downsample
    cx = float(intrinsics["principal_point_u"]) / downsample
    cy = float(intrinsics["principal_point_v"]) / downsample
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = focal
    matrix[1, 1] = focal
    matrix[0, 2] = cx
    matrix[1, 2] = cy
    return matrix


def converted_image_size(camera_cfg: dict, downsample: int) -> tuple[int, int]:
    """Return ``(width, height)`` of the converted image."""
    width = int(round(int(camera_cfg["resolution"]["width"]) / downsample))
    height = int(round(int(camera_cfg["resolution"]["height"]) / downsample))
    return width, height


def load_lidar_xyz(path: str | Path) -> np.ndarray:
    """Read one ``lidar_top`` parquet scan into metric **LiDAR-sensor-frame** XYZ.

    Coordinates are stored discretized; ``discretization_resolution`` in the
    schema metadata (default 0.005 m) restores metres.  Sentinel points with
    reflectivity -1 and zero coordinates are dropped.  No extrinsic is
    applied here: :meth:`RawScene.lidar_points_base` applies the calibration's
    ``T_to_reference`` (identity in the validated Scene 1 sample).
    """
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    resolution = float(metadata.get(b"discretization_resolution", b"0.005"))
    xyz = np.stack(
        [table["x"].to_numpy(), table["y"].to_numpy(), table["z"].to_numpy()], axis=1
    ).astype(np.float32)
    xyz *= resolution
    if "reflectivity" in table.column_names:
        reflectivity = table["reflectivity"].to_numpy()
        invalid = np.isclose(reflectivity, -1.0) & np.all(np.isclose(xyz, 0.0), axis=1)
        xyz = xyz[~invalid]
    return xyz


def points_in_box(
    points_world: np.ndarray,
    T_obj_world: np.ndarray,
    size_lwh: Sequence[float],
    margin: float = 0.15,
) -> np.ndarray:
    """KITScenes actor-local convention: x = length, y = width, z = height."""
    T_world_obj = np.linalg.inv(T_obj_world)
    local = (T_world_obj[:3, :3] @ points_world.T).T + T_world_obj[:3, 3]
    half = np.asarray(size_lwh, dtype=np.float64) / 2.0 + margin
    return np.all(np.abs(local) <= half, axis=1)


def store_ply(path: str | Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    """Write the HUGSIM point-cloud layout: xyz, zero normals, uint8 colors."""
    from plyfile import PlyData, PlyElement

    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.asarray(rgb, dtype=np.uint8)
    normals = np.zeros_like(xyz)
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ]
    elements = np.empty(len(xyz), dtype=dtype)
    attributes = np.concatenate([xyz, normals, rgb], axis=1)
    elements[:] = list(map(tuple, attributes))
    PlyData([PlyElement.describe(elements, "vertex")]).write(str(path))


@dataclass(frozen=True)
class RawScene:
    """One resolved raw KITScenes selection.  Never written to."""

    selection: SceneSelection
    root: Path
    calibration: dict
    poses: tuple[tuple[float, np.ndarray], ...]
    frame_indices: tuple[int, ...]
    reference_timestamps: np.ndarray | None = None

    @property
    def scene_id(self) -> str:
        return self.selection.scene_id

    @property
    def start_timestamp(self) -> float:
        return self.poses[self.frame_indices[0]][0]

    def image_path(self, kitscenes_camera: str, frame_index: int) -> Path:
        return self.root / kitscenes_camera / f"{frame_index:010d}.jpg"

    def lidar_path(self, frame_index: int) -> Path:
        return self.root / LIDAR_TOP / f"{frame_index:010d}.parquet"

    def lidar_to_base(self) -> np.ndarray:
        """Top-LiDAR extrinsic (identity in the validated Scene 1 sample; always applied, never assumed)."""
        entry = self.calibration.get(LIDAR_TOP)
        if entry is None or "T_to_reference" not in entry:
            raise KeyError(f"{LIDAR_TOP} missing T_to_reference in calibration")
        matrix = np.asarray(entry["T_to_reference"], dtype=np.float64)
        if matrix.shape != (4, 4):
            raise ValueError(f"{LIDAR_TOP}: T_to_reference must be 4x4, got {matrix.shape}")
        return matrix

    def lidar_points_base(self, frame_index: int) -> np.ndarray:
        """Top-LiDAR scan of ``frame_index`` in the base frame (float64)."""
        T = self.lidar_to_base()
        xyz = load_lidar_xyz(self.lidar_path(frame_index)).astype(np.float64)
        return (T[:3, :3] @ xyz.T).T + T[:3, 3]

    def ego_pose(self, frame_index: int) -> np.ndarray:
        return self.poses[frame_index][1]

    def world_to_hugsim(self) -> np.ndarray:
        """Validated normalization: the first selected front-camera pose becomes identity.

        KITScenes: point_world = T_ego_world @ T_cam_to_base @ point_cam.
        """
        _, T_ego_world_0 = self.poses[self.frame_indices[0]]
        T_front_to_base = np.asarray(self.calibration[FRONT_CAMERA]["T_to_reference"], dtype=np.float64)
        return np.linalg.inv(T_ego_world_0 @ T_front_to_base)

    def camera_to_hugsim(self, kitscenes_camera: str, frame_index: int) -> np.ndarray:
        T_cam_to_base = np.asarray(self.calibration[kitscenes_camera]["T_to_reference"], dtype=np.float64)
        return self.world_to_hugsim() @ self.ego_pose(frame_index) @ T_cam_to_base


OFFICIAL_DATA_DIRNAME = "data"


def candidate_sequence_dirs(source_root: str | Path, sequence_id: str) -> list[Path]:
    """Directories where a sequence may live: the flat sample layout ``<root>/<seq>``
    or the official layout ``<root>/data/<split>/<seq>`` (any split)."""
    root = Path(source_root).expanduser()
    candidates = [root / sequence_id]
    data = root / OFFICIAL_DATA_DIRNAME
    if data.is_dir():
        for split in sorted(path for path in data.iterdir() if path.is_dir()):
            candidates.append(split / sequence_id)
    return candidates


def resolve_sequence_dir(source_root: str | Path, selection: SceneSelection) -> Path:
    candidates = candidate_sequence_dirs(source_root, selection.sequence_id)
    matches = [sequence for sequence in candidates if (sequence / POSES_FILENAME).is_file()]
    if len(matches) > 1:
        raise RuntimeError(
            f"raw KITScenes sequence {selection.sequence_id!r} is ambiguous; found in "
            f"{[str(path) for path in matches]}. Point --source-root at one split."
        )
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"raw KITScenes sequence {selection.sequence_id!r} not found; looked in "
        f"{[str(path) for path in candidates]}"
    )


def file_digest(path: str | Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_input_fingerprint(raw: "RawScene", *, strict: bool = False) -> dict:
    """Content fingerprint of the raw inputs a preparation depends on.

    Calibration, poses and the reference timestamps are hashed in full.  Each
    selected image and LiDAR file is recorded by size and nanosecond
    modification time, or by full SHA-256 when ``strict`` is set (slower, but
    independent of file metadata).  Any change invalidates a completed
    preparation.
    """

    def describe(path: Path) -> list | str | None:
        if not path.is_file():
            return None
        if strict:
            return file_digest(path)
        info = path.stat()
        return [info.st_size, info.st_mtime_ns]

    frames = {}
    for frame_index in raw.frame_indices:
        entry = {kit: describe(raw.image_path(kit, frame_index)) for _, kit in CAMERAS}
        entry[LIDAR_TOP] = describe(raw.lidar_path(frame_index))
        frames[str(frame_index)] = entry
    reference = raw.root / TIMESTAMP_REFERENCE_FILENAME
    return {
        "mode": "strict" if strict else "metadata",
        "calibration_sha256": file_digest(raw.root / CALIBRATION_PATH),
        "poses_sha256": file_digest(raw.root / POSES_FILENAME),
        "timestamps_sha256": file_digest(reference) if reference.is_file() else None,
        "frames": frames,
    }


def load_raw_scene(source_root: str | Path, scene_id: str, *, require_reference_timeline: bool = True) -> RawScene:
    """Resolve and validate a raw scene selection.

    ``timestamp.reference.txt`` is required by default: the automatic dynamic
    pipeline indexes SeamSeg detections, LiDAR scans and images by the
    synchronized frame index that this file defines.  A dataset variant
    without it needs the explicit compatibility flag
    ``require_reference_timeline=False``; there is no silent fallback.
    """
    selection = parse_scene_id(scene_id)
    sequence = resolve_sequence_dir(source_root, selection)
    calibration = load_calibration(sequence / CALIBRATION_PATH)
    poses = load_poses(sequence / POSES_FILENAME)
    reference_path = sequence / TIMESTAMP_REFERENCE_FILENAME
    if reference_path.is_file():
        reference = load_reference_timestamps(reference_path)
    elif require_reference_timeline:
        raise FileNotFoundError(
            f"{sequence}: {TIMESTAMP_REFERENCE_FILENAME} is required for the synchronized frame timeline; "
            "pass require_reference_timeline=False only for a dataset variant that is known to lack it"
        )
    else:
        reference = None
    validate_timeline(np.array([t for t, _ in poses]), reference, origin=str(sequence))
    frame_indices = selection.frame_indices(len(poses))
    return RawScene(selection, sequence, calibration, tuple(poses), frame_indices, reference)


def raw_scene_problems(raw: RawScene, *, require_lidar: bool = True) -> list[str]:
    """Return every missing raw input for the selected frames (empty when complete)."""
    problems: list[str] = []
    for frame_index in raw.frame_indices:
        for _, kitscenes_name in CAMERAS:
            path = raw.image_path(kitscenes_name, frame_index)
            if not path.is_file():
                problems.append(f"missing image: {path}")
        if require_lidar and not raw.lidar_path(frame_index).is_file():
            problems.append(f"missing lidar scan: {raw.lidar_path(frame_index)}")
    return problems


def validate_raw_scene(raw: RawScene) -> None:
    problems = raw_scene_problems(raw)
    if problems:
        preview = "\n  ".join(problems[:10])
        more = f"\n  ... {len(problems) - 10} more" if len(problems) > 10 else ""
        raise FileNotFoundError(
            f"raw KITScenes scene {raw.scene_id} is incomplete ({len(problems)} problems):\n  {preview}{more}"
        )
