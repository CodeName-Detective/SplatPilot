"""Synthetic raw KITScenes scene for no-GPU preparation tests.

Geometry is chosen so that every validated preparation rule is exercised with
exactly predictable numbers: a flat ground plane 1.7 m below the base frame,
a wall above it, one tracked actor whose LiDAR points must be cut out, and a
front camera at the base origin looking along +x.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import mask_to_rle
from splatpilot.datasets.kitscenes.preprocessing.raw import CAMERAS

RAW_WIDTH, RAW_HEIGHT = 64, 32
DOWNSAMPLE = 2
FOCAL, CX, CY = 32.0, 32.0, 16.0
GROUND_Z = -1.7
SEQUENCE_ID = "0123abcd-synthetic-sequence"
SCENE_ID = f"{SEQUENCE_ID}_f000_001"
ACTOR_ID = 7
ACTOR_BOX_LWH = [4.0, 2.0, 1.6]
ACTOR_BASE_CENTER = np.array([12.0, 1.0, -1.0])

# camera x -> base -y (right), camera y -> base -z (down), camera z -> base +x.
R_CAM_TO_BASE = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
CAMERA_OFFSETS = {
    "camera_base_front_center": (0.0, 0.0, 0.0),
    "camera_ring_front_left": (0.5, 0.3, 0.0),
    "camera_ring_front_right": (0.5, -0.3, 0.0),
    "camera_ring_rear": (-0.5, 0.0, 0.0),
    "camera_ring_rear_left": (-0.5, 0.3, 0.0),
    "camera_ring_rear_right": (-0.5, -0.3, 0.0),
}


def ego_pose(frame: int) -> np.ndarray:
    pose = np.eye(4)
    pose[0, 3] = 2.0 * frame
    return pose


def actor_world_pose(frame: int) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = ego_pose(frame)[:3, 3] + ACTOR_BASE_CENTER
    return pose


class FakeSegmenter:
    """Rows at or below 9 (of 16) are road, the top rows sky, the rest building."""

    calls = 0

    def __call__(self, image):
        FakeSegmenter.calls += 1
        width, height = image.size
        mask = np.full((height, width), 2, dtype=np.uint8)
        mask[:2] = 10
        mask[9:] = 0
        return mask


class FakeVehicleSegmenter(FakeSegmenter):
    """Like :class:`FakeSegmenter`, but rows 2..11 (building + far road) are labelled ``car`` (13).

    LiDAR returns on the synthetic wall and on the far ground then land on one
    SegFormer vehicle component whose depth clusters exercise the six-camera
    semantic removal layer; the near road rows (12..15) stay ``road`` so the
    ground builder keeps its input.
    """

    def __call__(self, image):
        mask = super().__call__(image)
        mask[2:12] = 13
        return mask


def _lidar_points(frame: int, actor_grid: int = 3) -> np.ndarray:
    xs = np.arange(4.013, 25.01, 0.5)   # offset avoids projected pixels landing exactly on .5 boundaries
    ys = np.arange(-3.0, 3.01, 0.5)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    ground = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, GROUND_Z)], axis=1)
    wx, wy = np.meshgrid(np.arange(6.0, 20.01, 1.0), np.arange(-2.0, 2.01, 0.5), indexing="ij")
    wall = np.stack([wx.ravel(), wy.ravel(), np.full(wx.size, 1.0)], axis=1)
    steps = np.linspace(-1.0, 1.0, actor_grid)
    ax, ay, az = np.meshgrid(steps, steps * 0.5, steps * 0.5, indexing="ij")
    actor = np.stack([ax.ravel(), ay.ravel(), az.ravel()], axis=1) + ACTOR_BASE_CENTER
    return np.concatenate([ground, wall, actor], axis=0)


def _write_parquet(path: Path, xyz: np.ndarray) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    resolution = 1e-6  # fine enough that a rotated LiDAR frame round-trips without pixel flips
    discretized = np.round(xyz / resolution).astype(np.int32)
    reflectivity = np.full(len(xyz), 0.5, dtype=np.float32)
    # Sentinel rows: reflectivity -1 with zero coordinates must be dropped.
    discretized = np.concatenate([discretized, np.zeros((3, 3), dtype=np.int32)])
    reflectivity = np.concatenate([reflectivity, np.full(3, -1.0, dtype=np.float32)])
    table = pa.table(
        {
            "x": discretized[:, 0], "y": discretized[:, 1], "z": discretized[:, 2],
            "reflectivity": reflectivity,
        },
        metadata={b"discretization_resolution": str(resolution).encode()},
    )
    pq.write_table(table, path)


def write_raw_scene(root: Path, *, frames: int = 3, lidar_to_base: np.ndarray | None = None, actor_grid: int = 3) -> Path:
    """Create ``<root>/<SEQUENCE_ID>`` with ``frames`` raw frames and return the raw root.

    ``lidar_to_base`` (default identity) is written as the ``lidar_top``
    extrinsic and the parquet scans are stored in that LiDAR frame, so a
    non-identity transform must yield identical base-frame products.
    """
    import cv2

    T_lidar = np.eye(4) if lidar_to_base is None else np.asarray(lidar_to_base, dtype=np.float64)
    sequence = root / SEQUENCE_ID
    (sequence / "calibration").mkdir(parents=True)
    calibration = {"reference": "base_frame", "lidar_top": {"T_to_reference": T_lidar.tolist()}}
    for _, name in CAMERAS:
        transform = np.eye(4)
        transform[:3, :3] = R_CAM_TO_BASE
        transform[:3, 3] = CAMERA_OFFSETS[name]
        calibration[name] = {
            "T_to_reference": transform.tolist(),
            "intrinsics": {"focal_length": FOCAL, "principal_point_u": CX, "principal_point_v": CY},
            "resolution": {"width": RAW_WIDTH, "height": RAW_HEIGHT},
        }
    (sequence / "calibration" / "calib.json").write_text(json.dumps(calibration, indent=1))

    lines = ["# timestamp tx ty tz qx qy qz qw"]
    for frame in range(frames):
        tx = ego_pose(frame)[0, 3]
        lines.append(f"{100.0 + 0.1 * frame:.6f} {tx:.6f} 0 0 0 0 0 1")
    (sequence / "poses.txt").write_text("\n".join(lines) + "\n")
    (sequence / "timestamp.reference.txt").write_text("".join(f"{100.0 + 0.1 * frame:.4f}\n" for frame in range(frames)))

    rng = np.random.default_rng(1234)
    for frame in range(frames):
        for _, name in CAMERAS:
            (sequence / name).mkdir(exist_ok=True)
            image = rng.integers(0, 255, size=(RAW_HEIGHT, RAW_WIDTH, 3), dtype=np.uint8)
            assert cv2.imwrite(str(sequence / name / f"{frame:010d}.jpg"), image)
        (sequence / "lidar_top").mkdir(exist_ok=True)
        base_points = _lidar_points(frame, actor_grid)
        T_base_to_lidar = np.linalg.inv(T_lidar)
        lidar_points = (T_base_to_lidar[:3, :3] @ base_points.T).T + T_base_to_lidar[:3, 3]
        _write_parquet(sequence / "lidar_top" / f"{frame:010d}.parquet", lidar_points)
    return root


SEAMSEG_CAMERAS = ("camera_ring_front", "camera_ring_rear")


def write_seamseg_instances(root: Path, *, frames: int = 3) -> None:
    """Write SeamSeg-style instance files whose single car mask covers the projected actor.

    The two ring cameras used by actor extraction are calibrated like the six
    HUGSIM cameras (forward-looking at the base origin), so the actor at
    ``ACTOR_BASE_CENTER`` projects to a fixed pixel box in raw image coordinates.
    """
    import json as _json

    sequence = root / SEQUENCE_ID
    calibration = _json.loads((sequence / "calibration" / "calib.json").read_text())
    for camera in SEAMSEG_CAMERAS:
        if camera not in calibration:
            transform = np.eye(4)
            transform[:3, :3] = R_CAM_TO_BASE
            calibration[camera] = {
                "T_to_reference": transform.tolist(),
                "intrinsics": {"focal_length": FOCAL, "principal_point_u": CX, "principal_point_v": CY},
                "resolution": {"width": RAW_WIDTH, "height": RAW_HEIGHT},
            }
    (sequence / "calibration" / "calib.json").write_text(_json.dumps(calibration, indent=1))
    # actor centre (12, 1, -1) in base -> camera (-1, 1, 12) -> pixel (32 - 32/12, 16 + 32/12)
    u, v = CX - FOCAL * 1.0 / 12.0, CY + FOCAL * 1.0 / 12.0
    x0, y0, x1, y1 = int(u - 6), int(v - 3), int(u + 6), int(v + 3)
    mask = np.zeros((RAW_HEIGHT, RAW_WIDTH), dtype=bool)
    mask[y0:y1 + 1, x0:x1 + 1] = True
    import cv2

    rng = np.random.default_rng(99)
    for camera in SEAMSEG_CAMERAS:
        (sequence / camera).mkdir(exist_ok=True)
        for frame in range(frames):
            image_path = sequence / camera / f"{frame:010d}.jpg"
            if not image_path.exists():
                assert cv2.imwrite(str(image_path), rng.integers(0, 255, size=(RAW_HEIGHT, RAW_WIDTH, 3), dtype=np.uint8))
        folder = sequence / "processed" / "seamseg_instances" / camera
        folder.mkdir(parents=True, exist_ok=True)
        for frame in range(frames):
            payload = {
                "image_info": {"rel_path": f"{frame + 1000:010d}.jpg", "original_size": [RAW_HEIGHT, RAW_WIDTH], "batch_size": [RAW_HEIGHT, RAW_WIDTH]},
                "instances": [
                    {"id": 0, "class": 58, "objectness": 0.95, "bbox": [x0, y0, x1, y1], "mask_rle": mask_to_rle(mask)},
                    {"id": 1, "class": 48, "objectness": 0.8, "bbox": [0, 0, 5, 5], "mask_rle": mask_to_rle(np.zeros_like(mask))},
                ],
            }
            (folder / f"{frame:010d}.json").write_text(_json.dumps(payload))


def write_actor_annotations(path: Path, *, frames=(0, 1, 2)) -> Path:
    payload = {
        "0": {
            "id": ACTOR_ID,
            "class_name": "car",
            "frame_annotations": {
                "frame_idx": list(frames),
                "obj_to_world": [actor_world_pose(frame).tolist() for frame in frames],
                "box_size": [ACTOR_BOX_LWH for _ in frames],
            },
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1))
    return path


def tree_digest(root: Path) -> dict[str, str]:
    """Content hash of every file below ``root`` (proves the raw tree is untouched)."""
    digest = {}
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        digest[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digest


def write_generated_seamseg_set(target: Path, cameras, frames, *, tamper: str | None = None, payloads: dict | None = None) -> dict:
    """Write a generated-style SeamSeg set with a ``generation_manifest.json`` attributing it to the current generator.

    ``payloads`` maps ``(camera, frame)`` to the JSON payload to write (default: empty instance lists).
    ``tamper`` breaks the provenance on purpose: ``"producer"`` (other producer version),
    ``"weights"`` (other weights digest) or ``"file"`` (a file edited after the manifest was written).
    """
    import hashlib
    import json as _json

    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import GENERATION_MANIFEST_NAME, SEAMSEG_GENERATOR

    files: dict = {}
    for camera in cameras:
        files[camera] = {}
        for frame in frames:
            path = target / camera / f"{frame:010d}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = (payloads or {}).get((camera, frame), {"image_info": {}, "instances": [], "frame": frame, "camera": camera})
            path.write_text(_json.dumps(payload))
            files[camera][str(frame)] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "instances": len(payload.get("instances", []))}
    manifest = {
        "generation_id": "f" * 32, "producer_version": SEAMSEG_GENERATOR["producer_version"], "status": "experimental",
        "upstream": {"commit": SEAMSEG_GENERATOR["upstream_commit"]}, "weights": {"kind": "snapshot", "snapshot_sha256": SEAMSEG_GENERATOR["weights_sha256"]},
        "inference": SEAMSEG_GENERATOR["inference"], "export": SEAMSEG_GENERATOR["export"], "software": {},
        "cameras": list(cameras), "frames": list(frames), "files": files,
    }
    if tamper == "producer":
        manifest["producer_version"] = "someone-elses-port"
    elif tamper == "weights":
        manifest["weights"]["snapshot_sha256"] = "0" * 64
    elif tamper == "file":
        (target / cameras[0] / f"{frames[0]:010d}.json").write_text("{}")
    (target / GENERATION_MANIFEST_NAME).write_text(_json.dumps(manifest))
    return manifest
