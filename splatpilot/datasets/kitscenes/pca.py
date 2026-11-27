from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from .ego import CAMERA_NAMES


def _camera_from_rgb_path(rgb_path: str) -> str:
    parts = Path(rgb_path).parts
    for camera in CAMERA_NAMES:
        if camera in parts:
            return camera
    raise RuntimeError(f"could not identify KITScenes camera from rgb_path={rgb_path}")


def build_pca_ego_assets(
    scene_dir: str | Path,
    output_dir: str | Path,
    masks: Mapping[str, Path],
    *,
    rank: int = 16,
) -> Path:
    """Build the validated per-camera, BGR PCA ego representation."""
    scene = Path(scene_dir).expanduser().resolve()
    output = Path(output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads((scene / "meta_data.json").read_text(encoding="utf-8"))
    frames = metadata.get("frames")
    if not isinstance(frames, list) or not frames:
        raise RuntimeError(f"no frames found in {scene / 'meta_data.json'}")

    by_camera = {camera: [] for camera in CAMERA_NAMES}
    for frame in frames:
        by_camera[_camera_from_rgb_path(frame["rgb_path"])].append(frame)

    reference_timestamps: np.ndarray | None = None
    for camera in CAMERA_NAMES:
        camera_frames = sorted(
            by_camera[camera], key=lambda frame: (float(frame["timestamp"]), frame["rgb_path"])
        )
        if not camera_frames:
            raise RuntimeError(f"no frames found for {camera}")
        timestamps = np.asarray([float(frame["timestamp"]) for frame in camera_frames], dtype=np.float32)
        if reference_timestamps is None:
            reference_timestamps = timestamps
        elif len(timestamps) != len(reference_timestamps) or not np.allclose(
            timestamps, reference_timestamps, atol=1e-5, rtol=0.0
        ):
            raise RuntimeError(f"{camera}: timestamps differ from other cameras")

        mask_raw = cv2.imread(str(masks[camera]), cv2.IMREAD_GRAYSCALE)
        if mask_raw is None:
            raise RuntimeError(f"could not read ego mask: {masks[camera]}")
        mask = mask_raw > 0
        vectors = []
        for frame in camera_frames:
            image_path = scene / frame["rgb_path"]
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"could not read image: {image_path}")
            if image.shape[:2] != mask.shape:
                raise RuntimeError(
                    f"{camera}: image/mask size mismatch: {image.shape[:2]} vs {mask.shape}"
                )
            vectors.append(image[mask].reshape(-1).astype(np.float32))

        samples = np.stack(vectors, axis=0)
        mean = samples.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = (samples - mean[None, :]).astype(np.float32)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        actual_rank = min(int(rank), int(vt.shape[0]))
        basis = vt[:actual_rank].astype(np.float32)
        coefficients = (centered @ basis.T).astype(np.float32)
        np.savez_compressed(
            output / f"{camera}_pca_rank{rank}.npz",
            mean=mean,
            basis=basis,
            coefficients=coefficients,
            mask=mask.astype(np.uint8),
            rank=np.asarray(actual_rank, dtype=np.int32),
        )

    assert reference_timestamps is not None
    np.save(output / "timestamps.npy", reference_timestamps)
    return output


def validate_pca_ego_assets(path: str | Path, *, rank: int = 16) -> None:
    root = Path(path)
    if not (root / "timestamps.npy").is_file():
        raise FileNotFoundError(root / "timestamps.npy")
    for camera in CAMERA_NAMES:
        item = root / f"{camera}_pca_rank{rank}.npz"
        if not item.is_file():
            raise FileNotFoundError(item)
