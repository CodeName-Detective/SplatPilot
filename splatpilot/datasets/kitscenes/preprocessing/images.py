"""Raw image conversion and static metadata (validated ``load.py`` behavior)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .metadata import write_json_atomic
from .raw import CAMERAS, RawScene, converted_image_size, make_intrinsic_matrix

DEFAULT_DOWNSAMPLE = 8


def convert_images(
    raw: RawScene,
    output_root: str | Path,
    *,
    downsample: int = DEFAULT_DOWNSAMPLE,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Write ``images/<camera>/<frame>.jpg`` and the static ``meta_data.json``.

    Frames are emitted timestep-major with the six cameras in the validated
    order, timestamps are relative to the first selected pose, poses are
    normalized so the first front camera is the identity, and images are
    area-resampled by ``downsample``.  Returns the metadata mapping.
    """
    output = Path(output_root)
    image_root = output / "images"
    for hugsim_name, _ in CAMERAS:
        (image_root / hugsim_name).mkdir(parents=True, exist_ok=True)

    T_world_to_hugsim = raw.world_to_hugsim()
    meta_data: dict = {"camera_model": "OPENCV", "frames": [], "verts": {}}
    start_timestamp = raw.start_timestamp

    for frame_index in raw.frame_indices:
        timestamp, T_ego_world = raw.poses[frame_index]
        for hugsim_name, kitscenes_name in CAMERAS:
            camera_cfg = raw.calibration[kitscenes_name]
            source = raw.image_path(kitscenes_name, frame_index)
            if not source.exists():
                raise FileNotFoundError(source)
            T_cam_to_base = np.asarray(camera_cfg["T_to_reference"], dtype=np.float64)
            T_cam_hugsim = T_world_to_hugsim @ T_ego_world @ T_cam_to_base
            K = make_intrinsic_matrix(camera_cfg, downsample)
            width, height = converted_image_size(camera_cfg, downsample)
            destination = image_root / hugsim_name / f"{frame_index:010d}.jpg"

            image = cv2.imread(str(source))
            if image is None:
                raise RuntimeError(f"Could not read image: {source}")
            image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            temporary = destination.with_name(f".{destination.name}.tmp.jpg")
            if not cv2.imwrite(str(temporary), image):
                raise RuntimeError(f"Could not write image: {destination}")
            os.replace(temporary, destination)

            meta_data["frames"].append({
                "rgb_path": os.path.relpath(destination, output),
                "camtoworld": T_cam_hugsim.tolist(),
                "intrinsics": K.tolist(),
                "width": width,
                "height": height,
                "timestamp": float(timestamp - start_timestamp),
                "dynamics": {},
            })
        if progress is not None:
            progress(f"converted frame {frame_index}")

    expected = len(raw.frame_indices) * len(CAMERAS)
    if len(meta_data["frames"]) != expected:
        raise RuntimeError(f"expected {expected} frame entries, produced {len(meta_data['frames'])}")
    write_json_atomic(output / "meta_data.json", meta_data)
    return meta_data
