from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

CAMERA_NAMES = (
    "front_left_camera", "front_camera", "front_right_camera",
    "left_camera", "back_camera", "right_camera",
)
BACK_CAMERA_SHA256 = "635f0c8c9eb355123bd4248a129628a286cf7164319479b80383f885f3acab7f"
TRAINING_MASK_SHA256 = {
    "front_camera": "df07379344900b6168c3ccef3377d6e82feb9059beeb06d2db4aeaec43ee53ba",
    "front_left_camera": "f52652fef2832265bcbdf4690414337131b4ca1440939a23577010ecb38017cc",
    "front_right_camera": "838859db6f2d7cf4c544f47bdf6adaf362fadc7fd868181564005dd3e94bfaad",
    "back_camera": BACK_CAMERA_SHA256,
    "left_camera": "9052ac6a29d8eb42f6a410ffdef50d4462e165d5eb706cc50c51d36cd7184742",
    "right_camera": "d8809d65cbf332cf2317e30bd367689d58e4a8fbba1d316cec3cefe0d7c51b90",
}


def canonical_ego_masks() -> Mapping[str, Path]:
    root = Path(__file__).parent / "assets" / "ego_masks"
    masks = {camera: root / f"{camera}.png" for camera in CAMERA_NAMES}
    missing = [str(path) for path in masks.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing canonical KITScenes ego masks: {missing}")
    digest = hashlib.sha256(masks["back_camera"].read_bytes()).hexdigest()
    if digest != BACK_CAMERA_SHA256:
        raise ValueError(f"canonical back-camera ego mask hash mismatch: {digest}")
    return masks


def canonical_ego_training_masks() -> Mapping[str, Path]:
    """Return the validated, deliberately broader training exclusion masks.

    These are not interchangeable with the tight masks used by the PCA ego
    appearance layer.  Keeping both sets in the dataset plugin preserves the
    validated ground/world supervision behavior without copying masks into
    every source scene.
    """
    root = Path(__file__).parent / "assets" / "ego_train_masks"
    masks = {camera: root / f"{camera}.png" for camera in CAMERA_NAMES}
    missing = [str(path) for path in masks.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing canonical KITScenes training masks: {missing}")
    digests = {camera: hashlib.sha256(path.read_bytes()).hexdigest() for camera, path in masks.items()}
    mismatched = {
        camera: digest for camera, digest in digests.items()
        if digest != TRAINING_MASK_SHA256[camera]
    }
    if mismatched:
        raise ValueError(f"canonical KITScenes training mask hash mismatch: {mismatched}")
    return masks
