import os

import cv2
import torch


_EGO_TRAIN_MASK_CACHE = {}

EGO_CAMERA_NAMES = (
    "front_camera",
    "front_left_camera",
    "front_right_camera",
    "back_camera",
    "left_camera",
    "right_camera",
)


def load_ego_train_mask(
    cfg,
    image_name,
    image_hw,
    device,
):
    ego_cfg = cfg.get(
        "ego_training_mask",
        None,
    )

    if ego_cfg is None:
        return None

    if not bool(
        ego_cfg.get("enabled", False)
    ):
        return None

    mask_dir = os.path.expanduser(
        str(ego_cfg.get("dir", ""))
    )

    if not mask_dir:
        raise RuntimeError(
            "ego_training_mask.enabled=true "
            "but no mask directory was provided"
        )

    image_name = str(image_name)

    cam_name = None

    for cam in EGO_CAMERA_NAMES:
        if cam in image_name:
            cam_name = cam
            break

    if cam_name is None:
        raise RuntimeError(
            f"Cannot infer camera from image_name={image_name}"
        )

    H = int(image_hw[0])
    W = int(image_hw[1])

    key = (
        mask_dir,
        cam_name,
        H,
        W,
        str(device),
    )

    if key in _EGO_TRAIN_MASK_CACHE:
        return _EGO_TRAIN_MASK_CACHE[key]

    path = os.path.join(
        mask_dir,
        f"{cam_name}.png",
    )

    mask_np = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE,
    )

    if mask_np is None:
        raise FileNotFoundError(path)

    if mask_np.shape != (H, W):
        raise RuntimeError(
            f"{cam_name}: ego mask shape "
            f"{mask_np.shape} != image {(H, W)}"
        )

    mask_t = torch.from_numpy(
        mask_np > 0
    ).to(
        device=device,
        dtype=torch.bool,
    )

    _EGO_TRAIN_MASK_CACHE[key] = mask_t

    print(
        f"[EGO-MASK] {cam_name}: "
        f"{mask_t.float().mean().item()*100:.2f}% "
        f"excluded from ground supervision"
    )

    return mask_t
