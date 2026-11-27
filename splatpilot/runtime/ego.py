from pathlib import Path

import numpy as np


class PCAEgoLayer:
    CAMERAS = ("front_camera", "front_left_camera", "front_right_camera", "back_camera", "left_camera", "right_camera")

    def __init__(self, assets_dir: str | Path, rank: int = 16, feather_px: float = 4.0, enabled: bool = True) -> None:
        import cv2

        self.enabled = bool(enabled)
        if not self.enabled:
            return
        self.assets_dir = Path(assets_dir).expanduser().resolve()
        self.rank = int(rank)
        self.feather_px = float(feather_px)
        self.timestamps = np.load(self.assets_dir / "timestamps.npy").astype(np.float32)
        self.models = {}
        for camera in self.CAMERAS:
            path = self.assets_dir / f"{camera}_pca_rank16.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            data = np.load(path)
            coeff = data["coefficients"].astype(np.float32)[:, : self.rank]
            if len(coeff) != len(self.timestamps):
                raise ValueError(f"{camera}: coefficient/timestamp length mismatch")
            mask = data["mask"].astype(bool)
            distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
            self.models[camera] = {
                "mean": data["mean"].astype(np.float32),
                "basis": data["basis"].astype(np.float32)[: self.rank],
                "coeff": coeff,
                "mask": mask,
                "alpha": np.clip(distance / max(self.feather_px, 1e-6), 0.0, 1.0).astype(np.float32),
            }

    def _camera_name(self, name: str) -> str:
        for camera in self.CAMERAS:
            if camera in str(name):
                return camera
        raise ValueError(f"Could not infer camera from: {name}")

    def _coeff_at_time(self, coeff: np.ndarray, timestamp: float) -> np.ndarray:
        if timestamp <= self.timestamps[0]:
            return coeff[0]
        if timestamp >= self.timestamps[-1]:
            return coeff[-1]
        hi = int(np.searchsorted(self.timestamps, float(timestamp), side="right"))
        lo = hi - 1
        if self.timestamps[hi] <= self.timestamps[lo]:
            return coeff[lo]
        weight = (timestamp - self.timestamps[lo]) / (self.timestamps[hi] - self.timestamps[lo])
        return coeff[lo] * (1.0 - weight) + coeff[hi] * weight

    def reconstruct_numpy(self, camera_name: str, timestamp: float):
        model = self.models[self._camera_name(camera_name)]
        vector = np.clip(model["mean"] + self._coeff_at_time(model["coeff"], timestamp) @ model["basis"], 0.0, 255.0)
        rgb = vector.reshape(-1, 3)[:, ::-1].copy() / 255.0
        return rgb.astype(np.float32), model["mask"], model["alpha"]

    def apply(self, rendered_rgb, camera_name: str, timestamp: float):
        import torch

        if not self.enabled:
            return rendered_rgb
        pixels, mask, alpha = self.reconstruct_numpy(camera_name, timestamp)
        if tuple(mask.shape) != tuple(rendered_rgb.shape[-2:]):
            raise ValueError(f"{camera_name}: mask shape {mask.shape} != render {rendered_rgb.shape[-2:]}")
        device, dtype = rendered_rgb.device, rendered_rgb.dtype
        mask_t = torch.from_numpy(mask).to(device=device)
        alpha_t = torch.from_numpy(alpha).to(device=device, dtype=dtype)[None]
        pixels_t = torch.from_numpy(pixels).to(device=device, dtype=dtype)
        ego = torch.zeros_like(rendered_rgb)
        ego[:, mask_t] = pixels_t.T
        return torch.clamp(rendered_rgb * (1.0 - alpha_t) + ego * alpha_t, 0.0, 1.0)
