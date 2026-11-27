from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from omegaconf import OmegaConf

from splatpilot.assets import RendererAsset
from splatpilot.core.types import RenderRequest, RenderResult
from splatpilot.core.actors import resolve_actor_poses
from splatpilot.runtime.ego import PCAEgoLayer

from .models import RuntimeActorModel, RuntimeWorldModel
from .rasterizer import render_gaussians


@dataclass(frozen=True)
class RuntimeCamera:
    width: int
    height: int
    intrinsics: object
    world_from_camera: object
    timestamp: float


class HUGSIMRenderer:
    """Standalone inference backend for validated HUGSIM+EMD renderer assets."""

    def __init__(self, asset: RendererAsset, device: str = "cuda") -> None:
        import torch

        if not torch.cuda.is_available() and str(device).startswith("cuda"):
            raise RuntimeError("HUGSIM rendering requires a CUDA-capable PyTorch runtime")
        self.asset = asset
        self.device = device
        self.cfg = OmegaConf.load(asset.root / "cfg.yaml")
        world_state, iteration = torch.load(asset.root / "scene.pth", map_location=device, weights_only=False)
        if int(iteration) != asset.manifest.training.world_iteration:
            raise ValueError(f"scene.pth iteration {iteration} does not match manifest")
        self.world = RuntimeWorldModel(
            world_state, sh_degree=int(self.cfg.model.sh_degree), affine=bool(self.cfg.affine), device=device,
        )
        self.actors = {}
        for actor_id in asset.actor_ids:
            state, actor_iteration = torch.load(
                asset.root / f"dynamic_{actor_id}.pth", map_location=device, weights_only=False,
            )
            if int(actor_iteration) != int(iteration):
                raise ValueError(f"dynamic_{actor_id}.pth iteration does not match scene.pth")
            self.actors[actor_id] = RuntimeActorModel(state, self.cfg.get("emd", {}), device)

        color = [1.0, 1.0, 1.0] if bool(self.cfg.model.white_background) else [0.0, 0.0, 0.0]
        self.background = torch.tensor(color, dtype=torch.float32, device=device)
        ego = asset.manifest.ego_layer
        self.ego_layer = PCAEgoLayer(asset.path(ego.path), ego.rank, ego.feather_px, True)

    def _recorded_frame(self, camera_name: str, timestamp: float):
        return self.asset.recorded_frame(camera_name, timestamp)

    def render(self, request: RenderRequest) -> RenderResult:
        import torch

        frame = self._recorded_frame(request.camera_name, request.timestamp)
        camera_pose = request.world_from_camera if request.world_from_camera is not None else frame.world_from_camera
        intrinsics = request.camera_intrinsics if request.camera_intrinsics is not None else frame.intrinsics
        camera = RuntimeCamera(
            width=request.width or frame.width,
            height=request.height or frame.height,
            intrinsics=torch.as_tensor(intrinsics, dtype=torch.float32, device=self.device),
            world_from_camera=torch.as_tensor(camera_pose, dtype=torch.float32, device=self.device),
            timestamp=float(request.timestamp),
        )
        recorded_poses = self.asset.recorded_actor_poses(request.timestamp)
        raw_poses = resolve_actor_poses(recorded_poses, request.actor_poses, set(self.actors))
        poses: dict[str, object] = {
            actor_id: torch.as_tensor(pose, dtype=torch.float32, device=self.device)
            for actor_id, pose in raw_poses.items()
        }
        package = render_gaussians(camera, self.world, self.actors, poses, self.background)
        rgb = self.ego_layer.apply(package["rgb"], request.camera_name, request.timestamp)
        return RenderResult(rgb=rgb, depth=package["depth"], semantic=package["semantic"])
