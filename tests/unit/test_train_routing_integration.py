"""Gradient routing inside the integrated trainer loss (``train.compute_losses``): static / actor / removal-only pixels,
RGB and semantic CE.  Requires CUDA + gsplat (HUGSIM reference environment)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for the gsplat rasterizer", allow_module_level=True)
pytest.importorskip("gsplat")
from omegaconf import OmegaConf  # noqa: E402
from torch.nn import CrossEntropyLoss  # noqa: E402

from splatpilot.backends.hugsim.native import train  # noqa: E402
from splatpilot.backends.hugsim.native.scene.cameras import Camera  # noqa: E402
from splatpilot.backends.hugsim.native.scene.gaussian_model import GaussianModel  # noqa: E402
from splatpilot.backends.hugsim.native.scene.obj_model import ObjModel  # noqa: E402
from splatpilot.backends.hugsim.native.utils.graphics_utils import BasicPointCloud  # noqa: E402
from splatpilot.backends.hugsim.training import gradient_routing as gr  # noqa: E402

PARAMS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")


def _cfg(routing=True):
    return OmegaConf.create({"semantic": True, "opt": {"lambda_dssim": 0.2}, "ego_training_mask": {"enabled": False, "rescale_loss": True},
                             "gradient_routing": {"enabled": routing}})


def _scene(static_exclude=None, actor_supervise=None):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    wall = np.stack([rng.uniform(-6, 6, 600), rng.uniform(-6, 6, 600), np.full(600, 8.0)], 1)
    static = GaussianModel(sh_degree=1, feat_mutable=True, affine=False)
    static.create_from_pcd(BasicPointCloud(points=wall, colors=np.full((600, 3), 0.3), normals=np.zeros((600, 3))), 1.0)
    actor = ObjModel(sh_degree=1, feat_mutable=False)
    body = np.stack([rng.uniform(-0.8, 0.8, 200), rng.uniform(-0.6, 0.6, 200), rng.uniform(-0.4, 0.4, 200)], 1)
    actor.create_from_pcd(BasicPointCloud(points=body, colors=np.full((200, 3), 0.8), normals=np.zeros((200, 3))), 1.0)
    for g in (static, actor):
        for name in PARAMS:
            getattr(g, name).requires_grad_(True)
    static._feats3D.requires_grad_(True)
    K = np.eye(4); K[0, 0] = K[1, 1] = 40.0; K[0, 2] = K[1, 2] = 32.0
    B2W = torch.eye(4, device="cuda"); B2W[0, 3], B2W[1, 3], B2W[2, 3] = 1.6, 1.4, 4.0
    image = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    semantic = torch.full((1, 64, 64), 2, dtype=torch.long)
    cam = Camera(64, 64, image, K, np.eye(4), "front_camera_0", semantic2d=semantic, timestamp=0.0, dynamics={"a": B2W},
                 static_exclude=static_exclude, actor_supervise=actor_supervise)
    return static, actor, cam


def _actor_region(static, actor, cam):
    with torch.no_grad():
        comp = gr.render(cam, None, gr.DetachedBackground(static), {"a": actor}, {}, torch.zeros(3, device="cuda"))["render"]
        only = gr.render_static_only(cam, static, torch.zeros(3, device="cuda"))["render"]
    return ((comp - only).abs().sum(0) > 1e-3).cpu().numpy()


def _grad_sum(model, names=PARAMS):
    return sum(getattr(model, n).grad.abs().sum().item() for n in names if getattr(model, n).grad is not None)


def _zero(*models):
    for m in models:
        for n in PARAMS + ("_feats3D",):
            t = getattr(m, n)
            if torch.is_tensor(t) and t.grad is not None:
                t.grad = None


def _run(cfg, static, actor, cam):
    bg = torch.zeros(3, device="cuda")
    loss, parts, static_pkg, comp_pkg = train.compute_losses(cfg, cam, static, {"a": actor}, {}, bg, cam.original_image.cuda(), cam.semantic2d.cuda(), None, CrossEntropyLoss())
    loss.backward()
    return parts


def test_integrated_routing_static_actor_and_removal_only_pixels() -> None:
    static0, actor0, cam0 = _scene()
    region = _actor_region(static0, actor0, cam0)
    # STATIC pixels + ACTOR pixels (the actor region is excluded from static and supervises the actor)
    static, actor, cam = _scene(static_exclude=region, actor_supervise=region)
    parts = _run(_cfg(), static, actor, cam)
    assert {"static_rgb", "static_semantic", "actor_rgb", "actor_semantic"} <= set(parts)
    assert _grad_sum(static) > 0 and _grad_sum(actor) > 0                         # both branches learn from their own pixels
    static_grad_with_actor_pixels = static._xyz.grad.clone()
    # REMOVAL-ONLY pixels: exclude=1, supervise=0 -> the actor gets nothing, the static gradient is independent of those pixels
    static, actor, cam = _scene(static_exclude=region, actor_supervise=np.zeros_like(region))
    parts = _run(_cfg(), static, actor, cam)
    assert _grad_sum(actor) == 0.0 and actor._feats3D.grad is None
    assert torch.allclose(static._xyz.grad, static_grad_with_actor_pixels)          # actor supervision never touches static params
    reference = static._xyz.grad.clone(); reference_sem = static._feats3D.grad.clone()
    static2, actor2, cam2 = _scene(static_exclude=region, actor_supervise=np.zeros_like(region))
    with torch.no_grad():
        cam2.original_image[:, torch.from_numpy(region)] = torch.rand_like(cam2.original_image[:, torch.from_numpy(region)])   # perturb GT inside the removal-only pixels
        cam2.semantic2d[:, torch.from_numpy(region)] = 13
    _run(_cfg(), static2, actor2, cam2)
    assert torch.allclose(static2._xyz.grad, reference) and torch.allclose(static2._feats3D.grad, reference_sem)   # zero gradient from those pixels
    # ACTOR pixels: actor learns, static does not (composite background detached)
    static, actor, cam = _scene(static_exclude=np.ones_like(region), actor_supervise=region)
    parts = _run(_cfg(), static, actor, cam)
    assert _grad_sum(actor) > 0 and _grad_sum(static) == 0.0
    assert static._feats3D.grad is None or static._feats3D.grad.abs().sum().item() == 0.0
    assert parts["static_rgb"].item() == 0.0 and parts["static_semantic"].item() == 0.0


def test_routing_requires_masks_and_legacy_path_still_works() -> None:
    static, actor, cam = _scene()
    with pytest.raises(RuntimeError, match="no masks"):
        _run(_cfg(), static, actor, cam)
    _zero(static, actor)
    parts = _run(_cfg(routing=False), static, actor, cam)
    assert set(parts) == {"semantic", "rgb"} and _grad_sum(static) > 0 and _grad_sum(actor) > 0   # validated joint behaviour preserved
