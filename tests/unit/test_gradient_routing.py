"""Gradient routing prototype on the real renderer: static pixels train static Gaussians only, actor pixels train actor
Gaussians only, for RGB and for the semantic cross-entropy.  Requires CUDA + gsplat (HUGSIM reference environment)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for the gsplat rasterizer", allow_module_level=True)
pytest.importorskip("gsplat")

from splatpilot.backends.hugsim.native.scene.cameras import Camera  # noqa: E402
from splatpilot.backends.hugsim.native.scene.gaussian_model import GaussianModel  # noqa: E402
from splatpilot.backends.hugsim.native.scene.obj_model import ObjModel  # noqa: E402
from splatpilot.backends.hugsim.native.utils.graphics_utils import BasicPointCloud  # noqa: E402
from splatpilot.backends.hugsim.training import gradient_routing as gr  # noqa: E402


def _scene():
    torch.manual_seed(0); rng = np.random.default_rng(0)
    # static wall 8 m ahead covering the whole 64x64 view; actor box 4 m ahead covering the lower-right quarter
    wall = np.stack([rng.uniform(-6, 6, 600), rng.uniform(-6, 6, 600), np.full(600, 8.0)], 1)
    static = GaussianModel(sh_degree=1, feat_mutable=True, affine=False)
    static.create_from_pcd(BasicPointCloud(points=wall, colors=np.full((600, 3), 0.3), normals=np.zeros((600, 3))), 1.0)
    static.training_setup_dummy = None
    actor = ObjModel(sh_degree=1, feat_mutable=False)
    body = np.stack([rng.uniform(-0.8, 0.8, 200), rng.uniform(-0.6, 0.6, 200), rng.uniform(-0.4, 0.4, 200)], 1)
    actor.create_from_pcd(BasicPointCloud(points=body, colors=np.full((200, 3), 0.8), normals=np.zeros((200, 3))), 1.0)
    for g in (static, actor):
        for name in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"):
            getattr(g, name).requires_grad_(True)
    static._feats3D.requires_grad_(True)
    K = np.eye(4); K[0, 0] = K[1, 1] = 40.0; K[0, 2] = K[1, 2] = 32.0
    B2W = torch.eye(4, device="cuda"); B2W[0, 3], B2W[1, 3], B2W[2, 3] = 1.6, 1.4, 4.0
    image = rng.uniform(0, 1, (64, 64, 3)).astype(np.float32)
    semantic = torch.full((1, 64, 64), 2, dtype=torch.long)  # building everywhere
    cam = Camera(64, 64, image, K, np.eye(4), "front_camera_0", semantic2d=semantic, timestamp=0.0, dynamics={"a": B2W})
    return static, actor, cam


def _actor_mask(cam, static, actor):
    """Pixels where the actor is visible in the composite render (alpha of an actor-only render)."""
    with torch.no_grad():
        pkg = gr.render(cam, None, gr.DetachedBackground(static), {"a": actor}, {}, torch.zeros(3, device="cuda"))
        only_static = gr.render_static_only(cam, static, torch.zeros(3, device="cuda"))
        diff = (pkg["render"] - only_static["render"]).abs().sum(0)
    return diff > 1e-3


def _grads(model):
    return {n: (getattr(model, n).grad.abs().sum().item() if getattr(model, n).grad is not None else 0.0)
            for n in ("_xyz", "_features_dc", "_opacity", "_scaling")}


def _zero(*models):
    for m in models:
        for n in ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity", "_feats3D"):
            t = getattr(m, n)
            if torch.is_tensor(t) and t.grad is not None:
                t.grad = None


def test_static_loss_updates_only_static_gaussians_outside_the_exclusion_mask() -> None:
    static, actor, cam = _scene(); bg = torch.zeros(3, device="cuda")
    m_exclude = _actor_mask(cam, static, actor); assert 0 < m_exclude.sum() < m_exclude.numel()
    gt = cam.original_image.cuda(); gt_sem = cam.semantic2d.cuda()
    losses = gr.routed_losses(cam, static, {"a": actor}, {}, bg, gt, gt_sem, m_exclude, m_exclude)
    losses["static_rgb"].backward(retain_graph=True)
    gs, ga = _grads(static), _grads(actor)
    assert gs["_xyz"] > 0 and gs["_features_dc"] > 0, gs
    assert all(v == 0.0 for v in ga.values()), ga          # actors are not part of the static render
    # semantic CE on static pixels reaches the static semantic features and nothing else
    _zero(static, actor); losses["static_semantic"].backward(retain_graph=True)
    assert static._feats3D.grad is not None and static._feats3D.grad.abs().sum() > 0 and all(v == 0.0 for v in _grads(actor).values())
    # excluding every pixel kills the static gradient entirely (no leakage through the loss normalisation)
    _zero(static, actor)
    all_excluded = gr.routed_losses(cam, static, {"a": actor}, {}, bg, gt, gt_sem, torch.ones_like(m_exclude), m_exclude)
    all_excluded["static_rgb"].backward(); assert all(v == 0.0 for v in _grads(static).values())


def test_actor_loss_updates_only_actor_gaussians() -> None:
    static, actor, cam = _scene(); bg = torch.zeros(3, device="cuda")
    m_actor = _actor_mask(cam, static, actor)
    gt = cam.original_image.cuda(); gt_sem = cam.semantic2d.cuda()
    losses = gr.routed_losses(cam, static, {"a": actor}, {}, bg, gt, gt_sem, m_actor, m_actor)
    losses["actor_rgb"].backward(retain_graph=True)
    gs, ga = _grads(static), _grads(actor)
    assert ga["_xyz"] > 0 and ga["_features_dc"] > 0, ga
    assert all(v == 0.0 for v in gs.values()), gs          # the static background is detached in the composite render
    assert static._feats3D.grad is None
    # the actor semantic CE cannot move the static semantics either (and actors have fixed semantics by construction)
    _zero(static, actor); losses["actor_semantic"].backward()
    assert static._feats3D.grad is None and actor._feats3D.grad is None if hasattr(actor._feats3D, "grad") else True


def test_global_mask_on_total_loss_would_suppress_actor_supervision() -> None:
    """Documents why a single global dynamic mask is forbidden: masking actor pixels out of one joint loss removes the
    actor gradient completely, while the routed formulation keeps it."""
    static, actor, cam = _scene(); bg = torch.zeros(3, device="cuda")
    m_actor = _actor_mask(cam, static, actor); gt = cam.original_image.cuda()
    joint = gr.render(cam, None, static, {"a": actor}, {}, bg)["render"]
    gr.masked_rgb_loss(joint, gt, ~m_actor, 0.2).backward()        # global mask: dynamic pixels removed from the total loss
    assert all(v == 0.0 for v in _grads(actor).values())            # -> actor receives nothing
    _zero(static, actor)
    routed = gr.routed_losses(cam, static, {"a": actor}, {}, bg, gt, None, m_actor, m_actor)
    (routed["static_rgb"] + routed["actor_rgb"]).backward()
    assert _grads(actor)["_xyz"] > 0 and _grads(static)["_xyz"] > 0
