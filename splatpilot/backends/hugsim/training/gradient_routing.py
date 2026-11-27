"""PROTOTYPE (not wired into ``train.py``): route RGB and semantic gradients separately to static and actor Gaussians.

The validated HUGSIM trainer rasterizes static and actor Gaussians together and applies one RGB/CE loss to every
non-ego pixel, so static Gaussians receive gradients through actor pixels and would re-learn a dynamic vehicle whose
LiDAR was removed.  A single global dynamic mask on the total loss is not an option: it would also suppress the actor
supervision.  The smallest change to HUGSIM semantics that separates the two is

* ``render_static_only``: the existing renderer with an empty actor dictionary; loss only on pixels outside
  ``M_static_exclude`` (and outside the ego mask) -> gradients reach static Gaussians only, actors are absent;
* ``render_composite_detached``: the existing renderer with the static model wrapped in :class:`DetachedBackground`
  (every Gaussian attribute and the affine appearance output detached); loss only on ``M_actor_supervise`` pixels ->
  gradients reach actor Gaussians only.

Both renders reuse ``gaussian_renderer.render`` unchanged; only the two loss masks and the parameter detachment differ.
The semantic cross-entropy follows the same routing (actor semantics are fixed to ``car`` by construction, so the actor
CE carries no gradient but is kept for symmetry and future mutable actor semantics).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from splatpilot.backends.hugsim.native.gaussian_renderer import render
from splatpilot.backends.hugsim.native.utils.loss_utils import l1_loss, ssim_loss

_DETACHED = ("get_xyz", "get_opacity", "get_scaling", "get_rotation", "get_features", "get_3D_features",
             "get_full_xyz", "get_full_opacity", "get_full_scaling", "get_full_rotation", "get_full_features", "get_full_3D_features")


class DetachedBackground:
    """Read-only view of a ``GaussianModel`` whose tensors are detached from the graph (no gradient reaches the static model)."""

    def __init__(self, gaussians):
        object.__setattr__(self, "_g", gaussians)

    def __getattr__(self, name):
        value = getattr(self._g, name)
        if name in _DETACHED and torch.is_tensor(value):
            return value.detach()
        if name == "appearance_model" and value is not None:
            return lambda x: value(x).detach()
        return value


class _StaticView:
    """The camera without its actor poses: the renderer then rasterizes the static model alone."""

    def __init__(self, viewpoint):
        object.__setattr__(self, "_v", viewpoint)

    dynamics = {}

    def __getattr__(self, name):
        return getattr(self._v, name)


def render_static_only(viewpoint, gaussians, background):
    return render(_StaticView(viewpoint), None, gaussians, {}, {}, background)


def render_composite_detached(viewpoint, gaussians, dynamic_gaussians, unicycles, background):
    return render(viewpoint, None, DetachedBackground(gaussians), dynamic_gaussians, unicycles, background)


def masked_rgb_loss(image, gt, valid, lambda_dssim, rescale=True):
    """L1 + D-SSIM restricted to ``valid`` pixels.

    Both the render and the ground truth are zeroed outside ``valid`` (the ground trainer's idiom for non-ground
    pixels): excluded render pixels receive no gradient, and the SSIM window statistics near the mask boundary depend
    neither on the excluded ground truth nor on the excluded render, so the loss is exactly independent of what happens
    in excluded pixels.  Loss definitions (L1, SSIM) are unchanged."""
    if valid.sum() == 0:
        return image.sum() * 0.0
    keep = valid.unsqueeze(0).to(image.dtype)
    image_for_loss = image * keep
    gt_for_loss = gt * keep
    loss = (1.0 - lambda_dssim) * l1_loss(image_for_loss, gt_for_loss) + lambda_dssim * ssim_loss(image_for_loss, gt_for_loss)
    return loss / valid.float().mean().clamp_min(1e-6) if rescale else loss


def masked_rgb_terms(image, gt, valid, rescale=True):
    """``(l1, dssim)`` of :func:`masked_rgb_loss` so a caller can log the two terms separately (same arithmetic)."""
    if valid.sum() == 0:
        zero = image.sum() * 0.0
        return zero, zero
    keep = valid.unsqueeze(0).to(image.dtype)
    image_for_loss = image * keep
    gt_for_loss = gt * keep
    scale = 1.0 / valid.float().mean().clamp_min(1e-6) if rescale else 1.0
    return l1_loss(image_for_loss, gt_for_loss) * scale, ssim_loss(image_for_loss, gt_for_loss) * scale


def masked_semantic_loss(feats, gt_semantic, valid, weight=0.01, rescale=True):
    """Cross-entropy restricted to ``valid`` pixels (``feats``: C x H x W logits, ``gt_semantic``: 1 x H x W long).

    The mean over the valid pixels equals the trainer's full-image CE rescaled by the valid fraction, so ``rescale``
    only matters for the zero-valid edge case handled above."""
    if valid.sum() == 0:
        return feats.sum() * 0.0
    logits = feats.permute(1, 2, 0)[valid]
    return F.cross_entropy(logits, gt_semantic[0][valid]) * weight


def routed_losses(viewpoint, gaussians, dynamic_gaussians, unicycles, background, gt_image, gt_semantic,
                  m_static_exclude, m_actor_supervise, ego_mask=None, lambda_dssim=0.2, semantic_weight=0.01):
    """Return ``{"static_rgb", "static_semantic", "actor_rgb", "actor_semantic"}`` with the gradient routing above.

    ``m_static_exclude`` (H x W bool): pixels the static model must not learn from (known dynamic actor pixels, broad).
    ``m_actor_supervise`` (H x W bool): pixels trusted to supervise the actor appearance (tight, semantic-supported).
    """
    ego = torch.zeros_like(m_static_exclude) if ego_mask is None else ego_mask
    static_valid = ~m_static_exclude & ~ego
    actor_valid = m_actor_supervise & ~ego
    static_pkg = render_static_only(viewpoint, gaussians, background)
    losses = {"static_rgb": masked_rgb_loss(static_pkg["render"], gt_image, static_valid, lambda_dssim)}
    if gt_semantic is not None:
        losses["static_semantic"] = masked_semantic_loss(static_pkg["feats"], gt_semantic, static_valid, semantic_weight)
    if dynamic_gaussians and viewpoint.dynamics:
        comp_pkg = render_composite_detached(viewpoint, gaussians, dynamic_gaussians, unicycles, background)
        losses["actor_rgb"] = masked_rgb_loss(comp_pkg["render"], gt_image, actor_valid, lambda_dssim)
        if gt_semantic is not None:
            losses["actor_semantic"] = masked_semantic_loss(comp_pkg["feats"], gt_semantic, actor_valid, semantic_weight)
    return losses
