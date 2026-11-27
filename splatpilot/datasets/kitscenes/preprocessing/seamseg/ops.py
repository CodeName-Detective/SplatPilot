"""Tensor re-implementations of the upstream SeamSeg native operators and box utilities.

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.

``roi_sampling`` follows ``include/roi_sampling.h`` (continuous coordinate
``s = i + 0.5``, neighbours ``floor(s - 0.5)`` / ``+1``, bilinear weights
``delta = s - (k_l + 0.5)``, zero or border padding).  ``nms`` follows
``src/nms``: suppression when ``iou >= threshold`` in descending score
order, at most ``n_max`` survivors.  Box helpers mirror ``seamseg/utils/bbx``
(boxes are ``(y0, x0, y1, x1)`` everywhere inside the network).
"""

from __future__ import annotations

from math import log

import torch

SCALE_CLIP = log(1000.0 / 16.0)


def corners_to_center_scale(p0: torch.Tensor, p1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return 0.5 * (p0 + p1), p1 - p0


def center_scale_to_corners(yx: torch.Tensor, hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hw_half = 0.5 * hw
    return yx - hw_half, yx + hw_half


def shift_boxes(bbx: torch.Tensor, shift: torch.Tensor, dim: int = -1, scale_clip: float = SCALE_CLIP) -> torch.Tensor:
    """Faster R-CNN box decoding (``y += h*dy, x += w*dx, h *= exp(dh), w *= exp(dw)``)."""
    yx_in, hw_in = corners_to_center_scale(*bbx.split(2, dim=dim))
    dyx, dhw = shift.split(2, dim=dim)
    yx_out = yx_in + hw_in * dyx
    hw_out = hw_in * dhw.clamp(max=scale_clip).exp()
    return torch.cat(center_scale_to_corners(yx_out, hw_out), dim=dim)


def invert_roi_bbx(bbx: torch.Tensor, roi_size, img_size) -> torch.Tensor:
    """Boxes that, sampled with ``roi_sampling`` at ``img_size``, paste an ROI mask back into the image."""
    bbx_size = bbx[:, 2:] - bbx[:, :2]
    roi = bbx.new_tensor(roi_size)
    img = bbx.new_tensor(img_size)
    return torch.cat([-roi * bbx[:, :2] / bbx_size, roi * (img - bbx[:, :2]) / bbx_size], dim=1)


def ious(bbx0: torch.Tensor, bbx1: torch.Tensor) -> torch.Tensor:
    bbx0_tl, bbx0_br = bbx0.unsqueeze(1).split(2, -1)
    bbx1_tl, bbx1_br = bbx1.unsqueeze(0).split(2, -1)
    int_tl = torch.max(bbx0_tl, bbx1_tl)
    int_br = torch.min(bbx0_br, bbx1_br)
    intersection = (int_br - int_tl).clamp(min=0).prod(dim=-1)
    area0 = (bbx0_br - bbx0_tl).prod(dim=-1)
    area1 = (bbx1_br - bbx1_tl).prod(dim=-1)
    return intersection / (area0 + area1 - intersection)


def _nms_ious(bbx: torch.Tensor) -> torch.Tensor:
    """IoU as computed by the native NMS kernel (``max(br - tl, 0)`` products)."""
    tl = torch.max(bbx[:, None, :2], bbx[None, :, :2])
    br = torch.min(bbx[:, None, 2:], bbx[None, :, 2:])
    intersection = (br - tl).clamp(min=0).prod(dim=-1)
    area = (bbx[:, 2:] - bbx[:, :2]).clamp(min=0).prod(dim=-1)
    return intersection / (area[:, None] + area[None, :] - intersection)


def nms(bbx: torch.Tensor, scores: torch.Tensor, threshold: float, n_max: int = -1) -> torch.Tensor:
    """Greedy non-maximum suppression with the upstream ``>= threshold`` rule; returns kept indices in score order."""
    if bbx.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=bbx.device)
    order = scores.sort(0, descending=True)[1]
    conflict = (_nms_ious(bbx) >= threshold).cpu()
    order_cpu = order.cpu().tolist()
    limit = n_max if n_max > 0 else len(order_cpu)
    suppressed = torch.zeros(len(order_cpu), dtype=torch.bool)
    keep: list[int] = []
    for index in order_cpu:
        if suppressed[index]:
            continue
        keep.append(index)
        if len(keep) >= limit:
            break
        suppressed |= conflict[index]
    return torch.tensor(keep, dtype=torch.long, device=bbx.device)


def _neighbours(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k_l = torch.floor(s - 0.5)
    delta = s - (k_l + 0.5)
    return k_l.long(), delta


def roi_sampling(
    x: torch.Tensor, bbx: torch.Tensor, idx: torch.Tensor, roi_size: tuple[int, int], *, padding: str = "border",
) -> torch.Tensor:
    """Bilinear ROI sampling of ``x[idx]`` at boxes ``bbx`` (``(y0, x0, y1, x1)``) to ``roi_size``.

    ``y_img = (i + 0.5) / h_roi * (y1 - y0) + y0`` for ``i`` in ``range(h_roi)``
    (same for ``x``); each sample reads its four neighbours with zero or border
    padding and interpolates ``(1 - dy) * ((1 - dx) * p_ll + dx * p_lh) + dy * (...)``.
    Coordinates are computed in ``float32`` like the native ``coord_t``.
    """
    if padding not in ("zero", "border"):
        raise ValueError(f"unknown padding {padding!r}")
    if bbx.dtype != torch.float32:
        raise TypeError("bbx must have type float32")
    height, width = int(x.shape[2]), int(x.shape[3])
    roi_h, roi_w = int(roi_size[0]), int(roi_size[1])
    device = x.device
    i0, j0, i1, j1 = bbx[:, 0:1], bbx[:, 1:2], bbx[:, 2:3], bbx[:, 3:4]
    rows = (torch.arange(roi_h, device=device, dtype=torch.float32) + 0.5).unsqueeze(0)
    cols = (torch.arange(roi_w, device=device, dtype=torch.float32) + 0.5).unsqueeze(0)
    y_img = rows / float(roi_h) * (i1 - i0) + i0       # K x roi_h
    x_img = cols / float(roi_w) * (j1 - j0) + j0       # K x roi_w
    il, dy = _neighbours(y_img)
    jl, dx = _neighbours(x_img)
    ih, jh = il + 1, jl + 1

    def gather(ii: torch.Tensor, jj: torch.Tensor) -> torch.Tensor:
        # ii: K x roi_h, jj: K x roi_w -> K x C x roi_h x roi_w
        if padding == "border":
            ii_c = ii.clamp(0, height - 1)
            jj_c = jj.clamp(0, width - 1)
            values = x[idx[:, None, None], :, ii_c[:, :, None], jj_c[:, None, :]]  # K x roi_h x roi_w x C
            return values.permute(0, 3, 1, 2)
        valid = ((ii >= 0) & (ii < height))[:, :, None] & ((jj >= 0) & (jj < width))[:, None, :]
        ii_c = ii.clamp(0, height - 1)
        jj_c = jj.clamp(0, width - 1)
        values = x[idx[:, None, None], :, ii_c[:, :, None], jj_c[:, None, :]]
        values = values * valid[..., None].to(values.dtype)
        return values.permute(0, 3, 1, 2)

    p_ll, p_lh, p_hl, p_hh = gather(il, jl), gather(il, jh), gather(ih, jl), gather(ih, jh)
    dx_ = dx[:, None, None, :]
    dy_ = dy[:, None, :, None]
    hor_l = (1 - dx_) * p_ll + dx_ * p_lh
    hor_h = (1 - dx_) * p_hl + dx_ * p_hh
    return (1 - dy_) * hor_l + dy_ * hor_h
