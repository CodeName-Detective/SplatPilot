"""Evaluation forward pass of SeamSeg (``scripts/test_panoptic.py`` -> ``PanopticNet`` -> algos).

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.

Every numeric setting below was read from the snapshot's embedded ``config``
(``scripts/configurations/vistas_r50.ini`` merged over
``seamseg/config/defaults/panoptic.ini``), not inferred from tensor shapes.
The image transform is ``ISSTestTransform``: scale the shortest side to
``shortest_size`` (``longest_max_size`` is a training-only cap), PIL bilinear
resize, ``to_tensor``, per-channel mean/std normalisation; single images are
never padded.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np

from .ops import invert_roi_bbx, nms, roi_sampling, shift_boxes

from .config import EXPECTED_SNAPSHOT_CONFIG, SeamSegInferenceConfig  # noqa: F401  (re-exported)


@dataclass
class RawPrediction:
    """Raw per-image outputs in the layout of ``pred`` in ``scripts/test_panoptic.py``."""

    input_size: tuple[int, int]          # (H, W) of the network input (``batch_size`` in the JSON)
    original_size: tuple[int, int]       # (H, W) of the source image
    bbx_pred: "object"                   # S x 4 float32 tensor (y0, x0, y1, x1) in input coordinates, or None
    cls_pred: "object"                   # S long (thing index 0..num_thing-1), or None
    obj_pred: "object"                   # S float32 class probabilities, or None
    msk_pred: "object"                   # S x 28 x 28 float32 mask logits, or None
    sem_pred: "object" = None            # H x W long semantic prediction when requested


def preprocess_image(image, config: SeamSegInferenceConfig):
    """``ISSTestTransform`` on a PIL image; returns ``(tensor CxHxW float32, original (H, W))``."""
    import torch
    from PIL import Image

    width, height = image.size
    scale = config.shortest_size / min(width, height)
    out_size = (int(width * scale), int(height * scale))
    resized = image.convert("RGB").resize(out_size, resample=Image.BILINEAR)
    array = np.asarray(resized, dtype=np.uint8)
    tensor = torch.from_numpy(array.copy()).permute(2, 0, 1).contiguous().float().div(255)
    tensor.sub_(tensor.new_tensor(config.rgb_mean).view(-1, 1, 1))
    tensor.div_(tensor.new_tensor(config.rgb_std).view(-1, 1, 1))
    return tensor, (height, width)


class _FullPrecision:
    """Disable TF32 tensor-core rounding for the duration of a forward pass (restores the previous flags).

    The historical producer ran on pre-Ampere hardware in full ``float32``; on
    Ampere and newer GPUs PyTorch enables TF32 convolutions by default, which
    changes detections near the score threshold.
    """

    def __init__(self, torch_module) -> None:
        self.torch = torch_module

    def __enter__(self):
        torch = self.torch
        self.saved = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark)
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        return self

    def __exit__(self, *exc):
        torch = self.torch
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.benchmark = self.saved
        return False


class SeamSegInference:
    """Runs the ported network on single images (full float32, TF32 disabled while running)."""

    def __init__(self, weights, *, device: str = "cuda:0", config: SeamSegInferenceConfig = SeamSegInferenceConfig()) -> None:
        import torch

        from .model import PanopticNet

        self.torch = torch
        self.config = config
        self.device = torch.device(device)
        self.model = PanopticNet(
            num_stuff=config.num_stuff, num_thing=config.num_thing, fpn_out_channels=config.fpn_out_channels,
            extra_scales=config.fpn_extra_scales, num_anchors=len(config.rpn_anchor_ratios), roi_size=config.roi_size,
            sem_min_level=config.sem_min_level, sem_levels=config.sem_levels, sem_pooling_size=config.sem_pooling_size,
        )
        for module in ("body", "rpn_head", "roi_head", "sem_head"):
            getattr(self.model, module).load_state_dict(weights.state_dict[module], strict=True)
        self.model.eval().to(self.device)
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        strides = config.fpn_strides[config.rpn_min_level:config.rpn_min_level + config.rpn_levels]
        self.anchor_strides = strides
        self.base_anchors = [self._base_anchors(stride) for stride in strides]

    # ------------------------------------------------------------------ anchors
    def _base_anchors(self, stride: int) -> list[tuple[float, float, float, float]]:
        anchors = []
        center = stride / 2.0
        for ratio in self.config.rpn_anchor_ratios:
            h = stride * self.config.rpn_anchor_scale * sqrt(ratio)
            w = stride * self.config.rpn_anchor_scale * sqrt(1.0 / ratio)
            anchors.append((center - h / 2.0, center - w / 2.0, center + h / 2.0, center + w / 2.0))
        return anchors

    def _shifted_anchors(self, anchors, stride: int, height: int, width: int):
        torch = self.torch
        grid_y = torch.arange(0, stride * height, stride, dtype=torch.float32, device=self.device)
        grid_x = torch.arange(0, stride * width, stride, dtype=torch.float32, device=self.device)
        grid = torch.stack([grid_y.view(-1, 1).repeat(1, width), grid_x.view(1, -1).repeat(height, 1)], dim=-1)
        anchors = torch.tensor(anchors, dtype=torch.float32, device=self.device)
        shifted = anchors.view(1, 1, -1, 4) + grid.repeat(1, 1, 2).unsqueeze(2)
        return shifted.view(-1, 4)

    # ---------------------------------------------------------------- pipeline
    def _rpn(self, features, valid_size):
        torch = self.torch
        cfg = self.config
        levels = features[cfg.rpn_min_level:cfg.rpn_min_level + cfg.rpn_levels]
        obj_logits, bbx_logits, anchors = [], [], []
        for x_i, stride, base in zip(levels, self.anchor_strides, self.base_anchors):
            obj_i, bbx_i = self.model.rpn_head(x_i)
            h_i, w_i = int(obj_i.shape[-2]), int(obj_i.shape[-1])
            obj_logits.append(obj_i.permute(0, 2, 3, 1).contiguous().view(obj_i.size(0), -1))
            bbx_logits.append(bbx_i.permute(0, 2, 3, 1).contiguous().view(bbx_i.size(0), -1, 4))
            anchors.append(self._shifted_anchors(base, stride, h_i, w_i))
        obj_logits = torch.cat(obj_logits, dim=1)[0]
        bbx_logits = torch.cat(bbx_logits, dim=1)[0]
        anchors = torch.cat(anchors, dim=0)
        boxes = shift_boxes(anchors, bbx_logits)
        height, width = valid_size
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(min=0, max=height)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(min=0, max=width)
        if cfg.rpn_min_size > 0:
            size = boxes[:, 2:] - boxes[:, :2]
            valid = (size[:, 0] >= cfg.rpn_min_size) & (size[:, 1] >= cfg.rpn_min_size)
            if not bool(valid.any()):
                return None
            boxes, obj_logits = boxes[valid], obj_logits[valid]
        obj_logits, idx = obj_logits.topk(min(obj_logits.size(0), cfg.rpn_num_pre_nms))
        boxes = boxes[idx]
        keep = nms(boxes, obj_logits, cfg.rpn_nms_threshold, cfg.rpn_num_post_nms)
        if keep.numel() == 0:
            return None
        return boxes[keep]

    def _target_level(self, boxes):
        torch = self.torch
        cfg = self.config
        scales = (boxes[:, 2:] - boxes[:, :2]).prod(dim=-1).sqrt()
        level = torch.floor(cfg.roi_canonical_level + torch.log2(scales / cfg.roi_canonical_scale + 1e-6))
        return level.clamp(min=cfg.roi_min_level, max=cfg.roi_min_level + cfg.roi_levels - 1)

    def _rois(self, features, proposals, img_size):
        torch = self.torch
        cfg = self.config
        levels = features[cfg.roi_min_level:cfg.roi_min_level + cfg.roi_levels]
        target = self._target_level(proposals)
        rois = levels[0].new_zeros(proposals.size(0), levels[0].size(1), cfg.roi_size[0], cfg.roi_size[1])
        idx_all = torch.zeros(proposals.size(0), dtype=torch.long, device=proposals.device)
        for level_i, x_i in enumerate(levels):
            idx = target == (level_i + cfg.roi_min_level)
            if bool(idx.any()):
                stride = proposals.new_tensor([fs / os for fs, os in zip(x_i.shape[-2:], img_size)])
                boxes = (proposals[idx] - 0.5) * stride.repeat(2) + 0.5
                rois[idx] = roi_sampling(x_i, boxes, idx_all[idx], cfg.roi_size, padding="border")
        return rois

    def _detections(self, features, proposals, valid_size, img_size):
        torch = self.torch
        cfg = self.config
        rois = self._rois(features, proposals, img_size)
        cls_logits, bbx_logits, _ = self.model.roi_head(rois, True, False)
        weights = features[0].new_tensor(cfg.bbx_reg_weights)
        boxes = shift_boxes(proposals.unsqueeze(1), bbx_logits / weights)      # P x C x 4
        scores = torch.softmax(cls_logits, dim=1)                              # P x (C + 1)
        height, width = valid_size
        boxes[:, :, [0, 2]] = torch.clamp(boxes[:, :, [0, 2]], min=0, max=height)
        boxes[:, :, [1, 3]] = torch.clamp(boxes[:, :, [1, 3]], min=0, max=width)
        bbx_pred, cls_pred, obj_pred = [], [], []
        for cls_id in range(cfg.num_thing):
            bbx_cls, obj_cls = boxes[:, cls_id], scores[:, cls_id + 1]
            idx = obj_cls > cfg.roi_score_threshold
            if not bool(idx.any()):
                continue
            bbx_cls, obj_cls = bbx_cls[idx], obj_cls[idx]
            idx = (bbx_cls[:, 2] > bbx_cls[:, 0]) & (bbx_cls[:, 3] > bbx_cls[:, 1])
            if not bool(idx.any()):
                continue
            bbx_cls, obj_cls = bbx_cls[idx], obj_cls[idx]
            keep = nms(bbx_cls.contiguous(), obj_cls.contiguous(), cfg.roi_nms_threshold, -1)
            if keep.numel() == 0:
                continue
            bbx_cls, obj_cls = bbx_cls[keep], obj_cls[keep]
            bbx_pred.append(bbx_cls)
            cls_pred.append(bbx_cls.new_full((bbx_cls.size(0),), cls_id, dtype=torch.long))
            obj_pred.append(obj_cls)
        if not bbx_pred:
            return None, None, None
        bbx_pred, cls_pred, obj_pred = torch.cat(bbx_pred), torch.cat(cls_pred), torch.cat(obj_pred)
        if bbx_pred.size(0) > cfg.roi_max_predictions:
            _, idx = obj_pred.topk(cfg.roi_max_predictions)
            bbx_pred, cls_pred, obj_pred = bbx_pred[idx], cls_pred[idx], obj_pred[idx]
        return bbx_pred, cls_pred, obj_pred

    def _masks(self, features, bbx_pred, cls_pred, img_size):
        torch = self.torch
        rois = self._rois(features, bbx_pred, img_size)
        _, _, msk_logits = self.model.roi_head(rois, False, True)
        idx = torch.arange(0, cls_pred.numel(), dtype=torch.long, device=msk_logits.device)
        return msk_logits[idx, cls_pred, ...]

    def _semantic(self, features, img_size):
        torch = self.torch
        logits = self.model.sem_head(features)
        logits = torch.nn.functional.interpolate(logits, size=img_size, mode="bilinear", align_corners=False)
        return logits[0].max(dim=0)[1]

    def predict(self, image, *, semantic: bool = False) -> RawPrediction:
        """Raw predictions for one PIL image (boxes in network-input coordinates, masks as 28x28 logits)."""
        torch = self.torch
        tensor, original_size = preprocess_image(image, self.config)
        img = tensor.unsqueeze(0).to(self.device)
        img_size = (int(img.shape[-2]), int(img.shape[-1]))
        valid_size = img_size  # single image, no padding
        with torch.no_grad(), _FullPrecision(torch):
            features = self.model.body(img)
            proposals = self._rpn(features, valid_size)
            bbx_pred = cls_pred = obj_pred = msk_pred = None
            if proposals is not None:
                bbx_pred, cls_pred, obj_pred = self._detections(features, proposals, valid_size, img_size)
                if bbx_pred is not None:
                    msk_pred = self._masks(features, bbx_pred, cls_pred, img_size)
            sem_pred = self._semantic(features, img_size) if semantic else None
        return RawPrediction(img_size, original_size, bbx_pred, cls_pred, obj_pred, msk_pred, sem_pred)

    def paste_masks(self, msk_logits, boxes, out_size: tuple[int, int], *, chunk: int = 8):
        """Upstream ``PanopticPreprocessing`` mask pasting: sigmoid -> inverse ROI sampling (zero padding) -> ``> 0.5``.

        ``boxes`` must be expressed in the coordinate frame of ``out_size``.
        Returns a ``bool`` tensor ``S x H x W`` on the CPU.
        """
        torch = self.torch
        outputs = []
        with torch.no_grad(), _FullPrecision(torch):
          for start in range(0, msk_logits.size(0), chunk):
              logits = msk_logits[start:start + chunk]
              bbx = boxes[start:start + chunk]
              bbx_inv = invert_roi_bbx(bbx, list(logits.shape[-2:]), list(out_size))
              idx = torch.arange(0, logits.size(0), dtype=torch.long, device=logits.device)
              pasted = roi_sampling(logits.unsqueeze(1).sigmoid(), bbx_inv, idx, tuple(out_size), padding="zero")
              outputs.append((pasted.squeeze(1) > 0.5).cpu())
        return torch.cat(outputs, dim=0) if outputs else torch.zeros((0,) + tuple(out_size), dtype=torch.bool)
