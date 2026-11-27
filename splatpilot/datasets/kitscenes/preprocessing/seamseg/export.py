"""Raw SeamSeg predictions -> KITScenes ``seamseg_instances`` JSON (historical schema).

Reconstructed against the Scene 1 files shipped with KITScenes (the oracle):

* every detection with ``objectness > 0.5`` is exported, regardless of class
  (the panoptic ``score_threshold``; no occupancy/overlap suppression, the
  historical masks overlap freely);
* instances are ordered by descending objectness and numbered ``0..N-1``;
* ``class`` is the thing index plus ``num_stuff`` (Vistas category id);
* ``bbox`` is ``[x0, y0, x1, y1]`` in original-image pixels: the network box
  ``(y0, x0, y1, x1)`` scaled by ``original_size / batch_size`` per axis;
* the mask is the 28x28 logit map pasted into the original image with the
  upstream inverse ROI sampling (sigmoid, zero padding, ``> 0.5``) and stored
  as a COCO compressed RLE string;
* ``image_info`` records ``rel_path`` (the image name relative to the camera
  directory), ``original_size`` and ``batch_size`` (network input size).
"""

from __future__ import annotations

import numpy as np

from ..actor_extraction.instances import mask_to_rle
from .config import EXPORT_SCORE_THRESHOLD
from .inference import RawPrediction


def scale_boxes_to_original(bbx_pred, input_size: tuple[int, int], original_size: tuple[int, int]):
    """``(y0, x0, y1, x1)`` in network-input pixels -> ``(x0, y0, x1, y1)`` in original pixels (float32)."""
    scale_y = bbx_pred.new_tensor(original_size[0] / input_size[0])
    scale_x = bbx_pred.new_tensor(original_size[1] / input_size[1])
    x0 = bbx_pred[:, 1] * scale_x
    y0 = bbx_pred[:, 0] * scale_y
    x1 = bbx_pred[:, 3] * scale_x
    y1 = bbx_pred[:, 2] * scale_y
    return x0, y0, x1, y1


def export_frame(prediction: RawPrediction, *, rel_path: str, num_stuff: int, paste_masks, score_threshold: float = EXPORT_SCORE_THRESHOLD) -> dict:
    """Build the JSON payload of one image.

    ``paste_masks(msk_logits, boxes_yxyx, out_size)`` returns ``S x H x W``
    boolean masks (see :meth:`SeamSegInference.paste_masks`).
    """
    height, width = prediction.original_size
    payload = {
        "image_info": {
            "rel_path": rel_path,
            "original_size": [int(height), int(width)],
            "batch_size": [int(prediction.input_size[0]), int(prediction.input_size[1])],
        },
        "instances": [],
    }
    if prediction.bbx_pred is None or prediction.obj_pred is None:
        return payload
    keep = prediction.obj_pred > score_threshold
    if not bool(keep.any()):
        return payload
    obj = prediction.obj_pred[keep]
    bbx = prediction.bbx_pred[keep]
    cls = prediction.cls_pred[keep]
    msk = prediction.msk_pred[keep]
    order = obj.argsort(descending=True)
    obj, bbx, cls, msk = obj[order], bbx[order], cls[order], msk[order]
    x0, y0, x1, y1 = scale_boxes_to_original(bbx, prediction.input_size, prediction.original_size)
    boxes_original = bbx.new_zeros(bbx.shape)
    boxes_original[:, 0], boxes_original[:, 1], boxes_original[:, 2], boxes_original[:, 3] = y0, x0, y1, x1
    masks = paste_masks(msk, boxes_original, (int(height), int(width)))
    obj_np = obj.cpu().numpy().astype(np.float32)
    cls_np = cls.cpu().numpy()
    corners = [t.cpu().numpy().astype(np.float32) for t in (x0, y0, x1, y1)]
    for index in range(obj_np.shape[0]):
        payload["instances"].append({
            "id": index,
            "class": int(cls_np[index]) + int(num_stuff),
            "objectness": float(obj_np[index]),
            "bbox": [float(corner[index]) for corner in corners],
            "mask_rle": mask_to_rle(masks[index].numpy()),
        })
    return payload
