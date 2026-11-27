"""Ego-hull guard: detections mostly inside the canonical ego mask are dropped; disabled config and cameras without a mask pass through."""
from __future__ import annotations

import numpy as np

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import ActorExtractionConfig, EgoMaskConfig
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.ego_guard import ego_coverage, ego_mask_for_camera, filter_detections
from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import Detection, mask_to_rle


def _detection(mask: np.ndarray, frame=0, local_id=1):
    ys, xs = np.nonzero(mask)
    return Detection(frame=frame, camera="camera_ring_rear", local_id=local_id, class_id=58, score=0.9,
                     bbox=(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), mask_rle=mask_to_rle(mask),
                     image_height=mask.shape[0], image_width=mask.shape[1])


def test_coverage_and_filter():
    ego = np.zeros((40, 60), dtype=bool); ego[30:, :] = True          # ego hull: bottom quarter of the image
    hull = np.zeros((40, 60), dtype=bool); hull[32:38, 10:50] = True   # detection entirely inside the hull
    car = np.zeros((40, 60), dtype=bool); car[5:15, 20:40] = True      # detection above the hull
    edge = np.zeros((40, 60), dtype=bool); edge[26:34, 20:40] = True   # straddles: 4 of 8 rows inside -> 0.5
    d_hull, d_car, d_edge = _detection(hull, local_id=1), _detection(car, local_id=2), _detection(edge, local_id=3)
    assert ego_coverage(d_hull, ego) == 1.0 and ego_coverage(d_car, ego) == 0.0 and abs(ego_coverage(d_edge, ego) - 0.5) < 1e-9
    kept, dropped = filter_detections([d_hull, d_car, d_edge], ego, EgoMaskConfig(enabled=True, max_coverage=0.5))
    assert [d.local_id for d in kept] == [2] and [d["local_id"] for d in dropped] == [1, 3] and dropped[0]["ego_coverage"] == 1.0
    kept, dropped = filter_detections([d_hull, d_car], ego, EgoMaskConfig(enabled=True, max_coverage=0.6))
    assert [d.local_id for d in kept] == [2]
    kept, dropped = filter_detections([d_hull, d_car], ego, EgoMaskConfig(enabled=False))
    assert len(kept) == 2 and dropped == []
    kept, dropped = filter_detections([d_hull, d_car], None, EgoMaskConfig(enabled=True))   # camera without a canonical mask
    assert len(kept) == 2 and dropped == []


def test_canonical_mask_resampled_to_camera_resolution():
    rear = ego_mask_for_camera("camera_ring_rear", (2272, 3504))
    assert rear is not None and rear.shape == (2272, 3504) and rear.dtype == bool
    assert 0.05 < rear.mean() < 0.2 and rear[int(2272 * 260 / 284)].mean() > 0.5 and rear[0].mean() == 0.0   # hull (sensor dome) at the bottom of the rear image
    assert ego_mask_for_camera("camera_ring_front", (2272, 3504)) is None


def test_config_override_and_default_off():
    assert ActorExtractionConfig().ego_mask.enabled is False
    cfg = ActorExtractionConfig.from_overrides({"ego_mask": {"enabled": True, "max_coverage": 0.4}})
    assert cfg.ego_mask.enabled is True and cfg.ego_mask.max_coverage == 0.4
