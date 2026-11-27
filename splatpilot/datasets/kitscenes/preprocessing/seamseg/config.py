"""Torch-free inference and export settings of the SeamSeg port (shared with the source policy).

Every numeric setting was read from the snapshot's embedded ``config``
(``scripts/configurations/vistas_r50.ini`` merged over
``seamseg/config/defaults/panoptic.ini`` of the pinned upstream), not inferred
from tensor shapes.  This module is importable without PyTorch so that the
actor pipeline can validate generated caches against the generator identity.

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Values that must be present verbatim in the snapshot's embedded configuration for this port to apply.
EXPECTED_SNAPSHOT_CONFIG = {
    "body": {"body": "resnet50", "normalization_mode": "syncbn", "activation": "leaky_relu", "activation_slope": "0.01"},
    "fpn": {"out_channels": "256", "extra_scales": "2", "interpolation": "nearest", "inputs": '["mod2", "mod3", "mod4", "mod5"]',
            "out_strides": "(4, 8, 16, 32, 64, 128)"},
    "rpn": {"hidden_channels": "256", "stride": "1", "anchor_ratios": "(0.2, 0.5, 1, 2, 5)", "anchor_scale": "2",
            "nms_threshold": "0.7", "num_pre_nms_val": "6000", "num_post_nms_val": "1000", "min_size": "0",
            "fpn_min_level": "0", "fpn_levels": "6"},
    "roi": {"roi_size": "(14, 14)", "nms_threshold": "0.5", "score_threshold": "0.05", "max_predictions": "256",
            "fpn_min_level": "0", "fpn_levels": "4", "fpn_canonical_scale": "224", "fpn_canonical_level": "2",
            "bbx_reg_weights": "(10., 10., 5., 5.)"},
    "sem": {"fpn_min_level": "0", "fpn_levels": "4", "pooling_size": "(64, 64)"},
    "dataloader": {"shortest_size": "1920", "longest_max_size": "2304",
                   "rgb_mean": "(0.41738699, 0.45732192, 0.46886091)", "rgb_std": "(0.25685097, 0.26509955, 0.29067996)"},
}


@dataclass(frozen=True)
class SeamSegInferenceConfig:
    num_stuff: int = 28
    num_thing: int = 37
    shortest_size: int = 1920
    rgb_mean: tuple[float, float, float] = (0.41738699, 0.45732192, 0.46886091)
    rgb_std: tuple[float, float, float] = (0.25685097, 0.26509955, 0.29067996)
    fpn_out_channels: int = 256
    fpn_extra_scales: int = 2
    fpn_strides: tuple[int, ...] = (4, 8, 16, 32, 64, 128)
    rpn_anchor_ratios: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0)
    rpn_anchor_scale: float = 2.0
    rpn_nms_threshold: float = 0.7
    rpn_num_pre_nms: int = 6000       # validation-mode values (the test script runs the model in eval mode)
    rpn_num_post_nms: int = 1000
    rpn_min_size: int = 0
    rpn_min_level: int = 0
    rpn_levels: int = 6
    roi_size: tuple[int, int] = (14, 14)
    roi_nms_threshold: float = 0.5
    roi_score_threshold: float = 0.05
    roi_max_predictions: int = 256
    roi_min_level: int = 0
    roi_levels: int = 4
    roi_canonical_scale: int = 224
    roi_canonical_level: int = 2
    bbx_reg_weights: tuple[float, float, float, float] = (10.0, 10.0, 5.0, 5.0)
    sem_min_level: int = 0
    sem_levels: int = 4
    sem_pooling_size: tuple[int, int] = (64, 64)
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# Reconstructed KITScenes exporter settings (validated against the Scene 1 files, not historically proven).
EXPORT_VERSION = "kitscenes-seamseg-json-1"
EXPORT_SCORE_THRESHOLD = 0.5  # panoptic score_threshold of the snapshot configuration
EXPORT_SETTINGS = {
    "export_version": EXPORT_VERSION,
    "score_threshold": EXPORT_SCORE_THRESHOLD,
    "class_offset": SeamSegInferenceConfig().num_stuff,
    "mask_pasting": "inverse roi_sampling at original size, sigmoid > 0.5",
    "occupancy_suppression": False,
}
