"""Minimal SeamSeg (Mapillary Research) inference path for KITScenes instance generation.

This package is a self-contained port of the *inference* subset of the upstream
``mapillary/seamseg`` code (BSD-3-Clause, pinned revision recorded in
:mod:`.provenance`) so that ``processed/seamseg_instances``-style predictions can
be regenerated for clips that the dataset does not ship them for.  Only the
forward pass on modern PyTorch is implemented: body, FPN, RPN, ROI box/mask
head and the semantic head, plus the two native operators (ROI sampling and
NMS) re-expressed in plain tensor code with the same arithmetic.

Weights are never bundled: the user supplies the ``seamseg_r50_vistas``
archive (CC BY-NC-SA 4.0), which is verified by SHA-256 before use.  The
dataset-supplied mode of the actor pipeline never imports the network modules;
importing this package itself does not import PyTorch (the heavy modules are
loaded lazily through the attributes below).
"""

from __future__ import annotations

from importlib import import_module

from .checkpoint import WEIGHTS_ENV, SeamSegWeights, SeamSegWeightsError, load_seamseg_weights, resolve_weights_path
from .provenance import OFFICIAL_ARCHIVE_MD5, PINNED_UPSTREAM, PRODUCER_VERSION

_LAZY = {
    "SeamSegInference": ".inference",
    "SeamSegInferenceConfig": ".inference",
    "RawPrediction": ".inference",
    "export_frame": ".export",
    "generate_instances": ".generate",
    "GenerationManifest": ".generate",
}

__all__ = [
    "OFFICIAL_ARCHIVE_MD5",
    "PINNED_UPSTREAM",
    "PRODUCER_VERSION",
    "WEIGHTS_ENV",
    "GenerationManifest",
    "RawPrediction",
    "SeamSegInference",
    "SeamSegInferenceConfig",
    "SeamSegWeights",
    "SeamSegWeightsError",
    "export_frame",
    "generate_instances",
    "load_seamseg_weights",
    "resolve_weights_path",
]


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(name)
    return getattr(import_module(module, __name__), name)
