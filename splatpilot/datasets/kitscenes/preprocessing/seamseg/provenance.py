"""Provenance constants of the ported SeamSeg producer (no runtime dependency on the upstream clone)."""

from __future__ import annotations

# Upstream source the port was traced from (read-only reference; not vendored, not imported).
PINNED_UPSTREAM = {
    "repository": "https://github.com/mapillary/seamseg",
    "commit": "74ebe0790ce1fb1e1a7b9a2496f51a64e89b8a98",
    # last commit that changed any inference-relevant source file (later commits touch only
    # requirements.txt / copyright headers)
    "last_inference_source_change": "2b93918cd8d89e4f55fef1aac8ebec96c849379f",
    "source_license": "BSD-3-Clause (Copyright (c) 2019 mapillary)",
    "pretrained_model_license": "CC BY-NC-SA 4.0 (seamseg_r50_vistas.zip, Mapillary Research)",
    "inplace_abn": {
        "repository": "https://github.com/mapillary/inplace_abn",
        "eval_formula": "y = act((|w| + eps) * (x - running_mean) / sqrt(running_var + eps) + b), eps 1e-5",
    },
}

# Official release digest published in the upstream README model table for "SeamSeg ResNet50, Mapillary Vistas".
OFFICIAL_ARCHIVE_MD5 = "7046e54e54e9dcc38060b150e97f4a5a"

# Bump whenever the port, its recovered inference settings or the exporter change: it is part of
# SEAMSEG_PRODUCER (preparation identity), so generated predictions are invalidated with it.
PRODUCER_VERSION = "splatpilot-seamseg-port-1"
