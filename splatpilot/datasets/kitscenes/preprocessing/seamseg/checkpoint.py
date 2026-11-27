"""User-supplied ``seamseg_r50_vistas`` weights: location, SHA-256 verification, embedded config checks.

Derived from Mapillary Research SeamSeg (BSD-3-Clause); see THIRD_PARTY_NOTICES.md.

The pretrained model is licensed CC BY-NC-SA 4.0 and is never bundled or
committed.  ``load_seamseg_weights`` accepts either the released zip archive
(``config.ini``, ``metadata.bin``, ``seamseg_r50_vistas.tar``) or the
extracted ``.tar`` snapshot, verifies the digests recorded in
``SEAMSEG_PRODUCER`` and checks that the snapshot's embedded configuration is
the one the port was traced for.
"""

from __future__ import annotations

import configparser
import hashlib
import io
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

WEIGHTS_ENV = "SPLATPILOT_SEAMSEG_WEIGHTS"
ARCHIVE_MEMBER = "seamseg_r50_vistas.tar"
INSTALL_HINT = "pip install 'splatpilot[seamseg]'"


class SeamSegWeightsError(RuntimeError):
    """Raised when the SeamSeg weights are missing, unverifiable or not the expected snapshot."""


@dataclass(frozen=True)
class SeamSegWeights:
    path: Path                 # file the user pointed at (zip archive or tar snapshot)
    kind: str                  # "archive" | "snapshot"
    snapshot_sha256: str       # SHA-256 of the .tar snapshot
    archive_sha256: str | None  # SHA-256 of the zip archive when given
    state_dict: dict           # {"body": {...}, "rpn_head": {...}, "roi_head": {...}, "sem_head": {...}}
    config: configparser.ConfigParser
    training_meta: dict

    def provenance(self) -> dict:
        return {
            "kind": self.kind, "snapshot_sha256": self.snapshot_sha256, "archive_sha256": self.archive_sha256,
            "training_meta": {k: self.training_meta.get(k) for k in ("epoch", "global_step")},
        }


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_weights_path(explicit: str | os.PathLike | None) -> Path | None:
    """Explicit path, else the ``SPLATPILOT_SEAMSEG_WEIGHTS`` environment variable, else ``None``."""
    candidate = explicit if explicit is not None else os.environ.get(WEIGHTS_ENV)
    if candidate is None or str(candidate) == "":
        return None
    return Path(candidate).expanduser()


def load_seamseg_weights(path: str | os.PathLike, *, expected: dict | None = None) -> SeamSegWeights:
    """Read and verify the snapshot at ``path`` (zip archive or tar) without touching any global state."""
    from .inference import EXPECTED_SNAPSHOT_CONFIG

    try:
        import torch
    except ImportError as exc:  # pragma: no cover - torch is environment-managed
        raise SeamSegWeightsError(f"SeamSeg generation requires PyTorch ({exc})") from exc
    if expected is None:
        from ..actor_extraction.instances import SEAMSEG_PRODUCER

        expected = SEAMSEG_PRODUCER["checkpoint"]
    path = Path(path)
    if not path.is_file():
        raise SeamSegWeightsError(f"SeamSeg weights not found: {path}")
    archive_sha = None
    if zipfile.is_zipfile(path):
        archive_sha = _sha256_file(path)
        if archive_sha != expected["archive_sha256"]:
            raise SeamSegWeightsError(
                f"{path}: archive SHA-256 {archive_sha} does not match the historical producer archive {expected['archive_sha256']}"
            )
        with zipfile.ZipFile(path) as archive:
            try:
                snapshot_bytes = archive.read(ARCHIVE_MEMBER)
            except KeyError as exc:
                raise SeamSegWeightsError(f"{path}: archive does not contain {ARCHIVE_MEMBER}") from exc
        kind = "archive"
    else:
        snapshot_bytes = path.read_bytes()
        kind = "snapshot"
    snapshot_sha = _sha256_bytes(snapshot_bytes)
    if snapshot_sha != expected["checkpoint_tar_sha256"]:
        raise SeamSegWeightsError(
            f"{path}: snapshot SHA-256 {snapshot_sha} does not match the historical producer snapshot {expected['checkpoint_tar_sha256']}"
        )
    payload = torch.load(io.BytesIO(snapshot_bytes), map_location="cpu", weights_only=True)
    del snapshot_bytes
    try:
        state = payload["state_dict"]
        config_text = payload["config"]
        training_meta = dict(payload.get("training_meta", {}))
        state_dict = {module: {k: v for k, v in state[module].items()} for module in ("body", "rpn_head", "roi_head", "sem_head")}
    except (KeyError, TypeError) as exc:
        raise SeamSegWeightsError(f"{path}: not a SeamSeg training snapshot ({exc})") from exc
    config = configparser.ConfigParser(allow_no_value=True)
    config.read_string(config_text)
    mismatches = []
    for section, values in EXPECTED_SNAPSHOT_CONFIG.items():
        for key, value in values.items():
            actual = config.get(section, key, fallback=None)
            if actual is None or actual.replace(" ", "") != value.replace(" ", ""):
                mismatches.append(f"[{section}] {key}: snapshot {actual!r} != expected {value!r}")
    if mismatches:
        raise SeamSegWeightsError(f"{path}: embedded configuration differs from the traced producer: " + "; ".join(mismatches))
    return SeamSegWeights(path, kind, snapshot_sha, archive_sha, state_dict, config, training_meta)
