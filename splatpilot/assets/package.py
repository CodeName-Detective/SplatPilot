from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

from .loader import RendererAsset
from .manifest import (
    AssetManifest, BackendSpec, DatasetSpec, DynamicActorsSpec,
    EgoLayerSpec, TrainingSpec,
)


def _actor_sort_key(actor_id: str) -> tuple[int, str]:
    """Order numeric ids numerically and physical ids (``chain9``) by their numeric suffix, then by name."""
    digits = "".join(ch for ch in actor_id if ch.isdigit())
    return (int(digits) if digits else -1, actor_id)


def _actor_ids(metadata_path: Path) -> tuple[str, ...]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return tuple(sorted((str(value) for value in metadata.get("verts", {})), key=_actor_sort_key))


def _copy_required_export(source: Path, destination: Path, actor_ids: tuple[str, ...]) -> None:
    files = ["scene.pth", "ground_param.pkl", "meta_data.json"]
    files.extend(f"dynamic_{actor_id}.pth" for actor_id in actor_ids)
    for filename in files:
        input_path = source / filename
        if not input_path.is_file():
            raise FileNotFoundError(f"HUGSIM export is missing {input_path}")
        shutil.copy2(input_path, destination / filename)


def _write_runtime_config(source: Path, destination: Path) -> None:
    cfg = OmegaConf.load(source / "cfg.yaml")
    cfg.source_path = "."
    cfg.model_path = "."
    cfg.pop("training_checkpoint", None)
    cfg.pop("ego_training_mask", None)
    cfg.ego_layer = {
        "enabled": True, "type": "pca", "assets_dir": "ego/pca",
        "rank": 16, "feather_px": 4.0,
    }
    OmegaConf.save(cfg, destination / "cfg.yaml")


def package_hugsim_export(
    source_export: str | Path,
    pca_assets: str | Path,
    output: str | Path,
    *,
    scene_id: str,
    dataset: str = "kitscenes",
    ground_iteration: int = 30_000,
) -> RendererAsset:
    """Create a self-contained renderer asset without training state."""
    source = Path(source_export).expanduser().resolve()
    pca = Path(pca_assets).expanduser().resolve()
    target = Path(output).expanduser().resolve()
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing renderer asset: {target}")
    if not source.is_dir() or not pca.is_dir():
        raise FileNotFoundError(f"missing source export or PCA directory: {source}, {pca}")

    actor_ids = _actor_ids(source / "meta_data.json")
    cfg = OmegaConf.load(source / "cfg.yaml")
    world_iteration = int(cfg.get("exported_iteration", 0))
    if world_iteration <= 0:
        raise ValueError(f"cfg.yaml has invalid exported_iteration: {world_iteration}")

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        _copy_required_export(source, temporary, actor_ids)
        _write_runtime_config(source, temporary)
        ego_destination = temporary / "ego" / "pca"
        ego_destination.parent.mkdir(parents=True)
        shutil.copytree(pca, ego_destination)

        manifest = AssetManifest(
            backend=BackendSpec("hugsim_emd", 1),
            dataset=DatasetSpec(dataset, scene_id),
            training=TrainingSpec(int(ground_iteration), world_iteration),
            ego_layer=EgoLayerSpec("pca", "ego/pca", 16, 4.0),
            dynamic_actors=DynamicActorsSpec(actor_ids, True),
        )
        manifest.write_atomic(temporary / "manifest.json")
        RendererAsset.load(temporary).camera_rig.write(temporary / manifest.camera_rig.path)
        RendererAsset.load(temporary)
        temporary.rename(target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return RendererAsset.load(target)


PORTABLE_TEXT_SUFFIXES = (".json", ".jsonl", ".yaml", ".yml", ".txt", ".ini", ".cfg", ".toml", ".md", ".log", ".csv")


def scan_asset_for_paths(asset_dir: str | Path, forbidden: list[str | Path]) -> list[str]:
    """Return ``"<file>: <needle>"`` for every text file in the asset that mentions a forbidden path.

    The needles are absolute filesystem locations (source root, build root,
    prepared scene, home directory, reference checkouts) that must never end
    up in a portable renderer asset.  Text files with the suffixes in
    ``PORTABLE_TEXT_SUFFIXES`` are inspected (the asset contract only writes
    JSON/YAML/text; this is not a generic all-text scanner); both the literal
    and the resolved form of each needle are searched.
    """
    root = Path(asset_dir)
    needles: list[str] = []
    for item in forbidden:
        if item is None:
            continue
        text = str(item).rstrip("/")
        if len(text) < 2:
            continue
        needles.append(text)
        try:
            resolved = str(Path(text).resolve()).rstrip("/")
            if resolved != text and len(resolved) >= 2:
                needles.append(resolved)
        except OSError:
            pass
    findings: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in PORTABLE_TEXT_SUFFIXES:
            continue
        try:
            content = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for needle in needles:
            if needle in content:
                findings.append(f"{path.relative_to(root)}: {needle}")
    return findings
