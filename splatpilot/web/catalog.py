"""Discovery of renderer assets for the scene dropdown.

An asset is any directory holding a valid ``manifest.json`` (format
``autonomous_world_renderer``).  Roots are searched up to three levels deep so the
preferred build layout ``RENDERER_BUILDS/<dataset>/<scene_id>/renderer_asset`` is
found without configuration; symbolic links are followed.  Invalid manifests are
reported, never raised, so one broken build does not hide the others.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

from splatpilot.assets.manifest import AssetManifest, ManifestError

ROOTS_ENV = "SPLATPILOT_ASSET_ROOTS"
MAX_DEPTH = 3


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    scene_id: str
    dataset: str
    backend: str
    path: str
    actor_count: int
    world_iteration: int
    ground_iteration: int

    @property
    def label(self) -> str:
        return f"{self.scene_id} — {self.dataset}, {self.actor_count} actors, world {self.world_iteration}"

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["label"] = self.label
        return data


def default_asset_roots(extra: Iterable[str | Path] = ()) -> list[Path]:
    """Repository ``RENDERER_BUILDS``, the working directory's, ``$SPLATPILOT_ASSET_ROOTS`` and ``extra``."""
    candidates: list[Path] = [
        Path(__file__).resolve().parents[2] / "RENDERER_BUILDS",
        Path.cwd() / "RENDERER_BUILDS",
    ]
    env = os.environ.get(ROOTS_ENV, "")
    candidates.extend(Path(item) for item in env.split(os.pathsep) if item)
    candidates.extend(Path(item) for item in extra)
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _manifest_files(root: Path) -> list[Path]:
    if (root / "manifest.json").is_file():
        return [root / "manifest.json"]
    found: list[Path] = []
    pattern = "*"
    for _ in range(MAX_DEPTH):
        found.extend(path for path in root.glob(f"{pattern}/manifest.json") if path.is_file())
        pattern += "/*"
    return sorted(found)


def discover_assets(roots: Sequence[str | Path]) -> tuple[list[CatalogEntry], list[dict[str, str]]]:
    """Return ``(entries, problems)``: valid assets under ``roots`` and the manifests that failed to load."""
    entries: list[CatalogEntry] = []
    problems: list[dict[str, str]] = []
    seen_dirs: set[Path] = set()
    used_ids: dict[str, int] = {}
    for raw_root in roots:
        root = Path(raw_root).expanduser()
        if not root.is_dir():
            continue
        for manifest_path in _manifest_files(root):
            asset_dir = manifest_path.parent.resolve()
            if asset_dir in seen_dirs:
                continue
            seen_dirs.add(asset_dir)
            try:
                manifest = AssetManifest.load(manifest_path)
            except (ManifestError, OSError, KeyError, TypeError, ValueError) as exc:
                problems.append({"path": str(asset_dir), "error": f"{type(exc).__name__}: {exc}"})
                continue
            scene_id = manifest.dataset.scene_id
            count = used_ids.get(scene_id, 0)
            used_ids[scene_id] = count + 1
            entries.append(CatalogEntry(
                id=scene_id if count == 0 else f"{scene_id}#{count + 1}",
                scene_id=scene_id,
                dataset=manifest.dataset.name,
                backend=manifest.backend.name,
                path=str(asset_dir),
                actor_count=manifest.dynamic_actors.count,
                world_iteration=manifest.training.world_iteration,
                ground_iteration=manifest.training.ground_iteration,
            ))
    entries.sort(key=lambda entry: (entry.dataset, entry.scene_id, entry.id))
    return entries, problems
