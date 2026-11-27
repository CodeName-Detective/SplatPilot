"""Packaged configuration files (training defaults and actor-extraction presets)."""
from __future__ import annotations

from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
DEFAULT_TRAINING_CONFIG = CONFIG_DIR / "hugsim_default.yaml"
PHYSICAL_ROUTING_TRAINING_CONFIG = CONFIG_DIR / "hugsim_physical_routing.yaml"
ACTOR_EXTRACTION_PRESETS = CONFIG_DIR / "actor_extraction"


def actor_extraction_preset(name_or_path: str | Path) -> Path:
    """Resolve a preset name (``improved``) or a path to an actor-extraction override JSON file."""
    candidate = Path(name_or_path).expanduser()
    if candidate.is_file():
        return candidate
    preset = ACTOR_EXTRACTION_PRESETS / f"{name_or_path}.json"
    if preset.is_file():
        return preset
    available = sorted(p.stem for p in ACTOR_EXTRACTION_PRESETS.glob("*.json"))
    raise FileNotFoundError(f"actor-extraction config {name_or_path!r} is neither a file nor a preset ({', '.join(available)})")
