from __future__ import annotations

import shutil
from pathlib import Path

import torch
from omegaconf import OmegaConf


def _actor_sort_key(actor_id: object) -> tuple[int, str]:
    """Order numeric ids numerically and physical ids (``chain9``) by their numeric suffix, then by name."""
    text = str(actor_id)
    digits = "".join(ch for ch in text if ch.isdigit())
    return (int(digits) if digits else -1, text)


def export_training_checkpoint(
    checkpoint_path: str | Path,
    cfg_path: str | Path,
    source_scene: str | Path,
    output_path: str | Path,
) -> Path:
    """Export the validated full checkpoint into HUGSIM runtime files."""
    checkpoint_path = Path(checkpoint_path)
    output = Path(output_path)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    iteration = int(checkpoint["iteration"])
    torch.save((checkpoint["scene"]["model"], iteration), output / "scene.pth")
    for actor_id, state in sorted(checkpoint.get("dynamic", {}).items(), key=lambda item: _actor_sort_key(item[0])):
        torch.save((state["model"], iteration), output / f"dynamic_{actor_id}.pth")
    for track_id, state in checkpoint.get("unicycles", {}).items():
        torch.save(state["model"], output / f"unicycle_{track_id}.pth")

    cfg = OmegaConf.load(cfg_path)
    cfg.model_path = str(output)
    cfg.exported_iteration = iteration
    cfg.training_checkpoint = str(checkpoint_path.resolve())
    OmegaConf.save(cfg, output / "cfg.yaml")
    source = Path(source_scene)
    for filename in ("ground_param.pkl", "meta_data.json"):
        shutil.copy2(source / filename, output / filename)
    return output
