from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from omegaconf import DictConfig, OmegaConf

MILESTONES = (7_000, 15_000, 30_000)


def build_training_config(
    defaults_path: str | Path,
    *,
    source_path: str | Path,
    model_path: str | Path,
    training_mask_dir: str | Path,
) -> DictConfig:
    cfg = OmegaConf.load(Path(defaults_path))
    cfg.source_path = str(Path(source_path).expanduser().resolve())
    cfg.model_path = str(Path(model_path).expanduser().resolve())
    cfg.ego_training_mask.dir = str(Path(training_mask_dir).expanduser().resolve())
    cfg.train.iterations = 30_000
    cfg.train.checkpoint_iterations = list(MILESTONES)
    cfg.opt.position_lr_max_steps = 30_000
    return cfg


def save_training_config(cfg: DictConfig, path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output)
    return output


def normalized_training_config(cfg: DictConfig | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize path/run-history fields for reference equivalence checks."""
    data = OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)
    assert isinstance(data, dict)
    result = dict(data)
    result.pop("source_path", None)
    result.pop("model_path", None)
    ego = dict(result.get("ego_training_mask", {}))
    ego.pop("dir", None)
    result["ego_training_mask"] = ego
    train = dict(result.get("train", {}))
    train["checkpoint_iterations"] = list(MILESTONES)
    train["iterations"] = 30_000
    result["train"] = train
    return result
