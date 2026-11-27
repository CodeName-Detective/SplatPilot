from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import DictConfig

from splatpilot.assets.package import package_hugsim_export

from .checkpoint import inspect_checkpoint
from .config import MILESTONES, save_training_config
from .export import export_training_checkpoint


class HugsimTrainingBackend:
    """Adapter around the repository-owned validated HUGSIM training modules."""

    def __init__(self, *, python_executable: str | Path | None = None) -> None:
        self.repo_root = Path(__file__).resolve().parents[4]
        self.python_executable = str(
            Path(python_executable).expanduser().resolve()
            if python_executable
            else Path(sys.executable).resolve()
        )

    @staticmethod
    def _new_work_dir(intermediate: Path, stage: str) -> Path:
        root = intermediate / "runs"
        root.mkdir(parents=True, exist_ok=True)
        work = root / f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}"
        suffix = 0
        while work.exists():
            suffix += 1
            work = root / f"{stage}-{time.strftime('%Y%m%d-%H%M%S')}-{suffix}"
        work.mkdir()
        return work

    @staticmethod
    def _promote(source: Path, destination: Path, kind: str, iteration: int) -> None:
        source_info = inspect_checkpoint(source, kind, expected_iteration=iteration)
        if not source_info.valid:
            raise RuntimeError(f"new {kind} checkpoint is invalid: {source_info.error}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            existing = inspect_checkpoint(destination, kind, expected_iteration=iteration)
            if existing.valid:
                return
            raise RuntimeError(f"refusing to overwrite invalid existing checkpoint: {destination}")
        temporary = destination.with_name(f".{destination.name}.promoting")
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)

    def _run(self, command: list[str], log_path: Path, *, gpu: str) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        existing_pythonpath = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = str(self.repo_root) + (
            os.pathsep + existing_pythonpath if existing_pythonpath else ""
        )
        with log_path.open("a", encoding="utf-8") as log:
            log.write("COMMAND: " + " ".join(command) + "\n")
            log.flush()
            subprocess.run(
                command,
                cwd=self.repo_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    def train_ground(
        self,
        cfg: DictConfig,
        *,
        intermediate: Path,
        checkpoints: Path,
        logs: Path,
        gpu: str,
    ) -> None:
        work = self._new_work_dir(intermediate, "ground")
        cfg_path = save_training_config(cfg, intermediate / "effective_config.yaml")
        command = [
            self.python_executable, "-m", "splatpilot.backends.hugsim.native.train_ground",
            "--base_cfg", str(cfg_path), "--data_cfg", str(cfg_path),
            "--source_path", str(cfg.source_path), "--model_path", str(work),
        ]
        self._run(command, logs / "ground.log", gpu=gpu)
        for iteration in MILESTONES:
            source = work / "ckpts" / f"ground_chkpnt{iteration}.pth"
            self._promote(source, checkpoints / f"ground_chkpnt{iteration}.pth", "ground", iteration)

    def train_world(
        self,
        cfg: DictConfig,
        *,
        ground_checkpoint: Path,
        resume_checkpoint: Path | None,
        intermediate: Path,
        checkpoints: Path,
        logs: Path,
        gpu: str,
    ) -> None:
        work = self._new_work_dir(intermediate, "world")
        (work / "ckpts").mkdir()
        shutil.copy2(ground_checkpoint, work / "ckpts" / "ground_chkpnt30000.pth")
        cfg_path = save_training_config(cfg, intermediate / "effective_config.yaml")
        command = [
            self.python_executable, "-m", "splatpilot.backends.hugsim.native.train",
            "--base_cfg", str(cfg_path), "--data_cfg", str(cfg_path),
            "--source_path", str(cfg.source_path), "--model_path", str(work),
        ]
        if resume_checkpoint is not None:
            command.extend(("--resume_checkpoint", str(resume_checkpoint)))
        self._run(command, logs / "world.log", gpu=gpu)
        for iteration in MILESTONES:
            source = work / "ckpts" / f"checkpoint_{iteration}.pth"
            if source.exists():
                self._promote(source, checkpoints / f"checkpoint_{iteration}.pth", "world", iteration)

    def export_asset(
        self,
        *,
        checkpoint: Path,
        cfg_path: Path,
        source_scene: Path,
        pca_assets: Path,
        asset_path: Path,
        scene_id: str,
        rebuild: bool,
    ) -> None:
        raw_root = asset_path.parent / "intermediate" / "export"
        if raw_root.exists():
            shutil.rmtree(raw_root)
        export_training_checkpoint(checkpoint, cfg_path, source_scene, raw_root)
        backup = None
        if asset_path.exists():
            if not rebuild:
                raise FileExistsError(asset_path)
            backup = asset_path.with_name(f"renderer_asset.backup-{time.strftime('%Y%m%d-%H%M%S')}")
            if backup.exists():
                raise FileExistsError(f"asset backup already exists: {backup}")
            asset_path.rename(backup)
        try:
            package_hugsim_export(raw_root, pca_assets, asset_path, scene_id=scene_id)
        except BaseException:
            if backup is not None and backup.exists() and not asset_path.exists():
                backup.rename(asset_path)
            raise
