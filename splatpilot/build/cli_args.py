"""Command-line arguments and entry point shared by ``splatpilot build`` and ``scripts/build_scene.py``."""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

STAGES = ("prepare", "pca", "ground", "world", "export")


def add_build_arguments(parser: argparse.ArgumentParser, *, default_build_root: str | Path = "RENDERER_BUILDS") -> None:
    parser.add_argument("--dataset", required=True, choices=("kitscenes",))
    parser.add_argument("--scene", required=True, help="scene id: <sequence_id>_f<start>_<end>, e.g. <sequence_id>_f000_049")
    parser.add_argument("--gpu", default="0", help="physical GPU index used by the training stages")
    parser.add_argument("--source-root", type=Path, help="raw KITScenes root (env: KITSCENES_ROOT)")
    parser.add_argument(
        "--actors", type=Path,
        help="use explicit actor annotations (instances_info.json contract) instead of automatic actor extraction",
    )
    parser.add_argument("--no-actors", action="store_true", help="prepare an explicitly static scene (skip actor extraction)")
    parser.add_argument(
        "--actor-extraction-config",
        help="actor-extraction overrides: a preset name (`improved`) or a JSON file of nested overrides; "
             "default = the original extraction settings",
    )
    parser.add_argument(
        "--experimental-physical-actors", action="store_true",
        help="EXPERIMENTAL: train the physical actor layer with two-render gradient routing instead of the validated "
             "joint-render configuration (requires automatic actor extraction)",
    )
    parser.add_argument(
        "--prepared-scene", type=Path,
        help="development override: consume an already prepared HUGSIM-format scene instead of raw data",
    )
    parser.add_argument(
        "--seamseg-source", choices=("existing", "generate", "auto"), default="existing",
        help="SeamSeg instance source: existing (default, the dataset-supplied processed/seamseg_instances), generate "
             "(EXPERIMENTAL in-repository producer; needs --seamseg-weights), auto (dataset-supplied when complete, "
             "otherwise the experimental producer)",
    )
    parser.add_argument(
        "--seamseg-weights", type=Path,
        help="seamseg_r50_vistas archive or .tar snapshot (CC BY-NC-SA 4.0, user-supplied) for clips without "
             "dataset SeamSeg predictions (env: SPLATPILOT_SEAMSEG_WEIGHTS)",
    )
    parser.add_argument("--build-root", type=Path, default=Path(default_build_root))
    parser.add_argument("--dry-run", action="store_true", help="print the stage plan without running anything")
    parser.add_argument("--force-stage", action="append", default=[], choices=STAGES)
    parser.add_argument("--rebuild-asset", action="store_true")
    parser.add_argument("--python-executable", default=None)
    parser.add_argument("--until", choices=STAGES, help="stop after this stage")


def _preparation_settings(args: argparse.Namespace, parser: argparse.ArgumentParser):
    from splatpilot.configs import actor_extraction_preset
    from splatpilot.datasets.kitscenes.preprocessing import PreparationSettings
    from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.config import ActorExtractionConfig

    settings = PreparationSettings()
    if args.actor_extraction_config:
        try:
            overrides = json.loads(actor_extraction_preset(args.actor_extraction_config).read_text(encoding="utf-8"))
            settings = replace(settings, actor_extraction=ActorExtractionConfig.from_overrides(overrides))
        except (FileNotFoundError, KeyError, ValueError) as exc:
            parser.error(f"--actor-extraction-config: {exc}")
    if args.experimental_physical_actors:
        if args.actors is not None or args.no_actors:
            parser.error("--experimental-physical-actors requires automatic actor extraction (no --actors / --no-actors)")
        settings = replace(settings, actor_representation="physical")
    return settings


def run_build(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from splatpilot.backends.hugsim.training import HugsimTrainingBackend
    from splatpilot.build import SceneBuilder
    from splatpilot.configs import DEFAULT_TRAINING_CONFIG, PHYSICAL_ROUTING_TRAINING_CONFIG
    from splatpilot.datasets import get_dataset_adapter

    source_root = args.source_root or os.environ.get("KITSCENES_ROOT")
    if source_root is None and args.prepared_scene is None:
        parser.error("--source-root (raw KITScenes root) or KITSCENES_ROOT is required unless --prepared-scene is given")
    adapter = get_dataset_adapter(
        args.dataset,
        source_root=source_root,
        actor_annotations=args.actors,
        allow_no_actors=args.no_actors,
        prepared_scene=args.prepared_scene,
        seamseg_weights=args.seamseg_weights,
        seamseg_source=args.seamseg_source,
        settings=_preparation_settings(args, parser),
    )
    builder = SceneBuilder(
        dataset=adapter,
        backend=HugsimTrainingBackend(python_executable=args.python_executable),
        build_root=args.build_root,
        defaults_path=PHYSICAL_ROUTING_TRAINING_CONFIG if args.experimental_physical_actors else DEFAULT_TRAINING_CONFIG,
        gpu=args.gpu,
    )
    plan = builder.build(
        args.scene,
        dry_run=args.dry_run,
        force_stages=frozenset(args.force_stage),
        rebuild_asset=args.rebuild_asset,
        until=args.until,
    )
    print(plan.format())
    return 2 if plan.blocked else 0
