from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from splatpilot.assets.loader import RendererAsset
from splatpilot.backends.hugsim.training.checkpoint import discover_checkpoints
from splatpilot.backends.hugsim.training.config import MILESTONES, build_training_config, save_training_config


class StageDecision(str, Enum):
    RUN = "run"
    RESUME = "resume"
    SKIP = "skip"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class BuildAction:
    stage: str
    decision: StageDecision
    reason: str


@dataclass(frozen=True)
class BuildPlan:
    dataset: str
    scene_id: str
    source_scene: Path
    build_dir: Path
    actions: tuple[BuildAction, ...]
    prepared_scene: Path | None = None

    @property
    def blocked(self) -> bool:
        return any(action.decision is StageDecision.BLOCKED for action in self.actions)

    def format(self) -> str:
        lines = [
            f"Build plan: {self.dataset}/{self.scene_id}",
            f"  source: {self.source_scene}",
            f"  prepared: {self.prepared_scene}",
            f"  output: {self.build_dir}",
        ]
        for action in self.actions:
            lines.append(f"  {action.stage:<10} {action.decision.value.upper():<7} {action.reason}")
        return "\n".join(lines)


@dataclass(frozen=True)
class BuildPaths:
    root: Path

    @property
    def ground(self) -> Path:
        return self.root / "checkpoints" / "ground"

    @property
    def world(self) -> Path:
        return self.root / "checkpoints" / "world"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def intermediate(self) -> Path:
        return self.root / "intermediate"

    @property
    def prepared(self) -> Path:
        return self.intermediate / "prepared_scene"

    @property
    def prepared_staging(self) -> Path:
        return self.intermediate / "prepared_scene.staging"

    @property
    def pca(self) -> Path:
        return self.intermediate / "ego" / "pca"

    @property
    def config(self) -> Path:
        return self.intermediate / "effective_config.yaml"

    @property
    def asset(self) -> Path:
        return self.root / "renderer_asset"


STAGE_ORDER = ("prepare", "pca", "ground", "world", "export")
FORCEABLE_STAGES = frozenset(STAGE_ORDER)


class SceneBuilder:
    def __init__(
        self,
        *,
        dataset,
        backend,
        build_root: str | Path,
        defaults_path: str | Path,
        gpu: str = "0",
    ) -> None:
        self.dataset = dataset
        self.backend = backend
        self.build_root = Path(build_root).expanduser().resolve()
        self.defaults_path = Path(defaults_path).expanduser().resolve()
        self.gpu = str(gpu)

    @property
    def semantic_device(self) -> str:
        """Torch device used for in-process preparation work (semantic extraction)."""
        first = self.gpu.split(",")[0].strip()
        return f"cuda:{first}" if first.isdigit() else first or "cuda:0"

    def paths_for(self, scene_id: str) -> BuildPaths:
        return BuildPaths(self.build_root / self.dataset.name / scene_id)

    @staticmethod
    def _valid_asset(path: Path, dataset: str, scene_id: str) -> tuple[bool, str]:
        if not path.exists():
            return False, "not present"
        try:
            asset = RendererAsset.load(path)
            if asset.manifest.dataset.name != dataset or asset.manifest.dataset.scene_id != scene_id:
                raise ValueError("asset dataset/scene identity mismatch")
            if asset.manifest.training.world_iteration != 30_000:
                raise ValueError("asset is not a 30K world export")
            if asset.manifest.training.ground_iteration != 30_000:
                raise ValueError("asset is not backed by corrected ground 30K")
        except Exception as exc:
            return False, str(exc)
        return True, "validated portable 30K renderer asset"

    PCA_PROVENANCE = "pca_provenance.json"

    @staticmethod
    def prepared_scene_generation(prepared: Path) -> str | None:
        """Generation id of the prepared scene PCA must have been generated from.

        Every PREPARE promotion writes a fresh ``generation_id`` into the
        preparation manifest (independent of the logical identity and of
        mtimes).  An externally prepared scene without a manifest gets a
        content fingerprint of its top-level files instead.
        """
        import hashlib

        from splatpilot.datasets.kitscenes.preprocessing import prepared_generation_id

        if not prepared.is_dir():
            return None
        generation = prepared_generation_id(prepared)
        if generation is not None:
            return generation
        listing = sorted(
            (path.name, path.stat().st_size, path.stat().st_mtime_ns)
            for path in prepared.iterdir() if path.is_file()
        )
        return "external-" + hashlib.sha256(json.dumps(listing).encode("utf-8")).hexdigest()

    def _pca_state(self, path: Path, prepared: Path) -> tuple[bool, str]:
        """PCA is valid only when its recorded preparation generation equals the current one."""
        try:
            self.dataset.validate_ego_assets(path)
        except Exception as exc:  # noqa: BLE001
            return False, f"PCA assets missing or invalid: {exc}"
        provenance_path = path / self.PCA_PROVENANCE
        if not provenance_path.is_file():
            return False, "PCA lacks preparation provenance"
        try:
            recorded = json.loads(provenance_path.read_text(encoding="utf-8")).get("prepare_generation_id")
        except (OSError, ValueError):
            return False, "PCA provenance unreadable"
        current = self.prepared_scene_generation(prepared)
        if current is None or recorded != current:
            return False, "PCA was generated from a different preparation generation"
        return True, "validated rank-16 PCA matches the current preparation generation"

    def _write_pca_provenance(self, path: Path, prepared: Path, scene_id: str) -> None:
        """Portable PCA provenance: logical identifiers only, never filesystem paths.

        The PCA directory is copied into ``renderer_asset/ego/pca`` by the
        packager, so nothing machine-specific may be written here.
        """
        import hashlib

        manifest = prepared / "preparation_manifest.json"
        identity = None
        if manifest.is_file():
            try:
                identity = json.loads(manifest.read_text(encoding="utf-8")).get("identity")
            except (OSError, ValueError):
                identity = None
        frame_range = None
        if identity:
            frame_range = [identity.get("frame_start"), identity.get("frame_end")]
        masks = self.dataset.canonical_ego_masks()
        payload = {
            "dataset": self.dataset.name,
            "scene_id": scene_id,
            "frame_range": frame_range,
            "prepare_generation_id": self.prepared_scene_generation(prepared),
            "preparation_identity_sha256": (
                hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest() if identity else None
            ),
            "pca": {"rank": 16, "color_order": "BGR"},
            "ego_masks": {
                camera: (hashlib.sha256(Path(mask_path).read_bytes()).hexdigest() if Path(mask_path).is_file() else None)
                for camera, mask_path in sorted(masks.items())
            },
        }
        descriptor, temporary = tempfile.mkstemp(prefix=".pca_provenance.", dir=path)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
            os.replace(temporary, path / self.PCA_PROVENANCE)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def _checkpoint_state(self, paths: BuildPaths):
        ground = discover_checkpoints(paths.ground, "ground", MILESTONES)
        world = discover_checkpoints(paths.world, "world", MILESTONES)
        return ground, world

    def plan(
        self,
        scene_id: str,
        *,
        force_stages: frozenset[str] = frozenset(),
        rebuild_asset: bool = False,
    ) -> BuildPlan:
        unknown = force_stages - FORCEABLE_STAGES
        if unknown:
            raise ValueError(f"unknown force stages: {sorted(unknown)}")
        source = self.dataset.resolve_scene(scene_id).resolve()
        self.dataset.validate_scene(scene_id)
        self.dataset.canonical_ego_masks()
        self.dataset.canonical_ego_training_masks()
        paths = self.paths_for(scene_id)
        asset_valid, asset_reason = self._valid_asset(paths.asset, self.dataset.name, scene_id)
        ground, world = self._checkpoint_state(paths)
        preparation = self.dataset.preparation_status(scene_id, paths.prepared, paths.prepared_staging)
        prepared = Path(preparation.prepared)
        actions: list[BuildAction] = [
            self._prepare_action(preparation, paths, force_stages, ground, world, asset_valid)
        ]

        if asset_valid and not rebuild_asset and not force_stages:
            actions.extend((
                BuildAction("pca", StageDecision.SKIP, "valid terminal renderer asset already contains PCA assets"),
                BuildAction("ground", StageDecision.SKIP, "valid terminal renderer asset; no training requested"),
                BuildAction("world", StageDecision.SKIP, "valid terminal renderer asset; no training requested"),
                BuildAction("export", StageDecision.SKIP, asset_reason),
            ))
            return BuildPlan(self.dataset.name, scene_id, source, paths.root, tuple(actions), prepared)

        # PCA derives from the prepared images: it is valid only when its recorded preparation
        # digest matches the current prepared scene, and (re)preparing always regenerates it.
        prepare_pending = actions[0].decision in (StageDecision.RUN, StageDecision.RESUME)
        pca_ok, pca_reason = self._pca_state(paths.pca, prepared)
        if prepare_pending:
            actions.append(BuildAction("pca", StageDecision.RUN, "regenerate rank-16 scene PCA from the new preparation"))
        elif not pca_ok or "pca" in force_stages:
            actions.append(BuildAction("pca", StageDecision.RUN, f"generate validated rank-16 scene PCA ({pca_reason})"))
        else:
            actions.append(BuildAction("pca", StageDecision.SKIP, pca_reason))

        invalid_ground = [item for item in ground if not item.valid]
        invalid_world = [item for item in world if not item.valid]
        if invalid_ground:
            actions.append(BuildAction("ground", StageDecision.BLOCKED, f"invalid checkpoint exists: {invalid_ground[0].path}"))
        else:
            ground_30 = next((item for item in ground if item.iteration == 30_000 and item.valid), None)
            if ground_30 and "ground" in force_stages:
                actions.append(BuildAction("ground", StageDecision.BLOCKED, "force would overwrite a valid ground 30K checkpoint"))
            elif ground_30:
                actions.append(BuildAction("ground", StageDecision.SKIP, "validated independent ground 30K checkpoint exists"))
            else:
                actions.append(BuildAction("ground", StageDecision.RUN, "train corrected ego-masked ground to 30K"))

        if invalid_world:
            actions.append(BuildAction("world", StageDecision.BLOCKED, f"invalid checkpoint exists: {invalid_world[0].path}"))
        else:
            latest = max((item for item in world if item.valid), key=lambda item: item.iteration, default=None)
            if latest and latest.iteration == 30_000 and "world" in force_stages:
                actions.append(BuildAction("world", StageDecision.BLOCKED, "force would overwrite a valid world 30K checkpoint"))
            elif latest and latest.iteration == 30_000:
                actions.append(BuildAction("world", StageDecision.SKIP, "validated full world 30K checkpoint exists"))
            elif latest:
                actions.append(BuildAction("world", StageDecision.RESUME, f"resume full state at {latest.iteration}; next iteration is {latest.iteration + 1}"))
            else:
                actions.append(BuildAction("world", StageDecision.RUN, "train HUGSIM+EMD world with full checkpoints at 7K/15K/30K"))

        if paths.asset.exists() and not asset_valid and not rebuild_asset:
            actions.append(BuildAction("export", StageDecision.BLOCKED, f"existing renderer asset is invalid: {asset_reason}; use --rebuild-asset"))
        elif asset_valid and "export" in force_stages and not rebuild_asset:
            actions.append(BuildAction("export", StageDecision.BLOCKED, "use --rebuild-asset to explicitly replace a valid asset"))
        elif asset_valid and not rebuild_asset:
            actions.append(BuildAction("export", StageDecision.SKIP, asset_reason))
        else:
            actions.append(BuildAction("export", StageDecision.RUN, "export world 30K and validate portable renderer asset"))
        return BuildPlan(self.dataset.name, scene_id, source, paths.root, tuple(actions), prepared)

    @staticmethod
    def _prepare_action(preparation, paths: BuildPaths, force_stages, ground, world, asset_valid: bool) -> BuildAction:
        """Decide the PREPARE stage from the read-only preparation status.

        no preparation        -> RUN
        valid preparation     -> SKIP
        incomplete staging    -> RESUME (finish missing products in staging)
        invalid promoted      -> BLOCKED until --force-stage prepare
        --force-stage prepare -> RUN in isolated staging, unless downstream
                                 checkpoints/assets already depend on it
        """
        force = "prepare" in force_stages
        state = preparation.state
        downstream = [item for item in ground + world if item.valid]
        if force:
            if Path(preparation.prepared) != paths.prepared:
                return BuildAction("prepare", StageDecision.BLOCKED, "cannot force-rebuild an external prepared scene")
            if downstream or asset_valid:
                return BuildAction(
                    "prepare", StageDecision.BLOCKED,
                    "force would invalidate existing ground/world checkpoints or renderer asset; use a new build root",
                )
            return BuildAction("prepare", StageDecision.RUN, "rebuild preparation in isolated staging and replace")
        if state == "complete":
            return BuildAction("prepare", StageDecision.SKIP, f"valid prepared scene: {preparation.detail}")
        if state == "staging":
            return BuildAction("prepare", StageDecision.RESUME, preparation.detail)
        if state == "invalid":
            return BuildAction(
                "prepare", StageDecision.BLOCKED,
                f"prepared scene is invalid: {preparation.detail}; use --force-stage prepare",
            )
        return BuildAction("prepare", StageDecision.RUN, "convert raw source into the training-ready scene")

    def _config(self, source: Path, paths: BuildPaths):
        training_masks = self.dataset.canonical_ego_training_masks()
        mask_dirs = {path.parent.resolve() for path in training_masks.values()}
        if len(mask_dirs) != 1:
            raise RuntimeError("KITScenes training masks must share one plugin directory")
        return build_training_config(
            self.defaults_path,
            source_path=source,
            model_path=paths.intermediate / "world",
            training_mask_dir=next(iter(mask_dirs)),
        )

    def build(
        self,
        scene_id: str,
        *,
        dry_run: bool = False,
        force_stages: frozenset[str] = frozenset(),
        rebuild_asset: bool = False,
        until: str | None = None,
    ) -> BuildPlan:
        """Execute the plan; ``until`` stops after that stage (inclusive) without touching later ones."""
        if until is not None and until not in STAGE_ORDER:
            raise ValueError(f"unknown stage for until: {until!r}; expected one of {STAGE_ORDER}")
        plan = self.plan(scene_id, force_stages=force_stages, rebuild_asset=rebuild_asset)
        if until is not None:
            limit = STAGE_ORDER.index(until)
            plan = BuildPlan(
                plan.dataset, plan.scene_id, plan.source_scene, plan.build_dir,
                tuple(
                    action if STAGE_ORDER.index(action.stage) <= limit
                    else BuildAction(action.stage, StageDecision.SKIP, f"not requested (--until {until})")
                    for action in plan.actions
                ),
                plan.prepared_scene,
            )
        if dry_run:
            return plan
        if plan.blocked:
            raise RuntimeError(plan.format())
        paths = self.paths_for(scene_id)
        for directory in (paths.ground, paths.world, paths.logs, paths.intermediate):
            directory.mkdir(parents=True, exist_ok=True)
        decisions = {action.stage: action.decision for action in plan.actions}
        prepared = plan.prepared_scene if plan.prepared_scene is not None else paths.prepared
        if decisions["prepare"] in (StageDecision.RUN, StageDecision.RESUME):
            result = self.dataset.prepare_scene(
                scene_id, paths.prepared, paths.prepared_staging,
                device=self.semantic_device, replace_existing="prepare" in force_stages,
            )
            prepared = Path(result.source_path)
        needs_prepared = any(
            decisions[stage] in (StageDecision.RUN, StageDecision.RESUME)
            for stage in ("pca", "ground", "world", "export")
        )
        if needs_prepared:
            self.dataset.validate_prepared_scene(prepared)
            cfg = self._config(prepared, paths)
            save_training_config(cfg, paths.config)
        if decisions["pca"] is StageDecision.RUN:
            self.dataset.build_ego_assets(prepared, paths.pca)
            self._write_pca_provenance(paths.pca, prepared, scene_id)
        if decisions["ground"] is StageDecision.RUN:
            self.backend.train_ground(
                cfg, intermediate=paths.intermediate, checkpoints=paths.ground, logs=paths.logs, gpu=self.gpu
            )
        ground_30 = paths.ground / "ground_chkpnt30000.pth"
        if decisions["world"] in (StageDecision.RUN, StageDecision.RESUME):
            candidates = [item for item in discover_checkpoints(paths.world, "world", MILESTONES) if item.valid]
            resume = max(candidates, key=lambda item: item.iteration).path if candidates else None
            self.backend.train_world(
                cfg,
                ground_checkpoint=ground_30,
                resume_checkpoint=resume,
                intermediate=paths.intermediate,
                checkpoints=paths.world,
                logs=paths.logs,
                gpu=self.gpu,
            )
        if decisions["export"] is StageDecision.RUN:
            self.backend.export_asset(
                checkpoint=paths.world / "checkpoint_30000.pth",
                cfg_path=paths.config,
                source_scene=prepared,
                pca_assets=paths.pca,
                asset_path=paths.asset,
                scene_id=scene_id,
                rebuild=rebuild_asset,
            )
            RendererAsset.load(paths.asset)
            from splatpilot.assets.package import scan_asset_for_paths

            leaks = scan_asset_for_paths(paths.asset, [self.build_root, plan.source_scene, prepared, Path.home()])
            if leaks:
                raise RuntimeError(f"renderer asset contains machine-specific paths: {leaks[:5]}")
        self._write_state(plan, paths)
        return self.plan(scene_id)

    @staticmethod
    def _write_state(plan: BuildPlan, paths: BuildPaths) -> None:
        paths.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": plan.dataset,
            "scene_id": plan.scene_id,
            "source_scene": str(plan.source_scene),
            "prepared_scene": str(plan.prepared_scene),
            "actions": [{**asdict(action), "decision": action.decision.value} for action in plan.actions],
        }
        descriptor, temporary = tempfile.mkstemp(prefix=".build_state.", dir=paths.root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, paths.root / "build_state.json")
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
