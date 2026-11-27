from pathlib import Path
from typing import Mapping, Protocol

from splatpilot.core.types import PreparedScene


class PreparationState(Protocol):
    """Result of a read-only preparation check (see ``PreparationStatus``)."""

    state: str
    prepared: Path
    staging: Path
    detail: str

    @property
    def complete(self) -> bool: ...


class DatasetAdapter(Protocol):
    name: str

    def resolve_scene(self, scene_id: str) -> Path:
        """Return the raw source directory for ``scene_id``."""

    def validate_scene(self, scene_id: str) -> None:
        """Raise when the raw inputs required to prepare ``scene_id`` are missing."""

    def preparation_status(self, scene_id: str, prepared: Path, staging: Path) -> PreparationState: ...

    def prepare_scene(
        self, scene_id: str, prepared: Path, staging: Path, *, device: str, replace_existing: bool
    ) -> PreparedScene:
        """Build (or resume) the training-ready scene under ``prepared``."""

    def validate_prepared_scene(self, scene_path: Path) -> None: ...
    def canonical_ego_masks(self) -> Mapping[str, Path]: ...
    def canonical_ego_training_masks(self) -> Mapping[str, Path]: ...
    def build_ego_assets(self, scene_path: Path, output_path: Path) -> Path: ...
    def validate_ego_assets(self, output_path: Path) -> None: ...
