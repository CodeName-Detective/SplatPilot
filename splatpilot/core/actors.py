from __future__ import annotations

from typing import Mapping, TypeVar

Pose = TypeVar("Pose")


def resolve_actor_poses(
    recorded: Mapping[str, Pose],
    overrides: Mapping[str, Pose] | None,
    known_actor_ids: set[str],
) -> dict[str, Pose]:
    """Replace recorded poses with generic overrides without duplicating actors."""
    normalized = {str(actor_id): pose for actor_id, pose in (overrides or {}).items()}
    unknown = set(normalized) - known_actor_ids
    if unknown:
        raise ValueError(f"actor override references unknown actors: {sorted(unknown)}")
    result = {str(actor_id): pose for actor_id, pose in recorded.items()}
    result.update(normalized)
    return result
