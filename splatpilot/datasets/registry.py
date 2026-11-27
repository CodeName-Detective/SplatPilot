from typing import Any, Callable

_ADAPTERS: dict[str, Callable[..., Any]] = {}


def register_dataset(name: str, factory: Callable[..., Any]) -> None:
    key = name.strip().lower()
    if not key:
        raise ValueError("Dataset name must not be empty")
    _ADAPTERS[key] = factory


def get_dataset_adapter(name: str, **kwargs: Any) -> Any:
    key = name.strip().lower()
    try:
        factory = _ADAPTERS[key]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset adapter: {name!r}") from exc
    return factory(**kwargs)


# Built-in plugins are registered on package import. Optional third-party
# plugins can call register_dataset themselves.
from .kitscenes import KITScenesAdapter

register_dataset("kitscenes", KITScenesAdapter)
