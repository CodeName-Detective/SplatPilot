from typing import Protocol

from splatpilot.core.types import RenderRequest, RenderResult


class RendererBackend(Protocol):
    def render(self, request: RenderRequest) -> RenderResult: ...


class WorldRenderer:
    def __init__(self, backend: RendererBackend) -> None:
        self.backend = backend

    @classmethod
    def from_asset(cls, asset, *, device: str = "cuda") -> "WorldRenderer":
        if asset.manifest.backend.name == "hugsim_emd":
            from splatpilot.backends.hugsim import HUGSIMRenderer
            return cls(HUGSIMRenderer(asset, device=device))
        raise ValueError(f"unsupported renderer backend: {asset.manifest.backend.name}")

    def render(self, request: RenderRequest) -> RenderResult:
        return self.backend.render(request)
