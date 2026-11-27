"""Browser driving client: scene catalog, a GPU drive session and the FastAPI server around them.

Everything here is a runtime client of the unchanged ``WorldRenderer`` API, in the same
way as the OpenCV ``drive`` command: vehicle kinematics, scene clock and camera rig come
from ``splatpilot.interactive`` / ``splatpilot.runtime``; the web layer only adds
asset discovery, keyboard-state handling, JPEG streaming and the HTTP/WebSocket surface.
"""

from .catalog import CatalogEntry, default_asset_roots, discover_assets
from .session import DriveSession, StreamFrame, command_from_keys

__all__ = [
    "CatalogEntry", "DriveSession", "StreamFrame", "command_from_keys",
    "default_asset_roots", "discover_assets",
]
