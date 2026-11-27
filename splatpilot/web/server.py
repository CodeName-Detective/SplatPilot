"""FastAPI application: scene catalog, one GPU drive session, control endpoints and the frame WebSocket.

Endpoints:

    GET  /                          browser client
    GET  /api/scenes                discovered renderer assets (and manifests that failed to load)
    POST /api/scenes/{id}/load      load a scene (replaces the current session; asset loading runs in the background)
    GET  /api/session               current session state and last telemetry
    POST /api/session/control       {keys, paused, reset, speed_scale, view, cameras, jpeg_quality}
    POST /api/session/unload        free the GPU
    WS   /ws                        server -> one binary message per frame (see ``pack_frame``) and text JSON
                                    state/error messages; client -> control JSON

One scene is resident at a time: load/unload are serialized by a lifecycle lock and every
replacement bumps a *generation* counter.  Each WebSocket (and the REST control endpoint)
is a *connection* with its own pressed-key set; the manager applies the union of all
connections' keys to the session, so a connection that disconnects only releases its own
keys.  Controls and frames are bound to the generation a socket observed: a control sent
for a replaced scene is ignored (the client re-sends its key set every 500 ms) and a frame
of a replaced session is never forwarded after the socket has been told about the
replacement: every frame travels as ONE binary message that carries its generation, the
generation is re-checked immediately before that single send, and the rebind state message
for the new generation is sent by the same coroutine afterwards, so on any socket no frame
of an old generation can follow the state message that announces the new one.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import struct
import threading
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .catalog import CatalogEntry, default_asset_roots, discover_assets
from .session import DriveSession, MAX_QUALITY, MAX_SPEED_SCALE, MIN_QUALITY, MIN_SPEED_SCALE, VALID_KEYS

STATIC_DIR = Path(__file__).resolve().parent / "static"
END_POLICIES = ("clamp", "loop", "stop")
REST_CONNECTION = "rest"
FRAME_HEADER_STRUCT = struct.Struct(">I")  # big-endian length of the UTF-8 JSON header that precedes the JPEG


def pack_frame(generation: int, telemetry: Mapping[str, object], jpeg: bytes) -> bytes:
    """One binary WebSocket message: 4-byte header length, JSON header ``{type, generation, telemetry}``, JPEG bytes."""
    header = json.dumps({"type": "frame", "generation": int(generation), "telemetry": dict(telemetry)}).encode("utf-8")
    return FRAME_HEADER_STRUCT.pack(len(header)) + header + jpeg


def unpack_frame(message: bytes) -> tuple[dict[str, object], bytes]:
    """Inverse of ``pack_frame`` (used by tests and scripted clients)."""
    (length,) = FRAME_HEADER_STRUCT.unpack_from(message, 0)
    start = FRAME_HEADER_STRUCT.size
    header = json.loads(message[start:start + length].decode("utf-8"))
    return header, message[start + length:]


def model_payload(model: Any, *, exclude_none: bool = True) -> dict[str, Any]:
    """Pydantic v2 (``model_dump``) and v1 (``dict``) compatible serialization of a request model."""
    if hasattr(model, "model_dump"):
        return model.model_dump(exclude_none=exclude_none)
    return model.dict(exclude_none=exclude_none)


class LoadRequest(BaseModel):
    end_policy: str = "loop"
    view: str | None = None
    cameras: list[str] | None = None    # camera selection for the custom view (main camera + strip of the rest)


class ControlRequest(BaseModel):
    keys: list[str] | None = None
    paused: bool | None = None
    reset: bool = False
    speed_scale: float | None = Field(default=None, ge=MIN_SPEED_SCALE, le=MAX_SPEED_SCALE)
    view: str | None = None
    cameras: list[str] | None = None
    jpeg_quality: int | None = Field(default=None, ge=MIN_QUALITY, le=MAX_QUALITY)


class SessionManager:
    """Catalog plus the single resident ``DriveSession``; thread-safe for the HTTP and WebSocket handlers.

    ``_lifecycle`` serializes whole load/unload operations (close the old session, start the new one,
    install it); ``_state`` guards the resident session, the generation counter and the per-connection
    key sets.  Lock order is lifecycle -> state -> session; sessions never call back into the manager.
    """

    def __init__(
        self,
        roots: Sequence[str | Path],
        *,
        device: str = "cuda",
        session_factory: Callable[..., Any] = DriveSession,
        default_view: str = "front_camera",
        jpeg_quality: int = 85,
    ) -> None:
        self.roots = [Path(root) for root in roots]
        self.device = device
        self.session_factory = session_factory
        self.default_view = default_view
        self.jpeg_quality = jpeg_quality
        self._session: Any | None = None
        self._generation = 0
        self._connection_keys: dict[str, frozenset[str]] = {}
        self._lifecycle = threading.Lock()
        self._state = threading.Lock()
        self._entries: dict[str, CatalogEntry] = {}

    # ------------------------------------------------------------------ catalog
    def scenes(self) -> dict[str, object]:
        entries, problems = discover_assets(self.roots)
        with self._state:
            self._entries = {entry.id: entry for entry in entries}
        return {
            "roots": [str(root) for root in self.roots],
            "scenes": [entry.to_dict() for entry in entries],
            "problems": problems,
        }

    def _entry(self, scene_id: str) -> CatalogEntry:
        with self._state:
            entry = self._entries.get(scene_id)
        if entry is None:
            self.scenes()
            with self._state:
                entry = self._entries.get(scene_id)
        if entry is None:
            raise KeyError(scene_id)
        return entry

    # ---------------------------------------------------------------- lifecycle
    @property
    def session(self) -> Any | None:
        with self._state:
            return self._session

    @property
    def generation(self) -> int:
        with self._state:
            return self._generation

    def current(self) -> tuple[Any | None, int]:
        with self._state:
            return self._session, self._generation

    def _detach(self) -> Any | None:
        """Take the resident session out of service (new generation, keys forgotten); caller holds ``_lifecycle``."""
        with self._state:
            previous, self._session = self._session, None
            self._generation += 1
            self._connection_keys.clear()
        return previous

    def load(self, scene_id: str, *, end_policy: str = "loop", view: str | None = None,
             cameras: Sequence[str] | None = None) -> dict[str, object]:
        if end_policy not in END_POLICIES:
            raise ValueError(f"end_policy must be one of {END_POLICIES}")
        if cameras is not None and len(cameras) == 0:
            raise ValueError("select at least one camera")
        entry = self._entry(scene_id)
        extra = {"cameras": [str(name) for name in cameras]} if cameras else {}
        with self._lifecycle:
            previous = self._detach()
            if previous is not None:
                previous.close()
            session = self.session_factory(
                entry.path, device=self.device, end_policy=end_policy,
                view=view or self.default_view, jpeg_quality=self.jpeg_quality, **extra,
            )
            try:
                session.start()
            except BaseException:
                session.close()
                raise
            with self._state:
                self._session = session
        return self.state()

    def unload(self) -> dict[str, object]:
        with self._lifecycle:
            previous = self._detach()
            if previous is not None:
                previous.close()
        return self.state()

    # ----------------------------------------------------------------- controls
    def _apply_union_locked(self) -> None:
        union: set[str] = set()
        for keys in self._connection_keys.values():
            union.update(keys)
        if self._session is not None:
            self._session.set_keys(union)

    def set_connection_keys(self, connection: str, keys: Sequence[str], generation: int | None = None) -> bool:
        """Record ``connection``'s pressed keys; returns False when the session generation no longer matches."""
        pressed = frozenset(str(key).lower() for key in keys) & VALID_KEYS
        with self._state:
            if generation is not None and generation != self._generation:
                return False
            if self._session is None:
                return False
            self._connection_keys[connection] = pressed
            self._apply_union_locked()
            return True

    def drop_connection(self, connection: str) -> None:
        """Release the keys held by a disconnected connection; other connections keep theirs."""
        with self._state:
            if self._connection_keys.pop(connection, None) is not None:
                self._apply_union_locked()

    def apply_control(self, control: Mapping[str, object], *, connection: str = REST_CONNECTION, generation: int | None = None) -> bool:
        """Apply one control message from ``connection``; False when it targets a stale generation.

        Raises ``LookupError`` without a session and ``ValueError`` for rejected values (unknown view).
        """
        with self._state:
            session = self._session
            current = self._generation
        if session is None:
            raise LookupError("no scene is loaded")
        if generation is not None and generation != current:
            return False
        if control.get("keys") is not None:
            if not self.set_connection_keys(connection, control["keys"], generation=current):  # type: ignore[arg-type]
                return False
        remaining = {name: value for name, value in control.items() if name != "keys"}
        if remaining:
            session.apply(remaining)
        return True

    def connection_keys(self) -> dict[str, list[str]]:
        with self._state:
            return {name: sorted(keys) for name, keys in self._connection_keys.items()}

    # -------------------------------------------------------------------- state
    def state(self) -> dict[str, object]:
        session, generation = self.current()
        return {"generation": generation, "session": None if session is None else session.state()}


def create_app(
    roots: Sequence[str | Path] | None = None,
    *,
    device: str = "cuda",
    session_factory: Callable[..., Any] = DriveSession,
    jpeg_quality: int = 85,
    default_view: str = "front_camera",
) -> FastAPI:
    manager = SessionManager(
        roots if roots is not None else default_asset_roots(),
        device=device, session_factory=session_factory, jpeg_quality=jpeg_quality, default_view=default_view,
    )
    connection_ids = itertools.count(1)

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        manager.unload()

    app = FastAPI(title="SplatPilot Interactive Driving Simulator", lifespan=lifespan)
    app.state.manager = manager
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/scenes")
    async def scenes() -> dict[str, object]:
        return await asyncio.to_thread(manager.scenes)

    @app.post("/api/scenes/{scene_id}/load")
    async def load(scene_id: str, request: LoadRequest | None = None) -> dict[str, object]:
        request = request or LoadRequest()
        try:
            return await asyncio.to_thread(manager.load, scene_id, end_policy=request.end_policy, view=request.view, cameras=request.cameras)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown scene {scene_id!r}") from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

    @app.get("/api/session")
    async def session_state() -> dict[str, object]:
        return manager.state()

    @app.post("/api/session/control")
    async def control(request: ControlRequest) -> dict[str, object]:
        try:
            manager.apply_control(model_payload(request), connection=REST_CONNECTION)
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None
        return manager.state()

    @app.post("/api/session/unload")
    async def unload() -> dict[str, object]:
        return await asyncio.to_thread(manager.unload)

    @app.websocket("/ws")
    async def stream(websocket: WebSocket) -> None:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        connection = f"ws-{next(connection_ids)}"
        bound = {"generation": -1}  # the session generation this socket currently streams and controls

        async def receive_controls() -> None:
            while True:
                message = await websocket.receive_text()
                try:
                    payload = json.loads(message)
                except json.JSONDecodeError:
                    continue
                if not isinstance(payload, Mapping):
                    continue
                try:
                    manager.apply_control(payload, connection=connection, generation=bound["generation"])
                except LookupError:
                    continue  # nothing loaded; the client re-sends its keys once a scene appears
                except ValueError as exc:
                    await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))

        receiver = asyncio.ensure_future(receive_controls())
        last_id = 0
        try:
            while not receiver.done():
                session, generation = manager.current()
                if generation != bound["generation"]:
                    bound["generation"] = generation
                    last_id = 0
                    await websocket.send_text(json.dumps({
                        "type": "state", "generation": generation,
                        "session": None if session is None else session.state(),
                    }))
                if session is None:
                    await asyncio.sleep(0.5)
                    continue
                frame = await loop.run_in_executor(None, session.wait_for_frame, last_id, 0.5)
                if frame is None:
                    if manager.generation == generation:
                        await websocket.send_text(json.dumps({"type": "state", "generation": generation, "session": session.state()}))
                    continue
                last_id = frame.frame_id
                message = pack_frame(generation, frame.telemetry, frame.jpeg)
                if manager.generation != generation:
                    continue  # replaced or unloaded while waiting: drop the frame; the next iteration announces the new generation
                await websocket.send_bytes(message)  # header and JPEG leave together, so pairing cannot break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            receiver.cancel()
            with contextlib.suppress(BaseException):
                await receiver
            manager.drop_connection(connection)

    return app


def run_server(
    roots: Sequence[str | Path] | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    device: str = "cuda",
    jpeg_quality: int = 85,
    default_view: str = "front_camera",
    log_level: str = "info",
) -> None:
    import uvicorn

    app = create_app(roots, device=device, jpeg_quality=jpeg_quality, default_view=default_view)
    print(f"SplatPilot Interactive Driving Simulator: http://{host}:{port}/  (asset roots: {[str(r) for r in app.state.manager.roots]})")
    uvicorn.run(app, host=host, port=port, log_level=log_level)
