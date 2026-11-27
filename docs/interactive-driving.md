# Interactive driving

SplatPilot has two interactive clients of the same renderer API:

- **SplatPilot Interactive Driving Simulator** (`splatpilot web`): a browser
  application with a scene dropdown, WASD driving, camera views and telemetry.
  Recommended, and it works on a remote GPU server through an SSH tunnel.
- **Desktop client** (`splatpilot drive`): an OpenCV window on a machine with a
  display, plus a deterministic headless mode for recordings and benchmarks.

Both drive a planar kinematic vehicle model. Each camera is placed rigidly on
the vehicle through the packaged camera rig. The recorded dynamic actors keep
replaying their trajectories on the scene clock, while you move the ego vehicle
freely. Nothing is simulated physically: there is no collision with scenery or
actors.

## Browser simulator

### Start the server

```bash
splatpilot web --gpu 0 --port 8765 --view cockpit
# equivalent: python scripts/web_drive.py --gpu 0 --port 8765 --view cockpit
```

| Option | Default | Meaning |
|---|---|---|
| `--gpu N` | (current device) | sets `CUDA_VISIBLE_DEVICES` before the renderer loads |
| `--asset-root DIR` | see below | extra directory scanned for renderer assets (repeatable) |
| `--host` | `127.0.0.1` | bind address; keep it local and use an SSH tunnel for remote access |
| `--port` | `8765` | HTTP / WebSocket port |
| `--view` | `front_camera` | initial view: a camera name, `cockpit` or `surround` |
| `--jpeg-quality` | `85` | stream quality |

Assets are discovered under `./RENDERER_BUILDS`, the repository's
`RENDERER_BUILDS`, every directory in `$SPLATPILOT_ASSET_ROOTS` and every
`--asset-root` (see [scene-assets.md](scene-assets.md)). Without the `web` extra
the command stops with the install instruction.

### Open it

On the same machine, browse to <http://127.0.0.1:8765/>. For a remote GPU
server, forward the port from your computer first:

```bash
ssh -N -L 8765:127.0.0.1:8765 <user>@<gpu-server>
```

### Use it

1. **Choose a scene** in the dropdown (`scene_id — dataset, N actors, world 30000`),
   choose what happens at the end of the recording (`loop` repeats the recorded
   actors, `clamp` freezes them at the last time, `stop` also stops the clock),
   and press **Load**. Loading takes a few seconds. Press Load once: a second
   click restarts the load.
2. The first frame appears and the status reads **ready**. The scene waits, so
   you can pick a camera view first.
3. **Drive**: `W` accelerate, `S` brake / reverse, `A` / `D` steer (arrow keys
   work too). The scene clock starts with the first driving key.
4. **Views**: `1`–`6` select one camera, `9` **Front + strip** (front camera
   full size with the other five as a strip below), `0` **All six** (2×3 grid).
5. **Simulation**: `Space` pause / resume. `R` / **Reset to start** returns to the
   recorded start pose and time and waits for a key again. **Reset all** unloads
   the scene and restores the default settings. Sliders set the top speed
   (default 54 km/h) and the JPEG quality.
6. **Telemetry**: render FPS (renderer only), stream FPS (what the browser
   receives), speed, scene time and state in the overlay. Position, yaw, input,
   render and encode latency, JPEG size, GPU memory and frame id are in the side panel.

Keys are sent as a set of pressed keys and cleared when the page loses focus or
the connection drops, so the vehicle never keeps driving on its own. One scene is
resident at a time. Loading another scene replaces it, and **Unload** frees the GPU.

### Rendering cost

Every camera view is one Gaussian rasterization. The cost grows with the number
of dynamic actors, because each actor is a separate model evaluated every frame.

| View | Rasterizations per frame |
|---|---|
| single camera | 1 |
| Front + strip | 1 for the front camera every frame, the five strip cameras every third frame (≈2.7 on average) |
| All six | 6 |

See the README for measured frame rates.

### HTTP / WebSocket interface

The page is a thin client of a small API that other programs can use too:

- `GET /api/scenes`: discovered assets.
- `POST /api/scenes/{scene_id}/load` with `{"end_policy": "loop", "view": "cockpit"}`.
- `GET /api/session`: session state.
- `POST /api/session/control` with any of `keys`, `paused`, `reset`, `speed_scale`, `view`, `jpeg_quality`, `cameras`.
- `POST /api/session/unload`.
- `WS /ws`: the server pushes one binary message per rendered frame, containing a
  4-byte big-endian header length, a UTF-8 JSON header
  `{"type": "frame", "generation": g, "telemetry": {...}}` and the JPEG bytes
  (`splatpilot.web.server.unpack_frame` decodes it). Text messages are
  `{"type": "state", ...}` and `{"type": "error", ...}`. The client may send the
  same control JSON as the REST endpoint.

`cameras` selects a custom set for the `custom` view: the main camera plus a
strip of the others. The page does not expose it.

## Desktop client

```bash
splatpilot drive --asset RENDERER_BUILDS/kitscenes/<scene_id>/renderer_asset --view front
splatpilot drive --asset <renderer_asset> --view surround
```

Controls: `W` / `S` accelerate / reverse, `A` / `D` steer, `R` reset to the
recorded initial pose, `Q` or `Esc` quit.

Headless, deterministic recording (scripted keys, fixed time step):

```bash
splatpilot drive --asset <renderer_asset> --headless \
  --script "w:20,wa:15,w:10,wd:15,w:10,s:10" --record drive.mp4 --screenshot last.png
```

`--end-policy clamp|loop|stop` controls the end of the recorded timeline
(default `clamp`). Recorded actor poses between frames are interpolated, with
linear translation and quaternion slerp for rotation.

## How far can you drive away from the recorded path?

The reconstruction is accurate along the recorded trajectory and degrades as
the camera moves away from it. The [lateral-shift evaluation](lateral-shift-evaluation.md)
gives per-scene ranges. In short, ±1.5 m (half a lane) is acceptable at every
sampled time in 13 of 20 daylight scenes, open multi-lane layouts tolerate
3–6 m, and dense streets break at 0.5–1 m. Beyond that, expect smeared
near-field ground, floaters, and views from inside parked cars or trees, because
there is no collision handling.
