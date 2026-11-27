"""Lateral-shift robustness of a renderer asset: how far can the ego vehicle leave its recorded path sideways?

There is no ground-truth image for a camera that never drove the shifted path, so this evaluation does NOT report PSNR,
SSIM or LPIPS for shifted viewpoints.  Each shifted render is compared with diagnostics that need no reference image:

``warp_psnr``
    Self-consistency with the on-path render.  Every on-path pixel is lifted to 3D with the on-path rendered depth, moved
    into the shifted camera and compared with the shifted render there, only where the point is still visible (depth
    agreement within 10 %).  Floaters, smears and wrong geometry lower it.  It is a consistency measure between two
    renders, not an accuracy measure against reality.
``sharpness_rel``
    Laplacian variance of the shifted render relative to the on-path render at the same timestamp and camera.  Below
    ~0.6 the image is smeared, above ~1.3 it is dominated by floaters / speckle.
``holes``
    Fraction of pixels whose accumulated Gaussian opacity is below 0.5 (nothing reconstructed there).
``depth_err`` (optional, needs the scene's static LiDAR point cloud)
    Median relative error of the rendered expected depth against the static LiDAR cloud projected into the same camera
    (occlusion-aware nearest-wins splat, recorded actor boxes masked).  A geometric reference, not an appearance one.

Acceptance rule (fixed before the published results were reviewed; thresholds set by eye on two calibration scenes):
a render is *acceptable* when ``warp_psnr >= 24 dB``, ``holes <= 1 %``, ``0.6 <= sharpness_rel <= 1.3`` and, where the
LiDAR reference is trustworthy at that timestamp (on-path depth error <= 10 %), ``depth_err <= max(10 %, 2 x on-path)``.
The usable limit on one side is the largest probed shift for which that shift and every smaller one are acceptable:
*strict* = at every sampled timestamp, *typical* = median over timestamps of the per-timestamp limit.

Coordinate convention (``CameraRig`` vehicle frame): +X right, +Y down, +Z forward.  A lateral shift ``d`` translates
the recorded ego pose by ``d`` metres along its own +X axis (``d > 0`` = right, ``d < 0`` = left); camera orientations
and the scene time are unchanged, and the recorded actor poses at that time are used.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

CAMERAS = ("front_camera", "front_left_camera", "front_right_camera", "left_camera", "right_camera", "back_camera")
DEFAULT_OFFSETS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)


@dataclass(frozen=True)
class Acceptance:
    warp_psnr_min: float = 24.0
    holes_max: float = 0.01
    sharpness_range: tuple[float, float] = (0.6, 1.3)
    depth_abs_max: float = 0.10
    depth_ratio_max: float = 2.0
    depth_trust_max: float = 0.10   # use the LiDAR criterion only when the on-path depth error is at most this

    def acceptable(self, row: dict, on_path_depth_err: float | None) -> bool:
        ok = (row["warp_psnr"] >= self.warp_psnr_min and row["holes"] <= self.holes_max
              and self.sharpness_range[0] <= row["sharpness_rel"] <= self.sharpness_range[1])
        if ok and row.get("depth_err") is not None and on_path_depth_err is not None and on_path_depth_err <= self.depth_trust_max:
            ok = row["depth_err"] <= max(self.depth_abs_max, self.depth_ratio_max * on_path_depth_err)
        return bool(ok)


# ----------------------------------------------------------------------------------------------- geometry helpers
def lateral_shift(offset_m: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = float(offset_m)
    return T


def project_cloud(xyz: np.ndarray, cam_from_world: np.ndarray, K: np.ndarray, width: int, height: int,
                  max_depth: float = 80.0, splat: int = 2) -> np.ndarray:
    """Sparse depth image of a point cloud: nearest point wins over a (2*splat+1)^2 window so near surfaces shadow far
    points that fall between their samples (the LiDAR sits above the cameras and sees over nearby objects)."""
    p = (cam_from_world[:3, :3] @ xyz.T).T + cam_from_world[:3, 3]
    z = p[:, 2]
    ok = (z > 0.5) & (z < max_depth)
    u = np.round(K[0, 0] * p[ok, 0] / z[ok] + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * p[ok, 1] / z[ok] + K[1, 2]).astype(int)
    zz = z[ok].astype(np.float32)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, zz = u[inside], v[inside], zz[inside]
    depth = np.full((height, width), np.inf, np.float32)
    for dv in range(-splat, splat + 1):
        for du in range(-splat, splat + 1):
            uu, vv = u + du, v + dv
            ok2 = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            np.minimum.at(depth, (vv[ok2], uu[ok2]), zz[ok2])
    depth[~np.isfinite(depth)] = 0.0
    return depth


def mask_actor_boxes(depth: np.ndarray, asset, timestamp: float, cam_from_world: np.ndarray, K: np.ndarray,
                     dilate: int = 6) -> np.ndarray:
    """Zero the projected (dilated) boxes of the recorded actors: the static cloud has no actor points."""
    height, width = depth.shape
    for actor_id, pose in asset.recorded_actor_poses(timestamp).items():
        verts = asset.metadata.get("verts", {}).get(actor_id)
        if verts is None:
            continue
        pts = np.asarray(verts, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3:
            continue
        T = np.asarray(pose, dtype=np.float64)
        corners = (T[:3, :3] @ pts.T).T + T[:3, 3]
        pc = (cam_from_world[:3, :3] @ corners.T).T + cam_from_world[:3, 3]
        front = pc[pc[:, 2] > 0.1]
        if len(front) == 0:
            continue
        bu = K[0, 0] * front[:, 0] / front[:, 2] + K[0, 2]
        bv = K[1, 1] * front[:, 1] / front[:, 2] + K[1, 2]
        du = int(dilate + 0.25 * (bu.max() - bu.min()))
        dv = int(dilate + 0.35 * (bv.max() - bv.min()))
        u0, u1 = max(int(bu.min()) - du, 0), min(int(bu.max()) + du, width)
        v0, v1 = max(int(bv.min()) - dv, 0), min(int(bv.max()) + dv, height)
        if len(front) < len(pc):   # box straddles the image plane: it leaves the frame on the side of its hidden corners
            v0, v1 = 0, height
            if pc[pc[:, 2] <= 0.1][:, 0].mean() < 0:
                u0 = 0
            else:
                u1 = width
        if u1 > u0 and v1 > v0:
            depth[v0:v1, u0:u1] = 0.0
    return depth


def warp_consistency(rgb0, depth0, pose0, rgb1, depth1, pose1, K) -> dict:
    """Consistency of the shifted render (1) with the on-path render (0); see the module docstring."""
    K = np.asarray(K, dtype=np.float64)[:3, :3]
    H, W = depth0.shape
    v, u = np.mgrid[0:H, 0:W]
    z = depth0.reshape(-1)
    ok = z > 0
    pix = np.stack([u.reshape(-1), v.reshape(-1), np.ones(H * W)], 0)[:, ok]
    X0 = np.linalg.inv(K) @ pix * z[ok]
    Xw = pose0[:3, :3] @ X0 + pose0[:3, 3:4]
    c1 = np.linalg.inv(pose1)
    X1 = c1[:3, :3] @ Xw + c1[:3, 3:4]
    z1 = X1[2]
    front = z1 > 0.1
    q = K @ (X1[:, front] / z1[front])
    qu, qv = q[0], q[1]
    inside = (qu >= 0) & (qu < W - 1) & (qv >= 0) & (qv < H - 1)
    qu, qv, zz = qu[inside], qv[inside], z1[front][inside]
    src = np.flatnonzero(ok)[front][inside]
    u0, v0 = np.floor(qu).astype(int), np.floor(qv).astype(int)
    fu, fv = qu - u0, qv - v0

    def sample(img):
        a, b, c, d = img[v0, u0], img[v0, u0 + 1], img[v0 + 1, u0], img[v0 + 1, u0 + 1]
        w = (lambda x: x) if img.ndim == 2 else (lambda x: x[:, None])
        return a * w((1 - fu) * (1 - fv)) + b * w(fu * (1 - fv)) + c * w((1 - fu) * fv) + d * w(fu * fv)

    visible = np.abs(sample(depth1) - zz) / np.maximum(zz, 1e-3) < 0.10
    share = float(visible.sum() / max(ok.sum(), 1))
    if visible.sum() < 1000:
        return {"warp_l1": 1.0, "warp_psnr": 0.0, "warp_visible": share}
    c0 = rgb0.reshape(-1, 3)[src][visible]
    c1s = sample(rgb1.reshape(H, W, 3))[visible]
    err = np.abs(c0 - c1s)
    mse = float((err ** 2).mean())
    return {"warp_l1": float(err.mean()), "warp_psnr": float(10 * np.log10(1.0 / max(mse, 1e-10))), "warp_visible": share}


# ----------------------------------------------------------------------------------------------- evaluation
@dataclass
class SceneEvaluation:
    scene_id: str
    rows: list[dict] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    offsets: list[float] = field(default_factory=list)
    lidar_reference: bool = False


def sample_timestamps(timestamps: Sequence[float], count: int = 3) -> list[float]:
    """Evenly spaced over the clip at 10 % ... 90 % of its length (fixed protocol, no hand-picked frames)."""
    ts = list(timestamps)
    return [ts[int(round(f * (len(ts) - 1)))] for f in np.linspace(0.1, 0.9, count)]


def _render_probe(backend, asset, rig, world_from_ego, camera, t):
    import torch

    from splatpilot.backends.hugsim.rasterizer import render_gaussians
    from splatpilot.backends.hugsim.renderer import RuntimeCamera

    frame = asset.recorded_frame(camera, t)
    pose = rig.world_from_camera(world_from_ego, camera)
    cam = RuntimeCamera(frame.width, frame.height, torch.as_tensor(frame.intrinsics, dtype=torch.float32, device=backend.device),
                        torch.as_tensor(pose, dtype=torch.float32, device=backend.device), float(t))
    poses = {k: torch.as_tensor(v, dtype=torch.float32, device=backend.device) for k, v in asset.recorded_actor_poses(t).items()}
    pkg = render_gaussians(cam, backend.world, backend.actors, poses, backend.background)
    rgb = pkg["rgb"].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    alpha = pkg["alphas"].detach().float().cpu().numpy().squeeze()
    depth = pkg["depth"].detach().float().cpu().numpy().squeeze()
    return rgb, alpha, depth, pose, np.asarray(frame.intrinsics, dtype=np.float64)[:3, :3]


def evaluate_scene(asset, renderer, *, cameras: Iterable[str] = CAMERAS, offsets: Sequence[float] = DEFAULT_OFFSETS,
                   n_timestamps: int = 3, cloud_xyz: np.ndarray | None = None, keep_images: bool = False,
                   log=print) -> tuple[SceneEvaluation, dict]:
    """Render every (timestamp, camera, signed offset) probe and compute the diagnostics.

    Returns the evaluation and, when ``keep_images``, a dict ``{(t, camera, offset): uint8 RGB}`` of the renders."""
    import cv2

    backend = renderer.backend
    rig = asset.camera_rig
    cameras = [c for c in cameras if c in rig.ego_from_camera]
    times = sample_timestamps(asset.timestamps, n_timestamps)
    signed = [0.0] + [s * o for o in offsets for s in (-1.0, 1.0)]
    result = SceneEvaluation(asset.manifest.dataset.scene_id, timestamps=times, cameras=list(cameras),
                             offsets=list(offsets), lidar_reference=cloud_xyz is not None)
    images: dict = {}
    for t in times:
        base = rig.recorded_world_from_ego(asset.frames, t)
        for camera in cameras:
            ref = None
            for offset in signed:
                rgb, alpha, depth, pose, K = _render_probe(backend, asset, rig, base @ lateral_shift(offset), camera, t)
                gray = cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                depth_err = frac10 = None
                if cloud_xyz is not None:
                    cam_from_world = np.linalg.inv(pose)
                    gt = mask_actor_boxes(project_cloud(cloud_xyz, cam_from_world, K, depth.shape[1], depth.shape[0]),
                                          asset, t, cam_from_world, K)
                    valid = (gt > 0) & (depth > 0)
                    rel = np.abs(depth[valid] - gt[valid]) / gt[valid] if valid.any() else np.array([1.0])
                    depth_err, frac10 = float(np.median(rel)), float((rel > 0.1).mean())
                if offset == 0.0:
                    ref = {"sharp": sharp, "rgb": rgb, "depth": depth, "pose": pose}
                row = {"t": float(t), "camera": camera, "offset_m": float(offset), "holes": float((alpha < 0.5).mean()),
                       "sharpness_rel": sharp / max(ref["sharp"], 1e-6), "depth_err": depth_err, "depth_frac_gt_10pct": frac10}
                if offset == 0.0:
                    row.update({"warp_l1": 0.0, "warp_psnr": 99.0, "warp_visible": 1.0})
                else:
                    row.update(warp_consistency(ref["rgb"], ref["depth"], ref["pose"], rgb, depth, pose, K))
                result.rows.append(row)
                if keep_images:
                    images[(float(t), camera, float(offset))] = (rgb * 255).round().astype(np.uint8)
        log(f"  {result.scene_id[:8]} t={t:.2f}s: {len(cameras)} cameras x {len(signed)} offsets rendered")
    return result, images


def apply_acceptance(result: SceneEvaluation, rule: Acceptance = Acceptance()) -> dict:
    """Mark every row and derive per-camera strict / typical usable limits for both sides."""
    on_path = {(r["t"], r["camera"]): r for r in result.rows if r["offset_m"] == 0.0}
    for r in result.rows:
        r["acceptable"] = rule.acceptable(r, on_path[(r["t"], r["camera"])]["depth_err"])
    limits: dict = {}
    for camera in result.cameras:
        per_side = {}
        for side, sign in (("left_m", -1.0), ("right_m", 1.0)):
            per_t = []
            for t in result.timestamps:
                lim = 0.0
                for o in result.offsets:
                    sel = [r for r in result.rows if r["t"] == t and r["camera"] == camera and r["offset_m"] == sign * o]
                    if sel and sel[0]["acceptable"]:
                        lim = o
                    else:
                        break
                per_t.append(lim)
            first_bad = []
            for t in result.timestamps:
                bad = [o for o in result.offsets
                       if not next(r for r in result.rows if r["t"] == t and r["camera"] == camera and r["offset_m"] == sign * o)["acceptable"]]
                first_bad.append(min(bad) if bad else None)
            per_side[side] = {"strict": min(per_t), "typical": statistics.median(per_t), "per_timestamp": per_t,
                              "first_unacceptable_per_timestamp": first_bad}
        on_path_ok = all(on_path[(t, camera)]["acceptable"] for t in result.timestamps)
        per_side["on_path_acceptable"] = on_path_ok
        per_side["on_path_depth_err"] = (None if not result.lidar_reference else
                                         float(np.mean([on_path[(t, camera)]["depth_err"] for t in result.timestamps])))
        limits[camera] = per_side
    return limits


def failure_modes(result: SceneEvaluation, rule: Acceptance = Acceptance()) -> dict:
    """Count which criterion fails first for each unacceptable probe (per camera)."""
    counts: dict = {}
    for r in result.rows:
        if r.get("acceptable", True) or r["offset_m"] == 0.0:
            continue
        reasons = []
        if r["warp_psnr"] < rule.warp_psnr_min:
            reasons.append("inconsistent_geometry")
        if r["holes"] > rule.holes_max:
            reasons.append("holes")
        if r["sharpness_rel"] < rule.sharpness_range[0]:
            reasons.append("smear")
        if r["sharpness_rel"] > rule.sharpness_range[1]:
            reasons.append("floaters_speckle")
        if not reasons:
            reasons.append("depth_error")
        for reason in reasons:
            counts.setdefault(r["camera"], {}).setdefault(reason, 0)
            counts[r["camera"]][reason] += 1
    return counts


def save_evaluation(result: SceneEvaluation, limits: dict, modes: dict, path: Path, rule: Acceptance = Acceptance()) -> None:
    payload = {
        "scene_id": result.scene_id, "timestamps": result.timestamps, "cameras": result.cameras, "offsets_m": result.offsets,
        "lidar_reference": result.lidar_reference,
        "acceptance": {"warp_psnr_min": rule.warp_psnr_min, "holes_max": rule.holes_max, "sharpness_range": list(rule.sharpness_range),
                       "depth_abs_max": rule.depth_abs_max, "depth_ratio_max": rule.depth_ratio_max, "depth_trust_max": rule.depth_trust_max},
        "limits": limits, "failure_modes": modes, "rows": result.rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(path)
