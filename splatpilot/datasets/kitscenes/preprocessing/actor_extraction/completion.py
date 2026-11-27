"""Box completion for single-face LiDAR clusters (part of the `improved` extraction preset).

A vehicle seen head-on or from behind projects a cluster that is one face
wide (length ≈ vehicle width, width ≈ LiDAR depth of the face); a vehicle
seen from the side projects its side face (width ≈ depth).  The percentile
PCA box of :mod:`box3d` is then implausible and the observation is lost.
Completion keeps the LiDAR association and clustering untouched and only
re-estimates the box of an implausible observation:

* heading from the 2D track's own motion in world0 (local centred difference,
  else net direction), falling back to the PCA axis with the face type decided
  by the visible length;
* visible extents along / across the heading (same 2nd..98th percentiles);
* the box is anchored on the **ego-facing edge** of the visible points along
  and across the heading and extends away from the ego (base-frame origin) to
  the size target: the track's median plausible size, else the class target of
  :class:`CompletionConfig` (the near edge is stable while the visible extent
  of a partially seen vehicle fluctuates);
* result: ``size = target``, ``plausible = True``, ``completed = True`` plus a
  ``completion`` record; untouched observations keep the legacy values.
"""

from __future__ import annotations

import numpy as np

from .box3d import is_plausible
from .config import Box3DConfig, CompletionConfig, class_name
from .geometry import transform_point, transform_yaw

PERCENTILES = (2.0, 98.0)


def plausible_for_class(size, name: str, box: Box3DConfig, completion: CompletionConfig) -> bool:
    """Class-aware plausibility: car keeps the exact legacy ranges, other classes use ``completion.plausible``."""
    ranges = completion.plausible.get(name)
    if name == "car" or ranges is None:
        return bool(is_plausible(size, box))
    length, width, height = (float(v) for v in size)
    (l0, l1), (w0, w1), (h0, h1) = ranges
    return l0 <= length <= l1 and w0 <= width <= w1 and h0 <= height <= h1


def heading_directions(centers_world0: np.ndarray, frames: np.ndarray, config: CompletionConfig) -> list[np.ndarray | None]:
    """Per-observation unit heading (world0 xy) from the track's motion; ``None`` where motion is uninformative."""
    n = len(centers_world0)
    if n == 0:
        return []
    xy = np.asarray(centers_world0, dtype=np.float64)[:, :2]
    net = xy[-1] - xy[0]
    net_norm = float(np.linalg.norm(net))
    net_dir = net / net_norm if net_norm >= config.min_track_displacement_for_heading else None
    out: list[np.ndarray | None] = []
    w = max(1, int(config.heading_window))
    for i in range(n):
        a, b = max(0, i - w), min(n - 1, i + w)
        if b > a:
            step = xy[b] - xy[a]
            df = float(frames[b] - frames[a])
            norm = float(np.linalg.norm(step))
            if df > 0 and norm / df >= config.local_step_for_heading and norm > 1e-6:
                out.append(step / norm)
                continue
        out.append(net_dir)
    return out


def _canonical_yaw(h: np.ndarray) -> float:
    yaw = float(np.arctan2(h[1], h[0]))
    yaw = yaw % np.pi
    return yaw if yaw < np.pi else yaw - np.pi


def complete_observation(record: dict, cluster_base: np.ndarray, heading_base: np.ndarray | None, target, *,
                         T_world0_from_frame: np.ndarray, config: CompletionConfig, heading_source: str, target_source: str) -> bool:
    """Re-estimate ``record``'s box in place; returns False when the observation cannot be completed."""
    points = np.asarray(cluster_base, dtype=np.float64)
    if points.ndim != 2 or len(points) < 2:
        return False
    xy = points[:, :2]
    if heading_base is None:
        # PCA fallback: decide the face from the visible length along the principal axis
        yaw = float(record["yaw_base"])
        axis = np.array([np.cos(yaw), np.sin(yaw)])
        along = xy @ axis
        length_vis = float(np.percentile(along, PERCENTILES[1]) - np.percentile(along, PERCENTILES[0]))
        if length_vis >= config.pca_side_face_min_length:
            h = axis
        elif length_vis <= config.pca_end_face_max_length:
            h = np.array([-axis[1], axis[0]])
        else:
            return False
        heading_source = "pca_" + ("side_face" if h is axis else "end_face")
    else:
        h = np.asarray(heading_base, dtype=np.float64)[:2]
        norm = float(np.linalg.norm(h))
        if norm < 1e-9:
            return False
        h = h / norm
    p = np.array([-h[1], h[0]])
    along, across, z = xy @ h, xy @ p, points[:, 2]
    a0, a1 = np.percentile(along, PERCENTILES)
    c0, c1 = np.percentile(across, PERCENTILES)
    z0, z1 = np.percentile(z, PERCENTILES)
    length_vis, width_vis, height_vis = float(a1 - a0), float(c1 - c0), float(z1 - z0)
    L, W, H = (float(v) for v in target)
    along_c, across_c, z_c = (a0 + a1) / 2.0, (c0 + c1) / 2.0, (z0 + z1) / 2.0
    margin = config.completion_margin
    shift_along = shift_across = 0.0
    if length_vis < L - margin:
        sign = float(np.sign(along_c) or 1.0)                 # +1: the vehicle lies in the +h half plane, extends further along +h
        near_edge = a0 if sign > 0 else a1                    # ego-facing edge of the visible points
        new_c = near_edge + sign * L / 2.0
        shift_along, along_c = float(new_c - along_c), new_c
    if width_vis < W - margin:
        sign = float(np.sign(across_c) or 1.0)
        near_edge = c0 if sign > 0 else c1
        new_c = near_edge + sign * W / 2.0
        shift_across, across_c = float(new_c - across_c), new_c
    if height_vis < H - margin:
        z_c = float(z0) + H / 2.0
    center = np.array([h[0] * along_c + p[0] * across_c, h[1] * along_c + p[1] * across_c, z_c])
    size = np.array([max(L, length_vis), max(W, width_vis), max(H, height_vis)])
    yaw_base = _canonical_yaw(h)
    record.update({
        "center_base": center.tolist(), "center_world0": transform_point(T_world0_from_frame, center).tolist(),
        "size": size.tolist(), "yaw_base": yaw_base, "yaw_world0": transform_yaw(T_world0_from_frame, yaw_base),
        "plausible": True, "completed": True, "heading_source": heading_source,
        "completion": {"visible_size": [length_vis, width_vis, height_vis], "shift_along_m": shift_along, "shift_across_m": shift_across,
                       "target": [L, W, H], "target_source": target_source},
    })
    return True


def complete_track(observations: list[dict], cluster_lookup, T_world0_lookup, config: CompletionConfig, box: Box3DConfig) -> dict:
    """Complete the implausible observations of one 2D track in place; returns counts.

    ``observations`` are that track's 3D observation records in frame order; ``cluster_lookup(record)`` returns the base-frame
    cluster points; ``T_world0_lookup(frame)`` the world0-from-frame transform."""
    if not observations:
        return {"completed": 0, "skipped": 0}
    name = class_name(observations[0].get("class", 58))
    plausible_sizes = [o["size"] for o in observations if o["plausible"] and not o.get("completed")]
    if len(plausible_sizes) >= config.min_plausible_for_track_target:
        target, source = np.median(np.asarray(plausible_sizes, dtype=np.float64), axis=0).tolist(), "track_median"
    else:
        target, source = list(config.targets.get(name, config.targets["car"])), "class_target"
    centers = np.array([o["center_world0"] for o in observations], dtype=np.float64)
    frames = np.array([o["frame"] for o in observations], dtype=np.float64)
    headings = heading_directions(centers, frames, config)
    done = skipped = 0
    for o, h_world0 in zip(observations, headings):
        if o["plausible"]:
            continue
        T = np.asarray(T_world0_lookup(o["frame"]), dtype=np.float64)
        h_base = None if h_world0 is None else T[:3, :3].T @ np.array([h_world0[0], h_world0[1], 0.0])
        o.setdefault("measured_center_base", list(o["center_base"]))
        o.setdefault("measured_size", list(o["size"]))
        ok = complete_observation(o, cluster_lookup(o), h_base, target, T_world0_from_frame=T, config=config,
                                  heading_source="motion" if h_world0 is not None else "pca", target_source=source)
        if ok:
            done += 1
        else:
            o.pop("measured_center_base", None); o.pop("measured_size", None)
            skipped += 1
    return {"completed": done, "skipped": skipped}
