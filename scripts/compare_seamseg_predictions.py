#!/usr/bin/env python
"""Reproducible comparators for the ported SeamSeg producer.

Subcommands (no machine-specific paths; every location is an argument):

``json``   compare two ``seamseg_instances`` directories (``<camera>/<frame>.json``)
           image by image: instance counts, class-aware nearest-box matching,
           objectness / box / mask-IoU differences, exact RLE matches.
``dump``   run the port on images of a raw sequence and save raw predictions
           (``bbx_pred``, ``cls_pred``, ``obj_pred``, ``msk_pred``, optional ``sem_pred``)
           as ``<camera>_<frame>.pth`` in the layout of the upstream ``--raw`` output.
``raw``    compare such dumps (from the port or from the pinned upstream) against a
           fresh run of the port, or against another dump directory: images with the
           identical detection set and order, maximum tensor differences, and a
           set-level analysis of the remaining images (unmatched detections,
           score gap at the detection cap).

Examples::

    python scripts/compare_seamseg_predictions.py json --generated BUILD/preprocessing/seamseg_instances \\
        --reference RAW/<sequence>/processed/seamseg_instances --frames 0-49 --report json_report.json
    python scripts/compare_seamseg_predictions.py raw --dumps upstream_dumps/ --sequence RAW/<sequence> \\
        --weights seamseg_r50_vistas.zip --device cuda:0 --report raw_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from splatpilot.datasets.kitscenes.preprocessing.actor_extraction.instances import rle_to_mask  # noqa: E402

DEFAULT_CAMERAS = ("camera_ring_front", "camera_ring_rear")


def _parse_frames(text: str | None) -> list[int] | None:
    if not text:
        return None
    frames: list[int] = []
    for part in text.split(","):
        if "-" in part:
            start, end = part.split("-")
            frames.extend(range(int(start), int(end) + 1))
        else:
            frames.append(int(part))
    return frames


def _frames_in(directory: Path, camera: str) -> list[int]:
    return sorted(int(p.stem) for p in (directory / camera).glob("*.json") if p.stem.isdigit())


def _quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    return {"median": float(np.median(array)), "p90": float(np.quantile(array, 0.9)), "max": float(array.max()), "count": int(array.size)}


# ------------------------------------------------------------------------------------------ json
def compare_json(generated: Path, reference: Path, cameras, frames, *, tolerance: float, car_class: int) -> dict:
    stats = {"images": 0, "count_equal": 0, "reference_instances": 0, "generated_instances": 0,
             "reference_cars": 0, "generated_cars": 0, "matched": 0, "objectness_exact": 0, "bbox_exact": 0, "rle_exact": 0}
    obj_diff, box_diff, iou = [], [], []
    unmatched_reference, unmatched_generated = [], []
    per_image = []
    for camera in cameras:
        selected = frames if frames is not None else _frames_in(reference, camera)
        for frame in selected:
            ref_path = reference / camera / f"{frame:010d}.json"
            gen_path = generated / camera / f"{frame:010d}.json"
            ref = json.loads(ref_path.read_text())
            gen = json.loads(gen_path.read_text())
            height, width = ref["image_info"]["original_size"]
            ri, gi = ref["instances"], gen["instances"]
            stats["images"] += 1
            stats["count_equal"] += len(ri) == len(gi)
            stats["reference_instances"] += len(ri)
            stats["generated_instances"] += len(gi)
            stats["reference_cars"] += sum(i["class"] == car_class for i in ri)
            stats["generated_cars"] += sum(i["class"] == car_class for i in gi)
            rb = np.array([i["bbox"] for i in ri]).reshape(-1, 4)
            gb = np.array([i["bbox"] for i in gi]).reshape(-1, 4)
            used: set[int] = set()
            matched_here = 0
            for k, item in enumerate(ri):
                if len(gb) == 0:
                    unmatched_reference.append(item["objectness"])
                    continue
                distance = np.abs(gb - rb[k]).max(1)
                distance[[g["class"] != item["class"] for g in gi]] = np.inf
                for u in used:
                    distance[u] = np.inf
                j = int(distance.argmin())
                if not np.isfinite(distance[j]) or distance[j] > tolerance:
                    unmatched_reference.append(item["objectness"])
                    continue
                used.add(j)
                other = gi[j]
                matched_here += 1
                stats["objectness_exact"] += other["objectness"] == item["objectness"]
                stats["bbox_exact"] += other["bbox"] == item["bbox"]
                stats["rle_exact"] += other["mask_rle"] == item["mask_rle"]
                obj_diff.append(abs(other["objectness"] - item["objectness"]))
                box_diff.append(float(distance[j]))
                a = rle_to_mask(item["mask_rle"], height, width)
                b = rle_to_mask(other["mask_rle"], height, width)
                iou.append(float((a & b).sum() / max(1, (a | b).sum())))
            unmatched_generated.extend(g["objectness"] for j, g in enumerate(gi) if j not in used)
            stats["matched"] += matched_here
            per_image.append({"camera": camera, "frame": frame, "reference": len(ri), "generated": len(gi), "matched": matched_here,
                              "image_info_equal": ref["image_info"]["original_size"] == gen["image_info"]["original_size"]
                              and ref["image_info"]["batch_size"] == gen["image_info"]["batch_size"]})
    return {
        "summary": stats,
        "objectness_abs_diff": _quantiles(obj_diff), "bbox_abs_diff_px": _quantiles(box_diff), "mask_iou": _quantiles(iou),
        "mask_iou_p10": float(np.quantile(iou, 0.1)) if iou else None, "mask_iou_exact": int(sum(v == 1.0 for v in iou)),
        "unmatched_reference_objectness": _quantiles(unmatched_reference), "unmatched_generated_objectness": _quantiles(unmatched_generated),
        "per_image": per_image,
    }


# ------------------------------------------------------------------------------------------- raw
def _load_dump(path: Path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=False)


def _dump_name(camera: str, frame: int) -> str:
    return f"{camera}_{frame:010d}.pth"


def dump_predictions(sequence: Path, output: Path, cameras, frames, *, weights: Path, device: str, semantic: bool) -> int:
    import torch
    from PIL import Image

    from splatpilot.datasets.kitscenes.preprocessing.seamseg import SeamSegInference, load_seamseg_weights

    engine = SeamSegInference(load_seamseg_weights(weights), device=device)
    output.mkdir(parents=True, exist_ok=True)
    written = 0
    for camera in cameras:
        for frame in frames:
            with Image.open(sequence / camera / f"{frame:010d}.jpg") as image:
                prediction = engine.predict(image.convert("RGB"), semantic=semantic)
            payload = {
                "bbx_pred": None if prediction.bbx_pred is None else prediction.bbx_pred.cpu(),
                "cls_pred": None if prediction.cls_pred is None else prediction.cls_pred.cpu(),
                "obj_pred": None if prediction.obj_pred is None else prediction.obj_pred.cpu(),
                "msk_pred": None if prediction.msk_pred is None else prediction.msk_pred.cpu(),
                "sem_pred": None if prediction.sem_pred is None else prediction.sem_pred.to(torch.uint8).cpu(),
                "batch_size": list(prediction.input_size), "original_size": list(prediction.original_size), "device": device,
            }
            torch.save(payload, output / _dump_name(camera, frame))
            written += 1
    return written


def _compare_pair(reference: dict, candidate: dict) -> dict:
    """Compare two raw predictions of the same image."""
    import torch

    rb, cb = reference["bbx_pred"], candidate["bbx_pred"]
    if rb is None or cb is None:
        return {"identical_order": rb is None and cb is None, "reference_count": 0 if rb is None else int(rb.shape[0]),
                "candidate_count": 0 if cb is None else int(cb.shape[0])}
    report = {"reference_count": int(rb.shape[0]), "candidate_count": int(cb.shape[0])}
    same_layout = rb.shape == cb.shape and bool((reference["cls_pred"] == candidate["cls_pred"]).all())
    if same_layout:
        report["max_abs_bbox_px"] = float((rb - cb).abs().max())
        report["max_abs_objectness"] = float((reference["obj_pred"] - candidate["obj_pred"]).abs().max())
        if reference.get("msk_pred") is not None and candidate.get("msk_pred") is not None:
            report["max_abs_mask_logit"] = float((reference["msk_pred"] - candidate["msk_pred"]).abs().max())
        if reference.get("sem_pred") is not None and candidate.get("sem_pred") is not None:
            report["semantic_mismatch_fraction"] = float((reference["sem_pred"].long() != candidate["sem_pred"].long()).float().mean())
        report["identical_order"] = report["max_abs_bbox_px"] < 0.01
    else:
        report["identical_order"] = False
    if not report["identical_order"]:
        # set-level analysis: class-aware nearest box both ways
        distance = (rb[:, None, :] - cb[None, :, :]).abs().max(-1)[0]
        distance[reference["cls_pred"][:, None] != candidate["cls_pred"][None, :]] = float("inf")
        nearest_ref = distance.min(1)[0]
        nearest_cand = distance.min(0)[0]
        unmatched_ref = torch.nonzero(nearest_ref > 0.5).flatten()
        unmatched_cand = torch.nonzero(nearest_cand > 0.5).flatten()
        report["unmatched_reference"] = [
            {"index": int(i), "class": int(reference["cls_pred"][i]), "objectness": float(reference["obj_pred"][i])} for i in unmatched_ref
        ]
        report["unmatched_candidate"] = [
            {"index": int(i), "class": int(candidate["cls_pred"][i]), "objectness": float(candidate["obj_pred"][i])} for i in unmatched_cand
        ]
        matched = torch.isfinite(nearest_ref) & (nearest_ref <= 0.5)
        report["matched"] = int(matched.sum())
        if bool(matched.any()):
            idx = distance[matched].argmin(1)
            report["matched_max_abs_bbox_px"] = float(nearest_ref[matched].max())
            report["matched_max_abs_objectness"] = float((reference["obj_pred"][matched] - candidate["obj_pred"][idx]).abs().max())
        report["min_kept_objectness"] = {"reference": float(reference["obj_pred"].min()), "candidate": float(candidate["obj_pred"].min())}
    return report


def compare_raw(dumps: Path, cameras, frames, *, sequence: Path | None, weights: Path | None, device: str, other: Path | None) -> dict:
    engine = None
    if other is None:
        from splatpilot.datasets.kitscenes.preprocessing.seamseg import SeamSegInference, load_seamseg_weights

        if sequence is None or weights is None:
            raise SystemExit("raw: --sequence and --weights are required unless --other is given")
        engine = SeamSegInference(load_seamseg_weights(weights), device=device)
    results = []
    for camera in cameras:
        selected = frames
        if selected is None:
            selected = sorted(int(p.stem.rsplit("_", 1)[1]) for p in dumps.glob(f"{camera}_*.pth"))
        for frame in selected:
            reference = _load_dump(dumps / _dump_name(camera, frame))
            if other is not None:
                candidate = _load_dump(other / _dump_name(camera, frame))
            else:
                from PIL import Image

                with Image.open(sequence / camera / f"{frame:010d}.jpg") as image:
                    prediction = engine.predict(image.convert("RGB"), semantic=reference.get("sem_pred") is not None)
                candidate = {
                    "bbx_pred": prediction.bbx_pred.cpu() if prediction.bbx_pred is not None else None,
                    "cls_pred": prediction.cls_pred.cpu() if prediction.cls_pred is not None else None,
                    "obj_pred": prediction.obj_pred.cpu() if prediction.obj_pred is not None else None,
                    "msk_pred": prediction.msk_pred.cpu() if prediction.msk_pred is not None else None,
                    "sem_pred": prediction.sem_pred.cpu() if prediction.sem_pred is not None else None,
                }
            report = _compare_pair(reference, candidate)
            report.update({"camera": camera, "frame": frame})
            results.append(report)
            flag = "identical" if report["identical_order"] else "DIFFERS"
            print(f"{camera} {frame:04d}: {flag} " + ", ".join(f"{k}={v:.3e}" for k, v in report.items() if k.startswith("max_abs")), flush=True)
    identical = [r for r in results if r["identical_order"]]
    summary = {
        "images": len(results), "identical_set_and_order": len(identical),
        "identical_max_abs_bbox_px": max((r.get("max_abs_bbox_px", 0.0) for r in identical), default=None),
        "identical_max_abs_objectness": max((r.get("max_abs_objectness", 0.0) for r in identical), default=None),
        "identical_max_abs_mask_logit": max((r.get("max_abs_mask_logit", 0.0) for r in identical if "max_abs_mask_logit" in r), default=None),
        "differing_images": [{k: r[k] for k in ("camera", "frame", "reference_count", "candidate_count", "matched", "unmatched_reference", "unmatched_candidate", "min_kept_objectness") if k in r} for r in results if not r["identical_order"]],
    }
    return {"summary": summary, "per_image": results}


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    js = sub.add_parser("json", help="compare two seamseg_instances directories")
    js.add_argument("--generated", type=Path, required=True)
    js.add_argument("--reference", type=Path, required=True)
    js.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    js.add_argument("--frames", help="e.g. 0-49 or 0,3,7 (default: every reference file)")
    js.add_argument("--match-tolerance", type=float, default=20.0, help="max per-coordinate box distance (px) for a class match")
    js.add_argument("--car-class", type=int, default=58)
    js.add_argument("--report", type=Path)

    dp = sub.add_parser("dump", help="save raw port predictions for images of a raw sequence")
    dp.add_argument("--sequence", type=Path, required=True, help="raw sequence directory containing <camera>/<frame>.jpg")
    dp.add_argument("--output", type=Path, required=True)
    dp.add_argument("--weights", type=Path, required=True)
    dp.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    dp.add_argument("--frames", required=True)
    dp.add_argument("--device", default="cuda:0")
    dp.add_argument("--semantic", action="store_true")

    rw = sub.add_parser("raw", help="compare raw dumps against a fresh port run or another dump directory")
    rw.add_argument("--dumps", type=Path, required=True, help="reference dumps (<camera>_<frame>.pth)")
    rw.add_argument("--other", type=Path, help="second dump directory instead of a fresh run")
    rw.add_argument("--sequence", type=Path)
    rw.add_argument("--weights", type=Path)
    rw.add_argument("--cameras", default=",".join(DEFAULT_CAMERAS))
    rw.add_argument("--frames")
    rw.add_argument("--device", default="cuda:0")
    rw.add_argument("--report", type=Path)

    args = parser.parse_args()
    cameras = [c for c in args.cameras.split(",") if c]
    frames = _parse_frames(getattr(args, "frames", None))
    if args.command == "json":
        result = compare_json(args.generated, args.reference, cameras, frames, tolerance=args.match_tolerance, car_class=args.car_class)
        print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=2))
    elif args.command == "dump":
        count = dump_predictions(args.sequence, args.output, cameras, frames, weights=args.weights, device=args.device, semantic=args.semantic)
        print(f"wrote {count} dumps to {args.output}")
        return
    else:
        result = compare_raw(args.dumps, cameras, frames, sequence=args.sequence, weights=args.weights, device=args.device, other=args.other)
        print(json.dumps(result["summary"], indent=2))
    if getattr(args, "report", None):
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
        print(f"report written to {args.report}")


if __name__ == "__main__":
    main()
