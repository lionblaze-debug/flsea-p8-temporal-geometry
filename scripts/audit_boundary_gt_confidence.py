from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.independent_geometry import evenly_spaced_rows, median_finite
from arc_depth.p1_data import load_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit whether GT depth edges are sharp steps"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--mask-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames-per-fold", type=int, default=16)
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--edge-quantile", type=float, default=0.90)
    parser.add_argument("--min-outer-gap", type=float, default=0.05)
    parser.add_argument(
        "--min-transition-ratio",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--max-plateau-ratio",
        type=float,
        default=0.50,
    )
    return parser.parse_args()


def interior_mask(valid: np.ndarray) -> np.ndarray:
    interior = valid.copy()
    interior[:, :-1] &= valid[:, 1:]
    interior[:, 1:] &= valid[:, :-1]
    interior[:-1, :] &= valid[1:, :]
    interior[1:, :] &= valid[:-1, :]
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    return interior


def gradient(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.gradient(values, axis=(1, 0))


def evaluate_frame(
    gt: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    valid = np.isfinite(gt) & (gt > 0)
    interior = interior_mask(valid)
    log_depth = np.where(valid, np.log(np.maximum(gt, 1e-6)), 0.0)
    grad_y, grad_x = gradient(log_depth)
    magnitude = np.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-8)
    if interior.sum() < 100:
        return {"valid": False}
    edge_threshold = float(
        np.quantile(magnitude[interior], args.edge_quantile)
    )
    edge_mask = interior & (magnitude >= edge_threshold)
    edge_y, edge_x = np.nonzero(edge_mask)
    if len(edge_x) < 8:
        return {"valid": False}
    normal_x = grad_x[edge_y, edge_x]
    normal_y = grad_y[edge_y, edge_x]
    normal_norm = np.sqrt(normal_x * normal_x + normal_y * normal_y)
    normal_x /= np.maximum(normal_norm, 1e-8)
    normal_y /= np.maximum(normal_norm, 1e-8)
    offsets = np.arange(-6, 7, dtype=np.float64)
    sample_x = (
        edge_x[:, None]
        + normal_x[:, None] * offsets[None, :]
    )
    sample_y = (
        edge_y[:, None]
        + normal_y[:, None] * offsets[None, :]
    )
    samples = map_coordinates(
        log_depth,
        [sample_y, sample_x],
        order=1,
        mode="nearest",
    )
    negative_samples = samples[:, offsets < 0]
    positive_samples = samples[:, offsets > 0]
    negative_outer = negative_samples[:, :3]
    positive_outer = positive_samples[:, -3:]
    negative_inner = negative_samples[:, -2:]
    positive_inner = positive_samples[:, :2]
    outer_gap = np.abs(
        np.median(positive_outer, axis=1)
        - np.median(negative_outer, axis=1)
    )
    inner_gap = np.abs(
        np.median(positive_inner, axis=1)
        - np.median(negative_inner, axis=1)
    )
    transition_ratio = inner_gap / np.maximum(outer_gap, 1e-6)
    plateau_noise = (
        np.std(negative_outer, axis=1)
        + np.std(positive_outer, axis=1)
    )
    plateau_ratio = plateau_noise / np.maximum(outer_gap, 1e-6)
    confidence = (
        np.clip(transition_ratio, 0.0, 1.5)
        * np.exp(-plateau_ratio)
        * np.clip(outer_gap / 0.10, 0.0, 1.0)
    )
    step_edge = (
        (outer_gap >= args.min_outer_gap)
        & (transition_ratio >= args.min_transition_ratio)
        & (plateau_ratio <= args.max_plateau_ratio)
    )
    confidence_map = np.zeros_like(gt, dtype=np.float32)
    confidence_map[edge_y, edge_x] = confidence.astype(np.float32)
    step_mask = np.zeros_like(gt, dtype=bool)
    step_mask[edge_y, edge_x] = step_edge
    return {
        "valid": True,
        "edge_mask": edge_mask,
        "step_mask": step_mask,
        "confidence_map": confidence_map,
        "edge_count": int(edge_mask.sum()),
        "step_count": int(step_mask.sum()),
        "edge_threshold": edge_threshold,
        "outer_gap": outer_gap,
        "inner_gap": inner_gap,
        "transition_ratio": transition_ratio,
        "plateau_ratio": plateau_ratio,
        "confidence": confidence,
    }


def quantiles(
    values: list[np.ndarray] | np.ndarray,
) -> dict[str, float | None]:
    if isinstance(values, list):
        if not values:
            return {"p10": None, "p50": None, "p90": None}
        values = np.concatenate(values)
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return {"p10": None, "p50": None, "p90": None}
    return {
        "p10": float(np.quantile(finite, 0.10)),
        "p50": float(np.quantile(finite, 0.50)),
        "p90": float(np.quantile(finite, 0.90)),
    }


def summarize(rows: list[dict], frames: int) -> dict:
    valid_rows = [row for row in rows if row.get("valid")]
    edge_count = sum(row["edge_count"] for row in valid_rows)
    step_count = sum(row["step_count"] for row in valid_rows)
    return {
        "frames": frames,
        "valid_frames": len(valid_rows),
        "edges_total": edge_count,
        "step_edges_total": step_count,
        "step_edge_fraction": (
            step_count / edge_count if edge_count else None
        ),
        "edges_per_frame_median": median_finite(
            row["edge_count"] for row in valid_rows
        ),
        "step_edges_per_frame_median": median_finite(
            row["step_count"] for row in valid_rows
        ),
        "outer_gap_quantiles": quantiles(
            [row["outer_gap"] for row in valid_rows]
        ),
        "transition_ratio_quantiles": quantiles(
            [row["transition_ratio"] for row in valid_rows]
        ),
        "plateau_ratio_quantiles": quantiles(
            [row["plateau_ratio"] for row in valid_rows]
        ),
        "confidence_quantiles": quantiles(
            [row["confidence"] for row in valid_rows]
        ),
    }


def main() -> int:
    args = parse_args()
    folds = {}
    scene_rows: dict[str, list[dict]] = {}
    all_rows = []
    all_frames = 0
    for fold in range(args.max_folds):
        records = [
            json.loads(line)
            for line in (
                args.fold_root / f"fold{fold}/test_eval.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records = evenly_spaced_rows(records, args.frames_per_fold)
        rows = []
        for record in records:
            gt = load_depth(
                args.root / record["depth"],
                args.height,
                args.width,
            )[0].cpu().numpy().astype(np.float64)
            result = evaluate_frame(gt, args)
            if not result.get("valid"):
                continue
            result["fold"] = fold
            result["scene"] = str(record["scene"])
            result["image"] = str(record["image"])
            rows.append(result)
            scene_rows.setdefault(str(record["scene"]), []).append(result)
            relative = Path(str(record["image"])).with_suffix(".npz")
            output_path = args.mask_out / f"fold{fold}" / relative
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_path,
                gt_edge_mask=result["edge_mask"],
                gt_step_edge_mask=result["step_mask"],
                gt_boundary_confidence=result["confidence_map"],
                edge_threshold=np.float32(result["edge_threshold"]),
            )
        all_rows.extend(rows)
        all_frames += len(records)
        folds[f"fold{fold}"] = summarize(rows, len(records))
    report = {
        "experiment": "gt_boundary_confidence_audit",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "overall": summarize(all_rows, all_frames),
        "folds": folds,
        "scenes": {
            scene: summarize(rows, len(rows))
            for scene, rows in sorted(scene_rows.items())
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "overall": report["overall"],
                "folds": report["folds"],
                "scenes": report["scenes"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
