from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import load_rgb
from arc_depth.stereo_evidence_v2 import (
    choose_transform_variant,
    scaled_camera_matrix,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build left-right support termination boundary probe"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames-per-fold", type=int, default=16)
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--patch-radius", type=int, default=4)
    parser.add_argument("--search-radius", type=int, default=10)
    parser.add_argument("--reverse-radius", type=int, default=3)
    parser.add_argument("--pair-radius", type=float, default=32.0)
    parser.add_argument("--min-depth-gap", type=float, default=0.05)
    parser.add_argument("--max-pairs", type=int, default=256)
    return parser.parse_args()


def right_image_path(root: Path, left_path: str) -> Path:
    path = root / left_path
    text = str(path).replace("/LFT/", "/RGT/")
    name = Path(text).name
    if name.startswith("LFT_"):
        name = "RGT_" + name[len("LFT_") :]
    return Path(text).with_name(name)


def gray_uint8(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


def patch_at(
    image: np.ndarray,
    x: float,
    y: float,
    radius: int,
) -> np.ndarray | None:
    if (
        x < radius
        or y < radius
        or x >= image.shape[1] - radius
        or y >= image.shape[0] - radius
    ):
        return None
    return cv2.getRectSubPix(
        image,
        (radius * 2 + 1, radius * 2 + 1),
        (float(x), float(y)),
    ).astype(np.float64)


def ncc(first: np.ndarray, second: np.ndarray) -> float:
    first_centered = first - float(first.mean())
    second_centered = second - float(second.mean())
    denominator = float(
        np.linalg.norm(first_centered)
        * np.linalg.norm(second_centered)
    )
    if denominator <= 1e-8:
        return -1.0
    return float(
        np.sum(first_centered * second_centered) / denominator
    )


def best_patch_match(
    image: np.ndarray,
    template: np.ndarray,
    center: np.ndarray,
    radius: int,
    patch_radius: int,
) -> tuple[float, float, np.ndarray]:
    scores = []
    centers = []
    center_x = int(round(float(center[0])))
    center_y = int(round(float(center[1])))
    for offset_y in range(-radius, radius + 1):
        for offset_x in range(-radius, radius + 1):
            candidate_x = center_x + offset_x
            candidate_y = center_y + offset_y
            candidate = patch_at(
                image,
                candidate_x,
                candidate_y,
                patch_radius,
            )
            if candidate is None:
                continue
            scores.append(ncc(template, candidate))
            centers.append((candidate_x, candidate_y))
    if not scores:
        return -1.0, 0.0, np.asarray(center, dtype=np.float64)
    scores_array = np.asarray(scores, dtype=np.float64)
    order = np.argsort(scores_array)
    best_index = int(order[-1])
    best_score = float(scores_array[best_index])
    second_score = (
        float(scores_array[order[-2]]) if len(order) > 1 else -1.0
    )
    return (
        best_score,
        best_score - second_score,
        np.asarray(centers[best_index], dtype=np.float64),
    )


def support_for_point(
    left_gray: np.ndarray,
    right_gray: np.ndarray,
    left_point: np.ndarray,
    right_projection: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, float | np.ndarray | None]:
    template = patch_at(
        left_gray,
        float(left_point[0]),
        float(left_point[1]),
        args.patch_radius,
    )
    if template is None:
        return {
            "support": None,
            "ncc": None,
            "margin": None,
            "residual": None,
            "reverse_error": None,
            "texture": None,
        }
    texture = float(np.std(template))
    best_ncc, margin, best_right = best_patch_match(
        right_gray,
        template,
        right_projection,
        args.search_radius,
        args.patch_radius,
    )
    right_template = patch_at(
        right_gray,
        float(best_right[0]),
        float(best_right[1]),
        args.patch_radius,
    )
    if right_template is None:
        reverse_error = float("inf")
    else:
        _, _, best_left = best_patch_match(
            left_gray,
            right_template,
            left_point,
            args.reverse_radius,
            args.patch_radius,
        )
        reverse_error = float(
            np.linalg.norm(best_left - left_point)
        )
    residual = float(np.linalg.norm(best_right - right_projection))
    ncc_quality = float(np.clip((best_ncc + 1.0) * 0.5, 0.0, 1.0))
    residual_quality = float(np.exp(-(residual / 4.0) ** 2))
    reverse_quality = float(np.exp(-(reverse_error / 2.5) ** 2))
    texture_quality = float(np.clip(texture / 0.03, 0.0, 1.0))
    support = (
        ncc_quality
        * residual_quality
        * reverse_quality
        * texture_quality
    )
    return {
        "support": support,
        "ncc": best_ncc,
        "margin": margin,
        "residual": residual,
        "reverse_error": reverse_error,
        "texture": texture,
    }


def local_termination_scores(
    points: np.ndarray,
    depth: np.ndarray,
    support: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    count = min(9, len(points))
    tree = cKDTree(points)
    _, indices = tree.query(points, k=count)
    if indices.ndim == 1:
        indices = indices[:, None]
    output = np.zeros(len(points), dtype=np.float64)
    depth_gap_output = np.zeros(len(points), dtype=np.float64)
    log_depth = np.log(np.maximum(depth, 1e-6))
    for index in range(len(points)):
        neighbor_indices = indices[index]
        neighbor_indices = neighbor_indices[neighbor_indices != index]
        if len(neighbor_indices) == 0:
            continue
        support_gap = max(
            float(support[neighbor] - support[index])
            for neighbor in neighbor_indices
        )
        depth_gaps = np.abs(
            log_depth[neighbor_indices] - log_depth[index]
        )
        depth_gap = float(np.max(depth_gaps))
        output[index] = max(support_gap, 0.0) * depth_gap
        depth_gap_output[index] = depth_gap
    return output.astype(np.float32), depth_gap_output.astype(np.float32)


def boundary_pairs(
    points: np.ndarray,
    depth: np.ndarray,
    confidence: np.ndarray,
    support: np.ndarray,
    texture: np.ndarray,
    width: int,
    pair_radius: float,
    min_depth_gap: float,
    max_pairs: int,
) -> dict[str, np.ndarray]:
    empty = {
        "boundary_pair_pixels": np.empty((0, 2), dtype=np.int32),
        "boundary_pair_midpoints": np.empty((0, 2), dtype=np.float32),
        "boundary_pair_target": np.empty((0,), dtype=np.float32),
        "boundary_pair_score": np.empty((0,), dtype=np.float32),
        "boundary_pair_support_difference": np.empty(
            (0,),
            dtype=np.float32,
        ),
        "boundary_pair_direction": np.empty((0, 2), dtype=np.float32),
        "boundary_pair_near_more_supported": np.empty(
            (0,),
            dtype=bool,
        ),
    }
    if len(points) < 2:
        return empty
    tree = cKDTree(points)
    neighbors = tree.query_ball_point(points, r=pair_radius)
    log_depth = np.log(np.maximum(depth, 1e-6))
    rows = []
    for first, neighbor_indices in enumerate(neighbors):
        for second in neighbor_indices:
            second = int(second)
            if second <= first:
                continue
            gap = abs(float(log_depth[second] - log_depth[first]))
            if gap < min_depth_gap:
                continue
            support_difference = abs(
                float(support[second] - support[first])
            )
            strong_support = max(float(support[first]), float(support[second]))
            score = (
                gap
                * support_difference
                * strong_support
                * max(float(confidence[first]), float(confidence[second]))
                * max(float(texture[first]), float(texture[second]))
            )
            midpoint = np.round(
                0.5 * (points[first] + points[second])
            ).astype(np.float32)
            delta = points[second] - points[first]
            norm = float(np.linalg.norm(delta))
            if norm <= 1e-8:
                continue
            direction = np.asarray(
                [delta[1] / norm, delta[0] / norm],
                dtype=np.float32,
            )
            near_index = (
                first if depth[first] < depth[second] else second
            )
            far_index = second if near_index == first else first
            rows.append(
                {
                    "score": float(score),
                    "pixels": (
                        int(
                            round(points[first, 1]) * width
                            + round(points[first, 0])
                        ),
                        int(
                            round(points[second, 1]) * width
                            + round(points[second, 0])
                        ),
                    ),
                    "midpoint": midpoint,
                    "target": gap,
                    "support_difference": support_difference,
                    "direction": direction,
                    "near_more_supported": bool(
                        support[near_index] > support[far_index]
                    ),
                }
            )
    if not rows:
        return empty
    rows.sort(key=lambda row: row["score"], reverse=True)
    selected = []
    occupied = set()
    for row in rows:
        key = (
            int(round(float(row["midpoint"][0]))) // 4,
            int(round(float(row["midpoint"][1]))) // 4,
        )
        if key in occupied:
            continue
        occupied.add(key)
        selected.append(row)
        if len(selected) >= max_pairs:
            break
    return {
        "boundary_pair_pixels": np.asarray(
            [row["pixels"] for row in selected],
            dtype=np.int32,
        ),
        "boundary_pair_midpoints": np.asarray(
            [row["midpoint"] for row in selected],
            dtype=np.float32,
        ),
        "boundary_pair_target": np.asarray(
            [row["target"] for row in selected],
            dtype=np.float32,
        ),
        "boundary_pair_score": np.asarray(
            [row["score"] for row in selected],
            dtype=np.float32,
        ),
        "boundary_pair_support_difference": np.asarray(
            [row["support_difference"] for row in selected],
            dtype=np.float32,
        ),
        "boundary_pair_direction": np.asarray(
            [row["direction"] for row in selected],
            dtype=np.float32,
        ),
        "boundary_pair_near_more_supported": np.asarray(
            [row["near_more_supported"] for row in selected],
            dtype=bool,
        ),
    }


def main() -> int:
    args = parse_args()
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    left_k = scaled_camera_matrix(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    right_k = scaled_camera_matrix(
        calibration.right_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    )
    rows = []
    total = 0
    saved = 0
    for fold in range(args.max_folds):
        manifest = (
            args.fold_root / f"fold{fold}/test_eval.jsonl"
        )
        records = [
            json.loads(line)
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eligible = []
        for record in records:
            relative = Path(str(record["image"])).with_suffix(".npz")
            right_path = right_image_path(
                args.root,
                str(record["image"]),
            )
            if (
                (args.cache_root / relative).exists()
                and right_path.exists()
            ):
                eligible.append(record)
        records = eligible
        records = evenly_spaced_rows(records, args.frames_per_fold)
        total += len(records)
        for record in records:
            relative = Path(str(record["image"])).with_suffix(".npz")
            cache_path = args.cache_root / relative
            right_path = right_image_path(
                args.root,
                str(record["image"]),
            )
            if not cache_path.exists() or not right_path.exists():
                rows.append(
                    {
                        "fold": fold,
                        "image": record["image"],
                        "saved": False,
                        "reason": "missing_input",
                    }
                )
                continue
            with np.load(cache_path) as data:
                payload = {key: data[key] for key in data.files}
            points = np.asarray(payload["points"], dtype=np.float64)
            depth = np.asarray(payload["depth"], dtype=np.float64)
            confidence = np.asarray(
                payload["confidence"],
                dtype=np.float64,
            )
            finite = (
                np.isfinite(points).all(axis=1)
                & np.isfinite(depth)
                & (depth > 0)
                & np.isfinite(confidence)
                & (confidence > 0)
            )
            points = points[finite]
            depth = depth[finite]
            confidence = confidence[finite]
            if len(points) < 8:
                rows.append(
                    {
                        "fold": fold,
                        "image": record["image"],
                        "saved": False,
                        "reason": "too_few_points",
                    }
                )
                continue
            left_image = load_rgb(
                args.root / record["image"],
                args.height,
                args.width,
            ).permute(1, 2, 0).numpy()
            right_image = load_rgb(
                right_path,
                args.height,
                args.width,
            ).permute(1, 2, 0).numpy()
            left_gray = cv2.undistort(
                gray_uint8(left_image),
                left_k,
                np.asarray(calibration.left_dist, dtype=np.float64),
            )
            right_gray = cv2.undistort(
                gray_uint8(right_image),
                right_k,
                np.asarray(calibration.right_dist, dtype=np.float64),
            )
            _, _, _, projected_right = choose_transform_variant(
                points,
                depth,
                left_k,
                right_k,
                calibration.stereo_t_c1_c2,
                args.width,
                args.height,
            )
            right_in_bounds = (
                np.isfinite(projected_right).all(axis=1)
                & (
                    projected_right[:, 0]
                    >= args.patch_radius
                )
                & (
                    projected_right[:, 0]
                    < args.width - args.patch_radius
                )
                & (
                    projected_right[:, 1]
                    >= args.patch_radius
                )
                & (
                    projected_right[:, 1]
                    < args.height - args.patch_radius
                )
            )
            support = np.zeros(len(points), dtype=np.float64)
            ncc_values = np.full(len(points), np.nan, dtype=np.float64)
            margins = np.full(len(points), np.nan, dtype=np.float64)
            residuals = np.full(len(points), np.nan, dtype=np.float64)
            reverse_errors = np.full(len(points), np.nan, dtype=np.float64)
            textures = np.zeros(len(points), dtype=np.float64)
            for index in range(len(points)):
                result = support_for_point(
                    left_gray,
                    right_gray,
                    points[index],
                    projected_right[index],
                    args,
                )
                if result["support"] is None:
                    continue
                support[index] = float(result["support"])
                ncc_values[index] = float(result["ncc"])
                margins[index] = float(result["margin"])
                residuals[index] = float(result["residual"])
                reverse_errors[index] = float(result["reverse_error"])
                textures[index] = float(result["texture"])
            local_score, local_depth_gap = local_termination_scores(
                points,
                depth,
                support,
            )
            pair_payload = boundary_pairs(
                points,
                depth,
                confidence,
                support,
                textures,
                args.width,
                args.pair_radius,
                args.min_depth_gap,
                args.max_pairs,
            )
            payload.update(
                {
                    "support_points": points.astype(np.float32),
                    "support_right_projection": projected_right.astype(
                        np.float32
                    ),
                    "support_depth": depth.astype(np.float32),
                    "support_confidence": confidence.astype(np.float32),
                    "support_score": support.astype(np.float32),
                    "support_termination": (1.0 - support).astype(
                        np.float32
                    ),
                    "support_ncc": ncc_values.astype(np.float32),
                    "support_margin": margins.astype(np.float32),
                    "support_disparity_residual": residuals.astype(
                        np.float32
                    ),
                    "support_reverse_error": reverse_errors.astype(
                        np.float32
                    ),
                    "support_texture": textures.astype(np.float32),
                    "support_local_termination_score": local_score,
                    "support_local_depth_gap": local_depth_gap,
                    **pair_payload,
                }
            )
            output_path = args.out / f"fold{fold}" / relative
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(output_path, **payload)
            pair_count = int(
                len(pair_payload["boundary_pair_target"])
            )
            rows.append(
                {
                    "fold": fold,
                    "image": record["image"],
                    "saved": True,
                    "points": int(len(points)),
                    "support_median": float(np.median(support)),
                    "right_in_bounds_fraction": float(
                        np.mean(right_in_bounds)
                    ),
                    "supported_fraction": float(
                        np.mean(support >= 0.5)
                    ),
                    "boundary_pairs": pair_count,
                }
            )
            saved += 1
            if saved % 16 == 0:
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "saved": saved,
                            "total": total,
                        }
                    ),
                    flush=True,
                )
    valid = [row for row in rows if row.get("saved")]
    summary = {
        "experiment": "stereo_support_termination_probe",
        "config": {
            "frames_per_fold": args.frames_per_fold,
            "patch_radius": args.patch_radius,
            "search_radius": args.search_radius,
            "reverse_radius": args.reverse_radius,
            "pair_radius": args.pair_radius,
            "min_depth_gap": args.min_depth_gap,
        },
        "attempted": total,
        "saved": saved,
        "points_median": float(
            np.median([row["points"] for row in valid])
        )
        if valid
        else None,
        "support_median": float(
            np.median([row["support_median"] for row in valid])
        )
        if valid
        else None,
        "right_in_bounds_fraction_median": float(
            np.median(
                [
                    row["right_in_bounds_fraction"]
                    for row in valid
                ]
            )
        )
        if valid
        else None,
        "supported_fraction_median": float(
            np.median(
                [row["supported_fraction"] for row in valid]
            )
        )
        if valid
        else None,
        "boundary_pairs_median": float(
            np.median([row["boundary_pairs"] for row in valid])
        )
        if valid
        else None,
        "frames_with_8_boundary_pairs_fraction": float(
            np.mean([row["boundary_pairs"] >= 8 for row in valid])
        )
        if valid
        else None,
        "rows": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "support_termination_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "attempted",
                    "saved",
                    "points_median",
                    "support_median",
                    "right_in_bounds_fraction_median",
                    "supported_fraction_median",
                    "boundary_pairs_median",
                    "frames_with_8_boundary_pairs_fraction",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
