from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import load_rgb, scaled_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build temporal tracks and independent relative poses"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--semidense-root", type=Path, required=True)
    parser.add_argument("--base-cache-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--fold", type=int, default=-1)
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="train",
    )
    parser.add_argument("--max-features", type=int, default=5000)
    parser.add_argument("--ratio", type=float, default=0.80)
    parser.add_argument("--ransac-px", type=float, default=2.0)
    parser.add_argument("--min-tracks", type=int, default=16)
    return parser.parse_args()


def gray_uint8(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(
        (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8),
        cv2.COLOR_RGB2GRAY,
    )


def match_features(
    first: np.ndarray,
    second: np.ndarray,
    max_features: int,
    ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    sift = cv2.SIFT_create(nfeatures=max_features)
    kp_first, desc_first = sift.detectAndCompute(first, None)
    kp_second, desc_second = sift.detectAndCompute(second, None)
    if (
        desc_first is None
        or desc_second is None
        or len(kp_first) < 20
        or len(kp_second) < 20
    ):
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(desc_first, desc_second, k=2)
    backward = matcher.knnMatch(desc_second, desc_first, k=2)
    reverse: dict[int, int] = {}
    for pair in backward:
        if len(pair) < 2:
            continue
        best, next_best = pair
        if best.distance < ratio * next_best.distance:
            reverse[best.queryIdx] = best.trainIdx
    selected = []
    for pair in forward:
        if len(pair) < 2:
            continue
        best, next_best = pair
        if best.distance >= ratio * next_best.distance:
            continue
        if reverse.get(best.trainIdx) != best.queryIdx:
            continue
        selected.append(best)
    if len(selected) < 12:
        return np.empty((0, 2)), np.empty((0, 2))
    points_first = np.asarray(
        [kp_first[item.queryIdx].pt for item in selected],
        dtype=np.float64,
    )
    points_second = np.asarray(
        [kp_second[item.trainIdx].pt for item in selected],
        dtype=np.float64,
    )
    return points_first, points_second


def sample_depth(
    depth_map: np.ndarray,
    confidence_map: np.ndarray,
    points: np.ndarray,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.round(points[:, 0]).astype(int).clip(0, width - 1)
    y = np.round(points[:, 1]).astype(int).clip(0, height - 1)
    depth = depth_map[y, x]
    confidence = confidence_map[y, x]
    valid = (
        np.isfinite(depth)
        & np.isfinite(confidence)
        & (depth > 0)
        & (confidence > 0)
    )
    return depth, confidence, valid


def estimate_track(
    first_image: np.ndarray,
    second_image: np.ndarray,
    first_depth: np.ndarray,
    first_confidence: np.ndarray,
    second_depth: np.ndarray,
    second_confidence: np.ndarray,
    camera_matrix: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, object] | None:
    first_points, second_points = match_features(
        first_image,
        second_image,
        args.max_features,
        args.ratio,
    )
    if len(first_points) < args.min_tracks:
        return None
    first_z, first_sampled_confidence, first_valid = sample_depth(
        first_depth,
        first_confidence,
        first_points,
        args.width,
        args.height,
    )
    second_z, second_sampled_confidence, second_valid = sample_depth(
        second_depth,
        second_confidence,
        second_points,
        args.width,
        args.height,
    )
    valid = first_valid & second_valid
    if int(valid.sum()) < args.min_tracks:
        return None
    first_points = first_points[valid]
    second_points = second_points[valid]
    first_z = first_z[valid]
    second_z = second_z[valid]
    first_sampled_confidence = first_sampled_confidence[valid]
    second_sampled_confidence = second_sampled_confidence[valid]
    homogeneous = np.concatenate(
        [first_points, np.ones((len(first_points), 1))],
        axis=1,
    )
    normalized = homogeneous @ np.linalg.inv(camera_matrix).T
    rays = normalized[:, :2] / normalized[:, 2:3]
    points_3d = np.concatenate(
        [rays * first_z[:, None], first_z[:, None]],
        axis=1,
    )
    success, rotation_vector, translation, inliers = (
        cv2.solvePnPRansac(
            points_3d[:, :3],
            second_points,
            camera_matrix,
            None,
            flags=cv2.SOLVEPNP_EPNP,
            reprojectionError=args.ransac_px,
            iterationsCount=5000,
            confidence=0.999,
        )
    )
    if not success or inliers is None or len(inliers) < args.min_tracks:
        return None
    inliers = inliers.reshape(-1)
    projected, _ = cv2.projectPoints(
        points_3d[inliers, :3],
        rotation_vector,
        translation,
        camera_matrix,
        None,
    )
    projected = projected.reshape(-1, 2)
    reprojection = np.linalg.norm(
        projected - second_points[inliers],
        axis=1,
    )
    rotation, _ = cv2.Rodrigues(rotation_vector)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation.reshape(3)
    transformed = (
        rotation @ points_3d[inliers, :3].T
        + translation.reshape(3, 1)
    ).T
    source_ratio = np.abs(transformed[:, 2] - second_z[inliers]) / np.maximum(
        second_z[inliers],
        1e-6,
    )
    cycle_valid = source_ratio <= np.maximum(
        0.25,
        np.quantile(source_ratio, 0.75),
    )
    if int(cycle_valid.sum()) < args.min_tracks:
        return None
    selected = inliers[cycle_valid]
    confidence = np.minimum(
        first_sampled_confidence[selected],
        second_sampled_confidence[selected],
    )
    confidence *= np.exp(
        -reprojection[cycle_valid] / max(args.ransac_px, 1e-6)
    )
    confidence *= np.exp(
        -source_ratio[cycle_valid] / 0.25
    )
    return {
        "track_first_points": first_points[selected].astype(np.float32),
        "track_second_points": second_points[selected].astype(np.float32),
        "track_first_depth": first_z[selected].astype(np.float32),
        "track_second_depth": second_z[selected].astype(np.float32),
        "track_reprojection": reprojection[cycle_valid].astype(
            np.float32
        ),
        "track_source_depth_ratio": source_ratio[cycle_valid].astype(
            np.float32
        ),
        "track_confidence": confidence.astype(np.float32),
        "relative_transform": transform.astype(np.float32),
        "matches": int(len(first_points)),
        "pnp_inliers": int(len(inliers)),
        "cycle_tracks": int(len(selected)),
        "inlier_ratio": float(len(selected) / len(first_points)),
        "reprojection_median": float(np.median(reprojection)),
        "source_ratio_median": float(np.median(source_ratio)),
    }


def load_semidense(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        depth = np.squeeze(
            np.asarray(data["depth_map"], dtype=np.float32)
        )
        confidence = np.squeeze(
            np.asarray(data["confidence_map"], dtype=np.float32)
        )
        source_height = int(data["height"])
        source_width = int(data["width"])
    if source_height != height or source_width != width:
        depth = cv2.resize(
            depth,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
        confidence = cv2.resize(
            confidence,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )
    return depth, confidence


def main() -> int:
    args = parse_args()
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    camera_matrix = scaled_k(
        calibration.left_k,
        calibration.width,
        calibration.height,
        args.width,
        args.height,
    ).numpy().astype(np.float64)
    records = []
    folds = [args.fold] if args.fold >= 0 else [0, 1, 2, 3]
    manifest_name = f"{args.split}_triplets.jsonl"
    for fold in folds:
        path = args.fold_root / f"fold{fold}/{manifest_name}"
        records.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    unique = {}
    for record in records:
        unique.setdefault(str(record["target_image"]), record)
    selected = evenly_spaced_rows(
        list(unique.values()),
        args.max_frames,
    )
    rows = []
    for frame_index, record in enumerate(selected):
        target_path = args.root / record["target_image"]
        target_semidense_path = (
            args.semidense_root
            / Path(record["target_image"]).with_suffix(".npz")
        )
        if not target_semidense_path.exists():
            continue
        target = load_rgb(target_path, args.height, args.width)
        target_np = target.permute(1, 2, 0).numpy()
        target_gray = cv2.undistort(
            gray_uint8(target_np),
            camera_matrix,
            np.asarray(calibration.left_dist, dtype=np.float64),
        )
        target_depth, target_confidence = load_semidense(
            target_semidense_path,
            args.width,
            args.height,
        )
        pair_rows = []
        combined_points = []
        combined_depths = []
        combined_weights = []
        for source_relative, source_frame in zip(
            record["source_images"],
            record["source_frames"],
        ):
            source_semidense_path = (
                args.semidense_root
                / Path(source_relative).with_suffix(".npz")
            )
            if not source_semidense_path.exists():
                continue
            source = load_rgb(
                args.root / source_relative,
                args.height,
                args.width,
            )
            source_np = source.permute(1, 2, 0).numpy()
            source_gray = cv2.undistort(
                gray_uint8(source_np),
                camera_matrix,
                np.asarray(calibration.left_dist, dtype=np.float64),
            )
            source_depth, source_confidence = load_semidense(
                source_semidense_path,
                args.width,
                args.height,
            )
            result = estimate_track(
                target_gray,
                source_gray,
                target_depth,
                target_confidence,
                source_depth,
                source_confidence,
                camera_matrix,
                args,
            )
            if result is None:
                continue
            serializable_result = {
                key: (
                    value.tolist()
                    if isinstance(value, np.ndarray)
                    else value
                )
                for key, value in result.items()
            }
            pair_rows.append(
                {
                    "source_image": source_relative,
                    "source_frame": int(source_frame),
                    **serializable_result,
                }
            )
            result_points = np.asarray(
                result["track_first_points"],
                dtype=np.float64,
            )
            result_depths = np.asarray(
                result["track_first_depth"],
                dtype=np.float64,
            )
            result_reprojection = np.asarray(
                result["track_reprojection"],
                dtype=np.float64,
            )
            track_weight = np.exp(
                -result_reprojection / max(args.ransac_px, 1e-6)
            ) * float(result["inlier_ratio"])
            combined_points.append(result_points)
            combined_depths.append(result_depths)
            combined_weights.append(track_weight)
        if not pair_rows:
            continue
        output_path = (
            args.out
            / Path(record["target_image"]).with_suffix(".npz")
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        base_path = (
            args.base_cache_root
            / Path(record["target_image"]).with_suffix(".npz")
        )
        if base_path.exists():
            with np.load(base_path) as base_data:
                payload = {
                    key: base_data[key] for key in base_data.files
                }
        else:
            payload = {}
        track_depth_map = np.zeros(
            (args.height, args.width),
            dtype=np.float32,
        )
        track_weight_map = np.zeros_like(track_depth_map)
        if combined_points:
            points_array = np.concatenate(combined_points, axis=0)
            depth_array = np.concatenate(combined_depths, axis=0)
            weight_array = np.concatenate(combined_weights, axis=0)
            x = np.round(points_array[:, 0]).astype(int).clip(
                0,
                args.width - 1,
            )
            y = np.round(points_array[:, 1]).astype(int).clip(
                0,
                args.height - 1,
            )
            flat_indices = y * args.width + x
            order = np.argsort(weight_array)
            flat_depth = track_depth_map.reshape(-1)
            flat_weight = track_weight_map.reshape(-1)
            flat_depth[flat_indices[order]] = depth_array[order]
            flat_weight[flat_indices[order]] = weight_array[order]
        payload.update({
            "height": np.asarray(args.height, dtype=np.int32),
            "width": np.asarray(args.width, dtype=np.int32),
            "target_frame": np.asarray(
                int(record["target_frame"]),
                dtype=np.int32,
            ),
            "pairs": np.asarray(json.dumps(pair_rows)),
            "track_depth_map": track_depth_map,
            "track_weight_map": track_weight_map,
        })
        np.savez_compressed(output_path, **payload)
        rows.append(
            {
                "target_image": record["target_image"],
                "scene": record["scene"],
                "pairs": len(pair_rows),
                "tracks_median": float(
                    np.median(
                        [row["cycle_tracks"] for row in pair_rows]
                    )
                ),
                "reprojection_median": float(
                    np.median(
                        [
                            row["reprojection_median"]
                            for row in pair_rows
                        ]
                    )
                ),
                "inlier_ratio_median": float(
                    np.median(
                        [row["inlier_ratio"] for row in pair_rows]
                    )
                ),
            }
        )
        if (frame_index + 1) % 20 == 0:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "processed": frame_index + 1,
                        "total": len(selected),
                        "saved": len(rows),
                    }
                ),
                flush=True,
            )
    summary = {
        "experiment": "temporal_tracks_p8_probe",
        "config": {
            "max_frames": args.max_frames,
            "max_features": args.max_features,
            "ratio": args.ratio,
            "ransac_px": args.ransac_px,
            "min_tracks": args.min_tracks,
            "fold": args.fold,
            "split": args.split,
        },
        "attempted": len(selected),
        "saved": len(rows),
        "tracks_median": float(
            np.median([row["tracks_median"] for row in rows])
        )
        if rows
        else None,
        "reprojection_median": float(
            np.median(
                [row["reprojection_median"] for row in rows]
            )
        )
        if rows
        else None,
        "inlier_ratio_median": float(
            np.median(
                [row["inlier_ratio_median"] for row in rows]
            )
        )
        if rows
        else None,
        "rows": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "temporal_tracks_summary.json").write_text(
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
                    "tracks_median",
                    "reprojection_median",
                    "inlier_ratio_median",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
