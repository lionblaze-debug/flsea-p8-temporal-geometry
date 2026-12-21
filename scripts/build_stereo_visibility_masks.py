from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.ndimage import binary_dilation


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.p1_data import load_depth, load_rgb, scaled_k
from audit_boundary_gt_confidence import (
    evaluate_frame as evaluate_gt_boundary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build independent stereo visibility masks"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--mask-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames-per-fold", type=int, default=16)
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--min-depth", type=float, default=0.6)
    parser.add_argument("--max-depth", type=float, default=13.0)
    parser.add_argument("--lr-tolerance", type=float, default=1.0)
    parser.add_argument("--occlusion-dilation", type=int, default=1)
    parser.add_argument("--occlusion-relative-gap", type=float, default=0.15)
    parser.add_argument("--edge-quantile", type=float, default=0.90)
    parser.add_argument("--min-outer-gap", type=float, default=0.05)
    parser.add_argument("--min-transition-ratio", type=float, default=0.50)
    parser.add_argument("--max-plateau-ratio", type=float, default=0.50)
    return parser.parse_args()


def tensor_to_gray(image) -> np.ndarray:
    return (
        image.mean(dim=0).cpu().numpy() * 255.0
    ).clip(0, 255).astype(np.uint8)


def right_image_path(root: Path, left_path: str) -> Path:
    path = root / left_path
    text = str(path).replace("/LFT/", "/RGT/")
    name = Path(text).name
    if name.startswith("LFT_"):
        name = "RGT_" + name[len("LFT_") :]
    return Path(text).with_name(name)


def rectify_pair(
    left: np.ndarray,
    right: np.ndarray,
    calibration,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    left_k = scaled_k(
        calibration.left_k,
        calibration.width,
        calibration.height,
        width,
        height,
    ).numpy().astype(np.float64)
    right_k = scaled_k(
        calibration.right_k,
        calibration.width,
        calibration.height,
        width,
        height,
    ).numpy().astype(np.float64)
    transform = calibration.stereo_t_c1_c2
    if transform is None:
        raise ValueError("Missing stereo transform")
    rotation = transform[:3, :3].astype(np.float64)
    translation = transform[:3, 3].astype(np.float64)
    (
        left_rotation,
        right_rotation,
        left_projection,
        right_projection,
        _,
        _,
        _,
    ) = cv2.stereoRectify(
        left_k,
        calibration.left_dist,
        right_k,
        calibration.right_dist,
        (width, height),
        rotation,
        translation,
        flags=cv2.CALIB_ZERO_DISPARITY,
        alpha=0,
    )
    left_map_x, left_map_y = cv2.initUndistortRectifyMap(
        left_k,
        calibration.left_dist,
        left_rotation,
        left_projection,
        (width, height),
        cv2.CV_32FC1,
    )
    right_map_x, right_map_y = cv2.initUndistortRectifyMap(
        right_k,
        calibration.right_dist,
        right_rotation,
        right_projection,
        (width, height),
        cv2.CV_32FC1,
    )
    left_rectified = cv2.remap(
        left,
        left_map_x,
        left_map_y,
        cv2.INTER_LINEAR,
    )
    right_rectified = cv2.remap(
        right,
        right_map_x,
        right_map_y,
        cv2.INTER_LINEAR,
    )
    focal = float(left_projection[0, 0])
    baseline_m = float(np.linalg.norm(translation)) / 1000.0
    return (
        left_rectified,
        right_rectified,
        left_map_x,
        left_map_y,
        focal * baseline_m,
    )


def visibility_masks(
    gt_depth: np.ndarray,
    focal_baseline: float,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    valid_depth = (
        np.isfinite(gt_depth)
        & (gt_depth >= args.min_depth)
        & (gt_depth <= args.max_depth)
    )
    disparity = np.zeros_like(gt_depth, dtype=np.float32)
    disparity[valid_depth] = (
        focal_baseline / np.maximum(gt_depth[valid_depth], 1e-6)
    )
    y_coords, x_coords = np.nonzero(valid_depth)
    projected_x = np.rint(
        x_coords - disparity[y_coords, x_coords]
    ).astype(np.int64)
    inside = (projected_x >= 0) & (projected_x < args.width)
    y_inside = y_coords[inside]
    x_inside = projected_x[inside]
    x_original = x_coords[inside]
    depth_inside = gt_depth[y_inside, x_original]
    order = np.argsort(depth_inside)
    z_buffer = np.full(
        args.height * args.width,
        np.inf,
        dtype=np.float64,
    )
    winner = np.zeros((args.height, args.width), dtype=bool)
    occlusion = np.zeros((args.height, args.width), dtype=bool)
    for index in order:
        y = int(y_inside[index])
        x = int(x_original[index])
        target = y * args.width + int(x_inside[index])
        depth = float(depth_inside[index])
        existing = z_buffer[target]
        tolerance = max(
            0.02,
            args.occlusion_relative_gap * min(depth, existing),
        )
        if depth < existing - tolerance:
            z_buffer[target] = depth
            winner[y, x] = True
        else:
            occlusion[y, x] = True
    in_image = np.zeros((args.height, args.width), dtype=bool)
    in_image[y_inside, x_original] = True
    if args.occlusion_dilation > 0:
        occlusion = binary_dilation(
            occlusion,
            iterations=args.occlusion_dilation,
        )
    return {
        "gt_depth_rectified": gt_depth.astype(np.float32),
        "gt_disparity_rectified": disparity,
        "valid_depth": valid_depth,
        "projected_in_right": in_image,
        "visibility_winner": winner,
        "occlusion_gt": occlusion,
    }


def map_rectified_masks_to_original(
    masks: dict[str, np.ndarray],
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> dict[str, np.ndarray]:
    height, width = map_x.shape
    yy, xx = np.indices((height, width))
    original_x = np.rint(map_x).astype(np.int64)
    original_y = np.rint(map_y).astype(np.int64)
    valid = (
        (original_x >= 0)
        & (original_x < width)
        & (original_y >= 0)
        & (original_y < height)
    )
    output = {}
    for name, value in masks.items():
        target = np.zeros((height, width), dtype=value.dtype)
        target[original_y[valid], original_x[valid]] = value[valid]
        output[name] = target
    output["rectified_map_x"] = map_x.astype(np.float32)
    output["rectified_map_y"] = map_y.astype(np.float32)
    return output


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"frames": 0}
    keys = (
        "valid_fraction",
        "visible_fraction",
        "occlusion_fraction",
        "undefined_fraction",
        "boundary_fraction",
        "step_boundary_fraction",
        "occlusion_boundary_overlap",
    )
    return {
        "frames": len(rows),
        **{
            key: float(np.mean([row[key] for row in rows]))
            for key in keys
        },
    }


def main() -> int:
    args = parse_args()
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    boundary_args = SimpleNamespace(
        edge_quantile=args.edge_quantile,
        min_outer_gap=args.min_outer_gap,
        min_transition_ratio=args.min_transition_ratio,
        max_plateau_ratio=args.max_plateau_ratio,
    )
    fold_rows = {}
    all_rows = []
    for fold in range(args.max_folds):
        records = [
            json.loads(line)
            for line in (
                args.fold_root / f"fold{fold}/{args.split}_eval.jsonl"
            ).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        records = evenly_spaced_rows(records, args.frames_per_fold)
        rows = []
        for record in records:
            left_tensor = load_rgb(
                args.root / record["image"],
                args.height,
                args.width,
            )
            right_tensor = load_rgb(
                right_image_path(args.root, record["image"]),
                args.height,
                args.width,
            )
            left = tensor_to_gray(left_tensor)
            right = tensor_to_gray(right_tensor)
            (
                _left_rect,
                _right_rect,
                left_map_x,
                left_map_y,
                focal_baseline,
            ) = rectify_pair(
                left,
                right,
                calibration,
                args.width,
                args.height,
            )
            gt = (
                load_depth(
                    args.root / record["depth"],
                    args.height,
                    args.width,
                )[0]
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            gt_rectified = cv2.remap(
                gt.astype(np.float32),
                left_map_x,
                left_map_y,
                cv2.INTER_NEAREST,
            ).astype(np.float64)
            masks = visibility_masks(
                gt_rectified,
                focal_baseline,
                args,
            )
            masks = map_rectified_masks_to_original(
                masks,
                left_map_x,
                left_map_y,
            )
            boundary = evaluate_gt_boundary(gt, boundary_args)
            boundary_mask = (
                boundary.get("edge_mask", np.zeros_like(gt, dtype=bool))
                if boundary.get("valid")
                else np.zeros_like(gt, dtype=bool)
            )
            step_mask = (
                boundary.get("step_mask", np.zeros_like(gt, dtype=bool))
                if boundary.get("valid")
                else np.zeros_like(gt, dtype=bool)
            )
            total = masks["valid_depth"].size
            item = {
                "fold": fold,
                "scene": str(record["scene"]),
                "frame": int(record["frame_id"]),
                "valid_fraction": float(
                    masks["valid_depth"].sum() / total
                ),
                "visible_fraction": float(
                    (
                        masks["projected_in_right"]
                        & ~masks["occlusion_gt"]
                    ).sum()
                    / total
                ),
                "occlusion_fraction": float(
                    masks["occlusion_gt"].sum() / total
                ),
                "undefined_fraction": float(
                    (~masks["valid_depth"]).sum() / total
                ),
                "boundary_fraction": float(boundary_mask.sum() / total),
                "step_boundary_fraction": float(step_mask.sum() / total),
                "occlusion_boundary_overlap": float(
                    (
                        masks["occlusion_gt"] & step_mask
                    ).sum()
                    / max(int(step_mask.sum()), 1)
                ),
            }
            rows.append(item)
            relative = Path(str(record["image"])).with_suffix(".npz")
            output_path = args.mask_out / f"fold{fold}" / relative
            output_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output_path,
                **masks,
                gt_boundary_mask=boundary_mask,
                gt_step_boundary_mask=step_mask,
            )
        all_rows.extend(rows)
        fold_rows[f"fold{fold}"] = summarize(rows)
    report = {
        "experiment": "stereo_visibility_mask_audit",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "overall": summarize(all_rows),
        "folds": fold_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
