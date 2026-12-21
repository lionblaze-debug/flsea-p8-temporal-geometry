from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.mono import DepthNet, disparity_to_depth
from arc_depth.calibration import load_flsea_calibration
from arc_depth.dual_depth import (
    DualDepthNet,
    DynamicRangeDepthNet,
    LowFrequencyResidualDepthNet,
    PhysicsAdaptiveFusionDepthNet,
    PhysicsResidualDepthNet,
    ResidualDepthNet,
)
from arc_depth.prob_depth import (
    ProbabilisticDepthNet,
    ProbabilisticFusionDepthNet,
)
from arc_depth.p1_data import EvalDataset, build_undistort_maps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose depth dynamic range, bins, and geometric structure"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--undistort-input", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--dual-geometry-stream", action="store_true")
    parser.add_argument("--agdd-zero-init-gate", action="store_true")
    parser.add_argument("--agdd-physical-geometry", action="store_true")
    parser.add_argument("--agdd-fusion-scales", default="0,1,2,3")
    parser.add_argument(
        "--geometry-preprocess-mode",
        choices=("legacy", "robust"),
        default="legacy",
    )
    parser.add_argument("--geometry-channel-dropout", type=float, default=0.0)
    parser.add_argument("--agdd-residual", action="store_true")
    parser.add_argument("--agdd-style-gate", action="store_true")
    parser.add_argument("--dynamic-range-head", action="store_true")
    parser.add_argument("--physics-residual-head", action="store_true")
    parser.add_argument("--physics-adaptive-fusion", action="store_true")
    parser.add_argument("--probabilistic", action="store_true")
    parser.add_argument("--prob-fusion", action="store_true")
    parser.add_argument("--prob-hidden", type=int, default=16)
    parser.add_argument("--prob-var-min", type=float, default=1e-4)
    parser.add_argument("--prob-var-max", type=float, default=1.0)
    parser.add_argument("--frequency-residual", action="store_true")
    parser.add_argument("--residual-bound", type=float, default=0.2)
    parser.add_argument("--residual-hidden", type=int, default=16)
    return parser.parse_args()


def median(values: list[float]) -> float:
    return float(np.median(values)) if values else float("nan")


def mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else float("nan")


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    keep = np.isfinite(a) & np.isfinite(b)
    if keep.sum() < 100 or np.std(a[keep]) < 1e-12 or np.std(b[keep]) < 1e-12:
        return None
    value = spearmanr(a[keep], b[keep]).statistic
    return float(value) if np.isfinite(value) else None


def interior_mask(valid: np.ndarray) -> np.ndarray:
    interior = valid.copy()
    interior[:, :-1] &= valid[:, 1:]
    interior[:, 1:] &= valid[:, :-1]
    interior[:-1, :] &= valid[1:, :]
    interior[1:, :] &= valid[:-1, :]
    interior[[0, -1], :] = False
    interior[:, [0, -1]] = False
    return interior


def gradient_magnitude(value: np.ndarray) -> np.ndarray:
    gx, gy = np.gradient(value, axis=(1, 0))
    return np.sqrt(gx**2 + gy**2 + 1e-8)


def analyze_frame(
    image: np.ndarray,
    gt: np.ndarray,
    pred_raw: np.ndarray,
) -> dict[str, object] | None:
    valid = np.isfinite(gt) & np.isfinite(pred_raw) & (gt > 0) & (pred_raw > 0)
    if valid.sum() < 100:
        return None
    g = gt[valid]
    p = pred_raw[valid]
    scale = float(np.median(g) / max(np.median(p), 1e-8))
    pred = pred_raw * scale
    p = p * scale

    valid_ratio = float(valid.mean())
    gt_stats = {
        "mean": float(g.mean()),
        "std": float(g.std()),
        "p10": float(np.percentile(g, 10)),
        "p25": float(np.percentile(g, 25)),
        "p50": float(np.percentile(g, 50)),
        "p75": float(np.percentile(g, 75)),
        "p90": float(np.percentile(g, 90)),
    }
    pred_stats = {
        "mean": float(p.mean()),
        "std": float(p.std()),
        "p10": float(np.percentile(p, 10)),
        "p25": float(np.percentile(p, 25)),
        "p50": float(np.percentile(p, 50)),
        "p75": float(np.percentile(p, 75)),
        "p90": float(np.percentile(p, 90)),
    }
    dynamic = {
        "std_ratio": float(p.std() / max(gt_stats["std"], 1e-8)),
        "iqr_ratio": float(
            (pred_stats["p75"] - pred_stats["p25"])
            / max(gt_stats["p75"] - gt_stats["p25"], 1e-8)
        ),
        "p90_p10_ratio": float(
            (pred_stats["p90"] - pred_stats["p10"])
            / max(gt_stats["p90"] - gt_stats["p10"], 1e-8)
        ),
    }

    depth_edges = np.quantile(g, [0.25, 0.5, 0.75])
    bins = {
        "near": g < depth_edges[0],
        "near_mid": (g >= depth_edges[0]) & (g < depth_edges[1]),
        "mid_far": (g >= depth_edges[1]) & (g < depth_edges[2]),
        "far": g >= depth_edges[2],
    }
    bin_errors = {}
    for name, mask in bins.items():
        if mask.sum() < 20:
            bin_errors[name] = {
                "count": int(mask.sum()),
                "abs_rel": None,
                "rmse": None,
            }
            continue
        ratio = np.maximum(g[mask] / p[mask], p[mask] / g[mask])
        bin_errors[name] = {
            "count": int(mask.sum()),
            "abs_rel": float(np.mean(np.abs(g[mask] - p[mask]) / g[mask])),
            "rmse": float(np.sqrt(np.mean((g[mask] - p[mask]) ** 2))),
            "d1": float(np.mean(ratio < 1.25)),
        }

    interior = interior_mask(valid)
    gt_map = np.where(valid, gt, 0.0)
    pred_map = np.where(valid, pred, 0.0)
    gt_grad = gradient_magnitude(gt_map)
    pred_grad = gradient_magnitude(pred_map)
    gray = np.mean(image, axis=0)
    texture_grad = gradient_magnitude(np.where(valid, gray, 0.0))
    gt_grad_masked = gt_grad[interior]
    pred_grad_masked = pred_grad[interior]
    texture_grad_masked = texture_grad[interior]

    gt_edge_threshold = float(np.quantile(gt_grad_masked, 0.90))
    gt_low_threshold = float(np.quantile(gt_grad_masked, 0.25))
    texture_threshold = float(np.quantile(texture_grad_masked, 0.75))
    edge_mask = interior & (gt_grad >= gt_edge_threshold)
    texture_only = (
        interior
        & (texture_grad >= texture_threshold)
        & (gt_grad <= gt_low_threshold)
    )
    edge_recall = float(
        np.mean(pred_grad[edge_mask]) / max(np.mean(gt_grad[edge_mask]), 1e-8)
    )
    texture_leak = float(
        np.mean(pred_grad[texture_only])
        / max(np.mean(pred_grad_masked), 1e-8)
    )

    sample_size = 20000
    sample_indices = None
    if interior.sum() > sample_size:
        sample_indices = np.random.RandomState(1234).choice(
            int(interior.sum()),
            size=sample_size,
            replace=False,
        )
        flat_gt = gt_grad[interior][sample_indices]
        flat_pred = pred_grad[interior][sample_indices]
        flat_texture = texture_grad[interior][sample_indices]
    else:
        flat_gt = gt_grad_masked
        flat_pred = pred_grad_masked
        flat_texture = texture_grad_masked
    pred_gt_corr = safe_spearman(flat_pred, flat_gt)
    pred_texture_corr = safe_spearman(flat_pred, flat_texture)

    return {
        "valid_ratio": valid_ratio,
        "gt_stats": gt_stats,
        "pred_stats": pred_stats,
        "dynamic": dynamic,
        "depth_bins": bin_errors,
        "gradient": {
            "gt_mean": float(np.mean(gt_grad_masked)),
            "pred_mean": float(np.mean(pred_grad_masked)),
            "mean_ratio": float(
                np.mean(pred_grad_masked) / max(np.mean(gt_grad_masked), 1e-8)
            ),
            "edge_recall": edge_recall,
            "texture_leak": texture_leak,
            "pred_gt_grad_spearman": pred_gt_corr,
            "pred_texture_grad_spearman": pred_texture_corr,
        },
    }


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    undistort_maps = None
    if args.undistort_input:
        calibration = load_flsea_calibration(
            args.root
            / "calibration"
            / "dive1_2025_recalc.yaml"
        )
        undistort_maps = build_undistort_maps(
            calibration.left_k,
            calibration.left_dist,
            calibration.width,
            calibration.height,
            args.width,
            args.height,
        )
    dataset = EvalDataset(
        args.root,
        args.manifest,
        args.height,
        args.width,
        undistort_maps=undistort_maps,
    )
    if args.max_frames:
        dataset.records = dataset.records[: args.max_frames]
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    if args.frequency_residual:
        depth_net = LowFrequencyResidualDepthNet(
            residual_bound=args.residual_bound,
            hidden_channels=args.residual_hidden,
        ).to(device)
    elif args.prob_fusion:
        depth_net = ProbabilisticFusionDepthNet(
            zero_init_gate=args.agdd_zero_init_gate,
            physical_geometry=args.agdd_physical_geometry,
            fusion_scales=tuple(
                int(value) for value in args.agdd_fusion_scales.split(",")
            ),
            style_gate=args.agdd_style_gate,
            hidden_channels=args.prob_hidden,
            var_min=args.prob_var_min,
            var_max=args.prob_var_max,
        ).to(device)
    elif args.probabilistic:
        depth_net = ProbabilisticDepthNet(
            hidden_channels=args.prob_hidden,
            var_min=args.prob_var_min,
            var_max=args.prob_var_max,
        ).to(device)
    elif args.physics_adaptive_fusion:
        depth_net = PhysicsAdaptiveFusionDepthNet().to(device)
    elif args.physics_residual_head:
        depth_net = PhysicsResidualDepthNet().to(device)
    elif args.dynamic_range_head:
        depth_net = DynamicRangeDepthNet().to(device)
    elif args.agdd_residual:
        depth_net = ResidualDepthNet(
            physical_geometry=args.agdd_physical_geometry,
        ).to(device)
    elif args.dual_geometry_stream:
        depth_net = DualDepthNet(
            zero_init_gate=args.agdd_zero_init_gate,
            physical_geometry=args.agdd_physical_geometry,
            fusion_scales=tuple(
                int(value) for value in args.agdd_fusion_scales.split(",")
            ),
            style_gate=args.agdd_style_gate,
            geometry_preprocess_mode=args.geometry_preprocess_mode,
            geometry_channel_dropout=args.geometry_channel_dropout,
        ).to(device)
    else:
        depth_net = DepthNet().to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    depth_net.load_state_dict(checkpoint["depth"])
    depth_net.eval()

    rows = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device)
            pred = disparity_to_depth(depth_net(image)[0]).cpu().numpy()
            gt = batch["depth"].cpu().numpy()
            for index in range(image.shape[0]):
                result = analyze_frame(
                    image[index].cpu().numpy(),
                    gt[index, 0],
                    pred[index, 0],
                )
                if result is None:
                    continue
                result["scene"] = str(batch["scene"][index])
                result["frame"] = int(batch["frame_id"][index])
                rows.append(result)

    def aggregate(key: str) -> dict[str, object]:
        values = [row[key] for row in rows]
        if not values or not isinstance(values[0], dict):
            return {"count": len(values)}
        numeric = {}
        for field in values[0]:
            selected = [value[field] for value in values]
            finite = [value for value in selected if value is not None]
            numeric[field] = {
                "mean": mean(finite) if finite else None,
                "median": median(finite) if finite else None,
                "min": float(np.min(finite)) if finite else None,
                "max": float(np.max(finite)) if finite else None,
            }
        return {
            "count": len(values),
            "fields": numeric,
        }

    scene_rows: dict[str, list[dict]] = {}
    for row in rows:
        scene_rows.setdefault(str(row["scene"]), []).append(row)

    report = {
        "frames": len(rows),
        "A_valid_ratio": {
            "mean": mean([row["valid_ratio"] for row in rows]),
            "median": median([row["valid_ratio"] for row in rows]),
            "min": float(np.min([row["valid_ratio"] for row in rows])),
            "max": float(np.max([row["valid_ratio"] for row in rows])),
        },
        "B_depth_stats": {
            "gt": aggregate("gt_stats")["fields"],
            "pred": aggregate("pred_stats")["fields"],
            "dynamic": aggregate("dynamic")["fields"],
        },
        "C_depth_bins": {
            key: {
                "abs_rel_mean": mean(
                    [row["depth_bins"][key]["abs_rel"] for row in rows]
                ),
                "rmse_mean": mean(
                    [row["depth_bins"][key]["rmse"] for row in rows]
                ),
                "d1_mean": mean(
                    [row["depth_bins"][key]["d1"] for row in rows]
                ),
            }
            for key in ("near", "near_mid", "mid_far", "far")
        },
        "D_gradient": aggregate("gradient")["fields"],
        "per_scene": {
            scene: {
                "frames": len(group),
                "A_valid_ratio": mean(
                    [row["valid_ratio"] for row in group]
                ),
                "dynamic_std_ratio": mean(
                    [row["dynamic"]["std_ratio"] for row in group]
                ),
                "gradient_edge_recall": mean(
                    [row["gradient"]["edge_recall"] for row in group]
                ),
                "gradient_texture_leak": mean(
                    [row["gradient"]["texture_leak"] for row in group]
                ),
                "pred_gt_grad_spearman": median(
                    [
                        row["gradient"]["pred_gt_grad_spearman"]
                        for row in group
                        if row["gradient"]["pred_gt_grad_spearman"] is not None
                    ]
                ),
                "pred_texture_grad_spearman": median(
                    [
                        row["gradient"]["pred_texture_grad_spearman"]
                        for row in group
                        if row["gradient"]["pred_texture_grad_spearman"]
                        is not None
                    ]
                ),
            }
            for scene, group in sorted(scene_rows.items())
        },
        "frames_detail": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "frames_detail"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
