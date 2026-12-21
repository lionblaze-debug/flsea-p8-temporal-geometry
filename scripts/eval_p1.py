from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate P1 depth checkpoint")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--anchor-checkpoint", type=Path, default=None)
    parser.add_argument("--bounded-residual-log", type=float, default=0.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--undistort-input", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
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
    parser.add_argument("--trust-region-residual-scale", type=float, default=1.0)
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
    return parser


def main() -> int:
    args = build_parser().parse_args()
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
        persistent_workers=args.workers > 0,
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
            residual_scale=args.trust_region_residual_scale,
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
    anchor_net = None
    if args.bounded_residual_log > 0:
        if args.anchor_checkpoint is None:
            raise ValueError(
                "--anchor-checkpoint is required for bounded residual evaluation"
            )
        anchor_checkpoint = torch.load(
            args.anchor_checkpoint,
            map_location=device,
        )
        anchor_net = DepthNet().to(device)
        anchor_net.load_state_dict(anchor_checkpoint["depth"])
        anchor_net.eval()
    sums = {"abs_rel": 0.0, "sq_rel": 0.0, "rmse": 0.0, "rmse_log": 0.0,
            "d1": 0.0, "d2": 0.0, "d3": 0.0}
    count = 0
    total_pixels = 0
    rows = []
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            depth_gt = batch["depth"].cpu().numpy()
            disp = depth_net(image)[0]
            depth_pred_tensor = disparity_to_depth(disp)
            if anchor_net is not None:
                anchor_pred = disparity_to_depth(
                    anchor_net(image)[0]
                ).clamp(0.3, 13.0)
                delta = torch.log(depth_pred_tensor.clamp_min(1e-5)) - torch.log(
                    anchor_pred.clamp_min(1e-5)
                )
                depth_pred_tensor = anchor_pred * torch.exp(
                    args.bounded_residual_log
                    * torch.tanh(delta / args.bounded_residual_log)
                )
            depth_pred = depth_pred_tensor.cpu().numpy()
            for i in range(depth_gt.shape[0]):
                gt = depth_gt[i, 0]
                pred = depth_pred[i, 0]
                valid = np.isfinite(gt) & np.isfinite(pred) & (gt > 0) & (pred > 0)
                if valid.sum() < 100:
                    continue
                g = gt[valid]
                p = pred[valid]
                scale = float(np.median(g) / max(np.median(p), 1e-8))
                p = p * scale
                ratio = np.maximum(g / p, p / g)
                abs_rel = float(np.mean(np.abs(g - p) / g))
                sq_rel = float(np.mean((g - p) ** 2 / g))
                rmse = float(np.sqrt(np.mean((g - p) ** 2)))
                rmse_log = float(np.sqrt(np.mean((np.log(g) - np.log(p)) ** 2)))
                d1 = float(np.mean(ratio < 1.25))
                d2 = float(np.mean(ratio < 1.25 ** 2))
                d3 = float(np.mean(ratio < 1.25 ** 3))
                sums["abs_rel"] += abs_rel
                sums["sq_rel"] += sq_rel
                sums["rmse"] += rmse
                sums["rmse_log"] += rmse_log
                sums["d1"] += d1
                sums["d2"] += d2
                sums["d3"] += d3
                count += 1
                total_pixels += int(valid.sum())
                if count <= 20:
                    rows.append({"frame": int(batch["frame_id"][i]), "abs_rel": abs_rel})
    metrics = {key: value / max(count, 1) for key, value in sums.items()}
    metrics["frames"] = count
    metrics["valid_pixels"] = total_pixels
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
