from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.dual_depth import (
    DualDepthNet,
    DynamicRangeDepthNet,
    PhysicsAdaptiveFusionDepthNet,
    PhysicsResidualDepthNet,
    ResidualDepthNet,
)
from arc_depth.mono import (
    census_error,
    DepthNet,
    PoseNet,
    disparity_to_depth,
    image_texture,
    photometric_error,
    pose_to_matrix,
    reliability_weight,
    smoothness_loss,
    warp_with_transform,
)
from arc_depth.p1_data import (
    EvalDataset,
    TrainTripletDataset,
    build_undistort_maps,
)
from arc_depth.geometry_consistency import (
    ray_consistency_loss,
    surface_normal_consistency_loss,
)
from arc_depth.geometry_supervision import (
    asymmetric_gap_hinge_loss,
    edge_hinge_pair_loss,
    local_stereo_pair_loss,
    quantile_log_depth_loss,
    stratified_quantile_log_depth_loss,
    temporal_scale_range_loss,
)
from arc_depth.gradient_surgery import projected_backward
from arc_depth.photo_features import (
    appearance_feature,
    clahe_rgb,
    dog_magnitude,
    frequency_band_features,
    gradient_magnitude,
    gray_world,
    low_pass_luma,
    luma,
    rayleigh_stretch,
    ulap_proxy,
)
from arc_depth.reliability_net import ReliabilityNet
from arc_depth.stereo_critic import StereoEvidenceCritic
from arc_depth.ulap_reliability import UlapReliabilityHead
from arc_depth.ulap_variance import UlapVarianceHead
from arc_depth.ulap_calibration import physical_prior_risk
from arc_depth.water_prior import icad_matrix, unit_mean_reliability


PHOTO_FEATURE_CHOICES = (
    "raw",
    "color_norm",
    "deveil",
    "color_norm_deveil",
    "grad",
    "dog",
    "freq_low",
    "freq_band",
    "freq_high",
    "clahe",
    "grayworld",
    "rayleigh",
)


def photo_feature_map(image: torch.Tensor, mode: str) -> torch.Tensor:
    if mode in ("raw", "color_norm", "deveil", "color_norm_deveil"):
        return appearance_feature(image, mode)
    if mode == "grad":
        return gradient_magnitude(image)
    if mode == "dog":
        return dog_magnitude(image)
    if mode.startswith("freq_"):
        return frequency_band_features(image)[mode[len("freq_") :]]
    if mode == "clahe":
        return clahe_rgb(image)
    if mode == "grayworld":
        return gray_world(image)
    if mode == "rayleigh":
        return rayleigh_stretch(image)
    raise ValueError(f"unknown photo feature mode: {mode}")


def photo_pair_error(
    target_feature: torch.Tensor,
    warped_feature: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode in (
        "raw",
        "color_norm",
        "deveil",
        "color_norm_deveil",
        "clahe",
        "grayworld",
        "rayleigh",
    ):
        return photometric_error(target_feature, warped_feature)
    return torch.abs(target_feature - warped_feature).mean(dim=1, keepdim=True)


def estimate_ulap_scale(
    ulap: torch.Tensor,
    depth: torch.Tensor,
    valid_mask: torch.Tensor,
    per_image: bool,
    log_domain: bool,
    detach_depth: bool = True,
) -> torch.Tensor:
    eps = 1e-6
    depth_for_ratio = depth.detach() if detach_depth else depth
    if log_domain:
        ratio = torch.log(ulap + eps) - torch.log(depth_for_ratio + eps)
    else:
        ratio = ulap / depth_for_ratio.clamp_min(eps)
    if per_image:
        masked_ratio = torch.where(
            valid_mask,
            ratio,
            torch.full_like(ratio, float("nan")),
        )
        estimate = torch.nanmedian(masked_ratio.flatten(1), dim=1).values
        fallback = ratio.masked_select(valid_mask).median()
        estimate = torch.where(torch.isfinite(estimate), estimate, fallback)
        if log_domain:
            estimate = torch.exp(estimate)
        return estimate.clamp_min(eps).reshape(-1, 1, 1, 1)
    estimate = ratio.masked_select(valid_mask).median()
    if log_domain:
        estimate = torch.exp(estimate)
    return estimate.clamp_min(eps)


def ulap_valid_mask(
    image: torch.Tensor,
    ulap: torch.Tensor,
    valid: torch.Tensor,
    min_signal: float,
    min_intensity: float,
    max_intensity: float,
) -> torch.Tensor:
    gray = luma(image).detach()
    max_channel = image.max(dim=1, keepdim=True).values.detach()
    return (
        valid.float()
        * (ulap >= min_signal).to(valid.dtype)
        * (gray >= min_intensity).to(valid.dtype)
        * (max_channel <= max_intensity).to(valid.dtype)
    )


def sparse_log_depth_loss(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    confidence: torch.Tensor,
    min_points: int,
    center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = []
    coverages = []
    for index in range(depth.shape[0]):
        mask = confidence[index, 0] > 0
        count = int(mask.sum())
        coverages.append(float(count) / max(mask.numel(), 1))
        if count < min_points:
            continue
        predicted = depth[index, 0][mask].clamp_min(1e-6)
        target = sparse_depth[index, 0][mask].clamp_min(1e-6)
        weights = confidence[index, 0][mask]
        log_predicted = torch.log(predicted)
        log_target = torch.log(target)
        if center:
            log_predicted = log_predicted - log_predicted.mean()
            log_target = log_target - log_target.mean()
        error = torch.abs(log_predicted - log_target)
        if not center:
            error = error.clamp(max=math.log(4.0))
        values.append((error * weights).sum() / weights.sum().clamp_min(1e-6))
    if not values:
        return depth.new_zeros(()), depth.new_tensor(
            sum(coverages) / max(len(coverages), 1)
        )
    return torch.stack(values).mean(), depth.new_tensor(
        sum(coverages) / max(len(coverages), 1)
    )


def sparse_disagreement_gate(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    sparse_confidence: torch.Tensor,
    min_points: int,
    low: float,
    width: float,
    strength: float,
    grid_rows: int,
    grid_cols: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    risk_maps = torch.zeros_like(depth.detach())
    support_maps = torch.zeros_like(depth.detach())
    anchor_risks = []
    anchor_counts = []
    for index in range(depth.shape[0]):
        mask = (
            (sparse_confidence[index, 0] > 0)
            & (sparse_depth[index, 0] > 0)
            & torch.isfinite(depth[index, 0])
        )
        count = int(mask.sum())
        anchor_counts.append(float(count) / max(mask.numel(), 1))
        if count < min_points:
            continue
        predicted = depth[index, 0][mask].detach().clamp_min(1e-6)
        independent = sparse_depth[index, 0][mask].clamp_min(1e-6)
        scale = torch.median(independent / predicted).clamp_min(1e-6)
        residual = torch.abs(
            torch.log((predicted * scale).clamp_min(1e-6))
            - torch.log(independent)
        )
        risk = ((residual - low) / max(width, 1e-6)).clamp(0.0, 1.0)
        risk_maps[index, 0][mask] = risk
        support_maps[index, 0][mask] = 1.0
        anchor_risks.append(risk.mean())
    risk_grid = F.adaptive_max_pool2d(
        risk_maps,
        (grid_rows, grid_cols),
    )
    support_grid = F.adaptive_max_pool2d(
        support_maps,
        (grid_rows, grid_cols),
    )
    for kernel in (3, 5, 9):
        expanded_risk = F.max_pool2d(
            risk_grid,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )
        expanded_support = F.max_pool2d(
            support_grid,
            kernel_size=kernel,
            stride=1,
            padding=kernel // 2,
        )
        fill = (support_grid <= 0) & (expanded_support > 0)
        risk_grid = torch.where(fill, expanded_risk, risk_grid)
        support_grid = torch.where(fill, expanded_support, support_grid)
    risk_grid = F.avg_pool2d(
        risk_grid,
        kernel_size=3,
        stride=1,
        padding=1,
    )
    dense_risk = F.interpolate(
        risk_grid,
        size=depth.shape[-2:],
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)
    gate = (1.0 - strength * dense_risk).clamp(0.0, 1.0)
    if anchor_risks:
        anchor_risk = torch.stack(anchor_risks).mean()
    else:
        anchor_risk = depth.new_zeros(())
    support = depth.new_tensor(
        sum(anchor_counts) / max(len(anchor_counts), 1)
    )
    return gate, dense_risk, anchor_risk, support


def stereo_ordinal_loss(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    sparse_confidence: torch.Tensor,
    min_points: int,
    pair_count: int,
    minimum_gap: float,
) -> torch.Tensor:
    losses = []
    for index in range(depth.shape[0]):
        mask = sparse_confidence[index, 0] > 0
        coords = torch.nonzero(mask, as_tuple=False)
        if len(coords) < min_points:
            continue
        count = min(pair_count, max(len(coords), 4))
        first = coords[
            torch.randint(0, len(coords), (count,), device=depth.device)
        ]
        second = coords[
            torch.randint(0, len(coords), (count,), device=depth.device)
        ]
        distinct = torch.any(first != second, dim=1)
        first = first[distinct]
        second = second[distinct]
        if len(first) == 0:
            continue
        stereo_first = sparse_depth[
            index, 0, first[:, 0], first[:, 1]
        ].clamp_min(1e-6)
        stereo_second = sparse_depth[
            index, 0, second[:, 0], second[:, 1]
        ].clamp_min(1e-6)
        ratio = torch.maximum(
            stereo_first / stereo_second,
            stereo_second / stereo_first,
        )
        keep = ratio >= minimum_gap
        first = first[keep]
        second = second[keep]
        stereo_first = stereo_first[keep]
        stereo_second = stereo_second[keep]
        if len(first) == 0:
            continue
        order = torch.sign(stereo_second - stereo_first)
        predicted_first = depth[
            index, 0, first[:, 0], first[:, 1]
        ].clamp_min(1e-6)
        predicted_second = depth[
            index, 0, second[:, 0], second[:, 1]
        ].clamp_min(1e-6)
        rank = torch.log(predicted_second) - torch.log(predicted_first)
        losses.append(F.softplus(-order * rank).mean())
    return torch.stack(losses).mean() if losses else depth.new_zeros(())


def local_sparse_patch_loss(
    depth: torch.Tensor,
    sparse_depth: torch.Tensor,
    confidence: torch.Tensor,
    patch_size: int,
    samples_per_image: int,
    min_points: int,
    rank_pairs: int,
) -> torch.Tensor:
    losses = []
    half = max(patch_size // 2, 1)
    for index in range(depth.shape[0]):
        coords = torch.nonzero(
            confidence[index, 0] > 0,
            as_tuple=False,
        )
        if len(coords) < min_points:
            continue
        sample_count = min(samples_per_image, len(coords))
        selected = torch.randperm(
            len(coords),
            device=depth.device,
        )[:sample_count]
        centers = coords[selected]
        patch_losses = []
        for center in centers:
            y0 = int((center[0] - half).clamp_min(0))
            y1 = int((center[0] + half + 1).clamp_max(depth.shape[-2]))
            x0 = int((center[1] - half).clamp_min(0))
            x1 = int((center[1] + half + 1).clamp_max(depth.shape[-1]))
            local_mask = (
                confidence[index, 0, y0:y1, x0:x1] > 0
            )
            count = int(local_mask.sum())
            if count < min_points:
                continue
            predicted = torch.log(
                depth[
                    index,
                    0,
                    y0:y1,
                    x0:x1,
                ][local_mask].clamp_min(1e-6)
            )
            target = torch.log(
                sparse_depth[
                    index,
                    0,
                    y0:y1,
                    x0:x1,
                ][local_mask].clamp_min(1e-6)
            )
            predicted = predicted - predicted.median()
            target = target - target.median()
            scale_loss = F.smooth_l1_loss(
                predicted,
                target,
                beta=0.05,
            )
            rank_loss = depth.new_zeros(())
            if rank_pairs > 0 and count >= 2:
                pair_count = min(rank_pairs, max(count * 2, 4))
                first = torch.randint(
                    0,
                    count,
                    (pair_count,),
                    device=depth.device,
                )
                second = torch.randint(
                    0,
                    count,
                    (pair_count,),
                    device=depth.device,
                )
                distinct = first != second
                first = first[distinct]
                second = second[distinct]
                gap = torch.abs(target[first] - target[second])
                keep = gap >= 0.02
                first = first[keep]
                second = second[keep]
                if len(first) > 0:
                    order = torch.sign(
                        target[second] - target[first]
                    )
                    predicted_gap = (
                        predicted[second] - predicted[first]
                    )
                    rank_loss = F.softplus(
                        -order * predicted_gap
                    ).mean()
            patch_losses.append(scale_loss + 0.1 * rank_loss)
        if patch_losses:
            losses.append(torch.stack(patch_losses).mean())
    return torch.stack(losses).mean() if losses else depth.new_zeros(())


def seed_all(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def infer_depth_without_bn_update(depth_net, image: torch.Tensor) -> torch.Tensor:
    """Infer a detached depth target without changing BatchNorm statistics."""
    batch_norm_layers = [
        module
        for module in depth_net.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    ]
    momenta = [module.momentum for module in batch_norm_layers]
    for module in batch_norm_layers:
        module.momentum = 0.0
    try:
        with torch.no_grad():
            disparity = depth_net(image)[0]
            depth = disparity_to_depth(disparity).clamp(0.3, 13.0)
    finally:
        for module, momentum in zip(batch_norm_layers, momenta):
            module.momentum = momentum
    return depth


def evaluate_val(
    depth_net,
    root: Path,
    manifest: Path,
    height: int,
    width: int,
    batch_size: int,
    workers: int,
    undistort_maps=None,
) -> Dict[str, float]:
    dataset = EvalDataset(
        root,
        manifest,
        height,
        width,
        undistort_maps=undistort_maps,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
    )
    totals = {"abs_rel": 0.0, "rmse": 0.0, "d1": 0.0}
    count = 0
    device = next(depth_net.parameters()).device
    depth_net.eval()
    with torch.no_grad():
        for batch in loader:
            image = batch["image"].to(device, non_blocking=True)
            depth_gt = batch["depth"].cpu().numpy()
            pred = disparity_to_depth(depth_net(image)[0]).cpu().numpy()
            for index in range(depth_gt.shape[0]):
                gt = depth_gt[index, 0]
                p = pred[index, 0]
                valid = np.isfinite(gt) & np.isfinite(p) & (gt > 0) & (p > 0)
                if valid.sum() < 100:
                    continue
                g = gt[valid]
                p = p[valid]
                scale = float(np.median(g) / max(np.median(p), 1e-8))
                p = p * scale
                ratio = np.maximum(g / p, p / g)
                totals["abs_rel"] += float(np.mean(np.abs(g - p) / g))
                totals["rmse"] += float(np.sqrt(np.mean((g - p) ** 2)))
                totals["d1"] += float(np.mean(ratio < 1.25))
                count += 1
    depth_net.train()
    return {key: value / max(count, 1) for key, value in totals.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="ARC-Depth P1 Monodepth2-style baseline")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument(
        "--undistort-input",
        action="store_true",
        help=(
            "Apply the calibration radtan undistortion map to RGB and "
            "evaluation depth while retaining the scaled pinhole K."
        ),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--k", type=int, nargs="+", default=(1,))
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--val-workers", type=int, default=2)
    parser.add_argument("--best-min-epoch", type=int, default=0)
    parser.add_argument("--rot-scale", type=float, default=0.1)
    parser.add_argument("--pose-scale", type=float, default=0.01)
    parser.add_argument("--pose-weight", type=float, default=1e-4)
    parser.add_argument(
        "--source-aggregation",
        choices=("min", "softmin", "mean"),
        default="min",
    )
    parser.add_argument("--source-softmin-tau", type=float, default=0.02)
    parser.add_argument("--feature-weight", type=float, default=0.0)
    parser.add_argument("--smooth-weight", type=float, default=1e-3)
    parser.add_argument(
        "--smoothness-space",
        choices=("depth", "disparity"),
        default="depth",
    )
    parser.add_argument("--disable-automask", action="store_true")
    parser.add_argument("--multi-scale-photo", action="store_true")
    parser.add_argument(
        "--photo-feature",
        choices=PHOTO_FEATURE_CHOICES,
        default="raw",
    )
    parser.add_argument(
        "--aux-photo-feature",
        choices=("grad", "dog", "freq_low", "freq_band", "freq_high"),
        default="grad",
    )
    parser.add_argument("--aux-photo-weight", type=float, default=0.0)
    parser.add_argument("--lowfreq-photo-weight", type=float, default=0.0)
    parser.add_argument("--lowfreq-sigma", type=float, default=2.5)
    parser.add_argument("--lowfreq-physical-gate", action="store_true")
    parser.add_argument("--lowfreq-temporal-gate", action="store_true")
    parser.add_argument("--lowfreq-min-weight", type=float, default=0.1)
    parser.add_argument("--lowfreq-warmup-epochs", type=int, default=0)
    parser.add_argument("--lowfreq-ramp-epochs", type=int, default=1)
    parser.add_argument("--ulap-weight", type=float, default=0.0)
    parser.add_argument("--ulap-rank-weight", type=float, default=0.0)
    parser.add_argument("--texture-decorr-weight", type=float, default=0.0)
    parser.add_argument("--texture-decorr-geo-gate", action="store_true")
    parser.add_argument(
        "--texture-decorr-gate-mode",
        choices=("inverse_depth", "visual_parallax"),
        default="inverse_depth",
    )
    parser.add_argument("--texture-decorr-gate-scale", type=float, default=1.0)
    parser.add_argument("--texture-decorr-gate-min", type=float, default=0.0)
    parser.add_argument("--texture-decorr-warmup-epochs", type=int, default=0)
    parser.add_argument("--texture-decorr-ramp-epochs", type=int, default=1)
    parser.add_argument("--ulap-warmup-epochs", type=int, default=1)
    parser.add_argument("--ulap-ramp-epochs", type=int, default=2)
    parser.add_argument("--ulap-per-image-scale", action="store_true")
    parser.add_argument("--ulap-log-scale", action="store_true")
    parser.add_argument("--ulap-min-signal", type=float, default=0.0)
    parser.add_argument("--ulap-min-intensity", type=float, default=0.0)
    parser.add_argument("--ulap-max-intensity", type=float, default=1.0)
    parser.add_argument("--ulap-texture-weight", type=float, default=0.0)
    parser.add_argument("--ulap-temporal-weight", type=float, default=0.0)
    parser.add_argument("--learned-ulap-reliability", action="store_true")
    parser.add_argument("--ulap-reliability-reg", type=float, default=0.1)
    parser.add_argument("--ulap-hetero-prior", action="store_true")
    parser.add_argument("--ulap-var-min", type=float, default=0.02)
    parser.add_argument("--ulap-var-max", type=float, default=0.20)
    parser.add_argument("--ulap-var-tau", type=float, default=0.3)
    parser.add_argument(
        "--ulap-var-profile",
        choices=("inverse", "linear", "icad"),
        default="inverse",
        help=(
            "Physical variance direction. 'inverse' preserves the historical "
            "HUPF schedule; 'linear' makes variance increase with ULAP; "
            "'icad' fuses ULAP and ICAD attenuation."
        ),
    )
    parser.add_argument("--ulap-hetero-learnable", action="store_true")
    parser.add_argument("--ulap-variance-invert", action="store_true")
    parser.add_argument("--ulap-photo-var-alpha", type=float, default=0.0)
    parser.add_argument("--ulap-texture-var-alpha", type=float, default=0.0)
    parser.add_argument("--geometry-weight", type=float, default=0.0)
    parser.add_argument("--geometry-photo-gate", action="store_true")
    parser.add_argument("--geometry-photo-tau", type=float, default=0.1)
    parser.add_argument("--detached-geometry-weight", type=float, default=0.0)
    parser.add_argument("--detached-geometry-detach-pose", action="store_true")
    parser.add_argument("--detached-geometry-warmup-epochs", type=int, default=2)
    parser.add_argument("--detached-geometry-ramp-epochs", type=int, default=3)
    parser.add_argument("--rule-reliability", action="store_true")
    parser.add_argument("--tau-p", type=float, default=0.1)
    parser.add_argument("--tau-f", type=float, default=0.2)
    parser.add_argument("--tau-g", type=float, default=0.1)
    parser.add_argument("--init", type=Path, default=None)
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
    parser.add_argument("--anchor-retention-weight", type=float, default=0.0)
    parser.add_argument("--anchor-retention-warmup-epochs", type=int, default=1)
    parser.add_argument("--anchor-retention-ramp-epochs", type=int, default=2)
    parser.add_argument("--agdd-style-gate", action="store_true")
    parser.add_argument("--dynamic-range-head", action="store_true")
    parser.add_argument("--physics-residual-head", action="store_true")
    parser.add_argument("--physics-adaptive-fusion", action="store_true")
    parser.add_argument("--physics-anchor-weight", type=float, default=0.0)
    parser.add_argument("--physics-anchor-warmup-epochs", type=int, default=1)
    parser.add_argument("--physics-anchor-ramp-epochs", type=int, default=3)
    parser.add_argument("--surface-normal-weight", type=float, default=0.0)
    parser.add_argument("--surface-normal-warmup-epochs", type=int, default=1)
    parser.add_argument("--surface-normal-ramp-epochs", type=int, default=2)
    parser.add_argument("--ray-consistency-weight", type=float, default=0.0)
    parser.add_argument("--ray-consistency-warmup-epochs", type=int, default=1)
    parser.add_argument("--ray-consistency-ramp-epochs", type=int, default=2)
    parser.add_argument("--sparse-geometry-root", type=Path, default=None)
    parser.add_argument("--pair-geometry-root", type=Path, default=None)
    parser.add_argument("--sparse-geometry-weight", type=float, default=0.0)
    parser.add_argument("--sparse-geometry-warmup-epochs", type=int, default=1)
    parser.add_argument("--sparse-geometry-ramp-epochs", type=int, default=3)
    parser.add_argument("--sparse-geometry-min-points", type=int, default=8)
    parser.add_argument("--sparse-geometry-uncentered", action="store_true")
    parser.add_argument("--sparse-geometry-edge-protect", action="store_true")
    parser.add_argument("--sparse-edge-dilation", type=int, default=9)
    parser.add_argument(
        "--local-sparse-patch-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--local-sparse-patch-warmup-epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--local-sparse-patch-ramp-epochs",
        type=int,
        default=2,
    )
    parser.add_argument("--local-sparse-patch-size", type=int, default=16)
    parser.add_argument(
        "--local-sparse-patch-samples",
        type=int,
        default=64,
    )
    parser.add_argument(
        "--local-sparse-patch-min-points",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--local-sparse-ranking-pairs",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--sparse-disagreement-photo-gate",
        action="store_true",
    )
    parser.add_argument("--sparse-disagreement-low", type=float, default=0.05)
    parser.add_argument(
        "--sparse-disagreement-width",
        type=float,
        default=0.25,
    )
    parser.add_argument(
        "--sparse-disagreement-strength",
        type=float,
        default=0.75,
    )
    parser.add_argument(
        "--sparse-disagreement-warmup-epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--sparse-disagreement-ramp-epochs",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--sparse-disagreement-grid-rows",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--sparse-disagreement-grid-cols",
        type=int,
        default=80,
    )
    parser.add_argument(
        "--sparse-disagreement-min-support",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--sparse-disagreement-temporal-boost",
        action="store_true",
    )
    parser.add_argument(
        "--sparse-disagreement-temporal-strength",
        type=float,
        default=0.50,
    )
    parser.add_argument(
        "--sparse-disagreement-stereo-boost",
        action="store_true",
    )
    parser.add_argument(
        "--sparse-disagreement-stereo-strength",
        type=float,
        default=0.50,
    )
    parser.add_argument("--stereo-critic-checkpoint", type=Path, default=None)
    parser.add_argument("--stereo-critic-strength", type=float, default=0.8)
    parser.add_argument("--stereo-critic-floor", type=float, default=0.2)
    parser.add_argument("--stereo-ordinal-weight", type=float, default=0.0)
    parser.add_argument("--stereo-ordinal-pairs", type=int, default=256)
    parser.add_argument("--stereo-ordinal-min-gap", type=float, default=1.10)
    parser.add_argument("--stereo-ordinal-min-points", type=int, default=16)
    parser.add_argument("--stereo-ordinal-warmup-epochs", type=int, default=0)
    parser.add_argument("--stereo-ordinal-ramp-epochs", type=int, default=1)
    parser.add_argument("--stereo-quantile-weight", type=float, default=0.0)
    parser.add_argument("--stereo-quantile-min-points", type=int, default=16)
    parser.add_argument("--stereo-quantile-warmup-epochs", type=int, default=1)
    parser.add_argument("--stereo-quantile-ramp-epochs", type=int, default=2)
    parser.add_argument(
        "--stereo-stratified-quantile-weight",
        type=float,
        default=0.0,
    )
    parser.add_argument("--stereo-stratified-grid-rows", type=int, default=3)
    parser.add_argument("--stereo-stratified-grid-cols", type=int, default=3)
    parser.add_argument(
        "--stereo-stratified-min-points",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--stereo-stratified-warmup-epochs",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--stereo-stratified-ramp-epochs",
        type=int,
        default=2,
    )
    parser.add_argument("--stereo-local-pair-weight", type=float, default=0.0)
    parser.add_argument("--stereo-local-pair-min-pairs", type=int, default=16)
    parser.add_argument("--stereo-local-pair-warmup-epochs", type=int, default=1)
    parser.add_argument("--stereo-local-pair-ramp-epochs", type=int, default=2)
    parser.add_argument("--stereo-edge-hinge-weight", type=float, default=0.0)
    parser.add_argument("--stereo-edge-hinge-direct", action="store_true")
    parser.add_argument("--stereo-edge-hinge-min-pairs", type=int, default=4)
    parser.add_argument("--stereo-edge-hinge-margin", type=float, default=0.75)
    parser.add_argument("--stereo-edge-hinge-warmup-epochs", type=int, default=1)
    parser.add_argument("--stereo-edge-hinge-ramp-epochs", type=int, default=2)
    parser.add_argument("--freeze-depth-encoder", action="store_true")
    parser.add_argument("--train-decoder-tail", action="store_true")
    parser.add_argument("--freeze-pose", action="store_true")
    parser.add_argument("--temporal-track-weight", type=float, default=0.0)
    parser.add_argument("--temporal-track-min-points", type=int, default=16)
    parser.add_argument("--temporal-track-warmup-epochs", type=int, default=1)
    parser.add_argument("--temporal-track-ramp-epochs", type=int, default=2)
    parser.add_argument("--temporal-stratified-weight", type=float, default=0.0)
    parser.add_argument("--temporal-stratified-grid-rows", type=int, default=3)
    parser.add_argument("--temporal-stratified-grid-cols", type=int, default=3)
    parser.add_argument("--temporal-stratified-min-points", type=int, default=8)
    parser.add_argument("--temporal-stratified-warmup-epochs", type=int, default=1)
    parser.add_argument("--temporal-stratified-ramp-epochs", type=int, default=2)
    parser.add_argument("--temporal-scale-range-weight", type=float, default=0.0)
    parser.add_argument("--temporal-scale-range-warmup-epochs", type=int, default=1)
    parser.add_argument("--temporal-scale-range-ramp-epochs", type=int, default=2)
    parser.add_argument("--temporal-scale-range-min-points", type=int, default=8)
    parser.add_argument("--temporal-ignore-confidence", action="store_true")
    parser.add_argument("--temporal-sparse-consistency-gate", action="store_true")
    parser.add_argument("--temporal-consistency-tau", type=float, default=0.20)
    parser.add_argument("--temporal-consistency-min-points", type=int, default=2)
    parser.add_argument(
        "--geometry-gradient-projection",
        action="store_true",
    )
    parser.add_argument(
        "--geometry-target-norm-ratio",
        type=float,
        default=0.25,
    )
    parser.add_argument("--stereo-ema-weight", type=float, default=0.0)
    parser.add_argument("--stereo-ema-decay", type=float, default=0.99)
    parser.add_argument("--scale-anchor-root", type=Path, default=None)
    parser.add_argument("--scale-anchor-weight", type=float, default=0.0)
    parser.add_argument("--scale-anchor-warmup-epochs", type=int, default=1)
    parser.add_argument("--scale-anchor-ramp-epochs", type=int, default=2)
    parser.add_argument("--relnet-checkpoint", type=Path, default=None)
    parser.add_argument("--relnet-input-channels", type=int, default=6)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--balance-k", action="store_true")
    parser.add_argument("--adaptive-curriculum", action="store_true")
    parser.add_argument("--advance-coverage", type=float, default=0.65)
    parser.add_argument("--backoff-coverage", type=float, default=0.45)
    parser.add_argument("--min-level-epochs", type=int, default=2)
    parser.add_argument(
        "--reliability-branches",
        nargs="+",
        choices=("p", "f", "g"),
        default=("p", "f", "g"),
    )
    return parser


def make_loader(
    dataset,
    args,
    epoch: int = 0,
    curriculum_level: Optional[int] = None,
    generator=None,
) -> DataLoader:
    sampler = None
    if args.curriculum:
        if args.adaptive_curriculum and curriculum_level is not None:
            level = curriculum_level
        else:
            progress = 0.0
            if args.epochs > 1:
                progress = (epoch - 1) / float(args.epochs - 1)
            level = 0 if progress < 0.33 else (1 if progress < 0.66 else 2)
        weights = []
        for record in dataset.records:
            k = int(record["k"])
            if level == 0:
                weight = 1.0 if k == 1 else 0.0
            elif level == 1:
                weight = {1: 1.0, 2: 0.5}.get(k, 0.0)
            else:
                weight = {1: 1.0, 2: 0.7, 3: 0.4}.get(k, 0.0)
            weights.append(weight)
        base_count = sum(1 for record in dataset.records if int(record["k"]) == 1)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=max(args.batch_size, base_count),
            replacement=True,
            generator=generator,
        )
    elif args.balance_k and args.k != (1,):
        base_count = sum(1 for record in dataset.records if int(record["k"]) == 1)
        weights = [1.0] * len(dataset.records)
        sampler = WeightedRandomSampler(
            weights,
            num_samples=max(args.batch_size, base_count),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0 and sampler is None,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def main() -> int:
    args = build_parser().parse_args()
    seed_all(args.seed, deterministic=args.deterministic)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.deterministic:
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    undistort_maps = (
        build_undistort_maps(
            calibration.left_k,
            calibration.left_dist,
            calibration.width,
            calibration.height,
            args.width,
            args.height,
        )
        if args.undistort_input
        else None
    )
    dataset = TrainTripletDataset(
        root=args.root,
        manifest=args.manifest,
        k_values=tuple(args.k),
        height=args.height,
        width=args.width,
        base_k=calibration.left_k,
        src_width=calibration.width,
        src_height=calibration.height,
        sparse_geometry_root=args.sparse_geometry_root,
        pair_geometry_root=args.pair_geometry_root,
        scale_anchor_root=args.scale_anchor_root,
        undistort_maps=undistort_maps,
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed)
    loader = make_loader(dataset, args, generator=loader_generator)
    (args.out / "config.json").write_text(
        json.dumps(
            {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.physics_adaptive_fusion:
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
    pose_net = PoseNet().to(device)
    if args.init is not None:
        checkpoint = torch.load(args.init, map_location=device)
        adaptive_state = checkpoint["depth"]
        if args.dual_geometry_stream and any(
            key.startswith(("appearance.", "geometry.", "fusion."))
            for key in adaptive_state
        ):
            depth_net.load_state_dict(adaptive_state)
        elif args.physics_adaptive_fusion and any(
            key.startswith(("base.", "geometry.", "local_head.", "style_head."))
            for key in adaptive_state
        ):
            depth_net.load_state_dict(adaptive_state)
        elif (
            args.dual_geometry_stream
            or args.agdd_residual
            or args.dynamic_range_head
            or args.physics_residual_head
            or args.physics_adaptive_fusion
        ):
            depth_net.load_hupf_depth_state(checkpoint["depth"])
        else:
            depth_net.load_state_dict(checkpoint["depth"])
        pose_net.load_state_dict(checkpoint["pose"])
        print(json.dumps({"event": "loaded_init", "path": str(args.init)}), flush=True)
    relnet = None
    if args.relnet_checkpoint is not None:
        relnet = ReliabilityNet(args.relnet_input_channels).to(device)
        rel_checkpoint = torch.load(args.relnet_checkpoint, map_location=device)
        relnet.load_state_dict(rel_checkpoint["relnet"])
        relnet.eval()
        for parameter in relnet.parameters():
            parameter.requires_grad_(False)
        print(
            json.dumps({"event": "loaded_relnet", "path": str(args.relnet_checkpoint)}),
            flush=True,
        )
    stereo_critic = None
    if args.stereo_critic_checkpoint is not None:
        stereo_critic = StereoEvidenceCritic().to(device)
        critic_checkpoint = torch.load(
            args.stereo_critic_checkpoint,
            map_location=device,
        )
        stereo_critic.load_state_dict(critic_checkpoint["critic"])
        stereo_critic.eval()
        for parameter in stereo_critic.parameters():
            parameter.requires_grad_(False)
        print(
            json.dumps(
                {
                    "event": "loaded_stereo_critic",
                    "path": str(args.stereo_critic_checkpoint),
                }
            ),
            flush=True,
        )
    ulap_head = (
        UlapReliabilityHead().to(device)
        if args.learned_ulap_reliability
        else None
    )
    ulap_variance_head = (
        UlapVarianceHead().to(device)
        if args.ulap_hetero_learnable
        else None
    )
    if ulap_head is not None and args.init is not None:
        checkpoint = torch.load(args.init, map_location=device)
        if "ulap_head" in checkpoint:
            ulap_head.load_state_dict(checkpoint["ulap_head"])
    if ulap_variance_head is not None and args.init is not None:
        checkpoint = torch.load(args.init, map_location=device)
        if "ulap_variance_head" in checkpoint:
            ulap_variance_head.load_state_dict(
                checkpoint["ulap_variance_head"]
            )
    if args.freeze_depth_encoder and hasattr(depth_net, "encoder"):
        for parameter in depth_net.encoder.parameters():
            parameter.requires_grad_(False)
    if args.train_decoder_tail and hasattr(depth_net, "decoder"):
        for name, parameter in depth_net.decoder.named_parameters():
            parameter.requires_grad_(
                name.startswith("iconv0")
                or name.startswith("head0")
            )
    if args.freeze_pose:
        for parameter in pose_net.parameters():
            parameter.requires_grad_(False)
    train_parameters = [
        parameter
        for parameter in (
            list(depth_net.parameters())
            + list(pose_net.parameters())
        )
        if parameter.requires_grad
    ]
    if ulap_head is not None:
        train_parameters += list(ulap_head.parameters())
    if ulap_variance_head is not None:
        train_parameters += list(ulap_variance_head.parameters())
    depth_ema_teacher = None
    if args.stereo_ema_weight > 0:
        depth_ema_teacher = copy.deepcopy(depth_net).to(device).eval()
        for parameter in depth_ema_teacher.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(train_parameters, lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    metrics_path = args.out / "train_metrics.jsonl"
    print(
        json.dumps(
            {
                "event": "start",
                "records": len(dataset),
                "batch_size": args.batch_size,
                "batches_per_epoch": len(loader),
                "device": str(device),
            }
        ),
        flush=True,
    )
    global_step = 0
    start = time.time()
    curriculum_level = 0
    level_epochs = 0
    best_loss = float("inf")
    best_val_abs_rel = float("inf")
    for epoch in range(1, args.epochs + 1):
        depth_net.train()
        pose_net.train()
        epoch_loss = 0.0
        epoch_photo = 0.0
        epoch_smooth = 0.0
        epoch_ulap = 0.0
        epoch_aux_photo = 0.0
        epoch_lowfreq_photo = 0.0
        epoch_ulap_temporal = 0.0
        epoch_sparse_geometry = 0.0
        epoch_sparse_coverage = 0.0
        epoch_local_sparse_patch = 0.0
        epoch_sparse_disagreement_risk = 0.0
        epoch_sparse_disagreement_gate = 0.0
        epoch_sparse_disagreement_support = 0.0
        epoch_temporal_track_weight_effective = 0.0
        epoch_sparse_confidence_effective = 0.0
        epoch_scale_anchor = 0.0
        epoch_scale_coverage = 0.0
        epoch_physics_anchor = 0.0
        epoch_anchor_retention = 0.0
        epoch_surface_normal = 0.0
        epoch_ray_consistency = 0.0
        epoch_coverage = 0.0
        epoch_loader = (
            make_loader(
                dataset,
                args,
                epoch,
                curriculum_level,
                generator=loader_generator,
            )
            if args.curriculum
            else loader
        )
        ulap_scale = args.ulap_weight * min(
            max(
                (epoch - args.ulap_warmup_epochs)
                / max(args.ulap_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        lowfreq_scale = args.lowfreq_photo_weight * min(
            max(
                (epoch - args.lowfreq_warmup_epochs)
                / max(args.lowfreq_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        sparse_geometry_scale = args.sparse_geometry_weight * min(
            max(
                (epoch - args.sparse_geometry_warmup_epochs)
                / max(args.sparse_geometry_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        local_sparse_patch_scale = (
            args.local_sparse_patch_weight
            * min(
                max(
                    (
                        epoch
                        - args.local_sparse_patch_warmup_epochs
                    )
                    / max(args.local_sparse_patch_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
        )
        sparse_disagreement_ramp = min(
            max(
                (
                    epoch
                    - args.sparse_disagreement_warmup_epochs
                )
                / max(args.sparse_disagreement_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        sparse_disagreement_strength = (
            args.sparse_disagreement_strength
            * sparse_disagreement_ramp
            if args.sparse_disagreement_photo_gate
            else 0.0
        )
        sparse_disagreement_temporal_strength = (
            args.sparse_disagreement_temporal_strength
            * sparse_disagreement_ramp
            if args.sparse_disagreement_temporal_boost
            else 0.0
        )
        sparse_disagreement_stereo_strength = (
            args.sparse_disagreement_stereo_strength
            * sparse_disagreement_ramp
            if args.sparse_disagreement_stereo_boost
            else 0.0
        )
        stereo_ordinal_scale = args.stereo_ordinal_weight * min(
            max(
                (epoch - args.stereo_ordinal_warmup_epochs)
                / max(args.stereo_ordinal_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        stereo_quantile_scale = args.stereo_quantile_weight * min(
            max(
                (epoch - args.stereo_quantile_warmup_epochs)
                / max(args.stereo_quantile_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        stereo_stratified_scale = (
            args.stereo_stratified_quantile_weight
            * min(
                max(
                    (
                        epoch
                        - args.stereo_stratified_warmup_epochs
                    )
                    / max(args.stereo_stratified_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
        )
        stereo_local_pair_scale = args.stereo_local_pair_weight * min(
            max(
                (epoch - args.stereo_local_pair_warmup_epochs)
                / max(args.stereo_local_pair_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        stereo_edge_hinge_scale = args.stereo_edge_hinge_weight * min(
            max(
                (epoch - args.stereo_edge_hinge_warmup_epochs)
                / max(args.stereo_edge_hinge_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        temporal_track_scale = args.temporal_track_weight * min(
            max(
                (epoch - args.temporal_track_warmup_epochs)
                / max(args.temporal_track_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        temporal_stratified_scale = (
            args.temporal_stratified_weight
            * min(
                max(
                    (
                        epoch
                        - args.temporal_stratified_warmup_epochs
                    )
                    / max(args.temporal_stratified_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
        )
        temporal_scale_range_scale = (
            args.temporal_scale_range_weight
            * min(
                max(
                    (
                        epoch
                        - args.temporal_scale_range_warmup_epochs
                    )
                    / max(args.temporal_scale_range_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
        )
        scale_anchor_scale = args.scale_anchor_weight * min(
            max(
                (epoch - args.scale_anchor_warmup_epochs)
                / max(args.scale_anchor_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        physics_anchor_scale = args.physics_anchor_weight * min(
            max(
                (epoch - args.physics_anchor_warmup_epochs)
                / max(args.physics_anchor_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        anchor_retention_scale = args.anchor_retention_weight * min(
            max(
                (epoch - args.anchor_retention_warmup_epochs)
                / max(args.anchor_retention_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        surface_normal_scale = args.surface_normal_weight * min(
            max(
                (epoch - args.surface_normal_warmup_epochs)
                / max(args.surface_normal_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        ray_consistency_scale = args.ray_consistency_weight * min(
            max(
                (epoch - args.ray_consistency_warmup_epochs)
                / max(args.ray_consistency_ramp_epochs, 1),
                0.0,
            ),
            1.0,
        )
        for batch in epoch_loader:
            detached_geometry_scale = args.detached_geometry_weight * min(
                max(
                    (epoch - args.detached_geometry_warmup_epochs)
                    / max(args.detached_geometry_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
            texture_decorr_scale = args.texture_decorr_weight * min(
                max(
                    (epoch - args.texture_decorr_warmup_epochs)
                    / max(args.texture_decorr_ramp_epochs, 1),
                    0.0,
                ),
                1.0,
            )
            target = batch["target"].to(device, non_blocking=True)
            sources = batch["sources"].to(device, non_blocking=True)
            k = batch["k"].to(device, non_blocking=True)
            sparse_depth = batch["sparse_depth"].to(device, non_blocking=True)
            sparse_confidence = batch["sparse_mask"].to(
                device, non_blocking=True
            )
            sparse_edge = batch["sparse_edge_mask"].to(
                device, non_blocking=True
            )
            stereo_pairs = batch["stereo_pairs"].to(
                device,
                non_blocking=True,
            )
            stereo_pair_target = batch["stereo_pair_target"].to(
                device,
                non_blocking=True,
            )
            stereo_pair_mask = batch["stereo_pair_mask"].to(
                device,
                non_blocking=True,
            )
            stereo_pair_kind = batch["stereo_pair_kind"].to(
                device,
                non_blocking=True,
            )
            temporal_track_depth = batch["temporal_track_depth"].to(
                device,
                non_blocking=True,
            )
            temporal_track_weight = batch["temporal_track_weight"].to(
                device,
                non_blocking=True,
            )
            scale_depth = batch["scale_depth"].to(device, non_blocking=True)
            scale_confidence = batch["scale_mask"].to(
                device, non_blocking=True
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                disp_outputs = depth_net(target)
                disp = disp_outputs[0]
                depth = disparity_to_depth(disp).clamp(0.3, 13.0)
                anchor_retention = torch.zeros((), device=device)
                if (
                    anchor_retention_scale > 0
                    and isinstance(depth_net, ResidualDepthNet)
                ):
                    with torch.no_grad():
                        base_depth = disparity_to_depth(
                            depth_net.base(target)[0]
                        ).clamp(0.3, 13.0)
                    anchor_retention = torch.abs(
                        torch.log(depth.clamp_min(1e-4))
                        - torch.log(base_depth.clamp_min(1e-4))
                    ).mean()
                reprojection = []
                identity = []
                valid_maps = []
                pose_regs = []
                warped_sources = []
                geometry_terms = []
                geometry_weights = []
                detached_geometry_terms = []
                detached_geometry_weights = []
                ray_terms = []
                geo_maps = []
                parallax_maps = []
                visual_parallax_maps = []
                aux_photo_maps = []
                ulap_temporal_terms = []
                multi_scale_reprojection = (
                    [[] for _ in disp_outputs] if args.multi_scale_photo else None
                )
                multi_scale_identity = (
                    [[] for _ in disp_outputs] if args.multi_scale_photo else None
                )
                multi_scale_valid = (
                    [[] for _ in disp_outputs] if args.multi_scale_photo else None
                )
                target_photo_feature = photo_feature_map(target, args.photo_feature)
                target_aux_feature = (
                    photo_feature_map(target, args.aux_photo_feature)
                    if args.aux_photo_weight > 0
                    else None
                )
                if args.ulap_temporal_weight > 0:
                    target_ulap_temporal = ulap_proxy(target).detach()
                    target_temporal_mask = ulap_valid_mask(
                        target,
                        target_ulap_temporal,
                        torch.ones_like(depth),
                        args.ulap_min_signal,
                        args.ulap_min_intensity,
                        args.ulap_max_intensity,
                    )
                    target_temporal_scale = estimate_ulap_scale(
                        target_ulap_temporal,
                        depth,
                        target_temporal_mask.bool(),
                        per_image=True,
                        log_domain=args.ulap_log_scale,
                        detach_depth=False,
                    )
                for source_index in range(sources.shape[1]):
                    source = sources[:, source_index]
                    params = pose_net(target, source)
                    pose_regs.append(
                        params[:, :3].pow(2).mean() + params[:, 3:].pow(2).mean()
                    )
                    transform = pose_to_matrix(
                        params[:, :3] * args.rot_scale,
                        params[:, 3:] * args.pose_scale,
                    )
                    translation = params[:, :3] * args.rot_scale
                    baseline = torch.linalg.norm(translation, dim=1).reshape(
                        -1, 1, 1, 1
                    )
                    parallax_maps.append(1.0 / (baseline / depth + 1e-6))
                    visual_parallax_maps.append(
                        baseline / depth.clamp_min(1e-6)
                    )
                    if args.multi_scale_photo:
                        for scale_index, scale_disp in enumerate(disp_outputs):
                            scale_height, scale_width = scale_disp.shape[-2:]
                            if (
                                scale_height == args.height
                                and scale_width == args.width
                            ):
                                scale_target = target
                                scale_source = source
                                scale_k = k
                            else:
                                scale_target = F.interpolate(
                                    target,
                                    size=(scale_height, scale_width),
                                    mode="bilinear",
                                    align_corners=False,
                                )
                                scale_source = F.interpolate(
                                    source,
                                    size=(scale_height, scale_width),
                                    mode="bilinear",
                                    align_corners=False,
                                )
                                scale_k = k.clone()
                                scale_k[:, 0, :] *= scale_width / args.width
                                scale_k[:, 1, :] *= scale_height / args.height
                            scale_depth = disparity_to_depth(scale_disp).clamp(
                                0.3, 13.0
                            )
                            scale_warped, scale_valid = warp_with_transform(
                                scale_source,
                                scale_depth,
                                scale_k,
                                transform,
                            )
                            multi_scale_reprojection[scale_index].append(
                                photometric_error(scale_target, scale_warped)
                            )
                            multi_scale_identity[scale_index].append(
                                photometric_error(scale_target, scale_source)
                            )
                            multi_scale_valid[scale_index].append(scale_valid)
                    warped, valid = warp_with_transform(source, depth, k, transform)
                    warped_sources.append(warped)
                    source_photo_feature = photo_feature_map(source, args.photo_feature)
                    warped_photo_feature = photo_feature_map(warped, args.photo_feature)
                    if target_aux_feature is not None:
                        warped_aux_feature = photo_feature_map(
                            warped, args.aux_photo_feature
                        )
                        aux_photo_maps.append(
                            photo_pair_error(
                                target_aux_feature,
                                warped_aux_feature,
                                args.aux_photo_feature,
                            )
                        )
                    if args.ulap_temporal_weight > 0:
                        source_depth_temporal = infer_depth_without_bn_update(
                            depth_net, source
                        )
                        source_ulap_temporal = ulap_proxy(source).detach()
                        source_temporal_mask = ulap_valid_mask(
                            source,
                            source_ulap_temporal,
                            torch.ones_like(source_depth_temporal),
                            args.ulap_min_signal,
                            args.ulap_min_intensity,
                            args.ulap_max_intensity,
                        )
                        source_temporal_scale = estimate_ulap_scale(
                            source_ulap_temporal,
                            source_depth_temporal,
                            source_temporal_mask.bool(),
                            per_image=True,
                            log_domain=args.ulap_log_scale,
                        )
                        ulap_temporal_terms.append(
                            torch.abs(
                                torch.log(target_temporal_scale + 1e-6)
                                - torch.log(source_temporal_scale + 1e-6)
                            ).mean()
                        )
                    if (
                        relnet is not None
                        or args.geometry_photo_gate
                        or (
                            args.rule_reliability
                            and "g" in args.reliability_branches
                        )
                    ):
                        source_depth = infer_depth_without_bn_update(
                            depth_net, source
                        )
                        warped_depth, depth_valid = warp_with_transform(
                            source_depth, depth.detach(), k, transform.detach()
                        )
                        geo_map = torch.abs(depth.detach() - warped_depth) / (
                            depth.detach() + 1e-6
                        )
                        geo_maps.append(geo_map * depth_valid)
                    if args.geometry_weight > 0:
                        source_depth = disparity_to_depth(depth_net(source)[0]).clamp(0.3, 13.0)
                        warped_depth, depth_valid = warp_with_transform(
                            source_depth, depth, k, transform
                        )
                        geo_error = torch.abs(depth - warped_depth) / (depth + 1e-6)
                        geometry_terms.append((geo_error * depth_valid).sum())
                        geometry_weights.append(depth_valid.sum())
                    if detached_geometry_scale > 0:
                        source_depth_detached = infer_depth_without_bn_update(
                            depth_net, source
                        )
                        geometry_transform = (
                            transform.detach()
                            if args.detached_geometry_detach_pose
                            else transform
                        )
                        warped_depth_detached, detached_valid = warp_with_transform(
                            source_depth_detached,
                            depth.detach(),
                            k,
                            geometry_transform,
                        )
                        detached_error = torch.abs(
                            depth - warped_depth_detached
                        ) / (
                            depth + warped_depth_detached + 1e-6
                        )
                        detached_mask = detached_valid * (
                            warped_depth_detached > 0
                        ).to(detached_valid.dtype)
                        detached_geometry_terms.append(
                            (detached_error * detached_mask).sum()
                        )
                        detached_geometry_weights.append(detached_mask.sum())
                    reprojection.append(
                        photo_pair_error(
                            target_photo_feature,
                            warped_photo_feature,
                            args.photo_feature,
                        )
                    )
                    identity.append(
                        photo_pair_error(
                            target_photo_feature,
                            source_photo_feature,
                            args.photo_feature,
                        )
                    )
                    if ray_consistency_scale > 0:
                        source_depth_ray = infer_depth_without_bn_update(
                            depth_net, source
                        )
                        warped_depth_ray, ray_valid = warp_with_transform(
                            source_depth_ray,
                            depth,
                            k,
                            transform,
                        )
                        ray_terms.append(
                            ray_consistency_loss(
                                depth,
                                warped_depth_ray,
                                ray_valid,
                            )
                        )
                    valid_maps.append(valid)
                multi_scale_photo = torch.zeros((), device=device)
                if args.multi_scale_photo:
                    scale_weights = (0.5, 0.25, 0.125)
                    for scale_index, scale_weight in zip(
                        range(1, len(disp_outputs)),
                        scale_weights,
                    ):
                        scale_reproj = torch.min(
                            torch.cat(
                                multi_scale_reprojection[scale_index],
                                dim=1,
                            ),
                            dim=1,
                            keepdim=True,
                        )[0]
                        scale_identity = torch.min(
                            torch.cat(
                                multi_scale_identity[scale_index],
                                dim=1,
                            ),
                            dim=1,
                            keepdim=True,
                        )[0]
                        scale_valid = torch.max(
                            torch.cat(multi_scale_valid[scale_index], dim=1),
                            dim=1,
                            keepdim=True,
                        )[0]
                        scale_mask = (
                            scale_valid
                            if args.disable_automask
                            else (scale_reproj < scale_identity).float()
                            * scale_valid
                        )
                        scale_photo = (
                            scale_reproj * scale_mask
                        ).sum() / scale_mask.sum().clamp(min=1.0)
                        scale_invalid = 1.0 - scale_valid
                        scale_photo = scale_photo + 0.05 * (
                            scale_reproj * scale_invalid
                        ).sum() / scale_invalid.sum().clamp(min=1.0)
                        multi_scale_photo = (
                            multi_scale_photo + scale_weight * scale_photo
                        )
                reprojection_stack = torch.cat(reprojection, dim=1)
                identity_stack = torch.cat(identity, dim=1)
                if args.source_aggregation == "softmin":
                    tau = max(args.source_softmin_tau, 1e-6)
                    min_reproj = -tau * torch.logsumexp(
                        -reprojection_stack / tau,
                        dim=1,
                        keepdim=True,
                    )
                    min_identity = -tau * torch.logsumexp(
                        -identity_stack / tau,
                        dim=1,
                        keepdim=True,
                    )
                elif args.source_aggregation == "mean":
                    min_reproj = reprojection_stack.mean(
                        dim=1,
                        keepdim=True,
                    )
                    min_identity = identity_stack.mean(
                        dim=1,
                        keepdim=True,
                    )
                else:
                    min_reproj = reprojection_stack.min(
                        dim=1,
                        keepdim=True,
                    )[0]
                    min_identity = identity_stack.min(
                        dim=1,
                        keepdim=True,
                    )[0]
                valid = torch.max(torch.cat(valid_maps, dim=1), dim=1, keepdim=True)[0]
                automask = (
                    valid
                    if args.disable_automask
                    else (min_reproj < min_identity).float() * valid
                )
                critic_weight = torch.ones_like(automask)
                if stereo_critic is not None:
                    with torch.no_grad():
                        critic_risk = torch.sigmoid(
                            stereo_critic(target, depth.detach())
                        )
                    critic_weight = (
                        1.0
                        - args.stereo_critic_strength * critic_risk
                    ).clamp(args.stereo_critic_floor, 1.0)
                photo_weight_map = automask * critic_weight
                sparse_disagreement_risk = torch.zeros(
                    (),
                    device=device,
                )
                sparse_disagreement_gate_map = torch.ones_like(depth)
                sparse_disagreement_anchor_risk = torch.zeros(
                    (),
                    device=device,
                )
                sparse_disagreement_support = torch.zeros(
                    (),
                    device=device,
                )
                temporal_track_weight_for_loss = temporal_track_weight
                sparse_confidence_for_loss = sparse_confidence
                if (
                    sparse_disagreement_strength > 0
                    or sparse_disagreement_temporal_strength > 0
                    or sparse_disagreement_stereo_strength > 0
                ):
                    (
                        sparse_disagreement_gate_map,
                        sparse_disagreement_risk,
                        sparse_disagreement_anchor_risk,
                        sparse_disagreement_support,
                    ) = sparse_disagreement_gate(
                        depth,
                        sparse_depth,
                        sparse_confidence,
                        args.sparse_disagreement_min_support,
                        args.sparse_disagreement_low,
                        args.sparse_disagreement_width,
                        sparse_disagreement_strength,
                        args.sparse_disagreement_grid_rows,
                        args.sparse_disagreement_grid_cols,
                    )
                    if sparse_disagreement_strength > 0:
                        photo_weight_map = (
                            photo_weight_map * sparse_disagreement_gate_map
                        )
                    if sparse_disagreement_temporal_strength > 0:
                        temporal_track_weight_for_loss = (
                            temporal_track_weight
                            * (
                                1.0
                                + sparse_disagreement_temporal_strength
                                * sparse_disagreement_risk
                            )
                        )
                    if sparse_disagreement_stereo_strength > 0:
                        sparse_confidence_for_loss = (
                            sparse_confidence
                            * (
                                1.0
                                + sparse_disagreement_stereo_strength
                                * sparse_disagreement_risk
                            )
                        )
                photo = (
                    min_reproj * photo_weight_map
                ).sum() / photo_weight_map.sum().clamp(min=1.0)
                invalid = 1.0 - valid
                photo = photo + 0.05 * (min_reproj * invalid).sum() / (
                    invalid.sum().clamp(min=1.0)
                )
                photo = photo + multi_scale_photo
                lowfreq_photo = torch.zeros((), device=device)
                if lowfreq_scale > 0:
                    target_low = low_pass_luma(
                        target,
                        sigma=args.lowfreq_sigma,
                    )
                    lowfreq_maps = []
                    physical_gate = None
                    if args.lowfreq_physical_gate:
                        physics_risk = physical_prior_risk(target)["score"]
                        physical_gate = (
                            args.lowfreq_min_weight
                            + (1.0 - args.lowfreq_min_weight)
                            * (1.0 - physics_risk)
                        ).detach()
                    for warped in warped_sources:
                        low_error = torch.abs(
                            target_low
                            - low_pass_luma(
                                warped,
                                sigma=args.lowfreq_sigma,
                            )
                        )
                        if physical_gate is not None:
                            low_error = low_error * physical_gate
                        lowfreq_maps.append(low_error)
                    lowfreq_map = torch.min(
                        torch.stack(lowfreq_maps, dim=1),
                        dim=1,
                        keepdim=True,
                    )[0]
                    lowfreq_mask = automask
                    if args.lowfreq_temporal_gate:
                        lowfreq_mask = lowfreq_mask * valid_float
                    lowfreq_photo = (
                        lowfreq_map * lowfreq_mask
                    ).sum() / lowfreq_mask.sum().clamp(min=1.0)
                parallax_map = torch.stack(parallax_maps, dim=1).mean(dim=1)
                visual_parallax_map = torch.stack(
                    visual_parallax_maps,
                    dim=1,
                ).mean(dim=1)
                valid_float = valid.float()
                edge_protect = None
                if args.sparse_geometry_edge_protect:
                    dilation = max(1, int(args.sparse_edge_dilation) | 1)
                    edge_protect = F.max_pool2d(
                        sparse_edge,
                        kernel_size=dilation,
                        stride=1,
                        padding=dilation // 2,
                    ).clamp(0.0, 1.0)
                smooth_input = (
                    disp
                    if args.smoothness_space == "disparity"
                    else depth
                )
                smooth = smoothness_loss(
                    smooth_input,
                    target,
                    protect_mask=edge_protect,
                )
                texture_decorr = torch.zeros((), device=device)
                sparse_geometry, sparse_coverage = sparse_log_depth_loss(
                    depth,
                    sparse_depth,
                    sparse_confidence_for_loss,
                    args.sparse_geometry_min_points,
                    center=not args.sparse_geometry_uncentered,
                )
                local_sparse_patch = (
                    local_sparse_patch_loss(
                        depth,
                        sparse_depth,
                        sparse_confidence,
                        args.local_sparse_patch_size,
                        args.local_sparse_patch_samples,
                        args.local_sparse_patch_min_points,
                        args.local_sparse_ranking_pairs,
                    )
                    if local_sparse_patch_scale > 0
                    else torch.zeros((), device=device)
                )
                stereo_ordinal = stereo_ordinal_loss(
                    depth,
                    sparse_depth,
                    sparse_confidence_for_loss,
                    args.stereo_ordinal_min_points,
                    args.stereo_ordinal_pairs,
                    args.stereo_ordinal_min_gap,
                )
                stereo_quantile = (
                    quantile_log_depth_loss(
                        depth,
                        sparse_depth,
                        sparse_confidence_for_loss,
                        min_points=args.stereo_quantile_min_points,
                        weighted=sparse_disagreement_stereo_strength > 0,
                    )
                    if args.stereo_quantile_weight > 0
                    else torch.zeros((), device=device)
                )
                stereo_stratified = (
                    stratified_quantile_log_depth_loss(
                        depth,
                        sparse_depth,
                        sparse_confidence_for_loss,
                        grid_rows=args.stereo_stratified_grid_rows,
                        grid_cols=args.stereo_stratified_grid_cols,
                        min_points=args.stereo_stratified_min_points,
                        weighted=sparse_disagreement_stereo_strength > 0,
                    )
                    if args.stereo_stratified_quantile_weight > 0
                    else torch.zeros((), device=device)
                )
                temporal_track_loss, temporal_track_coverage = (
                    sparse_log_depth_loss(
                        depth,
                        temporal_track_depth,
                        temporal_track_weight_for_loss,
                        args.temporal_track_min_points,
                    )
                    if args.temporal_track_weight > 0
                    else (
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                    )
                )
                temporal_stratified = (
                    stratified_quantile_log_depth_loss(
                        depth,
                        temporal_track_depth,
                        temporal_track_weight_for_loss,
                        grid_rows=args.temporal_stratified_grid_rows,
                        grid_cols=args.temporal_stratified_grid_cols,
                        min_points=args.temporal_stratified_min_points,
                    )
                    if args.temporal_stratified_weight > 0
                    else torch.zeros((), device=device)
                )
                (
                    temporal_scale_range,
                    temporal_scale,
                    temporal_range,
                    temporal_rank,
                    temporal_scale_range_coverage,
                    temporal_consistency_gate,
                ) = (
                    temporal_scale_range_loss(
                        depth,
                        temporal_track_depth,
                        temporal_track_weight_for_loss,
                        independent_depth=sparse_depth,
                        independent_weight=sparse_confidence,
                        grid_rows=args.temporal_stratified_grid_rows,
                        grid_cols=args.temporal_stratified_grid_cols,
                        min_points=args.temporal_scale_range_min_points,
                        ignore_confidence=args.temporal_ignore_confidence,
                        consistency_gate=args.temporal_sparse_consistency_gate,
                        consistency_tau=args.temporal_consistency_tau,
                        consistency_min_points=(
                            args.temporal_consistency_min_points
                        ),
                    )
                    if args.temporal_scale_range_weight > 0
                    else (
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                        torch.zeros((), device=device),
                    )
                )
                local_pair_total = torch.zeros((), device=device)
                local_pair_smooth = torch.zeros((), device=device)
                local_pair_edge = torch.zeros((), device=device)
                if args.stereo_local_pair_weight > 0:
                    (
                        local_pair_total,
                        local_pair_smooth,
                        local_pair_edge,
                    ) = local_stereo_pair_loss(
                        depth,
                        stereo_pairs,
                        stereo_pair_target,
                        stereo_pair_mask,
                        stereo_pair_kind,
                        min_pairs=args.stereo_local_pair_min_pairs,
                    )
                edge_hinge_fn = (
                    asymmetric_gap_hinge_loss
                    if args.stereo_edge_hinge_direct
                    else edge_hinge_pair_loss
                )
                edge_hinge = (
                    edge_hinge_fn(
                        depth,
                        stereo_pairs,
                        stereo_pair_target,
                        stereo_pair_mask,
                        stereo_pair_kind,
                        min_pairs=args.stereo_edge_hinge_min_pairs,
                        margin=args.stereo_edge_hinge_margin,
                    )
                    if args.stereo_edge_hinge_weight > 0
                    else torch.zeros((), device=device)
                )
                geometry_objective = (
                    local_sparse_patch_scale * local_sparse_patch
                    + stereo_quantile_scale * stereo_quantile
                    + stereo_stratified_scale * stereo_stratified
                    + temporal_track_scale * temporal_track_loss
                    + temporal_stratified_scale * temporal_stratified
                    + temporal_scale_range_scale * temporal_scale_range
                    + stereo_local_pair_scale * local_pair_total
                    + stereo_edge_hinge_scale * edge_hinge
                )
                stereo_ema = torch.zeros((), device=device)
                if (
                    depth_ema_teacher is not None
                    and args.stereo_ema_weight > 0
                ):
                    with torch.no_grad():
                        teacher_depth = disparity_to_depth(
                            depth_ema_teacher(target)[0]
                        ).clamp(0.3, 13.0)
                    if stereo_critic is not None:
                        ema_support = valid_float * critic_risk
                    else:
                        ema_support = valid_float
                    ema_error = torch.abs(
                        torch.log(depth.clamp_min(1e-6))
                        - torch.log(teacher_depth.clamp_min(1e-6))
                    )
                    if ema_support.sum() > 0:
                        stereo_ema = (
                            ema_error * ema_support
                        ).sum() / ema_support.sum().clamp_min(1.0)
                scale_anchor, scale_coverage = sparse_log_depth_loss(
                    depth,
                    scale_depth,
                    scale_confidence,
                    1,
                )
                physics_anchor = torch.zeros((), device=device)
                if physics_anchor_scale > 0 and hasattr(depth_net, "anchor_loss"):
                    physics_anchor = depth_net.anchor_loss(target, depth)
                surface_normal = torch.zeros((), device=device)
                if surface_normal_scale > 0:
                    surface_normal = surface_normal_consistency_loss(
                        depth,
                        target,
                        k,
                        valid_float,
                    )
                ray_consistency = torch.zeros((), device=device)
                if ray_terms:
                    ray_consistency = torch.stack(ray_terms).mean()
                if args.texture_decorr_weight > 0:
                    texture_map = image_texture(target).detach()
                    depth_dx = F.pad(
                        depth[:, :, :, 1:] - depth[:, :, :, :-1],
                        (0, 1, 0, 0),
                    )
                    depth_dy = F.pad(
                        depth[:, :, 1:, :] - depth[:, :, :-1, :],
                        (0, 0, 0, 1),
                    )
                    depth_grad_map = torch.sqrt(
                        depth_dx.square() + depth_dy.square() + 1e-8
                    )
                    decorr_count = valid_float.sum(
                        dim=(1, 2, 3), keepdim=True
                    ).clamp_min(1.0)
                    depth_mean = (
                        depth_grad_map * valid_float
                    ).sum(dim=(1, 2, 3), keepdim=True) / decorr_count
                    texture_mean = (
                        texture_map * valid_float
                    ).sum(dim=(1, 2, 3), keepdim=True) / decorr_count
                    depth_centered = (
                        depth_grad_map - depth_mean
                    ) * valid_float
                    texture_centered = (
                        texture_map - texture_mean
                    ) * valid_float
                    decorr_cov = (
                        depth_centered * texture_centered
                    ).sum(dim=(1, 2, 3), keepdim=True)
                    decorr_var_depth = depth_centered.square().sum(
                        dim=(1, 2, 3), keepdim=True
                    )
                    decorr_var_texture = texture_centered.square().sum(
                        dim=(1, 2, 3), keepdim=True
                    )
                    decorr_corr = decorr_cov / torch.sqrt(
                        decorr_var_depth * decorr_var_texture + 1e-8
                    )
                    if args.texture_decorr_geo_gate:
                        parallax_detached = (
                            visual_parallax_map.detach()
                            if args.texture_decorr_gate_mode
                            == "visual_parallax"
                            else parallax_map.detach()
                        )
                        parallax_scale = torch.quantile(
                            parallax_detached.float().flatten(1),
                            0.95,
                            dim=1,
                        ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
                        parallax_norm = (
                            parallax_detached / parallax_scale
                        ).clamp(0.0, 1.0)
                        decorr_gate = (
                            1.0
                            - args.texture_decorr_gate_scale * parallax_norm
                        ).clamp(
                            min=args.texture_decorr_gate_min,
                            max=1.0,
                        )
                    else:
                        decorr_gate = 1.0
                    texture_decorr = (
                        decorr_corr.square() * decorr_gate
                    ).mean()
                pose_reg = torch.stack(pose_regs).mean()
                ulap_loss = torch.zeros((), device=device)
                ulap_rank = torch.zeros((), device=device)
                ulap_variance_mean = torch.zeros((), device=device)
                ulap_reliability_penalty = torch.zeros((), device=device)
                if ulap_scale > 0:
                    ulap = ulap_proxy(target).detach()
                    with torch.no_grad():
                        gray = luma(target).detach()
                        max_channel = target.max(dim=1, keepdim=True).values.detach()
                        ulap_mask = (
                            valid_float
                            * (ulap >= args.ulap_min_signal).to(valid_float.dtype)
                            * (gray >= args.ulap_min_intensity).to(valid_float.dtype)
                            * (max_channel <= args.ulap_max_intensity).to(
                                valid_float.dtype
                            )
                        )
                        scale_mask = ulap_mask.bool()
                        if scale_mask.sum() < 1:
                            scale_mask = valid_float.bool()
                        ulap_scale_est = estimate_ulap_scale(
                            ulap,
                            depth,
                            scale_mask,
                            args.ulap_per_image_scale,
                            args.ulap_log_scale,
                        )
                        ulap_weights = ulap_mask
                        if args.ulap_texture_weight > 0:
                            texture = image_texture(target).detach()
                            texture_weight = (
                                texture
                                / (texture + args.ulap_texture_weight)
                            ).clamp(0.0, 1.0)
                            ulap_weights = ulap_weights * texture_weight
                    if ulap_head is not None:
                        texture = image_texture(target).detach()
                        reliability_features = torch.cat(
                            [
                                ulap,
                                gray,
                                texture.clamp(0.0, 1.0),
                                max_channel,
                                valid_float,
                            ],
                            dim=1,
                        )
                        residual_multiplier = 0.5 + ulap_head(
                            reliability_features
                        )
                        fixed_weights = ulap_weights
                        ulap_weights = unit_mean_reliability(
                            fixed_weights * residual_multiplier,
                            valid_float,
                        )
                        relative_mean = (
                            (ulap_weights * fixed_weights).sum()
                            / fixed_weights.sum().clamp(min=1.0)
                        )
                        ulap_reliability_penalty = torch.relu(
                            0.5 - relative_mean
                        ).square()
                    ulap_target = torch.log1p(ulap)
                    ulap_pred = torch.log1p(ulap_scale_est.detach() * depth)
                    if args.ulap_rank_weight > 0:
                        rank_mask = ulap_mask.float()
                        rank_count = rank_mask.sum(
                            dim=(1, 2, 3), keepdim=True
                        ).clamp_min(1.0)
                        pred_mean = (
                            ulap_pred * rank_mask
                        ).sum(dim=(1, 2, 3), keepdim=True) / rank_count
                        target_mean = (
                            ulap_target * rank_mask
                        ).sum(dim=(1, 2, 3), keepdim=True) / rank_count
                        pred_centered = (ulap_pred - pred_mean) * rank_mask
                        target_centered = (
                            ulap_target - target_mean
                        ) * rank_mask
                        covariance = (
                            pred_centered * target_centered
                        ).sum(dim=(1, 2, 3), keepdim=True)
                        pred_var = pred_centered.square().sum(
                            dim=(1, 2, 3), keepdim=True
                        )
                        target_var = target_centered.square().sum(
                            dim=(1, 2, 3), keepdim=True
                        )
                        correlation = covariance / torch.sqrt(
                            pred_var * target_var + 1e-8
                        )
                        valid_correlation = rank_count[:, 0, 0, 0] >= 100
                        if valid_correlation.any():
                            ulap_rank = (
                                1.0 - correlation[valid_correlation]
                            ).mean()
                    if args.ulap_hetero_prior:
                        u_scale = torch.quantile(
                            ulap.float().flatten(1),
                            0.95,
                            dim=1,
                        ).reshape(-1, 1, 1, 1).clamp_min(0.05)
                        u_norm = (ulap / u_scale).clamp(0.0, 1.0)
                        if args.ulap_var_profile == "inverse":
                            variance = args.ulap_var_min + (
                                args.ulap_var_max - args.ulap_var_min
                            ) * torch.exp(
                                -u_norm / max(args.ulap_var_tau, 1e-6)
                            )
                        elif args.ulap_var_profile == "linear":
                            variance = args.ulap_var_min + (
                                args.ulap_var_max - args.ulap_var_min
                            ) * u_norm
                        else:
                            icad_score = icad_matrix(target).max(
                                dim=1, keepdim=True
                            ).values
                            icad_scale = torch.quantile(
                                icad_score.float().flatten(1),
                                0.95,
                                dim=1,
                            ).reshape(-1, 1, 1, 1).clamp_min(0.05)
                            icad_norm = (
                                icad_score / icad_scale
                            ).clamp(0.0, 1.0)
                            variance = args.ulap_var_min + (
                                args.ulap_var_max - args.ulap_var_min
                            ) * (0.5 * u_norm + 0.5 * icad_norm)
                        if (
                            args.ulap_photo_var_alpha > 0
                            or args.ulap_texture_var_alpha > 0
                        ):
                            valid_count = valid_float.sum().clamp(min=1.0)
                            photo_mean = (
                                min_reproj.detach() * valid_float
                            ).sum() / valid_count
                            photo_norm = (
                                min_reproj.detach()
                                / photo_mean.clamp_min(1e-6)
                            ).clamp(0.0, 3.0)
                            texture = image_texture(target).detach()
                            texture_mean = (
                                texture * valid_float
                            ).sum() / valid_count
                            texture_norm = (
                                texture / texture_mean.clamp_min(1e-6)
                            ).clamp(0.0, 3.0)
                            variance = variance * (
                                1.0
                                + args.ulap_photo_var_alpha * photo_norm
                                + args.ulap_texture_var_alpha * texture_norm
                            )
                        if ulap_variance_head is not None:
                            texture = image_texture(target).detach()
                            variance_features = torch.cat(
                                [
                                    ulap,
                                    gray,
                                    texture.clamp(0.0, 1.0),
                                    max_channel,
                                    valid_float,
                                ],
                                dim=1,
                            )
                            variance_scale = torch.exp(
                                ulap_variance_head(variance_features)
                            )
                            if args.ulap_variance_invert:
                                variance_scale = variance_scale.reciprocal()
                            variance = variance * variance_scale
                        variance = variance.clamp(1e-4, 1.0)
                        error = ulap_pred - ulap_target
                        nll = 0.5 * error.square() / variance + 0.5 * torch.log(
                            variance
                        )
                        ulap_loss = (nll * ulap_weights).sum() / ulap_weights.sum().clamp(
                            min=1.0
                        )
                        ulap_variance_mean = variance.detach().mean()
                    else:
                        ulap_loss = (
                            F.smooth_l1_loss(
                                ulap_pred,
                                ulap_target,
                                reduction="none",
                            )
                            * ulap_weights
                        ).sum() / ulap_weights.sum().clamp(min=1.0)
                aux_photo = torch.zeros((), device=device)
                if aux_photo_maps:
                    aux_photo_map = torch.stack(aux_photo_maps, dim=1).mean(dim=1)
                    aux_photo = (aux_photo_map * valid_float).sum() / (
                        valid_float.sum().clamp(min=1.0)
                    )
                ulap_temporal = (
                    torch.stack(ulap_temporal_terms).mean()
                    if ulap_temporal_terms
                    else torch.zeros((), device=device)
                )
                feature_maps = [census_error(target, warped) for warped in warped_sources]
                feature_map = torch.stack(feature_maps, dim=1).mean(dim=1)
                feature_weight_map = valid_float * critic_weight
                feature = (feature_map * feature_weight_map).sum() / (
                    feature_weight_map.sum().clamp(min=1.0)
                )
                geometry = (
                    sum(geometry_terms) / sum(geometry_weights).clamp(min=1.0)
                    if geometry_terms
                    else torch.zeros((), device=device)
                )
                detached_geometry = (
                    sum(detached_geometry_terms)
                    / sum(detached_geometry_weights).clamp(min=1.0)
                    if detached_geometry_terms
                    else torch.zeros((), device=device)
                )
                rel_p = valid_float
                rel_f = valid_float
                rel_g = valid_float
                if args.rule_reliability:
                    texture = image_texture(target).detach()
                    texture_gate = (texture / (texture + 0.02)).clamp(0.1, 1.0)
                    rel_p = (
                        reliability_weight(min_reproj, valid_float, args.tau_p)
                        if "p" in args.reliability_branches
                        else valid_float
                    )
                    rel_f = (
                        reliability_weight(feature_map, valid_float, args.tau_f)
                        if "f" in args.reliability_branches
                        else valid_float
                    )
                    if "f" in args.reliability_branches:
                        rel_f = rel_f * texture_gate
                    if "g" in args.reliability_branches:
                        geo_map = torch.stack(geo_maps, dim=1).mean(dim=1)
                        rel_g = reliability_weight(geo_map, valid_float, args.tau_g)
                    else:
                        rel_g = valid_float
                    photo_weight = rel_p * automask * critic_weight
                    photo = (photo_weight * min_reproj).sum() / (
                        photo_weight.sum().clamp(min=1.0)
                    )
                    feature_weight_map = (
                        rel_f * rel_g * valid_float * critic_weight
                    )
                    feature = (feature_weight_map * feature_map).sum() / (
                        valid_float.sum().clamp(min=1.0)
                    )
                elif args.geometry_photo_gate:
                    geo_map = torch.stack(geo_maps, dim=1).mean(dim=1)
                    rel_g_photo = unit_mean_reliability(
                        reliability_weight(
                            geo_map,
                            valid_float,
                            args.geometry_photo_tau,
                        ),
                        valid_float,
                    )
                    rel_p = rel_g_photo
                    rel_g = rel_g_photo
                    photo_weight = rel_g_photo * automask * critic_weight
                    photo = (photo_weight * min_reproj).sum() / (
                        photo_weight.sum().clamp(min=1.0)
                    )
                elif relnet is not None:
                    texture = image_texture(target).detach()
                    texture_gate = (texture / (texture + 0.02)).clamp(0.1, 1.0)
                    geo_map = torch.stack(geo_maps, dim=1).mean(dim=1)
                    with torch.no_grad():
                        rel_inputs = torch.cat(
                            [
                                (min_reproj / 2.0).clamp(0, 1),
                                (feature_map / 2.0).clamp(0, 1),
                                (geo_map / 2.0).clamp(0, 1),
                                valid_float,
                                texture.clamp(0, 1),
                                disp.clamp(0, 1),
                            ],
                            dim=1,
                        )
                        if args.relnet_input_channels == 9:
                            risk = physical_prior_risk(target)
                            temporal = (
                                torch.exp(
                                    -min_reproj / max(args.tau_p, 1e-6)
                                )
                                * torch.exp(
                                    -geo_map / max(args.tau_g, 1e-6)
                                )
                            ).clamp(0.0, 1.0)
                            rel_inputs = torch.cat(
                                [
                                    rel_inputs,
                                    risk["u_norm"].clamp(0.0, 1.0),
                                    risk["icad_norm"].clamp(0.0, 1.0),
                                    temporal,
                                ],
                                dim=1,
                            )
                        rel = torch.sigmoid(relnet(rel_inputs))
                    rel_p = rel[:, 0:1] * valid_float
                    rel_f = rel[:, 1:2] * valid_float * texture_gate
                    rel_g = rel[:, 2:3] * valid_float
                    photo_weight = rel_p * automask * critic_weight
                    photo = (photo_weight * min_reproj).sum() / (
                        photo_weight.sum().clamp(min=1.0)
                    )
                    feature_weight_map = (
                        rel_f * rel_g * valid_float * critic_weight
                    )
                    feature = (feature_weight_map * feature_map).sum() / (
                        valid_float.sum().clamp(min=1.0)
                    )
                base_loss = (
                    photo
                    + args.smooth_weight * smooth
                    + args.pose_weight * pose_reg
                    + args.feature_weight * feature
                    + ulap_scale * ulap_loss
                    + args.ulap_rank_weight * ulap_rank
                    + texture_decorr_scale * texture_decorr
                    + args.ulap_reliability_reg * ulap_reliability_penalty
                    + args.aux_photo_weight * aux_photo
                    + lowfreq_scale * lowfreq_photo
                    + args.ulap_temporal_weight * ulap_temporal
                    + args.geometry_weight * geometry
                    + detached_geometry_scale * detached_geometry
                    + sparse_geometry_scale * sparse_geometry
                    + stereo_ordinal_scale * stereo_ordinal
                    + args.stereo_ema_weight * stereo_ema
                    + scale_anchor_scale * scale_anchor
                    + physics_anchor_scale * physics_anchor
                    + anchor_retention_scale * anchor_retention
                    + surface_normal_scale * surface_normal
                    + ray_consistency_scale * ray_consistency
                )
                loss = (
                    base_loss
                    + geometry_objective
                )
            projection_metrics = {}
            use_projection = bool(
                args.geometry_gradient_projection
                and (
                    stereo_quantile_scale > 0
                    or stereo_stratified_scale > 0
                    or temporal_track_scale > 0
                    or stereo_local_pair_scale > 0
                    or stereo_edge_hinge_scale > 0
                    or local_sparse_patch_scale > 0
                )
                and base_loss.requires_grad
                and geometry_objective.requires_grad
            )
            if use_projection:
                active_parameters = [
                    parameter
                    for parameter in train_parameters
                    if parameter.requires_grad
                ]
                ramp_candidates = [0.0]
                if args.stereo_quantile_weight > 0:
                    ramp_candidates.append(
                        stereo_quantile_scale
                        / args.stereo_quantile_weight
                    )
                if args.stereo_stratified_quantile_weight > 0:
                    ramp_candidates.append(
                        stereo_stratified_scale
                        / args.stereo_stratified_quantile_weight
                    )
                if args.temporal_track_weight > 0:
                    ramp_candidates.append(
                        temporal_track_scale
                        / args.temporal_track_weight
                    )
                if args.stereo_local_pair_weight > 0:
                    ramp_candidates.append(
                        stereo_local_pair_scale
                        / args.stereo_local_pair_weight
                    )
                if args.stereo_edge_hinge_weight > 0:
                    ramp_candidates.append(
                        stereo_edge_hinge_scale
                        / args.stereo_edge_hinge_weight
                    )
                if args.local_sparse_patch_weight > 0:
                    ramp_candidates.append(
                        local_sparse_patch_scale
                        / args.local_sparse_patch_weight
                    )
                ramp_fraction = min(max(ramp_candidates), 1.0)
                projection_metrics = projected_backward(
                    base_loss,
                    geometry_objective,
                    active_parameters,
                    args.geometry_target_norm_ratio * ramp_fraction,
                )
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                train_parameters,
                1.0,
            )
            if use_projection:
                optimizer.step()
            else:
                scaler.step(optimizer)
                scaler.update()
            if depth_ema_teacher is not None:
                with torch.no_grad():
                    teacher_parameters = dict(
                        depth_ema_teacher.named_parameters()
                    )
                    for name, parameter in depth_net.named_parameters():
                        teacher_parameter = teacher_parameters.get(name)
                        if teacher_parameter is None:
                            continue
                        teacher_parameter.mul_(
                            args.stereo_ema_decay
                        ).add_(
                            parameter.detach(),
                            alpha=1.0 - args.stereo_ema_decay,
                        )
            global_step += 1
            epoch_loss += float(loss.detach())
            epoch_photo += float(photo.detach())
            epoch_smooth += float(smooth.detach())
            epoch_ulap += float(ulap_loss.detach())
            epoch_aux_photo += float(aux_photo.detach())
            epoch_lowfreq_photo += float(lowfreq_photo.detach())
            epoch_ulap_temporal += float(ulap_temporal.detach())
            epoch_sparse_geometry += float(sparse_geometry.detach())
            epoch_sparse_coverage += float(sparse_coverage.detach())
            epoch_local_sparse_patch += float(
                local_sparse_patch.detach()
            )
            epoch_sparse_disagreement_risk += float(
                sparse_disagreement_risk.mean().detach()
            )
            epoch_sparse_disagreement_gate += float(
                sparse_disagreement_gate_map.mean().detach()
            )
            epoch_sparse_disagreement_support += float(
                sparse_disagreement_support.detach()
            )
            epoch_temporal_track_weight_effective += float(
                temporal_track_weight_for_loss.mean().detach()
            )
            epoch_sparse_confidence_effective += float(
                sparse_confidence_for_loss.mean().detach()
            )
            epoch_scale_anchor += float(scale_anchor.detach())
            epoch_scale_coverage += float(scale_coverage.detach())
            epoch_physics_anchor += float(physics_anchor.detach())
            epoch_anchor_retention += float(anchor_retention.detach())
            epoch_surface_normal += float(surface_normal.detach())
            epoch_ray_consistency += float(ray_consistency.detach())
            epoch_coverage += float(automask.mean())
            if global_step % args.log_every == 0:
                record = {
                    "event": "step",
                    "epoch": epoch,
                    "step": global_step,
                    "loss": float(loss.detach()),
                    "photo": float(photo.detach()),
                    "smooth": float(smooth.detach()),
                    "ulap": float(ulap_loss.detach()),
                    "ulap_rank": float(ulap_rank.detach()),
                    "texture_decorr": float(texture_decorr.detach()),
                    "texture_decorr_scale": texture_decorr_scale,
                    "ulap_variance": float(ulap_variance_mean.detach()),
                    "ulap_reliability_penalty": float(
                        ulap_reliability_penalty.detach()
                    ),
                    "aux_photo": float(aux_photo.detach()),
                    "lowfreq_photo": float(lowfreq_photo.detach()),
                    "lowfreq_photo_scale": lowfreq_scale,
                    "ulap_temporal": float(ulap_temporal.detach()),
                    "feature": float(feature.detach()),
                    "geometry": float(geometry.detach()),
                    "detached_geometry": float(detached_geometry.detach()),
                    "detached_geometry_scale": detached_geometry_scale,
                    "sparse_geometry": float(sparse_geometry.detach()),
                    "sparse_geometry_scale": sparse_geometry_scale,
                    "sparse_coverage": float(sparse_coverage.detach()),
                    "local_sparse_patch": float(
                        local_sparse_patch.detach()
                    ),
                    "local_sparse_patch_scale": (
                        local_sparse_patch_scale
                    ),
                    "sparse_disagreement_strength": (
                        sparse_disagreement_strength
                    ),
                    "sparse_disagreement_risk": float(
                        sparse_disagreement_risk.mean().detach()
                    ),
                    "sparse_disagreement_anchor_risk": float(
                        sparse_disagreement_anchor_risk.detach()
                    ),
                    "sparse_disagreement_gate_mean": float(
                        sparse_disagreement_gate_map.mean().detach()
                    ),
                    "sparse_disagreement_support": float(
                        sparse_disagreement_support.detach()
                    ),
                    "sparse_disagreement_temporal_strength": (
                        sparse_disagreement_temporal_strength
                    ),
                    "temporal_track_weight_effective": float(
                        temporal_track_weight_for_loss.mean().detach()
                    ),
                    "sparse_disagreement_stereo_strength": (
                        sparse_disagreement_stereo_strength
                    ),
                    "sparse_confidence_effective": float(
                        sparse_confidence_for_loss.mean().detach()
                    ),
                    "stereo_quantile": float(
                        stereo_quantile.detach()
                    ),
                    "stereo_quantile_scale": stereo_quantile_scale,
                    "stereo_stratified_quantile": float(
                        stereo_stratified.detach()
                    ),
                    "stereo_stratified_quantile_scale": (
                        stereo_stratified_scale
                    ),
                    "temporal_track": float(
                        temporal_track_loss.detach()
                    ),
                    "temporal_track_scale": temporal_track_scale,
                    "temporal_track_coverage": float(
                        temporal_track_coverage.detach()
                    ),
                    "temporal_stratified": float(
                        temporal_stratified.detach()
                    ),
                    "temporal_stratified_scale": temporal_stratified_scale,
                    "temporal_scale_range": float(
                        temporal_scale_range.detach()
                    ),
                    "temporal_scale": float(temporal_scale.detach()),
                    "temporal_range": float(temporal_range.detach()),
                    "temporal_rank": float(temporal_rank.detach()),
                    "temporal_scale_range_scale": (
                        temporal_scale_range_scale
                    ),
                    "temporal_scale_range_coverage": float(
                        temporal_scale_range_coverage.detach()
                    ),
                    "temporal_consistency_gate": float(
                        temporal_consistency_gate.detach()
                    ),
                    "stereo_local_pair": float(
                        local_pair_total.detach()
                    ),
                    "stereo_local_pair_smooth": float(
                        local_pair_smooth.detach()
                    ),
                    "stereo_local_pair_edge": float(
                        local_pair_edge.detach()
                    ),
                    "stereo_local_pair_scale": (
                        stereo_local_pair_scale
                    ),
                    "stereo_edge_hinge": float(
                        edge_hinge.detach()
                    ),
                    "stereo_edge_hinge_scale": stereo_edge_hinge_scale,
                    "gradient_projection": projection_metrics,
                    "scale_anchor": float(scale_anchor.detach()),
                    "scale_anchor_scale": scale_anchor_scale,
                    "scale_coverage": float(scale_coverage.detach()),
                    "physics_anchor": float(physics_anchor.detach()),
                    "physics_anchor_scale": physics_anchor_scale,
                    "anchor_retention": float(anchor_retention.detach()),
                    "anchor_retention_scale": anchor_retention_scale,
                    "surface_normal": float(surface_normal.detach()),
                    "surface_normal_scale": surface_normal_scale,
                    "ray_consistency": float(ray_consistency.detach()),
                    "ray_consistency_scale": ray_consistency_scale,
                    "rel_p": float(rel_p.mean()),
                    "rel_f": float(rel_f.mean()),
                    "rel_g": float(rel_g.mean()),
                    "coverage": float(automask.mean()),
                    "elapsed_s": time.time() - start,
                }
                print(json.dumps(record), flush=True)
                with metrics_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
            if args.max_steps and global_step >= args.max_steps:
                break
        count = max(
            1,
            len(epoch_loader)
            if not args.max_steps
            else min(len(epoch_loader), args.max_steps),
        )
        record = {
            "event": "epoch",
            "epoch": epoch,
            "loss": epoch_loss / count,
            "photo": epoch_photo / count,
            "smooth": epoch_smooth / count,
            "ulap": epoch_ulap / count,
            "aux_photo": epoch_aux_photo / count,
            "lowfreq_photo": epoch_lowfreq_photo / count,
            "ulap_temporal": epoch_ulap_temporal / count,
            "sparse_geometry": epoch_sparse_geometry / count,
            "sparse_coverage": epoch_sparse_coverage / count,
            "local_sparse_patch": epoch_local_sparse_patch / count,
            "local_sparse_patch_scale": local_sparse_patch_scale,
            "sparse_disagreement_strength": (
                sparse_disagreement_strength
            ),
            "sparse_disagreement_risk": (
                epoch_sparse_disagreement_risk / count
            ),
            "sparse_disagreement_gate_mean": (
                epoch_sparse_disagreement_gate / count
            ),
            "sparse_disagreement_support": (
                epoch_sparse_disagreement_support / count
            ),
            "sparse_disagreement_temporal_strength": (
                sparse_disagreement_temporal_strength
            ),
            "temporal_track_weight_effective": (
                epoch_temporal_track_weight_effective / count
            ),
            "sparse_disagreement_stereo_strength": (
                sparse_disagreement_stereo_strength
            ),
            "sparse_confidence_effective": (
                epoch_sparse_confidence_effective / count
            ),
            "gradient_projection": projection_metrics,
            "scale_anchor": epoch_scale_anchor / count,
            "scale_coverage": epoch_scale_coverage / count,
            "physics_anchor": epoch_physics_anchor / count,
            "anchor_retention": epoch_anchor_retention / count,
            "surface_normal": epoch_surface_normal / count,
            "ray_consistency": epoch_ray_consistency / count,
            "coverage": epoch_coverage / count,
            "curriculum_level": curriculum_level if args.adaptive_curriculum else None,
            "elapsed_s": time.time() - start,
        }
        if args.adaptive_curriculum:
            mean_coverage = epoch_coverage / count
            mean_loss = epoch_loss / count
            level_epochs += 1
            if (
                level_epochs >= args.min_level_epochs
                and mean_coverage >= args.advance_coverage
                and mean_loss <= best_loss * 1.05
            ):
                curriculum_level = min(2, curriculum_level + 1)
                level_epochs = 0
                record["controller_action"] = "advance"
            elif mean_coverage < args.backoff_coverage:
                curriculum_level = max(0, curriculum_level - 1)
                level_epochs = 0
                record["controller_action"] = "backoff"
            else:
                record["controller_action"] = "hold"
            record["next_curriculum_level"] = curriculum_level
            best_loss = min(best_loss, mean_loss)
        print(json.dumps(record), flush=True)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        state = {
            "depth": depth_net.state_dict(),
            "pose": pose_net.state_dict(),
            "config": {
                "height": args.height,
                "width": args.width,
                "lr": args.lr,
                "epochs": args.epochs,
                "k": args.k,
                "init": str(args.init) if args.init else None,
                "relnet_checkpoint": (
                    str(args.relnet_checkpoint) if args.relnet_checkpoint else None
                ),
                "lowfreq_photo_weight": args.lowfreq_photo_weight,
                "lowfreq_sigma": args.lowfreq_sigma,
                "lowfreq_physical_gate": args.lowfreq_physical_gate,
                "lowfreq_temporal_gate": args.lowfreq_temporal_gate,
                "lowfreq_min_weight": args.lowfreq_min_weight,
                "lowfreq_warmup_epochs": args.lowfreq_warmup_epochs,
                "lowfreq_ramp_epochs": args.lowfreq_ramp_epochs,
            },
        }
        if ulap_head is not None:
            state["ulap_head"] = ulap_head.state_dict()
        if ulap_variance_head is not None:
            state["ulap_variance_head"] = ulap_variance_head.state_dict()
        torch.save(state, args.out / "latest.pt")
        if args.val_manifest is not None and epoch % args.val_every == 0:
            val_metrics = evaluate_val(
                depth_net,
                args.root,
                args.val_manifest,
                args.height,
                args.width,
                args.val_batch_size,
                args.val_workers,
                undistort_maps=undistort_maps,
            )
            val_record = {"event": "val", "epoch": epoch, **val_metrics}
            print(json.dumps(val_record), flush=True)
            with (args.out / "val_metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(val_record) + "\n")
            if (
                epoch >= args.best_min_epoch
                and val_metrics["abs_rel"] < best_val_abs_rel
            ):
                best_val_abs_rel = val_metrics["abs_rel"]
                torch.save(state, args.out / "best.pt")
                print(
                    json.dumps(
                        {"event": "best", "epoch": epoch, "abs_rel": best_val_abs_rel}
                    ),
                    flush=True,
                )
        if args.max_steps and global_step >= args.max_steps:
            break
    print(json.dumps({"event": "done", "steps": global_step}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

