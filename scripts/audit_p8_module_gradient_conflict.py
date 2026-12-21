from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.calibration import load_flsea_calibration
from arc_depth.dual_depth import DualDepthNet
from arc_depth.geometry_supervision import (
    quantile_log_depth_loss,
    stratified_quantile_log_depth_loss,
)
from arc_depth.independent_geometry import evenly_spaced_rows
from arc_depth.mono import (
    PoseNet,
    disparity_to_depth,
    photometric_error,
    pose_to_matrix,
    warp_with_transform,
)
from arc_depth.p1_data import TrainTripletDataset, load_depth
from train_p1 import sparse_log_depth_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit P8 module-level gradient conflicts"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--fold-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sparse-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--rot-scale", type=float, default=0.1)
    parser.add_argument("--pose-scale", type=float, default=0.01)
    return parser.parse_args()


def module_parameters(model: DualDepthNet) -> dict[str, list[torch.nn.Parameter]]:
    decoder = model.decoder
    return {
        "fusion_bottleneck": list(model.fusion[3].parameters()),
        "decoder_bottleneck": (
            list(decoder.iconv4.parameters())
            + list(decoder.head3.parameters())
        ),
        "decoder_mid": (
            list(decoder.iconv3.parameters())
            + list(decoder.iconv2.parameters())
            + list(decoder.head2.parameters())
            + list(decoder.head1.parameters())
        ),
        "decoder_high": (
            list(decoder.iconv1.parameters())
            + list(decoder.iconv0.parameters())
            + list(decoder.head0.parameters())
        ),
    }


def flattened_gradient(
    loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
    retain_graph: bool,
) -> torch.Tensor:
    if not loss.requires_grad:
        return torch.zeros(
            sum(parameter.numel() for parameter in parameters),
            device=parameters[0].device,
            dtype=torch.float32,
        )
    gradients = torch.autograd.grad(
        loss,
        parameters,
        retain_graph=retain_graph,
        allow_unused=True,
    )
    pieces = [
        (
            gradient
            if gradient is not None
            else torch.zeros_like(parameter)
        ).reshape(-1)
        for parameter, gradient in zip(parameters, gradients)
    ]
    if not pieces:
        return torch.zeros(1, device=loss.device)
    return torch.cat(pieces)


def cosine(first: torch.Tensor, second: torch.Tensor) -> float | None:
    denominator = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(
        second
    )
    if float(denominator) <= 1e-12:
        return None
    return float(torch.dot(first, second) / denominator)


def projection_statistics(
    base: torch.Tensor,
    geometry: torch.Tensor,
) -> dict[str, float | None]:
    base_norm_sq = float(torch.dot(base, base))
    if base_norm_sq <= 1e-12:
        return {
            "coefficient": None,
            "cosine": None,
            "projected_change_ratio": None,
        }
    dot = float(torch.dot(base, geometry))
    coefficient = dot / base_norm_sq
    projected = (
        geometry - coefficient * base
        if coefficient < 0
        else geometry
    )
    total = base + geometry
    total_norm = float(torch.linalg.vector_norm(total))
    change = float(torch.linalg.vector_norm(projected - geometry))
    return {
        "coefficient": coefficient,
        "cosine": cosine(base, geometry),
        "projected_change_ratio": (
            change / total_norm if total_norm > 1e-12 else None
        ),
    }


def median_scale_abs_rel(
    gt: np.ndarray,
    prediction: np.ndarray,
) -> float | None:
    valid = (
        np.isfinite(gt)
        & np.isfinite(prediction)
        & (gt > 0)
        & (prediction > 0)
    )
    if int(valid.sum()) < 100:
        return None
    scale = float(
        np.median(gt[valid])
        / max(np.median(prediction[valid]), 1e-8)
    )
    scaled = prediction * scale
    return float(
        np.mean(np.abs(scaled[valid] - gt[valid]) / gt[valid])
    )


def summarize(rows: list[dict]) -> dict:
    modules = sorted(
        {
            module
            for row in rows
            for module in row["modules"]
        }
    )
    output = {}
    for module in modules:
        item = {}
        for pair in (
            "photo_stereo",
            "photo_temporal",
            "stereo_temporal",
        ):
            cosines = [
                row["modules"][module][pair]["cosine"]
                for row in rows
                if row["modules"][module][pair]["cosine"] is not None
            ]
            changes = [
                row["modules"][module][pair][
                    "projected_change_ratio"
                ]
                for row in rows
                if row["modules"][module][pair][
                    "projected_change_ratio"
                ]
                is not None
            ]
            item[pair] = {
                "count": len(cosines),
                "cosine_mean": (
                    float(np.mean(cosines)) if cosines else None
                ),
                "cosine_median": (
                    float(np.median(cosines)) if cosines else None
                ),
                "cosine_p25": (
                    float(np.quantile(cosines, 0.25))
                    if cosines
                    else None
                ),
                "cosine_p75": (
                    float(np.quantile(cosines, 0.75))
                    if cosines
                    else None
                ),
                "conflict_fraction": (
                    float(np.mean(np.asarray(cosines) < 0))
                    if cosines
                    else None
                ),
                "projected_change_ratio_mean": (
                    float(np.mean(changes)) if changes else None
                ),
            }
        output[module] = item
    return {
        "frames": len(rows),
        "modules": output,
    }


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calibration = load_flsea_calibration(
        args.root / "calibration" / "dive1_2025_recalc.yaml"
    )
    dataset = TrainTripletDataset(
        root=args.root,
        manifest=args.fold_root / f"fold{args.fold}/train_triplets.jsonl",
        k_values=(1,),
        height=args.height,
        width=args.width,
        base_k=calibration.left_k,
        src_width=calibration.width,
        src_height=calibration.height,
        sparse_geometry_root=args.sparse_root,
    )
    available = {
        path.relative_to(args.sparse_root)
        .with_suffix(".tif")
        .as_posix()
        for path in args.sparse_root.rglob("*.npz")
    }
    dataset.records = [
        record
        for record in dataset.records
        if str(record["target_image"]) in available
    ]
    dataset.records = evenly_spaced_rows(dataset.records, args.samples)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = DualDepthNet(zero_init_gate=True).to(device)
    model.load_state_dict(checkpoint["depth"])
    model.eval()
    pose_net = PoseNet().to(device)
    pose_net.load_state_dict(checkpoint["pose"])
    pose_net.eval()
    for parameter in pose_net.parameters():
        parameter.requires_grad_(False)
    modules = module_parameters(model)
    selected_parameters = []
    ranges = {}
    cursor = 0
    for name, parameters in modules.items():
        trainable = [parameter for parameter in parameters if parameter.requires_grad]
        start = cursor
        selected_parameters.extend(trainable)
        cursor += sum(parameter.numel() for parameter in trainable)
        ranges[name] = (start, cursor)
    rows = []
    with torch.enable_grad():
        for batch_index, batch in enumerate(loader):
            target = batch["target"].to(device)
            sources = batch["sources"].to(device)
            k = batch["k"].to(device)
            sparse_depth = batch["sparse_depth"].to(device)
            sparse_confidence = batch["sparse_mask"].to(device)
            temporal_depth_tensor = batch[
                "temporal_track_depth"
            ].to(device)
            temporal_weight_tensor = batch[
                "temporal_track_weight"
            ].to(device)
            record = dataset.records[batch_index]
            gt = (
                load_depth(
                    args.root / record["target_depth"],
                    args.height,
                    args.width,
                )[0]
                .cpu()
                .numpy()
            )

            model.zero_grad(set_to_none=True)
            disparity = model(target)[0]
            depth = disparity_to_depth(disparity).clamp(0.3, 13.0)
            reprojections = []
            identities = []
            valid_maps = []
            for source_index in range(sources.shape[1]):
                source = sources[:, source_index]
                pose = pose_net(target, source)
                transform = pose_to_matrix(
                    pose[:, :3] * args.rot_scale,
                    pose[:, 3:] * args.pose_scale,
                )
                warped, valid = warp_with_transform(
                    source,
                    depth,
                    k,
                    transform,
                )
                reprojections.append(photometric_error(target, warped))
                identities.append(photometric_error(target, source))
                valid_maps.append(valid)
            min_reprojection = torch.min(
                torch.cat(reprojections, dim=1),
                dim=1,
                keepdim=True,
            )[0]
            min_identity = torch.min(
                torch.cat(identities, dim=1),
                dim=1,
                keepdim=True,
            )[0]
            valid = torch.max(
                torch.cat(valid_maps, dim=1),
                dim=1,
                keepdim=True,
            )[0]
            automask = (min_reprojection < min_identity).float() * valid
            photo_loss = (
                (min_reprojection * automask).sum()
                / automask.sum().clamp_min(1.0)
            )
            stereo_loss = quantile_log_depth_loss(
                depth,
                sparse_depth,
                sparse_confidence,
                min_points=16,
            ) + stratified_quantile_log_depth_loss(
                depth,
                sparse_depth,
                sparse_confidence,
                grid_rows=3,
                grid_cols=3,
                min_points=8,
            )
            temporal_loss, temporal_coverage = sparse_log_depth_loss(
                depth,
                temporal_depth_tensor,
                temporal_weight_tensor,
                16,
            )
            photo_grad = flattened_gradient(
                photo_loss,
                selected_parameters,
                retain_graph=True,
            )
            stereo_grad = flattened_gradient(
                stereo_loss,
                selected_parameters,
                retain_graph=True,
            )
            temporal_grad = flattened_gradient(
                temporal_loss,
                selected_parameters,
                retain_graph=False,
            )
            row = {
                "scene": str(record["scene"]),
                "frame": int(record["target_frame"]),
                "abs_rel": median_scale_abs_rel(
                    gt,
                    depth[0, 0].detach().cpu().numpy(),
                ),
                "temporal_coverage": float(temporal_coverage.detach()),
                "modules": {},
            }
            for name, (start, end) in ranges.items():
                photo_module = photo_grad[start:end]
                stereo_module = stereo_grad[start:end]
                temporal_module = temporal_grad[start:end]
                row["modules"][name] = {
                    "photo_stereo": projection_statistics(
                        photo_module,
                        stereo_module,
                    ),
                    "photo_temporal": projection_statistics(
                        photo_module,
                        temporal_module,
                    ),
                    "stereo_temporal": projection_statistics(
                        stereo_module,
                        temporal_module,
                    ),
                }
            rows.append(row)
    report = {
        "experiment": "p8_module_gradient_conflict",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "summary": summarize(rows),
        "per_frame": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
