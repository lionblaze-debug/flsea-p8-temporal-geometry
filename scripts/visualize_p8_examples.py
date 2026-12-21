from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.dual_depth import DualDepthNet
from arc_depth.mono import disparity_to_depth
from arc_depth.p1_data import load_depth, load_rgb


SCENE_TO_FOLD = {
    "canyon2": 0,
    "rock_garden2": 2,
    "canyon1": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render representative Fixed P8 prediction examples with "
            "per-frame offline metrics."
        )
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--frames-per-scene", type=int, default=5)
    parser.add_argument("--keep-per-scene", type=int, default=2)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evenly_spaced(
    rows: list[dict],
    count: int,
) -> list[dict]:
    if len(rows) <= count:
        return list(rows)
    indices = np.linspace(
        0,
        len(rows) - 1,
        num=count,
    ).round().astype(int)
    return [rows[int(index)] for index in indices]


def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> DualDepthNet:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )
    model = DualDepthNet(
        zero_init_gate=True,
        physical_geometry=False,
        fusion_scales=(0, 1, 2, 3),
    ).to(device)
    model.load_state_dict(checkpoint["depth"])
    model.eval()
    return model


def gradient_correlation(
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
) -> float | None:
    if int(valid.sum()) < 1000:
        return None
    log_gt = np.log(np.clip(gt, 1e-6, None)).astype(np.float32)
    log_pred = np.log(np.clip(pred, 1e-6, None)).astype(np.float32)
    gx_gt = np.zeros_like(log_gt)
    gy_gt = np.zeros_like(log_gt)
    gx_pred = np.zeros_like(log_pred)
    gy_pred = np.zeros_like(log_pred)
    gx_gt[:, 1:] = np.diff(log_gt, axis=1)
    gy_gt[1:, :] = np.diff(log_gt, axis=0)
    gx_pred[:, 1:] = np.diff(log_pred, axis=1)
    gy_pred[1:, :] = np.diff(log_pred, axis=0)
    grad_gt = np.sqrt(gx_gt * gx_gt + gy_gt * gy_gt)
    grad_pred = np.sqrt(
        gx_pred * gx_pred + gy_pred * gy_pred
    )
    mask = valid.copy()
    mask[:, 0] = False
    mask[0, :] = False
    x = grad_gt[mask]
    y = grad_pred[mask]
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(spearmanr(x, y).statistic)


def evaluate_prediction(
    pred: np.ndarray,
    gt: np.ndarray,
) -> tuple[dict[str, float | int | None], np.ndarray]:
    valid = (
        np.isfinite(gt)
        & np.isfinite(pred)
        & (gt > 0)
        & (pred > 0)
    )
    if int(valid.sum()) < 100:
        raise ValueError("prediction has too few valid pixels")
    scale = float(
        np.median(gt[valid] / pred[valid])
    )
    scaled = pred * scale
    abs_rel = float(
        np.mean(
            np.abs(scaled[valid] - gt[valid])
            / gt[valid]
        )
    )
    ratio = np.maximum(
        gt[valid] / scaled[valid],
        scaled[valid] / gt[valid],
    )
    d1 = float(np.mean(ratio < 1.25))
    log_depth = np.log(scaled[valid])
    dynamic_range = float(
        np.quantile(log_depth, 0.98)
        - np.quantile(log_depth, 0.02)
    )
    metrics = {
        "scale": scale,
        "scaled_abs_rel": abs_rel,
        "d1": d1,
        "log_depth_range": dynamic_range,
        "gt_gradient_spearman": gradient_correlation(
            gt,
            scaled,
            valid,
        ),
        "valid_fraction": float(valid.mean()),
    }
    return metrics, valid


def save_figure(
    output_path: Path,
    rgb: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    valid: np.ndarray,
    metrics: dict[str, float | int | None],
    scene: str,
    frame_id: int,
) -> None:
    gt_show = np.where(valid, gt, np.nan)
    pred_show = np.where(valid, pred, np.nan)
    rel_err = np.full_like(gt, np.nan, dtype=np.float32)
    rel_err[valid] = np.abs(
        pred[valid] - gt[valid]
    ) / gt[valid]
    depth_values = np.concatenate(
        [
            gt[valid],
            pred[valid],
        ]
    )
    vmin = float(np.quantile(depth_values, 0.02))
    vmax = float(np.quantile(depth_values, 0.98))
    vmin = max(vmin, 1e-3)
    vmax = max(vmax, vmin * 1.01)

    fig = plt.figure(
        figsize=(16.5, 4.15),
        constrained_layout=True,
        facecolor="white",
    )
    grid = fig.add_gridspec(
        1,
        5,
        width_ratios=(1.0, 1.0, 1.0, 1.0, 0.055),
    )
    axes = [fig.add_subplot(grid[0, index]) for index in range(4)]
    colorbar_axis = fig.add_subplot(grid[0, 4])
    depth_norm = LogNorm(vmin=vmin, vmax=vmax)
    depth_cmap = plt.get_cmap("magma").copy()
    depth_cmap.set_bad("#262626")
    error_cmap = plt.get_cmap("inferno").copy()
    error_cmap.set_bad("#262626")

    axes[0].imshow(np.clip(rgb, 0.0, 1.0))
    axes[0].set_title("Input RGB", fontsize=12)
    im_depth = axes[1].imshow(
        gt_show,
        cmap=depth_cmap,
        norm=depth_norm,
    )
    axes[1].set_title("GT depth", fontsize=12)
    axes[2].imshow(
        pred_show,
        cmap=depth_cmap,
        norm=depth_norm,
    )
    axes[2].set_title("Fixed P8 prediction", fontsize=12)
    axes[3].imshow(
        rel_err,
        cmap=error_cmap,
        vmin=0.0,
        vmax=0.5,
    )
    axes[3].set_title("Relative error (clipped at 0.5)", fontsize=12)
    for axis in axes:
        axis.set_axis_off()

    colorbar = fig.colorbar(im_depth, cax=colorbar_axis)
    colorbar.set_label("Depth (m, log scale)", fontsize=10)
    fig.suptitle(
        (
            f"Fixed P8 Temporal Geometry | {scene} | frame {frame_id} | "
            f"Scaled AbsRel {metrics['scaled_abs_rel']:.3f} | "
            f"D1 {metrics['d1']:.3f}"
        ),
        fontsize=14,
        fontweight="bold",
    )
    fig.savefig(
        output_path,
        dpi=170,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)


def main() -> int:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = (
        torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if args.device == "auto"
        else torch.device(args.device)
    )
    protocol_root = (
        args.project_root / "manifests_protocols" / "folds"
    )
    checkpoint_root = (
        args.project_root
        / "runs"
        / "P8_TEMPORAL_TRACKS_FIXED"
    )
    model_cache: dict[int, DualDepthNet] = {}
    records = []

    with torch.no_grad():
        for scene, fold in SCENE_TO_FOLD.items():
            manifest = protocol_root / f"fold{fold}" / "test_eval.jsonl"
            scene_rows = [
                row
                for row in read_jsonl(manifest)
                if str(row.get("scene")) == scene
            ]
            candidates = evenly_spaced(
                scene_rows,
                args.frames_per_scene,
            )
            if fold not in model_cache:
                model_cache[fold] = load_model(
                    checkpoint_root
                    / f"fold{fold}"
                    / "p8_temporal"
                    / "best.pt",
                    device,
                )
            model = model_cache[fold]
            scene_results = []
            for row in candidates:
                image = load_rgb(
                    args.root / row["image"],
                    args.height,
                    args.width,
                )
                gt = load_depth(
                    args.root / row["depth"],
                    args.height,
                    args.width,
                )[0].numpy()
                prediction = disparity_to_depth(
                    model(image[None].to(device))[0]
                )[0, 0].cpu().numpy()
                metrics, valid = evaluate_prediction(
                    prediction,
                    gt,
                )
                scaled = prediction * float(metrics["scale"])
                metrics["scene"] = scene
                metrics["fold"] = fold
                metrics["frame_id"] = int(row["frame_id"])
                metrics["image"] = str(row["image"])
                metrics["quality_score"] = float(
                    metrics["scaled_abs_rel"]
                    + 0.015
                    / max(
                        float(metrics["log_depth_range"]),
                        0.1,
                    )
                )
                scene_results.append(
                    (
                        metrics,
                        image,
                        gt,
                        scaled,
                        valid,
                    )
                )
            selected = sorted(
                scene_results,
                key=lambda item: item[0]["quality_score"],
            )[: args.keep_per_scene]
            for metrics, image, gt, scaled, valid in selected:
                filename = (
                    f"p8_{scene}_frame{metrics['frame_id']:06d}.png"
                )
                output_path = args.out / filename
                save_figure(
                    output_path,
                    image.permute(1, 2, 0).cpu().numpy(),
                    gt,
                    scaled,
                    valid,
                    metrics,
                    scene,
                    int(metrics["frame_id"]),
                )
                metrics["file"] = filename
                records.append(metrics)

    summary = {
        "method": "Fixed P8 Temporal Geometry",
        "checkpoint_layout": str(checkpoint_root),
        "resolution": [args.height, args.width],
        "examples": records,
    }
    (args.out / "metadata.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

