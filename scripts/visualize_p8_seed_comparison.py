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


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.dual_depth import DualDepthNet
from arc_depth.mono import disparity_to_depth
from arc_depth.p1_data import EvalDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize one P8 test frame across seeds"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed13", type=Path, required=True)
    parser.add_argument("--seed14", type=Path, required=True)
    parser.add_argument("--seed15", type=Path, required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    return parser.parse_args()


def load_model(path: Path, device: torch.device) -> DualDepthNet:
    checkpoint = torch.load(path, map_location=device)
    model = DualDepthNet(zero_init_gate=True).to(device)
    model.load_state_dict(checkpoint["depth"])
    model.eval()
    return model


def metrics(
    gt: np.ndarray,
    prediction: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    valid = (
        np.isfinite(gt)
        & np.isfinite(prediction)
        & (gt > 0)
        & (prediction > 0)
    )
    scale = float(
        np.median(gt[valid])
        / max(np.median(prediction[valid]), 1e-8)
    )
    scaled = prediction * scale
    error = np.abs(scaled - gt) / np.maximum(gt, 1e-6)
    return scaled, {
        "abs_rel": float(np.mean(error[valid])),
        "rmse": float(np.sqrt(np.mean((scaled[valid] - gt[valid]) ** 2))),
        "d1": float(
            np.mean(
                np.maximum(
                    gt[valid] / scaled[valid],
                    scaled[valid] / gt[valid],
                )
                < 1.25
            )
        ),
    }


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = EvalDataset(
        args.root,
        args.manifest,
        args.height,
        args.width,
    )
    records = [
        record
        for record in dataset.records
        if int(record["frame_id"]) == args.frame
    ]
    if not records:
        raise ValueError(f"frame {args.frame} not found")
    dataset.records = records[:1]
    sample = dataset[0]
    image = sample["image"].unsqueeze(0).to(device)
    gt = sample["depth"][0].cpu().numpy()
    models = {
        "seed13": load_model(args.seed13, device),
        "seed14": load_model(args.seed14, device),
        "seed15": load_model(args.seed15, device),
    }
    predictions = {}
    scores = {}
    with torch.no_grad():
        for name, model in models.items():
            depth = disparity_to_depth(model(image)[0])[0, 0].cpu().numpy()
            scaled, score = metrics(gt, depth)
            predictions[name] = scaled
            scores[name] = score
    depth_high = float(np.percentile(gt[gt > 0], 99))
    error = np.abs(predictions["seed15"] - gt) / np.maximum(gt, 1e-6)
    error_high = float(np.percentile(error[np.isfinite(error)], 95))
    panels = [
        ("RGB", np.transpose(image[0].cpu().numpy(), (1, 2, 0)), None, None),
        ("GT depth", gt, "magma", (0.3, depth_high)),
        (
            f"seed13  AbsRel={scores['seed13']['abs_rel']:.4f}",
            predictions["seed13"],
            "magma",
            (0.3, depth_high),
        ),
        (
            f"seed14  AbsRel={scores['seed14']['abs_rel']:.4f}",
            predictions["seed14"],
            "magma",
            (0.3, depth_high),
        ),
        (
            f"seed15  AbsRel={scores['seed15']['abs_rel']:.4f}",
            predictions["seed15"],
            "magma",
            (0.3, depth_high),
        ),
        ("seed15 AbsRel", error, "inferno", (0.0, error_high)),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for axis, (title, value, cmap, limits) in zip(axes.flat, panels):
        if cmap is None:
            axis.imshow(np.clip(value, 0.0, 1.0))
        else:
            image_obj = axis.imshow(
                value,
                cmap=cmap,
                vmin=limits[0],
                vmax=limits[1],
            )
            fig.colorbar(image_obj, ax=axis, fraction=0.035, pad=0.02)
        axis.set_title(title)
        axis.axis("off")
    scene = str(sample["scene"])
    fig.suptitle(
        f"{scene} frame {args.frame}: P8 seed comparison",
        fontsize=15,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "scene": scene,
                "frame": args.frame,
                "metrics": scores,
                "out": str(args.out),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
