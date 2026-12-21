from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth.dual_depth import DualDepthNet
from arc_depth.mono import disparity_to_depth
from arc_depth.p1_data import EvalDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Fixed P8 seed selection and ensembles"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="seed13=/path/to/best.pt",
    )
    parser.add_argument("--val-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-frames", action="store_true")
    return parser.parse_args()


def load_models(
    mappings: list[str],
    device: torch.device,
) -> dict[str, torch.nn.Module]:
    models = {}
    for mapping in mappings:
        name, separator, raw_path = mapping.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError(f"invalid checkpoint mapping: {mapping}")
        checkpoint = torch.load(
            Path(raw_path),
            map_location=device,
        )
        model = DualDepthNet(
            zero_init_gate=True,
            physical_geometry=False,
            fusion_scales=(0, 1, 2, 3),
            style_gate=False,
        ).to(device)
        model.load_state_dict(checkpoint["depth"])
        model.eval()
        models[name] = model
    return models


def valid_arrays(
    gt: np.ndarray,
    pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray] | None:
    valid = (
        np.isfinite(gt)
        & np.isfinite(pred)
        & (gt > 0)
        & (pred > 0)
    )
    if int(valid.sum()) < 100:
        return None
    return gt[valid].astype(np.float64), pred[valid].astype(np.float64)


def align_to_gt(
    gt: np.ndarray,
    pred: np.ndarray,
) -> np.ndarray:
    scale = float(np.median(gt) / max(np.median(pred), 1e-8))
    return pred * scale


def metrics(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    ratio = np.maximum(
        gt / np.maximum(pred, 1e-8),
        pred / np.maximum(gt, 1e-8),
    )
    error = pred - gt
    return {
        "abs_rel": float(np.mean(np.abs(error) / gt)),
        "sq_rel": float(np.mean(error**2 / gt)),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "rmse_log": float(
            np.sqrt(
                np.mean(
                    (np.log(gt) - np.log(np.maximum(pred, 1e-8))) ** 2
                )
            )
        ),
        "d1": float(np.mean(ratio < 1.25)),
        "d2": float(np.mean(ratio < 1.25**2)),
        "d3": float(np.mean(ratio < 1.25**3)),
    }


def aggregate(
    rows: list[dict[str, float]],
) -> dict[str, float | int]:
    if not rows:
        return {"frames": 0, "abs_rel": None}
    result: dict[str, float | int] = {"frames": len(rows)}
    for key in rows[0]:
        result[key] = float(np.mean([row[key] for row in rows]))
    return result


def selection_for_fold(
    summary_path: Path,
    fold: int,
) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fold_row = next(
        row for row in summary["folds"] if int(row["fold"]) == fold
    )
    ranked = sorted(
        fold_row["seeds"],
        key=lambda row: float(row["val_abs_rel"]),
    )
    return {
        "best": f"seed{ranked[0]['seed']}",
        "top2": [
            f"seed{ranked[0]['seed']}",
            f"seed{ranked[1]['seed']}",
        ],
        "ranked": [
            {
                "name": f"seed{row['seed']}",
                "val_abs_rel": float(row["val_abs_rel"]),
                "test_abs_rel": float(row["test_abs_rel"]),
            }
            for row in ranked
        ],
    }


def add_frame_metrics(
    values: dict[str, list[dict[str, float]]],
    name: str,
    gt: np.ndarray,
    pred: np.ndarray,
) -> None:
    arrays = valid_arrays(gt, pred)
    if arrays is None:
        return
    aligned = align_to_gt(*arrays)
    values.setdefault(name, []).append(metrics(*arrays[:1], aligned))


def main() -> int:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_models(args.checkpoint, device)
    required = {"seed13", "seed14", "seed15"}
    if set(models) != required:
        raise ValueError(
            f"expected checkpoints {sorted(required)}, got {sorted(models)}"
        )
    selection = selection_for_fold(args.val_summary, args.fold)
    dataset = EvalDataset(
        args.root,
        args.manifest,
        args.height,
        args.width,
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

    values: dict[str, list[dict[str, float]]] = {}
    frame_rows = []
    disagreement_rows = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            image = batch["image"].to(device, non_blocking=True)
            depth_gt = batch["depth"].cpu().numpy()
            disparities = {
                name: model(image)[0].cpu().numpy()
                for name, model in models.items()
            }
            depths = {
                name: disparity_to_depth(
                    torch.from_numpy(disparity)
                ).numpy()
                for name, disparity in disparities.items()
            }
            for index in range(depth_gt.shape[0]):
                gt = depth_gt[index, 0]
                frame_values = {}
                frame_depths = {
                    name: depths[name][index, 0] for name in models
                }
                frame_disparities = {
                    name: disparities[name][index, 0] for name in models
                }
                for name in models:
                    add_frame_metrics(
                        values,
                        name,
                        gt,
                        frame_depths[name],
                    )
                    arrays = valid_arrays(gt, frame_depths[name])
                    if arrays is not None:
                        frame_values[name] = metrics(
                            *arrays[:1],
                            align_to_gt(*arrays),
                        )

                fused_candidates = {
                    "mean_disp": np.mean(
                        list(frame_disparities.values()),
                        axis=0,
                    ),
                    "median_disp": np.median(
                        list(frame_disparities.values()),
                        axis=0,
                    ),
                    "mean_depth": np.mean(
                        list(frame_depths.values()),
                        axis=0,
                    ),
                    "median_depth": np.median(
                        list(frame_depths.values()),
                        axis=0,
                    ),
                }
                for name, disparity in fused_candidates.items():
                    depth = (
                        disparity_to_depth(
                            torch.from_numpy(disparity).unsqueeze(0)
                        )
                        .squeeze(0)
                        .numpy()
                        if name.endswith("disp")
                        else disparity
                    )
                    add_frame_metrics(values, name, gt, depth)
                    arrays = valid_arrays(gt, depth)
                    if arrays is not None:
                        frame_values[name] = metrics(
                            *arrays[:1],
                            align_to_gt(*arrays),
                        )

                aligned_depths = {}
                for name, depth in frame_depths.items():
                    arrays = valid_arrays(gt, depth)
                    if arrays is None:
                        aligned_depths[name] = depth
                        continue
                    aligned_values = align_to_gt(*arrays)
                    aligned = np.full_like(depth, np.nan, dtype=np.float64)
                    valid = (
                        np.isfinite(gt)
                        & np.isfinite(depth)
                        & (gt > 0)
                        & (depth > 0)
                    )
                    aligned[valid] = aligned_values
                    aligned_depths[name] = aligned

                aligned_mean = np.nanmean(
                    list(aligned_depths.values()),
                    axis=0,
                )
                aligned_median = np.nanmedian(
                    list(aligned_depths.values()),
                    axis=0,
                )
                for name, depth in {
                    "gt_aligned_mean_depth": aligned_mean,
                    "gt_aligned_median_depth": aligned_median,
                }.items():
                    add_frame_metrics(values, name, gt, depth)
                    arrays = valid_arrays(gt, depth)
                    if arrays is not None:
                        frame_values[name] = metrics(
                            *arrays[:1],
                            align_to_gt(*arrays),
                        )

                selected_best = selection["best"]
                add_frame_metrics(
                    values,
                    "val_best",
                    gt,
                    frame_depths[selected_best],
                )
                arrays = valid_arrays(gt, frame_depths[selected_best])
                if arrays is not None:
                    frame_values["val_best"] = metrics(
                        *arrays[:1],
                        align_to_gt(*arrays),
                    )

                top2 = selection["top2"]
                top2_mean_disp = np.mean(
                    [frame_disparities[name] for name in top2],
                    axis=0,
                )
                add_frame_metrics(
                    values,
                    "val_top2_mean_disp",
                    gt,
                    disparity_to_depth(
                        torch.from_numpy(top2_mean_disp).unsqueeze(0)
                    )
                    .squeeze(0)
                    .numpy(),
                )

                disparity_spread = float(
                    np.mean(
                        np.std(
                            list(frame_disparities.values()),
                            axis=0,
                        )
                    )
                    / max(
                        float(
                            np.mean(
                                np.abs(
                                    list(frame_disparities.values())
                                )
                            )
                        ),
                        1e-8,
                    )
                )
                disagreement_rows.append(
                    {
                        "scene": str(batch["scene"][index]),
                        "frame": int(batch["frame_id"][index]),
                        "disparity_spread": disparity_spread,
                    }
                )
                if args.save_frames:
                    frame_rows.append(
                        {
                            "scene": str(batch["scene"][index]),
                            "frame": int(batch["frame_id"][index]),
                            "metrics": frame_values,
                        }
                    )

    report = {
        "fold": args.fold,
        "manifest": str(args.manifest),
        "frames": len(disagreement_rows),
        "selection": selection,
        "models": {
            name: aggregate(rows)
            for name, rows in sorted(values.items())
        },
        "disagreement": {
            "mean": float(
                np.mean(
                    [row["disparity_spread"] for row in disagreement_rows]
                )
            )
            if disagreement_rows
            else None,
            "median": float(
                np.median(
                    [row["disparity_spread"] for row in disagreement_rows]
                )
            )
            if disagreement_rows
            else None,
            "p90": float(
                np.quantile(
                    [row["disparity_spread"] for row in disagreement_rows],
                    0.9,
                )
            )
            if disagreement_rows
            else None,
        },
    }
    if args.save_frames:
        report["per_frame"] = frame_rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "fold": args.fold,
                "frames": report["frames"],
                "selection": selection,
                "models": report["models"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
