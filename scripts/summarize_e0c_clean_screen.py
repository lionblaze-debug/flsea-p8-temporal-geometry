from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize paired control/E0-C runs on clean "
            "leave-one-scene-out folds."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help=(
            "Directory containing fold<k>/<control|e0c>/"
            "seed<seed>/ result folders."
        ),
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def geometry_value(
    geometry: dict,
    key: str,
) -> float | None:
    if key == "std_ratio":
        value = (
            geometry.get("B_depth_stats", {})
            .get("dynamic", {})
            .get("std_ratio", {})
            .get("mean")
        )
    elif key == "edge_recall":
        value = (
            geometry.get("D_gradient", {})
            .get("edge_recall", {})
            .get("mean")
        )
    elif key == "texture_leak":
        value = (
            geometry.get("D_gradient", {})
            .get("texture_leak", {})
            .get("mean")
        )
    elif key == "gt_gradient_spearman":
        value = (
            geometry.get("D_gradient", {})
            .get("pred_gt_grad_spearman", {})
            .get("mean")
        )
    elif key == "prediction_to_gt_scale":
        value = geometry.get("mean_ratio")
    else:
        value = None
    return float(value) if value is not None else None


def load_run(
    run_dir: Path,
) -> dict[str, float | int | None] | None:
    test_path = run_dir / "test_eval_metrics.json"
    val_path = run_dir / "val_eval_metrics.json"
    geometry_path = run_dir / "geometry_test.json"
    if not test_path.exists() or not geometry_path.exists():
        return None
    test = load_json(test_path)
    val = (
        load_json(val_path)
        if val_path.exists()
        else {}
    )
    geometry = load_json(geometry_path)
    return {
        "val_abs_rel": val.get("abs_rel"),
        "test_abs_rel": test.get("abs_rel"),
        "test_sq_rel": test.get("sq_rel"),
        "test_rmse": test.get("rmse"),
        "test_rmse_log": test.get("rmse_log"),
        "test_d1": test.get("d1"),
        "test_frames": test.get("frames"),
        "prediction_to_gt_scale": geometry_value(
            geometry,
            "prediction_to_gt_scale",
        ),
        "std_ratio": geometry_value(
            geometry,
            "std_ratio",
        ),
        "edge_recall": geometry_value(
            geometry,
            "edge_recall",
        ),
        "texture_leak": geometry_value(
            geometry,
            "texture_leak",
        ),
        "gt_gradient_spearman": geometry_value(
            geometry,
            "gt_gradient_spearman",
        ),
    }


def delta_dict(
    raw: dict,
    control: dict,
) -> dict[str, float | None]:
    output = {}
    for key in control:
        left = raw.get(key)
        right = control.get(key)
        if (
            isinstance(left, (int, float))
            and isinstance(right, (int, float))
        ):
            output[key] = float(left) - float(right)
        else:
            output[key] = None
    return output


def mean_metric(
    rows: list[dict],
    key: str,
) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]
    return float(sum(values) / len(values)) if values else None


def main() -> int:
    args = parse_args()
    pairs = []
    for fold_dir in sorted(args.root.glob("fold*")):
        fold_name = fold_dir.name
        for control_dir in sorted(
            (fold_dir / "control").glob("seed*")
        ):
            seed = control_dir.name
            e0c_dir = fold_dir / "e0c" / seed
            control = load_run(control_dir)
            raw = load_run(e0c_dir)
            if control is None or raw is None:
                continue
            pairs.append(
                {
                    "fold": fold_name,
                    "seed": seed,
                    "control": control,
                    "e0c": raw,
                    "delta": delta_dict(raw, control),
                }
            )
    keys = [
        "val_abs_rel",
        "test_abs_rel",
        "test_rmse_log",
        "test_d1",
        "prediction_to_gt_scale",
        "std_ratio",
        "edge_recall",
        "texture_leak",
        "gt_gradient_spearman",
    ]
    summary = {
        "root": str(args.root),
        "pairs": pairs,
        "macro": {
            "control": {
                key: mean_metric(
                    [row["control"] for row in pairs],
                    key,
                )
                for key in keys
            },
            "e0c": {
                key: mean_metric(
                    [row["e0c"] for row in pairs],
                    key,
                )
                for key in keys
            },
            "delta": {
                key: mean_metric(
                    [row["delta"] for row in pairs],
                    key,
                )
                for key in keys
            },
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

