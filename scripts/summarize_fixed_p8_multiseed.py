from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize Fixed P8 three-seed results"
    )
    parser.add_argument("--root13", type=Path, required=True)
    parser.add_argument("--root13-fold1", type=Path, required=True)
    parser.add_argument("--root14", type=Path, required=True)
    parser.add_argument("--root15", type=Path, required=True)
    parser.add_argument("--control-summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def metrics_path(
    args: argparse.Namespace,
    seed: str,
    fold: int,
    name: str,
) -> Path:
    if seed == "13":
        root = args.root13_fold1 if fold == 1 else args.root13
    elif seed == "14":
        root = args.root14
    else:
        root = args.root15
    return root / f"fold{fold}/p8_temporal/{name}.json"


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def geom_value(geometry: dict, name: str) -> float:
    if name == "std_ratio":
        return float(
            geometry["B_depth_stats"]["dynamic"]["std_ratio"]["mean"]
        )
    if name == "edge_recall":
        return float(
            geometry["D_gradient"]["edge_recall"]["mean"]
        )
    if name == "texture_leak":
        return float(
            geometry["D_gradient"]["texture_leak"]["mean"]
        )
    if name == "gt_gradient_spearman":
        return float(
            geometry["D_gradient"]["pred_gt_grad_spearman"]["mean"]
        )
    raise ValueError(name)


def main() -> int:
    args = parse_args()
    controls = {
        int(row["fold"]): row
        for row in load_json(args.control_summary)["rows"]
        if row["mode"] == "p6_stratified"
    }
    seeds = ("13", "14", "15")
    rows = []
    for fold in range(4):
        seed_rows = []
        for seed in seeds:
            val = load_json(metrics_path(args, seed, fold, "val_metrics"))
            test = load_json(metrics_path(args, seed, fold, "test_metrics"))
            geometry = load_json(
                metrics_path(args, seed, fold, "geometry_test")
            )
            seed_rows.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "val_abs_rel": float(val["abs_rel"]),
                    "test_abs_rel": float(test["abs_rel"]),
                    "std_ratio": geom_value(geometry, "std_ratio"),
                    "edge_recall": geom_value(geometry, "edge_recall"),
                    "texture_leak": geom_value(geometry, "texture_leak"),
                    "gt_gradient_spearman": geom_value(
                        geometry,
                        "gt_gradient_spearman",
                    ),
                }
            )
        control = controls[fold]
        rows.append(
            {
                "fold": fold,
                "seeds": seed_rows,
                "val_abs_rel": mean_std(
                    [row["val_abs_rel"] for row in seed_rows]
                ),
                "test_abs_rel": mean_std(
                    [row["test_abs_rel"] for row in seed_rows]
                ),
                "control_val_abs_rel": float(
                    control["control_val_abs_rel"]
                ),
                "control_test_abs_rel": float(
                    control["control_test_abs_rel"]
                ),
                "val_delta": float(
                    np.mean(
                        [row["val_abs_rel"] for row in seed_rows]
                    )
                    - control["control_val_abs_rel"]
                ),
                "test_delta": float(
                    np.mean(
                        [row["test_abs_rel"] for row in seed_rows]
                    )
                    - control["control_test_abs_rel"]
                ),
                "std_ratio": mean_std(
                    [row["std_ratio"] for row in seed_rows]
                ),
                "edge_recall": mean_std(
                    [row["edge_recall"] for row in seed_rows]
                ),
                "texture_leak": mean_std(
                    [row["texture_leak"] for row in seed_rows]
                ),
                "gt_gradient_spearman": mean_std(
                    [
                        row["gt_gradient_spearman"]
                        for row in seed_rows
                    ]
                ),
            }
        )

    def split_mean(split: str) -> float:
        return float(
            np.mean([row[split]["mean"] for row in rows])
        )

    report = {
        "experiment": "fixed_p8_three_seed",
        "seeds": list(seeds),
        "folds": rows,
        "summary": {
            "val_abs_rel_mean": split_mean("val_abs_rel"),
            "test_abs_rel_mean": split_mean("test_abs_rel"),
            "control_val_abs_rel_mean": float(
                np.mean(
                    [row["control_val_abs_rel"] for row in rows]
                )
            ),
            "control_test_abs_rel_mean": float(
                np.mean(
                    [row["control_test_abs_rel"] for row in rows]
                )
            ),
            "val_improved_folds": [
                row["fold"] for row in rows if row["val_delta"] < 0
            ],
            "test_improved_folds": [
                row["fold"] for row in rows if row["test_delta"] < 0
            ],
            "std_ratio_mean": float(
                np.mean([row["std_ratio"]["mean"] for row in rows])
            ),
            "edge_recall_mean": float(
                np.mean([row["edge_recall"]["mean"] for row in rows])
            ),
            "texture_leak_mean": float(
                np.mean([row["texture_leak"]["mean"] for row in rows])
            ),
            "gt_gradient_spearman_mean": float(
                np.mean(
                    [
                        row["gt_gradient_spearman"]["mean"]
                        for row in rows
                    ]
                )
            ),
        },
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

