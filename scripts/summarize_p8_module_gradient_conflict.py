from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MODULES = (
    "fusion_bottleneck",
    "decoder_bottleneck",
    "decoder_mid",
    "decoder_high",
)
PAIRS = (
    "photo_stereo",
    "photo_temporal",
    "stereo_temporal",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize P8 module gradient conflicts"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def correlation(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3:
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def summarize_pair(rows: list[dict], module: str, pair: str) -> dict:
    cosines = []
    changes = []
    conflict_error = []
    nonconflict_error = []
    correlations = []
    for fold_rows in rows:
        frame_cosines = []
        frame_errors = []
        for row in fold_rows["per_frame"]:
            cosine = row["modules"][module][pair]["cosine"]
            change = row["modules"][module][pair][
                "projected_change_ratio"
            ]
            error = row["abs_rel"]
            if cosine is not None:
                cosines.append(cosine)
                frame_cosines.append(cosine)
                if error is not None:
                    frame_errors.append(error)
                    if cosine < 0:
                        conflict_error.append(error)
                    else:
                        nonconflict_error.append(error)
            if change is not None:
                changes.append(change)
        if len(frame_cosines) >= 3 and len(frame_errors) >= 3:
            correlations.append(
                correlation(frame_cosines, frame_errors)
            )
    return {
        "count": len(cosines),
        "cosine_mean": float(np.mean(cosines)) if cosines else None,
        "cosine_median": float(np.median(cosines)) if cosines else None,
        "cosine_p25": (
            float(np.quantile(cosines, 0.25)) if cosines else None
        ),
        "cosine_p75": (
            float(np.quantile(cosines, 0.75)) if cosines else None
        ),
        "conflict_fraction": (
            float(np.mean(np.asarray(cosines) < 0))
            if cosines
            else None
        ),
        "projected_change_ratio_mean": (
            float(np.mean(changes)) if changes else None
        ),
        "projected_change_ratio_median": (
            float(np.median(changes)) if changes else None
        ),
        "conflict_abs_rel": (
            float(np.mean(conflict_error))
            if conflict_error
            else None
        ),
        "nonconflict_abs_rel": (
            float(np.mean(nonconflict_error))
            if nonconflict_error
            else None
        ),
        "conflict_minus_nonconflict": (
            float(
                np.mean(conflict_error)
                - np.mean(nonconflict_error)
            )
            if conflict_error and nonconflict_error
            else None
        ),
        "cosine_error_correlations": correlations,
        "negative_correlation_folds": sum(
            value is not None and value < 0
            for value in correlations
        ),
    }


def main() -> int:
    args = parse_args()
    seeds = ("13", "14", "15")
    reports = {}
    run_rows = {}
    for seed in seeds:
        fold_rows = []
        fold_ids = []
        for fold in range(4):
            path = args.root / f"seed{seed}" / f"fold{fold}.json"
            fold_rows.append(load(path))
            fold_ids.append(fold)
        run_rows[seed] = fold_rows
        reports[f"seed{seed}"] = {
            module: {
                pair: summarize_pair(fold_rows, module, pair)
                for pair in PAIRS
            }
            for module in MODULES
        }

    merged = {}
    for module in MODULES:
        merged[module] = {}
        for pair in PAIRS:
            all_rows = [
                row
                for seed in seeds
                for row in run_rows[seed]
            ]
            merged[module][pair] = summarize_pair(
                all_rows,
                module,
                pair,
            )

    gate_rows = []
    for module in MODULES:
        for pair in ("photo_stereo", "photo_temporal"):
            item = merged[module][pair]
            gate_rows.append(
                {
                    "module": module,
                    "pair": pair,
                    **item,
                }
            )
    passed = [
        row
        for row in gate_rows
        if row["projected_change_ratio_median"] is not None
        and row["projected_change_ratio_median"] >= 0.01
        and row["negative_correlation_folds"] >= 9
        and row["conflict_minus_nonconflict"] is not None
        and row["conflict_minus_nonconflict"] > 0
    ]
    report = {
        "experiment": "p8_module_gradient_conflict_summary",
        "per_seed": reports,
        "merged": merged,
        "gate": {
            "criterion": (
                "projected change median >=1%, negative cosine-error "
                "correlation in >=9/12 runs, and conflict error > "
                "nonconflict error"
            ),
            "passed": passed,
            "passed_count": len(passed),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"gate": report["gate"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
