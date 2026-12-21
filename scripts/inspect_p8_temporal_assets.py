from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MANIFEST = Path(
    "/project/liuziang/ARC-Depth/manifests_protocols/"
    "folds/fold0/test_eval.jsonl"
)
ANCHOR_ROOT = Path(
    "/project/liuziang/ARC-Depth/sparse_anchors/"
    "P8_TEMPORAL_TRACKS_FIXED"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", type=Path, default=None)
    args = parser.parse_args()
    with MANIFEST.open("r", encoding="utf-8") as handle:
        for _ in range(2):
            print(handle.readline().strip())

    anchor = args.anchor or next(
        (ANCHOR_ROOT / "canyon2").rglob("*.npz")
    )
    print("anchor", anchor)
    with np.load(anchor) as data:
        if "convention" in data:
            print("convention", data["convention"])
        if "calibration_convention" in data:
            print(
                "calibration_convention",
                data["calibration_convention"],
            )
        if "points" in data:
            points = data["points"]
            print(
                "points_range",
                float(points[:, 0].min()),
                float(points[:, 0].max()),
                float(points[:, 1].min()),
                float(points[:, 1].max()),
            )
            print("points_head", points[:5].tolist())
        for key in data.files:
            value = data[key]
            numeric = np.issubdtype(value.dtype, np.number)
            preview = None
            if key == "pairs":
                preview = str(value)[:2500]
            print(
                json.dumps(
                    {
                        "key": key,
                        "shape": list(value.shape),
                        "dtype": str(value.dtype),
                        "preview": preview,
                        "finite": (
                            int(np.isfinite(value).sum())
                            if numeric
                            else None
                        ),
                        "nonzero": (
                            int((value != 0).sum())
                            if numeric
                            else None
                        ),
                    }
                )
            )


if __name__ == "__main__":
    main()
