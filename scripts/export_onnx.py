from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from arc_depth import dual_depth as dual_depth_module
from arc_depth.dual_depth import DualDepthNet
from arc_depth.mono import disparity_to_depth
from arc_depth.photo_features import ulap_proxy


def quantile_95_dim(
    value: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    moved = value.movedim(dim, -1).contiguous()
    leading_shape = moved.shape[:-1]
    count = moved.shape[-1]
    flat = moved.reshape(-1, count)
    tail_count = min(
        count,
        int(math.ceil(0.05 * count)) + 2,
    )
    tail = torch.topk(
        flat,
        k=tail_count,
        dim=1,
        largest=True,
    ).values
    tail = torch.sort(tail, dim=1).values
    start = count - tail_count
    position = 0.95 * (count - 1)
    lower_position = math.floor(position)
    upper_position = math.ceil(position)
    lower_index = min(
        max(lower_position - start, 0),
        tail_count - 1,
    )
    upper_index = min(
        max(upper_position - start, 0),
        tail_count - 1,
    )
    weight = position - lower_position
    lower = tail[:, lower_index]
    upper = tail[:, upper_index]
    output = lower + (upper - lower) * weight
    return output.reshape(*leading_shape)


def exportable_icad_matrix(image: torch.Tensor) -> torch.Tensor:
    blue_mean = image[:, 2].mean(dim=(1, 2), keepdim=True)
    green_mean = image[:, 1].mean(dim=(1, 2), keepdim=True)
    use_green = (green_mean >= blue_mean).to(
        image.dtype
    ).reshape(image.shape[0], 1, 1, 1)
    reference = (
        use_green * image[:, 1:2]
        + (1.0 - use_green) * image[:, 2:3]
    )
    icad = torch.relu(reference - image)
    scale = quantile_95_dim(icad.flatten(2), dim=2).reshape(
        image.shape[0],
        image.shape[1],
        1,
        1,
    )
    return (icad / scale.clamp_min(1e-6)).clamp(0.0, 4.0)


def exportable_geometry_channels(
    image: torch.Tensor,
    physical: bool = False,
    preprocess_mode: str = "legacy",
) -> torch.Tensor:
    gray = image.mean(dim=1, keepdim=True)
    mean = F.avg_pool2d(
        gray,
        5,
        stride=1,
        padding=2,
        count_include_pad=False,
    )
    variance = F.avg_pool2d(
        (gray - mean).square(),
        5,
        stride=1,
        padding=2,
        count_include_pad=False,
    )
    standardized = (gray - mean) / torch.sqrt(variance + 1e-6)
    if preprocess_mode == "robust":
        local_contrast = (
            torch.tanh(standardized)
            * (gray > 0.02).to(gray.dtype)
            * (gray < 0.98).to(gray.dtype)
        ).detach()
    else:
        local_contrast = torch.sigmoid(standardized).detach()
    ulap = ulap_proxy(image)
    if preprocess_mode == "robust":
        ulap = torch.log1p(ulap)
    ulap_scale = quantile_95_dim(
        ulap.float().flatten(1),
        dim=1,
    ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
    ulap_norm = (ulap / ulap_scale).clamp(0.0, 1.0).detach()
    icad = exportable_icad_matrix(image).max(
        dim=1,
        keepdim=True,
    ).values
    if preprocess_mode == "robust":
        icad = torch.log1p(icad)
        saturation = image.max(
            dim=1,
            keepdim=True,
        ).values >= 0.995
        icad = icad * (1.0 - saturation.to(icad.dtype))
    icad_scale = quantile_95_dim(
        icad.float().flatten(1),
        dim=1,
    ).reshape(-1, 1, 1, 1).clamp_min(1e-6)
    icad_norm = (icad / icad_scale).clamp(0.0, 1.0).detach()
    if physical:
        combo = torch.sqrt(
            (ulap_norm * icad_norm).clamp_min(0.0)
        )
        return torch.cat([ulap_norm, icad_norm, combo], dim=1)
    return torch.cat([local_contrast, ulap_norm, icad_norm], dim=1)


class P8DepthExport(nn.Module):
    def __init__(self, model: DualDepthNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        disparity = self.model(image)[0]
        return disparity_to_depth(disparity).clamp(0.3, 13.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export the Fixed P8 depth model to ONNX."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--seed", type=int, default=20261224)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    model = DualDepthNet(zero_init_gate=True)
    model.load_state_dict(checkpoint["depth"], strict=True)
    model.eval()
    dual_depth_module.geometry_channels = exportable_geometry_channels
    export_model = P8DepthExport(model).eval()
    example = torch.rand(
        1,
        3,
        args.height,
        args.width,
        dtype=torch.float32,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            export_model,
            (example,),
            str(args.output),
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["image"],
            output_names=["depth"],
            dynamic_axes=None,
            training=torch.onnx.TrainingMode.EVAL,
            dynamo=False,
            external_data=False,
        )
        torch_output = export_model(example).cpu().numpy()

    import onnxruntime as ort

    session = ort.InferenceSession(
        str(args.output),
        providers=["CPUExecutionProvider"],
    )
    ort_output = session.run(
        None,
        {"image": example.numpy().astype(np.float32)},
    )[0]
    absolute = np.abs(torch_output - ort_output)
    verification = {
        "shape": list(ort_output.shape),
        "max_abs_error": float(absolute.max()),
        "mean_abs_error": float(absolute.mean()),
        "allclose_atol_1e-4_rtol_1e-4": bool(
            np.allclose(
                torch_output,
                ort_output,
                atol=1e-4,
                rtol=1e-4,
            )
        ),
    }
    metadata = {
        "model": "Fixed P8 DualDepthNet",
        "checkpoint_file": args.checkpoint.name,
        "checkpoint_sha256": sha256(args.checkpoint),
        "onnx_file": args.output.name,
        "onnx_sha256": sha256(args.output),
        "onnx_size_bytes": args.output.stat().st_size,
        "opset": args.opset,
        "export_compatibility": (
            "ULAP/ICAD 95th-percentile normalization is exported with an "
            "exact TopK + Sort + linear-interpolation implementation"
        ),
        "input": {
            "name": "image",
            "shape": [1, 3, args.height, args.width],
            "dtype": "float32",
            "layout": "NCHW",
            "range": [0.0, 1.0],
            "preprocessing": (
                "raw RGB resized directly to 640x320 and divided by 255; "
                "Fixed P8 does not apply calibration undistortion"
            ),
        },
        "output": {
            "name": "depth",
            "shape": [1, 1, args.height, args.width],
            "dtype": "float32",
            "unit": "meter",
            "range": [0.3, 13.0],
        },
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "verification": verification,
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
