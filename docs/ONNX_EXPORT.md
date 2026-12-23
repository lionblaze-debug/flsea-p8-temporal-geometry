# ONNX Export

## Artifact

`onnx/p8_fixed_fold0_seed20261113_depth.onnx`

- architecture: Fixed P8 `DualDepthNet`;
- checkpoint: fold0, seed `20261113`;
- opset: 17;
- size: about 99.9 MiB;
- numerical check: PyTorch vs ONNX Runtime max absolute depth error
  `4.77e-7 m`.

## Interface

```text
input:
  image: float32[1, 3, 320, 640], RGB, range [0, 1]

output:
  depth: float32[1, 1, 320, 640], meters, range [0.3, 13.0]
```

Preprocessing must resize the raw RGB image directly to `640x320` and
divide by 255. Fixed P8 was trained without calibration undistortion.

## Runtime Example

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession(
    "onnx/p8_fixed_fold0_seed20261113_depth.onnx",
    providers=["CPUExecutionProvider"],
)
depth = session.run(
    None,
    {"image": image_nchw_float32},
)[0]
```

The exported model is deterministic and uses a fixed input shape.

## Export

```bash
python scripts/export_onnx.py \
  --checkpoint /path/to/best.pt \
  --output onnx/p8_fixed_fold0_seed20261113_depth.onnx
```

`torch.quantile` is not directly exportable. The script uses an exact
ONNX-compatible q95 implementation based on `TopK`, `Sort`, and linear
interpolation for the ULAP/ICAD normalization inside
`geometry_channels`.
