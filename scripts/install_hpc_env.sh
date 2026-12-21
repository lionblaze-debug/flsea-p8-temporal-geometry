#!/usr/bin/env bash
set -euo pipefail

PROJECT="$HOME/project/ARC-Depth"
cd "$PROJECT"

source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

python -m pip install \
  numpy==1.26.4 \
  scipy==1.11.4 \
  tifffile==2024.8.30 \
  imagecodecs==2024.6.1 \
  opencv-python-headless==4.10.0.84 \
  matplotlib==3.7.5 \
  beautifulsoup4==4.12.3 \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

python -m pip install \
  torch==2.1.2 \
  torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu121

python - <<'PY'
import cv2
import numpy as np
import scipy
import tifffile
import torch
import torchvision

print("numpy", np.__version__)
print("scipy", scipy.__version__)
print("opencv", cv2.__version__)
print("tifffile", tifffile.__version__)
print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("cuda_available", torch.cuda.is_available())
PY
