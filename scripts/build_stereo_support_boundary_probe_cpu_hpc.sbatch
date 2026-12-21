#!/usr/bin/env bash
#SBATCH --job-name=arc_sst_probe
#SBATCH --partition=hpxg
#SBATCH --account=liuziang
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=arc_sst_probe-%j.out

set -euo pipefail
PROJECT="$HOME/project/ARC-Depth"
DATA="$HOME/project/datasets/FLSea"
OUT="${SST_PROBE_OUT:-$PROJECT/sparse_anchors/SST_BOUNDARY_PROBE}"
FRAMES="${SST_FRAMES_PER_FOLD:-16}"
MAX_FOLDS="${SST_MAX_FOLDS:-4}"
cd "$PROJECT"
source venv/bin/activate
python -u scripts/build_stereo_support_boundary_probe.py \
  --root "$DATA" \
  --fold-root "$PROJECT/manifests_protocols/folds" \
  --cache-root "$PROJECT/sparse_anchors/P10_STEREO_TRAIN/sparse_v2" \
  --out "$OUT" \
  --frames-per-fold "$FRAMES" \
  --max-folds "$MAX_FOLDS"
