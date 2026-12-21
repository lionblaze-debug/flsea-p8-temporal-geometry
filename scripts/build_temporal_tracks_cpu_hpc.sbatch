#!/usr/bin/env bash
#SBATCH --job-name=arc_track_probe
#SBATCH --partition=hpxg
#SBATCH --account=liuziang
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=arc_track_probe-%j.out

set -euo pipefail
PROJECT="$HOME/project/ARC-Depth"
DATA="$HOME/project/datasets/FLSea"
OUT="${P8_TRACK_OUT:-$PROJECT/sparse_anchors/P8_TEMPORAL_TRACKS_PROBE}"
MAX_FRAMES="${P8_TRACK_MAX_FRAMES:-120}"
cd "$PROJECT"
source venv/bin/activate
python -u scripts/build_temporal_tracks.py \
  --root "$DATA" \
  --fold-root "$PROJECT/manifests_protocols/folds" \
  --semidense-root "$PROJECT/sparse_anchors/P10_STEREO_TRAIN/semidense" \
  --base-cache-root "$PROJECT/sparse_anchors/P10_STEREO_TRAIN/sparse_v2" \
  --out "$OUT" \
  --max-frames "$MAX_FRAMES"
