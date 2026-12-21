#!/usr/bin/env bash
#SBATCH --job-name=arc_p8_3seed
#SBATCH --partition=hpxg
#SBATCH --account=liuziang
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=arc_p8_3seed-%j.out

set -euo pipefail
PROJECT="$HOME/project/ARC-Depth"
cd "$PROJECT"
source venv/bin/activate
python -u scripts/summarize_fixed_p8_multiseed.py \
  --root13 "$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED" \
  --root13-fold1 "$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED13_FOLD1" \
  --root14 "$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED14" \
  --root15 "$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED15" \
  --control-summary "$PROJECT/runs/P6_STRATIFIED/summary.json" \
  --out "$PROJECT/results/P10_INDEPENDENT_GEOMETRY/FIXED_P8_THREE_SEED_SUMMARY.json"
