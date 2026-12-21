#!/usr/bin/env bash
#SBATCH --job-name=arc_p8_temporal
#SBATCH --partition=gpu
#SBATCH --account=zhangyu6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=arc_p8_temporal-%j.out

set -euo pipefail
export ARC_DEPTH_ROOT="$HOME/project/ARC-Depth"
export FLSEA_ROOT="$HOME/project/datasets/FLSea"
export P8_CACHE="${P8_CACHE:-$HOME/project/ARC-Depth/sparse_anchors/P8_TEMPORAL_TRACKS}"
export P8_OUT="${P8_OUT:-$HOME/project/ARC-Depth/runs/P8_TEMPORAL_TRACKS}"
export P8_SMOKE="${P8_SMOKE:-0}"
export P8_SEED_OVERRIDE="${P8_SEED_OVERRIDE:-}"
export P8_INIT_SEED_OVERRIDE="${P8_INIT_SEED_OVERRIDE:-}"
export P8_FOLDS="${P8_FOLDS:-0 1 2 3}"
bash "$HOME/project/ARC-Depth/scripts/run_p8_temporal_hpc.sh"
