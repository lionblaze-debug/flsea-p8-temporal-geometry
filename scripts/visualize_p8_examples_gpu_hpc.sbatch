#!/usr/bin/env bash
#SBATCH --job-name=vis_p8_examples
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=vis_p8_examples-%j.out

set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$ARC_DEPTH_ROOT"

OUT="$ARC_DEPTH_ROOT/results/VISUALIZATION_EXAMPLES_20261222/p8"
mkdir -p "$OUT"

python -u scripts/visualize_p8_examples.py \
  --root "$ARC_DEPTH_DATA" \
  --project-root "$ARC_DEPTH_ROOT" \
  --out "$OUT" \
  --height 320 \
  --width 640 \
  --frames-per-scene 5 \
  --keep-per-scene 2 \
  --device cuda

