#!/usr/bin/env bash
#SBATCH --job-name=arc_grad_h15
#SBATCH --partition=a100x4
#SBATCH --account=zhangyu6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
ADDON=grad OUT_TAG=grad_common_hupf15 SEED=20261113 FOLDS=0 \
  INIT_CHECKPOINT="$HOME/project/ARC-Depth/runs/AGDD_COMMON_INIT_HUPF20261115/seed20261113/best.pt" \
  bash "$ARC_DEPTH_ROOT/scripts/run_agdd_addon_hpc.sh"
