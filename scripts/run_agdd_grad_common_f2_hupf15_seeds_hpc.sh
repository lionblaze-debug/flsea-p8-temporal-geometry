#!/usr/bin/env bash
set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
PROJECT="$ARC_DEPTH_ROOT"
INIT_CHECKPOINT="$PROJECT/runs/AGDD_COMMON_INIT_HUPF20261115_FOLD2/seed20261113/best.pt"

cd "$PROJECT"
for seed in 20261113 20261114 20261115; do
  ADDON=grad \
  OUT_TAG=grad_common_f2_hupf15 \
  SEED="$seed" \
  FOLDS=2 \
  INIT_CHECKPOINT="$INIT_CHECKPOINT" \
    bash scripts/run_agdd_addon_hpc.sh
done
