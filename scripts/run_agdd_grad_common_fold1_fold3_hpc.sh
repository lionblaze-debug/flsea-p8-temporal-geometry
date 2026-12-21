#!/usr/bin/env bash
set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"
PROJECT="$ARC_DEPTH_ROOT"
OUT="$PROJECT/runs/AGDD_COMMON_INIT_FOURFOLD"

cd "$PROJECT"
for fold in ${FOLDS:-1 3}; do
  init="$OUT/fold${fold}/seed20261113/best.pt"
  if [ ! -f "$init" ]; then
    echo "missing common-init AGDD checkpoint: $init" >&2
    exit 1
  fi

  for seed in ${SEEDS:-20261113 20261114 20261115}; do
    ADDON=grad \
    OUT_TAG=grad_common_hupf15 \
    SEED="$seed" \
    FOLDS="$fold" \
    INIT_CHECKPOINT="$init" \
      bash scripts/run_agdd_addon_hpc.sh
  done
done
