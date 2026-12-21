#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-/project/liuziang/ARC-Depth}"
ROOT="${ROOT:-/project/liuziang/datasets/FLSea}"
SEED="${SEED:-14}"
SAMPLES="${SAMPLES:-64}"
OUT="${OUT:-$PROJECT/results/P10_INDEPENDENT_GEOMETRY/P8_MODULE_GRADIENT_CONFLICT/seed${SEED}}"

mkdir -p "$OUT"
cd "$PROJECT"
source venv/bin/activate

for fold in 0 1 2 3; do
  if [ "$SEED" = "13" ]; then
    if [ "$fold" = "1" ]; then
      checkpoint="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED13_FOLD1/fold1/p8_temporal/best.pt"
    else
      checkpoint="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED/fold${fold}/p8_temporal/best.pt"
    fi
  elif [ "$SEED" = "14" ]; then
    checkpoint="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED14/fold${fold}/p8_temporal/best.pt"
  else
    checkpoint="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED15/fold${fold}/p8_temporal/best.pt"
  fi

  python -u scripts/audit_p8_module_gradient_conflict.py \
    --root "$ROOT" \
    --fold-root manifests_protocols/folds \
    --fold "$fold" \
    --checkpoint "$checkpoint" \
    --sparse-root sparse_anchors/P8_TEMPORAL_TRACKS_FIXED \
    --out "$OUT/fold${fold}.json" \
    --samples "$SAMPLES" \
    --batch-size 1 \
    --workers 2 \
    > "$OUT/fold${fold}.log" 2>&1
done

echo "completed" > "$OUT/COMPLETED"
