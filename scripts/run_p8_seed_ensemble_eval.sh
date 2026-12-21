#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-/project/liuziang/ARC-Depth}"
ROOT="${ROOT:-/project/liuziang/datasets/FLSea}"
PROTOCOL="$PROJECT/manifests_protocols/folds"
SUMMARY="$PROJECT/results/P10_INDEPENDENT_GEOMETRY/FIXED_P8_THREE_SEED_SUMMARY.json"
OUT="$PROJECT/results/P10_INDEPENDENT_GEOMETRY/P8_SEED_ENSEMBLE"
SPLIT="${SPLIT:-test}"

if [ "$SPLIT" = "val" ]; then
  OUT="$OUT/val"
fi

mkdir -p "$OUT"
cd "$PROJECT"
source venv/bin/activate

for fold in 0 1 2 3; do
  if [ "$fold" = "1" ]; then
    seed13="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED13_FOLD1/fold1/p8_temporal/best.pt"
  else
    seed13="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED/fold${fold}/p8_temporal/best.pt"
  fi
  seed14="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED14/fold${fold}/p8_temporal/best.pt"
  seed15="$PROJECT/runs/P8_TEMPORAL_TRACKS_FIXED_SEED15/fold${fold}/p8_temporal/best.pt"

  python -u scripts/evaluate_p8_seed_ensemble.py \
    --root "$ROOT" \
    --manifest "$PROTOCOL/fold${fold}/${SPLIT}_eval.jsonl" \
    --fold "$fold" \
    --checkpoint "seed13=$seed13" \
    --checkpoint "seed14=$seed14" \
    --checkpoint "seed15=$seed15" \
    --val-summary "$SUMMARY" \
    --out "$OUT/fold${fold}.json" \
    --height 320 \
    --width 640 \
    --batch-size 4 \
    --workers 4 \
    > "$OUT/fold${fold}.log" 2>&1
done

echo "completed" > "$OUT/COMPLETED"
