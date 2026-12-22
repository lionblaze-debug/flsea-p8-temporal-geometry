#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-/project/liuziang/ARC-Depth}"
DATA="${DATA:-/home/liuziang/project/datasets/FLSea}"
PROTOCOL="${PROTOCOL:-$PROJECT/manifests_protocols/loso3_folds/fold2}"
SOURCE_ROOT="${SOURCE_ROOT:-$PROJECT/runs/AGDD_ADDON/grad_common_hupf15/fold3}"
OUT_ROOT="${OUT_ROOT:-$PROJECT/runs/AGDD_CLEAN_RESELECTION_20261222/fold2}"
WORKERS="${WORKERS:-4}"
SEEDS="${SEEDS:-20261113 20261115}"

cd "$PROJECT"
source venv/bin/activate

for seed in $SEEDS; do
  for checkpoint_name in best latest; do
    checkpoint="$SOURCE_ROOT/seed${seed}/${checkpoint_name}.pt"
    [[ -f "$checkpoint" ]] || {
      echo "missing checkpoint: $checkpoint" >&2
      exit 3
    }
    out="$OUT_ROOT/seed${seed}/${checkpoint_name}"
    mkdir -p "$out"
    for split in val test; do
      manifest="$PROTOCOL/${split}_eval_valid.jsonl"
      [[ -f "$manifest" ]] || {
        echo "missing manifest: $manifest" >&2
        exit 3
      }
      python -u scripts/eval_p1.py \
        --root "$DATA" \
        --manifest "$manifest" \
        --checkpoint "$checkpoint" \
        --out "$out/${split}_metrics.json" \
        --dual-geometry-stream \
        --agdd-zero-init-gate \
        --height 320 \
        --width 640 \
        --batch-size 8 \
        --workers "$WORKERS" \
        > "$out/${split}.log" 2>&1
    done
  done
done

echo "completed" > "$OUT_ROOT/COMPLETED"

