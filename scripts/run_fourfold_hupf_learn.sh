#!/usr/bin/env bash
set -u

ROOT=/root/autodl-tmp/FLSea
PROJECT=/root/autodl-tmp/ARC-Depth
PYTHON=/root/miniconda3/bin/python
PROTOCOL="$PROJECT/manifests_protocols/folds"
RUN="$PROJECT/runs/fourfold_hupf_learn"

mkdir -p "$RUN"
cd "$PROJECT" || exit 1

run_one() {
  local fold="$1"
  local seed="$2"
  local dir="$RUN/fold${fold}/HUPF_LEARN_seed${seed}"
  if [ -f "$dir/val_best_metrics.json" ] && [ -f "$dir/test_best_metrics.json" ]; then
    echo "[$(date '+%F %T')] fold${fold} HUPF_LEARN seed=${seed} already complete"
    return
  fi
  mkdir -p "$dir"
  echo "[$(date '+%F %T')] fold${fold} HUPF_LEARN seed=${seed} train start"
  "$PYTHON" -u scripts/train_p1.py \
    --root "$ROOT" \
    --manifest "$PROTOCOL/fold${fold}/train_triplets.jsonl" \
    --out "$dir" \
    --epochs 12 \
    --batch-size 4 \
    --height 320 \
    --width 640 \
    --workers 4 \
    --amp \
    --deterministic \
    --lr 1e-4 \
    --seed "$seed" \
    --k 1 \
    --val-manifest "$PROTOCOL/fold${fold}/val_eval.jsonl" \
    --val-every 1 \
    --val-batch-size 8 \
    --val-workers 2 \
    --ulap-weight 0.05 \
    --ulap-warmup-epochs 1 \
    --ulap-ramp-epochs 2 \
    --ulap-min-signal 0.01 \
    --ulap-min-intensity 0.03 \
    --ulap-max-intensity 0.98 \
    --ulap-texture-weight 0.02 \
    --ulap-hetero-prior \
    --ulap-hetero-learnable \
    --ulap-var-min 0.05 \
    --ulap-var-max 0.10 \
    --ulap-var-tau 0.5 \
    > "$dir/train.log" 2>&1
  echo "[$(date '+%F %T')] fold${fold} HUPF_LEARN seed=${seed} train done"
  for ckpt in best.pt latest.pt; do
    name="${ckpt%.pt}"
    "$PYTHON" -u scripts/eval_p1.py \
      --root "$ROOT" \
      --manifest "$PROTOCOL/fold${fold}/val_eval.jsonl" \
      --checkpoint "$dir/$ckpt" \
      --out "$dir/val_${name}_metrics.json" \
      --height 320 --width 640 --batch-size 8 --workers 4 \
      > "$dir/val_${name}_eval.log" 2>&1
    "$PYTHON" -u scripts/eval_p1.py \
      --root "$ROOT" \
      --manifest "$PROTOCOL/fold${fold}/test_eval.jsonl" \
      --checkpoint "$dir/$ckpt" \
      --out "$dir/test_${name}_metrics.json" \
      --height 320 --width 640 --batch-size 8 --workers 4 \
      > "$dir/test_${name}_eval.log" 2>&1
  done
  echo "[$(date '+%F %T')] fold${fold} HUPF_LEARN seed=${seed} eval done"
}

for fold in 1 2 3; do
  for seed in 20261113 20261114 20261115; do
    run_one "$fold" "$seed"
  done
done
