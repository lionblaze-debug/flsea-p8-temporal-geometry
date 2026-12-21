#!/usr/bin/env bash
set -euo pipefail

PROJECT="${ARC_DEPTH_ROOT:-$HOME/project/ARC-Depth}"
DATA="${FLSEA_ROOT:-$HOME/project/datasets/FLSea}"
PROTOCOL="$PROJECT/manifests_protocols/folds"
CACHE="${P8_CACHE:-$PROJECT/sparse_anchors/P8_TEMPORAL_TRACKS}"
OUT="${P8_OUT:-$PROJECT/runs/P8_TEMPORAL_TRACKS}"
SMOKE="${P8_SMOKE:-0}"
FOLDS="${P8_FOLDS:-0 1 2 3}"
TRAIN_WORKERS="${P8_WORKERS:-4}"
VAL_WORKERS="${P8_VAL_WORKERS:-2}"
HEIGHT="${P8_HEIGHT:-320}"
WIDTH="${P8_WIDTH:-640}"
UNDISTORT_ARGS=()
if [ "${P8_UNDISTORT:-0}" = "1" ]; then
  UNDISTORT_ARGS+=(--undistort-input)
fi

cd "$PROJECT"
source venv/bin/activate
mkdir -p "$OUT"

if [ "$SMOKE" = "1" ]; then
  fold=0
  seed=20261113
  dir="$OUT/smoke/fold${fold}/p8_temporal"
  mkdir -p "$dir"
  init="$PROJECT/runs/fourfold_hupf_learn/fold${fold}/HUPF_LEARN_seed${seed}/best.pt"
  python -u scripts/train_p1.py \
    --root "$DATA" \
    --manifest "$PROJECT/manifests_protocols/P8_SMOKE_MANIFEST.jsonl" \
    --out "$dir" \
    --epochs 1 \
    --max-steps 4 \
    --log-every 1 \
    --batch-size 2 \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    "${UNDISTORT_ARGS[@]}" \
    --workers 0 \
    --deterministic \
    --lr 1e-4 \
    --seed "$seed" \
    --k 1 \
    --init "$init" \
    --dual-geometry-stream \
    --agdd-zero-init-gate \
    --aux-photo-feature grad \
    --aux-photo-weight 0.01 \
    --ulap-weight 0.05 \
    --ulap-warmup-epochs 0 \
    --ulap-ramp-epochs 1 \
    --ulap-min-signal 0.01 \
    --ulap-min-intensity 0.03 \
    --ulap-max-intensity 0.98 \
    --ulap-texture-weight 0.02 \
    --ulap-hetero-prior \
    --ulap-hetero-learnable \
    --ulap-var-min 0.05 \
    --ulap-var-max 0.10 \
    --ulap-var-tau 0.5 \
    --sparse-geometry-root "$CACHE" \
    --stereo-quantile-weight 1.0 \
    --stereo-quantile-warmup-epochs 0 \
    --stereo-quantile-ramp-epochs 1 \
    --stereo-stratified-quantile-weight 1.0 \
    --stereo-stratified-warmup-epochs 0 \
    --stereo-stratified-ramp-epochs 1 \
    --temporal-track-weight 1.0 \
    --temporal-track-warmup-epochs 0 \
    --temporal-track-ramp-epochs 1 \
    --geometry-gradient-projection \
    --geometry-target-norm-ratio 0.25 \
    > "$dir/train.log" 2>&1
  echo "P8 smoke complete: $dir"
  exit 0
fi

for fold in $FOLDS; do
  if [ -n "${P8_SEED_OVERRIDE:-}" ]; then
    train_seed="$P8_SEED_OVERRIDE"
  elif [ "$fold" = "1" ]; then
    train_seed=20261115
  else
    train_seed=20261113
  fi
  if [ -n "${P8_INIT_SEED_OVERRIDE:-}" ]; then
    init_seed="$P8_INIT_SEED_OVERRIDE"
  elif [ "$fold" = "1" ]; then
    init_seed=20261115
  else
    init_seed=20261113
  fi
  init="$PROJECT/runs/fourfold_hupf_learn/fold${fold}/HUPF_LEARN_seed${init_seed}/best.pt"
  if [ ! -f "$init" ]; then
    echo "missing initialization checkpoint: $init" >&2
    exit 3
  fi
  dir="$OUT/fold${fold}/p8_temporal"
  mkdir -p "$dir"
  echo "fold=$fold train_seed=$train_seed init_seed=$init_seed out=$dir"
  if [ ! -f "$dir/best.pt" ]; then
    python -u scripts/train_p1.py \
      --root "$DATA" \
      --manifest "$PROTOCOL/fold${fold}/train_triplets.jsonl" \
      --out "$dir" \
      --epochs 12 \
      --batch-size 4 \
      --height "$HEIGHT" \
      --width "$WIDTH" \
      "${UNDISTORT_ARGS[@]}" \
      --workers "$TRAIN_WORKERS" \
      --deterministic \
      --lr 1e-4 \
      --seed "$train_seed" \
      --k 1 \
      --val-manifest "$PROTOCOL/fold${fold}/val_eval.jsonl" \
      --val-every 1 \
      --val-batch-size 8 \
      --val-workers "$VAL_WORKERS" \
      --init "$init" \
      --dual-geometry-stream \
      --agdd-zero-init-gate \
      --aux-photo-feature grad \
      --aux-photo-weight 0.01 \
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
      --sparse-geometry-root "$CACHE" \
      --stereo-quantile-weight 1.0 \
      --stereo-quantile-warmup-epochs 1 \
      --stereo-quantile-ramp-epochs 2 \
      --stereo-stratified-quantile-weight 1.0 \
      --stereo-stratified-warmup-epochs 1 \
      --stereo-stratified-ramp-epochs 2 \
      --temporal-track-weight 1.0 \
      --temporal-track-warmup-epochs 1 \
      --temporal-track-ramp-epochs 2 \
      --geometry-gradient-projection \
      --geometry-target-norm-ratio 0.25 \
      > "$dir/train.log" 2>&1
  fi
  for split in val test; do
    python -u scripts/eval_p1.py \
      --root "$DATA" \
      --manifest "$PROTOCOL/fold${fold}/${split}_eval.jsonl" \
      --checkpoint "$dir/best.pt" \
      --out "$dir/${split}_metrics.json" \
      --dual-geometry-stream \
      --agdd-zero-init-gate \
      --height "$HEIGHT" --width "$WIDTH" \
      --batch-size 8 --workers 2 \
      "${UNDISTORT_ARGS[@]}" \
      > "$dir/${split}_eval.log" 2>&1
  done
  python -u scripts/diagnose_depth_geometry.py \
    --root "$DATA" \
    --manifest "$PROTOCOL/fold${fold}/test_eval.jsonl" \
    --checkpoint "$dir/best.pt" \
    --out "$dir/geometry_test.json" \
    --dual-geometry-stream \
    --agdd-zero-init-gate \
    --height "$HEIGHT" --width "$WIDTH" \
    --batch-size 8 --workers 2 \
    "${UNDISTORT_ARGS[@]}" \
    > "$dir/geometry_test.log" 2>&1
done

all_complete=1
for fold in 0 1 2 3; do
  if [ ! -f "$OUT/fold${fold}/p8_temporal/best.pt" ]; then
    all_complete=0
  fi
done
if [ "$all_complete" = "1" ]; then
  python scripts/summarize_r3_r5.py \
    --root "$OUT" \
    --modes p8_temporal \
    --out "$OUT/summary.json"
else
  echo "partial P8 run complete; aggregate summary deferred until all four folds exist"
fi
