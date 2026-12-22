#!/usr/bin/env bash
set -euo pipefail

PROJECT="${PROJECT:-/project/liuziang/ARC-Depth}"
DATA="${DATA:-/project/liuziang/datasets/FLSea}"
ARM="${1:?arm required: control or e0c}"
FOLD="${2:?fold required}"
SEED="${3:?seed required}"
INIT="${4:?compatible HUPF initialization required}"

PROTOCOL="${PROTOCOL:-$PROJECT/manifests_protocols/loso3_folds/fold${FOLD}}"
VAL_MANIFEST="$PROTOCOL/val_eval_valid.jsonl"
TEST_MANIFEST="$PROTOCOL/test_eval_valid.jsonl"
CACHE="${CACHE:-$PROJECT/sparse_anchors/P8_TEMPORAL_TRACKS_FIXED}"
OUT="${OUT:-$PROJECT/runs/E0C_CLEAN_LOSO3_SCREEN/fold${FOLD}/${ARM}/seed${SEED}}"
EPOCHS="${EPOCHS:-6}"
MAX_STEPS="${MAX_STEPS:-5000}"
BEST_MIN_EPOCH="${BEST_MIN_EPOCH:-4}"
WORKERS="${WORKERS:-1}"

[[ -f "$INIT" ]] || {
  echo "missing init: $INIT" >&2
  exit 3
}
[[ -f "$VAL_MANIFEST" ]] || {
  echo "missing val manifest: $VAL_MANIFEST" >&2
  exit 3
}
[[ -f "$TEST_MANIFEST" ]] || {
  echo "missing test manifest: $TEST_MANIFEST" >&2
  exit 3
}

mkdir -p "$OUT"
cd "$PROJECT"
source venv/bin/activate

arm_args=()
case "$ARM" in
  control)
    ;;
  e0c)
    arm_args+=(
      --sparse-disagreement-stereo-boost
      --sparse-disagreement-stereo-strength 0.5
      --sparse-disagreement-low 0.05
      --sparse-disagreement-width 0.25
      --sparse-disagreement-warmup-epochs 1
      --sparse-disagreement-ramp-epochs 2
      --sparse-disagreement-grid-rows 40
      --sparse-disagreement-grid-cols 80
      --sparse-disagreement-min-support 8
    )
    ;;
  *)
    echo "unsupported arm: $ARM" >&2
    exit 4
    ;;
esac

if [[ ! -f "$OUT/best.pt" ]]; then
  python -u scripts/train_p1.py \
    --root "$DATA" \
    --manifest "$PROTOCOL/train_triplets.jsonl" \
    --out "$OUT" \
    --epochs "$EPOCHS" \
    --max-steps "$MAX_STEPS" \
    --batch-size 4 \
    --height 320 \
    --width 640 \
    --workers "$WORKERS" \
    --deterministic \
    --lr 1e-4 \
    --seed "$SEED" \
    --k 1 \
    --val-manifest "$VAL_MANIFEST" \
    --val-every 1 \
    --val-batch-size 8 \
    --val-workers "$WORKERS" \
    --best-min-epoch "$BEST_MIN_EPOCH" \
    --init "$INIT" \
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
    --local-sparse-patch-weight 0.0 \
    --local-sparse-patch-warmup-epochs 1 \
    --local-sparse-patch-ramp-epochs 2 \
    --local-sparse-patch-size 16 \
    --local-sparse-patch-samples 64 \
    --local-sparse-patch-min-points 4 \
    --local-sparse-ranking-pairs 32 \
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
    --source-aggregation min \
    "${arm_args[@]}" \
    > "$OUT/train.log" 2>&1
fi

python -u scripts/eval_p1.py \
  --root "$DATA" \
  --manifest "$VAL_MANIFEST" \
  --checkpoint "$OUT/best.pt" \
  --out "$OUT/val_eval_metrics.json" \
  --dual-geometry-stream \
  --agdd-zero-init-gate \
  --height 320 \
  --width 640 \
  --batch-size 8 \
  --workers "$WORKERS" \
  > "$OUT/val_eval.log" 2>&1

python -u scripts/eval_p1.py \
  --root "$DATA" \
  --manifest "$TEST_MANIFEST" \
  --checkpoint "$OUT/best.pt" \
  --out "$OUT/test_eval_metrics.json" \
  --dual-geometry-stream \
  --agdd-zero-init-gate \
  --height 320 \
  --width 640 \
  --batch-size 8 \
  --workers "$WORKERS" \
  > "$OUT/test_eval.log" 2>&1

python -u scripts/diagnose_depth_geometry.py \
  --root "$DATA" \
  --manifest "$TEST_MANIFEST" \
  --checkpoint "$OUT/best.pt" \
  --out "$OUT/geometry_test.json" \
  --dual-geometry-stream \
  --agdd-zero-init-gate \
  --height 320 \
  --width 640 \
  --batch-size 8 \
  --workers "$WORKERS" \
  > "$OUT/geometry_test.log" 2>&1

echo "completed" > "$OUT/COMPLETED"

