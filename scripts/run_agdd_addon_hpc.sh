#!/usr/bin/env bash
set -euo pipefail

source "$HOME/project/ARC-Depth/scripts/hpc_env.sh"

ROOT="$ARC_DEPTH_DATA"
PROJECT="$ARC_DEPTH_ROOT"
PYTHON="$PROJECT/venv/bin/python"
PROTOCOL="$PROJECT/manifests_protocols/folds"
SEED="${SEED:-20261113}"
ADDON="${ADDON:-g5}"
OUT_TAG="${OUT_TAG:-$ADDON}"
OUT="$PROJECT/runs/AGDD_ADDON/$OUT_TAG"

case "$ADDON" in
  g5)
    EXTRA_ARGS="--texture-decorr-weight ${G5_WEIGHT:-0.005} --texture-decorr-geo-gate --texture-decorr-gate-scale 1.0 --texture-decorr-gate-min 0.0 --texture-decorr-warmup-epochs 1 --texture-decorr-ramp-epochs 2"
    ;;
  grad)
    EXTRA_ARGS="--aux-photo-feature grad --aux-photo-weight ${GRAD_WEIGHT:-0.01}"
    ;;
  *)
    echo "unknown ADDON: $ADDON" >&2
    exit 2
    ;;
esac

mkdir -p "$OUT"
cd "$PROJECT"

for fold in ${FOLDS:-0 2}; do
  if [ "$fold" = "0" ]; then
    train_manifest="$PROJECT/manifests/train_triplets.jsonl"
    val_manifest="$PROJECT/manifests/val_eval.jsonl"
    test_manifest="$PROJECT/manifests/test_eval.jsonl"
  else
    train_manifest="$PROTOCOL/fold${fold}/train_triplets.jsonl"
    val_manifest="$PROTOCOL/fold${fold}/val_eval.jsonl"
    test_manifest="$PROTOCOL/fold${fold}/test_eval.jsonl"
  fi

  if [ -n "${INIT_CHECKPOINT:-}" ]; then
    init="$INIT_CHECKPOINT"
  else
    init="$PROJECT/runs/AGDD_FAIR_ORIGINAL/fold${fold}/seed${SEED}/best.pt"
  fi
  dir="$OUT/fold${fold}/seed${SEED}"
  checkpoint="$dir/best.pt"
  if [ ! -f "$init" ]; then
    echo "missing AGDD init: $init" >&2
    exit 1
  fi
  mkdir -p "$dir"

  if [ ! -f "$checkpoint" ]; then
    "$PYTHON" -u scripts/train_p1.py \
      --root "$ROOT" \
      --manifest "$train_manifest" \
      --out "$dir" \
      --epochs 6 \
      --batch-size 4 \
      --height 320 \
      --width 640 \
      --workers 4 \
      --amp \
      --deterministic \
      --lr 1e-4 \
      --seed "$SEED" \
      --k 1 \
      --val-manifest "$val_manifest" \
      --val-every 1 \
      --val-batch-size 8 \
      --val-workers 2 \
      --init "$init" \
      --dual-geometry-stream \
      --agdd-zero-init-gate \
      $EXTRA_ARGS \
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
  fi

  for split in val test; do
    if [ "$split" = "val" ]; then
      manifest="$val_manifest"
    else
      manifest="$test_manifest"
    fi
    "$PYTHON" -u scripts/eval_p1.py \
      --root "$ROOT" \
      --manifest "$manifest" \
      --checkpoint "$checkpoint" \
      --out "$dir/${split}_metrics.json" \
      --dual-geometry-stream \
      --agdd-zero-init-gate \
      --height 320 --width 640 --batch-size 8 --workers 4 \
      > "$dir/${split}_eval.log" 2>&1
  done

  "$PYTHON" -u scripts/diagnose_depth_geometry.py \
    --root "$ROOT" \
    --manifest "$test_manifest" \
    --checkpoint "$checkpoint" \
    --out "$dir/geometry_test.json" \
    --dual-geometry-stream \
    --agdd-zero-init-gate \
    --height 320 --width 640 --batch-size 8 --workers 4 \
    > "$dir/geometry_test.log" 2>&1

  "$PYTHON" -u scripts/eval_reliability_metrics.py \
    --root "$ROOT" \
    --manifest "$test_manifest" \
    --out "$dir/cal_score_test.json" \
    --height 320 --width 640 --batch-size 8 --workers 4 \
    > "$dir/cal_score_test.log" 2>&1
done
