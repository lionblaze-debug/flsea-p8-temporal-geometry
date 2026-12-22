# Raw Stereo Training-Only Temporal-Track Supervision - 2026-12-22

## Purpose

Borrow the useful part of the P8 temporal pipeline without changing the
raw-stereo inference interface.

The raw matcher remains a pair-only stereo network. During training
only, it receives an additional scale-free temporal-track depth loss
from the P8 temporal-track cache.

## Method

- Cache:
  `sparse_anchors/P8_TEMPORAL_TRACKS_FIXED`.
- Training coverage:
  - 240 / 243 prepared training frames have temporal tracks;
  - 49,352 track points in total.
- Loss:
  - sample predicted left depth at cache track points;
  - compare centered log depth to cached temporal-track depth;
  - weighted smooth-L1 with `beta = 0.10`.
- Schedule:

```text
temporal_track_weight = 0.25
warmup = 100 steps
ramp   = 200 steps
minimum points per frame = 8
```

- The loss starts after step 100 and reaches full weight at step 300.
- Inference is unchanged: only the synchronized left/right stereo pair
  is needed.
- Model, stage1 checkpoint, optimizer, and all original stereo losses
  are unchanged.

Training jobs:

```text
5279608  seed20261219
5280266  seed20261220
5280267  seed20261221
```

Evaluation jobs:

```text
5280173  seed20261219
5280736  seed20261220
5280737  seed20261221
```

Best validation steps:

```text
seed20261219: step 900
seed20261220: step 1000
seed20261221: step 1000
```

## Three-Seed Test Macro

Lower is better for AbsRel/metric scores; higher is better for AUROC,
hit rates, and D1.

| Metric | `baseline_long` | + temporal track | Delta |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.41677 | **0.41236** | -0.00441 |
| `dense_score_clean` | 0.28926 | **0.28677** | -0.00249 |
| `scaled_abs_rel` | 0.62211 | **0.61354** | -0.00857 |
| `unscaled_abs_rel` | 0.72426 | **0.71572** | -0.00854 |
| `visible_smooth_abs_rel` | 0.15415 | **0.15095** | -0.00320 |
| `visible_boundary_abs_rel` | 0.17913 | **0.17688** | -0.00225 |
| `occluded_boundary_abs_rel` | 0.27119 | **0.26854** | -0.00265 |
| `projectable_boundary_abs_rel` | 0.18984 | **0.18743** | -0.00241 |
| `visible_boundary_gradient_auroc` | 0.55949 | **0.56047** | +0.00097 |
| `texture_leak` | 1.27054 | **1.26784** | -0.00270 |
| `scaled_std_ratio` | 3.04397 | 3.02708 | -0.01689 |
| `edge_recall` | 0.98924 | 0.97521 | -0.01403 |
| `endpoint_error_median_px` | 2.14050 | **2.13817** | -0.00233 |
| `endpoint_hit_at_5px` | 0.95231 | **0.95485** | +0.00254 |
| `boundary_endpoint_error_median_px` | 2.18544 | **2.18151** | -0.00393 |
| `boundary_endpoint_hit_at_5px` | 0.92786 | **0.93070** | +0.00284 |

## Per-Scene Deltas vs `baseline_long`

```text
scene          dense       visible boundary   occluded boundary
canyon1       -0.00281     -0.00259           -0.00356
canyon2       -0.00303     -0.00286           -0.00206
rock_garden2  -0.00164     -0.00129           -0.00232
```

All three scenes improve on dense score, visible boundary, and occluded
boundary.

## Comparison With Original Baseline

`baseline_long_temporal` vs the original 600-step raw baseline:

```text
dense_score_clean:       0.29358 -> 0.28677
scaled_abs_rel:          0.63577 -> 0.61354
visible boundary AbsRel: 0.18335 -> 0.17688
occluded boundary AbsRel:0.28241 -> 0.26854
endpoint hit@5:          0.94108 -> 0.95485
```

The gain is larger than either longer training or temporal-track
supervision alone.

## Interpretation

1. Borrowing P8 training-time temporal surface ownership is effective.
   It improves dense structure while preserving pair-only inference
   and endpoint geometry.
2. The improvement is not obtained by sacrificing endpoint accuracy.
   Endpoint median, hit@5, and boundary endpoint hit@5 all improve.
3. The improvement is consistent across all three scenes and three
   seeds.
4. This does not close the entire gap to P8 dense boundary quality,
   but it replaces the previous negative structural-fusion path with a
   positive, low-cost training intervention.

## Decision

- Promote `baseline_long_temporal` as the new raw-stereo dense method.
- Keep inference pair-only and deployment cost unchanged.
- Do not add a temporal network branch or PoseNet unless the
  training-only intervention is insufficient for the target claim.
- Re-run final comparisons against the original 600-step baseline,
  `baseline_long`, and `ace02` using the promoted arm.

## Artifacts

- `summary.json`
- Training implementation:
  `scripts/train_raw_separate_stereo_matcher.py`
- Training entry:
  `scripts/train_raw_within3_temporal_gpu_hpc.sbatch`

