# Why the Current Stereo Line Lags P8 on Dense Depth - 2026-12-22

## Question

Why does the calibrated raw-stereo matcher underperform the P8
monocular-temporal line on dense depth, despite stereo geometry being
expected to provide stronger scale and correspondence constraints?

## 1. The Existing Comparison Is Not Architecture-Matched

P8 is not a pure monocular system:

- it consumes temporal source frames with a PoseNet;
- it uses sparse stereo quantile and temporal-track supervision;
- it contains a 26.19M-parameter dual-stream depth network;
- it uses a long self-supervised training schedule plus physical priors.

The current raw matcher:

- uses only one synchronized left/right pair;
- has no temporal source frames or PoseNet;
- has 0.16M parameters, about 164x fewer;
- uses 400 stage1 steps plus 200 continuation steps.

In addition, the current raw checkpoints use a within-scene temporal
split, while the old P8 checkpoints use scene-isolated folds. The
cross-line audit is a frozen-output comparison, not a matched
architecture or budget experiment.

## 2. Stereo Excels at Sparse Metric Geometry

The raw matcher consistently wins SIFT endpoint geometry:

```text
P8 endpoint median:       4.553 px
raw ace02 endpoint median: 1.987 px
```

This confirms the expected stereo contribution: calibrated pairwise
geometry gives accurate depth at visible, matchable anchors.

The dense deficits occur where pair geometry becomes conditional:

- far-range disparity is small and depth is sensitive to depth error;
- underwater attenuation, backscatter, caustics, and view-dependent
  appearance break left/right photometric correspondence;
- occlusion changes which surface is visible in each camera;
- low-texture and boundary regions rarely provide a clean dense match.

The cost-volume audit shows why current dense supervision does not fix
this:

```text
entropy localization of visible boundaries: AUROC 0.542
entropy detection of compressed boundaries: AUROC 0.407
```

Compressed boundaries are not high-uncertainty pixels. They are often
assigned confidently to the wrong mode. The loss of directional
boundary evidence already exists upstream in the cost volume, before
soft-argmin aggregation.

## 3. Shared vs Separate Encoders

The existing matched step-400 comparison gives:

| Metric | Shared encoder | Separate + InfoNCE |
| --- | ---: | ---: |
| Endpoint median px | 2.1837 | **2.1638** |
| Endpoint hit@5 | **0.9123** | 0.9059 |
| Boundary endpoint median px | **2.2111** | 2.2336 |
| Scaled AbsRel | **0.6478** | 0.6518 |
| Boundary AbsRel | **0.5641** | 0.5658 |
| Edge gradient ratio | **0.3939** | 0.3918 |
| Texture leak | 1.5245 | **1.5143** |
| Boundary-gradient AUROC | 0.5662 | **0.5713** |
| Dense score | 0.6725 | 0.6730 |

The encoders are effectively tied on dense score. The shared encoder is
better on boundary errors and boundary endpoint error; the separate
encoder has small AUROC/texture advantages. There is no evidence for a
reliable separate-encoder benefit.

## 4. Feature/RGB Cost-Volume Spatial Center

The feature encoder places a stride-4 cell near input coordinate `4j`.
The RGB branch uses `avg_pool2d(image, 4, 4)`, whose cell center is
approximately `4j + 1.5`. Both branches currently share the same
rescaled K matrix.

This is a real architecture consistency issue, especially under
calibrated rotation or unequal focal lengths. However:

- pure horizontal translation largely cancels the common offset;
- the cost-volume identifiability audit already shows upstream
  ambiguity and confidently wrong modes;
- no evidence shows that this `1.5 px` convention mismatch is the main
  cause of dense boundary loss.

Fixing it is reasonable for a future architecture revision, but does not
justify a new training campaign on the current cost volume.

## 5. Training Budget and Convergence

The convergence audit found that the 5000-step screens were not
convergence experiments for the P8-line runs: many runs had their best
validation result before the last epoch. The current raw phase-1/phase-2
checkpoints use only 600 total steps.

Therefore, part of the observed dense gap is simply an under-budget,
small-capacity, pair-only model versus a long-trained temporal model.
The current evidence cannot attribute the entire dense gap to an
intrinsic failure of stereo.

## Decision

1. Do not perform another dense-boundary loss search around the current
   stereo cost volume.
2. Do not launch a matched-budget retrain solely to rescue dense depth;
   it would improve comparison fairness but would not supply the missing
   independent boundary observation.
3. Keep the raw-stereo line as:
   - a strong sparse endpoint/occlusion-geometry specialist;
   - a negative diagnostic showing that pairwise visibility does not by
     itself create dense boundary ownership.
4. A future structural attempt should bring a genuinely new independent
   dense boundary or surface-ownership observation into P8, or place a
   corrected stereo cost volume inside the temporal P8 geometry stream.
   Output-level fusion with the current dense maps is already ruled out.

## Later Update

The longer-budget control and training-only P8 temporal-track
supervision changed one part of this diagnosis:

- extending raw-stereo continuation from 200 to 1000 steps improved
  `dense_score_clean` from `0.29358` to `0.28926`;
- adding training-only track-depth supervision and increasing its
  weight to `0.50` further improved it to `0.28412`, while inference
  remained pair-only.

Therefore, training budget and missing temporal training supervision
were real contributors to the raw dense gap. The core boundary
conclusion remains: even after these gains, raw stereo has not reached
P8 dense-boundary accuracy, so current raw evidence still cannot replace
a dense boundary observation.

