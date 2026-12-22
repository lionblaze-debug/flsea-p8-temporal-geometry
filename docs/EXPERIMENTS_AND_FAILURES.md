# Main Negative Results And Decision Gates

These results motivated freezing the P8 line as a dense reference and
stopping further boundary-specific modules.

## 1. HUPF And AGDD Context

HUPF established a four-fold three-seed test AbsRel mean of `0.2264`.
The later AGDD+grad study reported a 12-run mean of `0.2014`, but its
effect was not uniform across folds and fold3 regressed relative to its
shared initialization anchor.

Fixed P8 is a later, separately configured model. Its three-seed
four-fold mean is `0.169149`, beating the P6 stratified control
`0.224229` in all four folds. Results from these studies must retain
their original protocols and should not be merged into one table
without qualification.

## 2. Mixed-Distribution Output Head

The two-component mixture head increased edge recall but failed to
provide a useful boundary signal:

- component-separation boundary AUROC: `0.637480`;
- base predicted-gradient boundary AUROC: `0.663138`;
- mixture expected-depth AbsRel worsened by about `0.055`;
- mixture MAP-depth AbsRel worsened by about `0.070`.

With a separation regularizer, the two components collapsed. The
representation had extra capacity, but photometric supervision did not
provide a reliable foreground/background separation target.

## 3. Cross-Seed Disagreement

Four-fold mean boundary AUROC:

```text
raw disagreement:           0.489652
mutual-scale disagreement:  0.504759
```

Frame-level disagreement was weakly related to frame error and could
not localize boundaries. A frame-level gate improved average AbsRel
from `0.165541` to `0.164875`, but almost all of the gain came from
fold0 and did not justify a new main method.

## 4. Visibility And Gradient-Conflict Attempts

Additional boundary/occlusion attempts failed:

- visibility-region gates did not yield a stable cross-fold gain;
- whole-frame module gradient cosines were close to zero;
- module-level gradient projection changed a median of about `0%` of
  update norm;
- regional sparse signals could diagnose boundary compression offline
  but could not be densely propagated without crossing the wrong edges.

These are representation, observation, and optimization-level negative
results, not isolated tuning failures.

## 5. E0-C Clean Re-Screen

The old `E0C_WEIGHTED_STEREO_FOLD0` candidate passed all three fold0
seeds but was stopped after fold1 failed on `rock_garden1`. A clean
LOSO3 fold1 re-test without `rock_garden1` reproduced the accuracy gain:

```text
control test AbsRel: 0.20263
E0-C   test AbsRel: 0.19474
delta:              -0.00789
```

The accuracy conclusion was therefore contaminated by `rock_garden1`.
The boundary conclusion is not rescued: E0-C reduced dynamic std ratio
by `0.0892` and edge recall by `0.0199`. It remains a global-accuracy
tradeoff, not a boundary method.

## 6. AGDD+grad Fold3 Reselection

The old fold3 AGDD+grad checkpoints were evaluated on clean LOSO3
fold2 without retraining:

```text
seed13: clean val prefers latest; test AbsRel 0.23396 -> 0.22199
seed15: clean val/test prefer historical best
```

Selection contamination therefore matters for some seeds, but does not
explain the entire fold3 regression. If fold3 is reused, select seed13
from `latest` and seed15 from `best`; no retraining is needed.

## 7. Stereo Prior Incrementality For P8

Current raw-stereo internal evidence was tested as a potential input to
P8 before any structural-fusion training:

```text
P8 base (gradient + texture), all boundary: AUROC 0.70493
full raw features, all boundary:            AUROC 0.70478
P8 base, visible boundary:                  AUROC 0.70996
full raw features, visible boundary:        AUROC 0.70911
```

The maximum positive improvement was `+0.00042`, below the promotion
gate, with inconsistent signs across scenes. Current raw entropy,
confidence, cycle, and disagreement are redundant with P8 gradient and
texture for predicting boundary compression. Structural fusion from the
current raw evidence was therefore not trained.

## 8. P8 Temporal Tracks Transfer As Training Supervision

The P8 temporal-track cache was reused as a training-only auxiliary
loss for the raw stereo matcher while keeping inference pair-only.
Across three seeds and scenes:

```text
raw dense_score_clean: 0.28926 -> 0.28412
raw visible boundary:  0.17913 -> 0.17486
raw occluded boundary: 0.27119 -> 0.26605
raw endpoint hit@5:    0.95231 -> 0.95838
```

This is a positive transfer from P8 processing into the stereo line
without adding deployment cost. Wrong-frame and spatial-shuffle
controls show that spatially coherent track-depth structure, rather
than exact same-frame correspondence alone, is the primary mechanism.

## 9. Cross-Line Complementarity

The frozen cross-line audit found a clean task split:

- P8 wins every dense metric in every scene;
- the calibrated raw-stereo matcher wins every endpoint metric;
- dense and endpoint blends are worse than their stronger component.

The full report is in `CROSSLINE_COMPLEMENTARITY_20261221.md`.

## 10. Current Decision

Do not claim that Fixed P8 solves boundary smoothing/compression. Its
role is the strongest dense reference and the anchor of the diagnostic
evidence chain. A new method requires a new independent dense boundary
or surface-ownership observation, not another router or regularizer
over the existing signals.

