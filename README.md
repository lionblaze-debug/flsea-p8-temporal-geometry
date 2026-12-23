# FLSea P8 Temporal Geometry

![Fixed P8 prediction example](assets/cover.png)

*Representative Fixed P8 prediction on `rock_garden2`, frame 1374:
Scaled AbsRel 0.110 and D1 0.886. Panels show input RGB, GT depth,
prediction, and relative error.*

Research snapshot of the monocular-temporal Stereo line developed on
FLSea-Stereo. This repository is separated from the calibrated
raw-stereo matcher repository because the two systems have different
inputs, architectures, losses, training protocols, and evaluation
behaviors.

This is a source and result archive. It does not include the FLSea
dataset, generated manifests, sparse-anchor caches, checkpoints, or
Slurm logs.

## What This Method Is

The model consumes a target left image and temporally adjacent left
images. GT depth is used only for offline evaluation and diagnostics.
The training objective is self-supervised and combines:

- temporal photometric reprojection and self-motion estimation;
- underwater ULAP/ICAD appearance priors;
- HUPF heteroscedastic ULAP weighting;
- a zero-initialized AGDD appearance-to-geometry gate;
- sparse stereo quantile and temporal-track geometry supervision;
- optional geometry-gradient projection.

The final fixed configuration is `P8_TEMPORAL_TRACKS_FIXED`:

- `DualDepthNet`: appearance and geometry encoders with gated fusion;
- `320 x 640` input;
- `k = 1` temporal source frame;
- `epochs = 12`, `batch_size = 4`, `lr = 1e-4`;
- `ulap_weight = 0.05`;
- `stereo_quantile_weight = 1.0`;
- `stereo_stratified_quantile_weight = 1.0`;
- `temporal_track_weight = 1.0`;
- `geometry_gradient_projection = true`;
- `geometry_target_norm_ratio = 0.25`.

The exact archived configurations are in `configs/p8/`, with HUPF
initialization and AGDD+grad configurations in `configs/hupf/` and
`configs/agdd_grad/`.

## ONNX Export

The canonical fold0/seed20261113 Fixed P8 checkpoint is exported to
`onnx/p8_fixed_fold0_seed20261113_depth.onnx`:

- input: `image [1, 3, 320, 640]`, float32, raw RGB resized to
  `640x320` and divided by 255;
- output: `depth [1, 1, 320, 640]`, float32, meters in `[0.3, 13.0]`;
- opset 17, single self-contained file (about 99.9 MiB);
- ONNX Runtime `CPUExecutionProvider` verification against PyTorch:
  maximum absolute error `4.77e-7`.

The export script replaces the training-only `torch.quantile` 95th
percentile in ULAP/ICAD normalization with a mathematically equivalent
ONNX `TopK + Sort + linear interpolation` implementation. It does not
change model weights or inference values. See `docs/ONNX_EXPORT.md`.

## Repository Layout

```text
arc_depth/                 core model, data, losses, and calibration code
scripts/                   training, evaluation, cache building, and audits
configs/p8/                Fixed P8 run configurations for folds 0-3
configs/hupf/              archived HUPF initialization configurations
configs/agdd_grad/         archived AGDD+grad configurations
assets/                    cover image and representative example gallery
docs/                      method notes, results, failures, reproducibility
results/                   compact JSON diagnostics
data/                      expected external data and manifest layout
```

## Main Results

Fixed P8, four scene-isolated folds and three seeds:

| Method | Val AbsRel | Test AbsRel |
| --- | ---: | ---: |
| Fixed P8 | **0.168488** | **0.169149** |
| P6 stratified control | 0.217227 | 0.224229 |

Fixed P8 beats the P6 control in all four folds. Removing temporal-track
supervision degrades the four-fold test mean by `+0.003883`; removing
geometry-gradient projection degrades it by `+0.003435`, although the
gradient-projection effect is fold-dependent.

In the frozen three-scene cross-line audit, P8 remained the strongest
dense source:

| Metric (3-scene macro) | P8 | Raw `ace02` |
| --- | ---: | ---: |
| projectable AbsRel | **0.1099** | 0.1764 |
| visible boundary AbsRel | **0.1195** | 0.1807 |
| occluded boundary AbsRel | **0.1441** | 0.2601 |
| SIFT endpoint median | 4.553 px | **1.987 px** |

The models split by output family: P8 is stronger on dense geometry,
while the calibrated raw matcher is much stronger on sparse endpoint
reprojection. Direct output fusion does not improve P8.

The dense-gap diagnosis is documented in
`docs/BINOCULAR_DENSE_GAP_DIAGNOSIS_20261222.md`: the comparison is not
matched in capacity or budget, P8 already incorporates sparse stereo
supervision and temporal context, and the current raw cost volume loses
directional boundary evidence upstream.

A structural-fusion prerequisite audit then tested whether raw entropy,
peak confidence, cycle error, scale-aligned P8/raw disagreement, and raw
gradient add information about P8 boundary compression beyond P8
gradient and image texture. The full-feature model changed AUROC by
`-0.00015` on all boundaries and `-0.00084` on visible boundaries.
Current raw evidence is redundant for this target, so no structural
fusion training was started. See
`docs/STEREO_PRIOR_FOR_P8_20261222.md`.

The P8 temporal-track cache also transfers usefully as a training-only
auxiliary loss for the raw-stereo matcher, leaving inference pair-only.
Across three seeds and scenes, raw `dense_score_clean` improved from
`0.28926` to `0.28412`, visible boundary from `0.17913` to `0.17486`,
and endpoint hit@5 from `95.23%` to `95.84%`. Controlled wrong-frame
and spatial-shuffle experiments show that spatially coherent track
depth is useful even when exact same-frame alignment is broken. See
`docs/TEMPORAL_MECHANISM_CONTROLS_20261222.md`.

### E0-C Clean Re-Screen

The historical E0-C weighted-stereo candidate was re-tested on a clean
LOSO3 fold with no `rock_garden1` in training, validation, or test.
It improved test AbsRel from `0.20263` to `0.19474`, confirming that
the old accuracy rejection was contaminated. However, dynamic std
ratio dropped by `0.0892` and edge recall dropped by `0.0199`, so E0-C
is not a boundary-compression solution. See
`docs/E0C_CLEAN_LOSO3_SCREEN_20261222.md`.

### AGDD+grad Fold3 Clean Reselection

Existing `best`/`latest` checkpoints were evaluated on clean LOSO3
fold2 without retraining. Clean validation prefers `latest` for seed13
(test AbsRel `0.23396 -> 0.22199`) but keeps `best` for seed15. Thus
fold3 was partially affected by `rock_garden1` selection, but the
overall regression is not selection-only. See
`docs/AGDD_FOLD3_CLEAN_RESELECTION_20261222.md`.

## Example Predictions

The cover image is one of six representative examples in
`assets/examples/`. Each figure includes the input image, GT depth,
prediction, relative error, and the per-frame offline metrics used for
selection. The complete candidate set and exact values are recorded in
`assets/examples/metadata.json`.

See `docs/P8_THREE_SEED_ABLATION_REPORT.md`,
`docs/P8_MECHANISM_GATE_EXPERIMENT_REPORT_20261204.md`, and
`docs/CROSSLINE_COMPLEMENTARITY_20261221.md` for the full evidence.

## Scope And Limitations

- The method does not solve boundary smoothing/compression.
- Mixed-distribution heads, cross-seed disagreement, visibility-region
  gating, and module-level gradient-conflict projection did not produce
  a reliable boundary improvement.
- The cross-line endpoint comparison is not a matched training-budget
  or matched scene-split architecture comparison.
- Several Slurm scripts retain the original cluster account and path
  assumptions. Adjust them before running on another system.

## Start Here

- Method: `docs/METHOD.md`
- Reproducibility: `docs/REPRODUCIBILITY.md`
- Failed mechanisms and decision gates:
  `docs/EXPERIMENTS_AND_FAILURES.md`
- Original Fixed P8 reports: `docs/P8_*.md`

