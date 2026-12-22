# Stereo Prior Incrementality Audit For P8 - 2026-12-22

## Question

Before implementing structural fusion, test whether current raw-stereo
internal evidence contains incremental information about P8 boundary
compression beyond P8's own predicted gradient and image texture.

If there is no incremental information, inserting the existing raw
cost volume, entropy, visibility, or depth disagreement into P8 cannot
supply a new boundary signal.

## Protocol

- Raw model: clean balanced within-scene `ace02`, seed `20261219`.
- P8 models: Fixed P8 fold0/2/3 checkpoints matched to held-out scenes.
- Frames: 16 evenly spaced valid test frames per scene,
  48 frames total.
- Common audit grid: `320 x 640`.
- Offline target: P8 directional retention `< 0.5` along the GT
  log-depth gradient on GT boundary pixels.
- Training/evaluation: cross-scene logistic models; each held-out
  scene is predicted by a model fit only on the other two scenes.
- Features are converted to per-frame percentile ranks on the boundary
  mask before sampling.
- Raw-source features:
  - `raw_entropy`;
  - `raw_pmax` bilateral peak confidence;
  - `raw_cycle_error`;
  - scale-aligned `raw_disagreement` against P8 without GT;
  - `raw_gradient`.
- P8-only baseline: `p8_gradient + texture`.

Job:

```text
5276084  stereo_prior  COMPLETED
```

## Results

### All Boundary

2,209,631 boundary pixels before balanced per-frame sampling.

| Model | Cross-scene frame-macro AUROC | Delta vs base |
| --- | ---: | ---: |
| base (`p8_gradient + texture`) | 0.70493 | - |
| + raw visibility/uncertainty | 0.70534 | +0.00042 |
| + raw disagreement/gradient | 0.70515 | +0.00022 |
| full | 0.70478 | -0.00015 |

Per-scene full-model delta:

```text
canyon1:       -0.00090
canyon2:       +0.00507
rock_garden2:  -0.00462
```

### Visible Boundary

1,947,214 visible-boundary pixels before balanced per-frame sampling.

| Model | Cross-scene frame-macro AUROC | Delta vs base |
| --- | ---: | ---: |
| base | 0.70996 | - |
| + raw visibility/uncertainty | 0.70968 | -0.00028 |
| + raw disagreement/gradient | 0.70920 | -0.00076 |
| full | 0.70911 | -0.00084 |

Per-scene full-model delta:

```text
canyon1:       -0.00164
canyon2:       +0.00517
rock_garden2:  -0.00608
```

## Interpretation

1. P8 gradient plus image texture already predicts boundary compression
   well (`AUROC ~0.70`).
2. Current raw-stereo internal evidence adds essentially zero
   cross-scene information: the largest positive delta is only
   `+0.00042` for all boundaries, while visible-boundary deltas are
   negative.
3. The incremental effect has inconsistent sign across scenes:
   `canyon2` improves slightly, while `canyon1` and `rock_garden2`
   regress.
4. The pre-registered promotion gate was not met:
   - required delta at least `+0.02`;
   - required same direction on at least 2/3 scenes.

## Decision

- Do not implement or train a structural fusion from the current raw
  cost volume into P8.
- Current raw entropy, peak confidence, cycle visibility, depth
  disagreement, and raw gradient are redundant with P8 gradient and
  texture for predicting boundary compression.
- This closes the structural-fusion path without additional training.
- Reopening the boundary method now requires a genuinely new independent
  dense boundary or surface-ownership observation. Rearranging current
  P8 and raw signals does not add information.

