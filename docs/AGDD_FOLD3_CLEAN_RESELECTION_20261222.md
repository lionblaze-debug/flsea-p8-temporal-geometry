# AGDD+grad Fold3 Clean Reselection Audit - 2026-12-22

## Purpose

Check whether the historical fold3 regression of `AGDD+grad` was caused
by checkpoint selection on `rock_garden1`.

The old fold3 model was trained on `canyon2 + rock_garden2` and tested
on `canyon1`, but selected its checkpoint on `rock_garden1`. Those
training and test scenes are compatible with clean LOSO3 `fold2`.

## Zero-Training Protocol

No model was retrained. Existing `best.pt` and `latest.pt` checkpoints
for seeds `20261113` and `20261115` were evaluated on:

```text
manifests_protocols/loso3_folds/fold2/val_eval_valid.jsonl
manifests_protocols/loso3_folds/fold2/test_eval_valid.jsonl
```

Both manifests exclude `rock_garden1` and use valid-only entries.
Evaluation flags matched the archived AGDD+dual-stream configuration.

Job:

```text
5275463  agdd_clean_resel  COMPLETED  00:05:43
```

## Results

### Seed 20261113

Historical selection: `best.pt` at epoch 2 on `rock_garden1`.

| Checkpoint | Clean val AbsRel | Clean test AbsRel | Test RMSE | Test D1 |
| --- | ---: | ---: | ---: | ---: |
| `best` | 0.26977 | 0.23396 | **1.37828** | 0.60243 |
| `latest` | **0.25866** | **0.22199** | 1.42927 | **0.62551** |
| Delta | -0.01111 | -0.01197 | +0.05099 | +0.02308 |

Clean validation prefers `latest`. It also improves clean test AbsRel
by about `0.012`, at the cost of worse RMSE.

### Seed 20261115

Historical selection: `best.pt` at epoch 4 on `rock_garden1`.

| Checkpoint | Clean val AbsRel | Clean test AbsRel | Test RMSE | Test D1 |
| --- | ---: | ---: | ---: | ---: |
| `best` | **0.25756** | **0.21811** | **1.31268** | **0.63377** |
| `latest` | 0.26583 | 0.24174 | 1.47927 | 0.57803 |
| Delta | +0.00828 | +0.02363 | +0.16659 | -0.05575 |

Clean validation and test both prefer the historical `best.pt`.
Changing to `latest.pt` would make this seed substantially worse.

## Interpretation

1. `rock_garden1` selection contamination is real but seed-dependent.
   Seed13 selected a checkpoint that is worse on clean validation and
   clean test; seed15 selected the better checkpoint despite using the
   contaminated validation scene.
2. The historical fold3 regression is not explained entirely by
   `rock_garden1`. Clean reselection can improve seed13, but it cannot
   create a uniform cross-seed gain.
3. No new AGDD+grad training is justified.
   If fold3 AGDD+grad is ever reported again, use clean reselection:
   `latest` for seed13 and `best` for seed15.

## Decision

- Do not reopen the AGDD+grad line for retraining.
- Keep the old fold3 regression as a real mixed finding, with a
  documented partially contaminated selection caveat.
- If the P8 line is used for a final table, selection should use clean
  `loso3_folds` manifests rather than legacy fold validation scenes.

## Artifacts

- `fold2/seed20261113/{best,latest}/{val,test}_metrics.json`
- `fold2/seed20261115/{best,latest}/{val,test}_metrics.json`
- Script:
  `scripts/eval_agdd_fold3_clean_reselection_hpc.sh`

