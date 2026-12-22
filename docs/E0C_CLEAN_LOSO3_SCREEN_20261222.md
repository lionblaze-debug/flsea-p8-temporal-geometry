# E0-C Clean LOSO3 Screen - 2026-12-22

## Purpose

Re-test the historical `E0C_WEIGHTED_STEREO_FOLD0` candidate without
`rock_garden1` in training, validation, or test.

The original E0-C screen improved all three fold0 seeds on `canyon2`
but was stopped after two fold1 seeds failed on `rock_garden1`.
`rock_garden1` has an approximately 2x stereo/GT depth mismatch and an
8.3 px vertical residual, so that stop decision was contaminated.

## Clean Protocol

- Clean LOSO3 `fold1`.
- Train scenes: `canyon1`, `rock_garden2`.
- Validation and test scene: `canyon2`.
- Validation: `val_eval_valid.jsonl`, 1178 frames.
- Test: `test_eval_valid.jsonl`, 1161 frames.
- Seed: `20261115`.
- Initialization:
  `runs/fourfold_hupf_learn/fold1/HUPF_LEARN_seed20261115/best.pt`.
  This HUPF model was trained on `canyon1 + rock_garden2` and selected
  on `canyon2`, so neither training nor selection uses `rock_garden1`.
- Both arms use identical P8/B2-R0 settings, 6 epochs, max 5000 steps,
  learning rate `1e-4`, batch size 4, and `best_min_epoch=4`.
- The only difference is E0-C:
  `sparse_disagreement_stereo_strength=0.5`.

Jobs:

```text
5273138  control  COMPLETED  00:52:48
5273139  e0c      COMPLETED  00:55:02
```

## Results

| Metric | Control | E0-C | Delta |
| --- | ---: | ---: | ---: |
| Val AbsRel | 0.23787 | 0.23574 | **-0.00213** |
| Test AbsRel | 0.20263 | 0.19474 | **-0.00789** |
| Test sq_rel | 0.22183 | 0.20104 | -0.02079 |
| Test RMSE | 0.97968 | 0.94055 | -0.03912 |
| Test RMSE-log | 0.26284 | 0.25230 | -0.01054 |
| Test D1 | 0.71196 | 0.71764 | +0.00568 |
| GT gradient Spearman | 0.32306 | 0.33365 | +0.01059 |
| Dynamic std ratio | 0.75608 | 0.66685 | **-0.08922** |
| Edge recall | 0.17848 | 0.15861 | **-0.01987** |
| Texture leak | 0.55981 | 0.56667 | +0.00686 |

The final checkpoints were selected at epoch 4 for control and epoch 5
for E0-C using validation AbsRel.

## Interpretation

1. The global accuracy gain is real and clean.
   E0-C improves test AbsRel by `0.00789`, essentially reproducing the
   old fold0 seed15 gain (`0.00739`). The historical accuracy signal was
   not an artifact of `rock_garden1`.
2. The old blanket rejection was contaminated.
   Failure on `rock_garden1` alone should not have closed the global
   accuracy candidate.
3. The method is not a boundary-compression solution.
   On the clean protocol, E0-C reduces dynamic std ratio by `0.0892`
   and edge recall by `0.0199`, while texture leak also worsens. It
   improves depth error partly by further compressing range and reducing
   edge response.
4. The old geometry neutrality was partly tied to the contaminated
   training distribution.
   Old fold0 reported a small std-ratio gain and almost zero edge change;
   the clean fold1 run exposes a clear structural tradeoff.

## Decision

- Do not promote E0-C as a boundary-smoothing/compression method.
- Keep it as a documented global-Accuracy tradeoff: valid accuracy gain,
  negative structural side effects.
- Do not spend compute expanding E0-C to other clean folds yet. A second
  clean fold requires a newly trained clean HUPF initialization and
  would not change the boundary verdict.
- Proceed to the lower-cost clean `ace00` endpoint check on balanced
  within-scene stage1 checkpoints.

## Artifacts

- `summary.json`
- Remote run directory:
  `runs/E0C_CLEAN_LOSO3_SCREEN/fold1/`
- Script:
  `scripts/run_e0c_clean_screen_hpc.sh`

