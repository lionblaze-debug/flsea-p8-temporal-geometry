# Temporal-Track Mechanism Controls And Weight Sweep - 2026-12-22

## Purpose

Determine whether the gain from P8 temporal-track supervision is driven
by exact temporal correspondence, spatially coherent depth structure,
or only by adding another auxiliary depth loss. Also select the best
track weight.

## Seed-20261219 Controls

All arms use the same stage1 checkpoint, 1000 continuation steps,
balanced within-scene protocol, and pair-only inference graph.

| Arm | Mode | Weight | Dense | Scaled AbsRel | Visible boundary | Occluded boundary | Texture leak | Endpoint hit@5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline_long` | off | 0 | 0.28547 | 0.61068 | 0.17627 | 0.26829 | 1.26589 | 0.95464 |
| `w010` | real | 0.10 | 0.28440 | 0.60676 | 0.17529 | 0.26684 | 1.26485 | 0.95539 |
| `w025` | real | 0.25 | 0.28297 | 0.60161 | 0.17400 | 0.26505 | 1.26351 | 0.95716 |
| `w050` | real | 0.50 | **0.28101** | **0.59425** | **0.17221** | 0.26261 | **1.26160** | **0.95856** |
| wrong-frame | wrong frame | 0.25 | 0.28210 | 0.60170 | 0.17296 | **0.26116** | 1.26987 | 0.95729 |
| spatial shuffle | shuffled track depth | 0.25 | 0.28464 | 0.60554 | 0.17570 | 0.26630 | 1.26373 | 0.95593 |

### Mechanism Reading

1. Real tracks beat spatial shuffle on dense score, AbsRel, visible
   boundary, occluded boundary, and endpoint hit@5. Spatial coherence of
   the track depth is therefore useful.
2. Wrong-frame tracks still capture most of the dense improvement.
   Exact same-frame alignment is not required; a spatially coherent
   near-frame depth structure supplies most of the regularization.
3. Because wrong-frame tracks worsen texture leak and endpoint error
   relative to real tracks, the best interpretation is:
   **training-only spatially coherent track-depth supervision**, not
   exact temporal identity propagation.
4. Weight matters monotonically in the tested range: `0.10 < 0.25 <
   0.50` on the primary dense metrics.

## Three-Seed Promotion: `w050`

The best seed-19 setting was replicated on all three seeds and scenes.

### Macro Results

| Metric | `baseline_long` | `w050` | Delta |
| --- | ---: | ---: | ---: |
| `selection_score_clean` | 0.41677 | **0.40886** | -0.00791 |
| `dense_score_clean` | 0.28926 | **0.28412** | -0.00513 |
| `scaled_abs_rel` | 0.62211 | **0.61028** | -0.01182 |
| `unscaled_abs_rel` | 0.72426 | **0.71300** | -0.01126 |
| `visible_smooth_abs_rel` | 0.15415 | **0.14720** | -0.00695 |
| `visible_boundary_abs_rel` | 0.17913 | **0.17486** | -0.00427 |
| `occluded_boundary_abs_rel` | 0.27119 | **0.26605** | -0.00514 |
| `projectable_boundary_abs_rel` | 0.18984 | **0.18525** | -0.00458 |
| `visible_boundary_gradient_auroc` | 0.55949 | **0.56294** | +0.00344 |
| `texture_leak` | 1.27054 | **1.26328** | -0.00725 |
| `scaled_std_ratio` | 3.04397 | 3.02124 | -0.02273 |
| `scaled_iqr_ratio` | 1.83510 | 1.80020 | -0.03490 |
| `scaled_p90_p10_ratio` | 2.44980 | 2.40477 | -0.04503 |
| `edge_recall` | 0.98924 | 0.96100 | -0.02824 |
| `endpoint_error_median_px` | 2.14050 | 2.14428 | +0.00378 |
| `endpoint_hit_at_5px` | 0.95231 | **0.95838** | +0.00607 |
| `boundary_endpoint_error_median_px` | 2.18544 | 2.18119 | -0.00425 |
| `boundary_endpoint_hit_at_5px` | 0.92786 | **0.93529** | +0.00743 |

### Paired Confidence Intervals vs `baseline_long`

| Metric | Mean delta | Bootstrap 95% CI | Wins |
| --- | ---: | ---: | ---: |
| `dense_score_clean` | -0.005133 | [-0.006656, -0.003307] | 8/9 |
| `scaled_abs_rel` | -0.011822 | [-0.016294, -0.007181] | 9/9 |
| `visible boundary` | -0.004272 | [-0.006027, -0.001903] | 8/9 |
| `occluded boundary` | -0.005145 | [-0.005910, -0.004530] | 9/9 |
| `projectable boundary` | -0.004580 | [-0.006009, -0.002690] | 8/9 |
| `boundary AUROC` | +0.003444 | [+0.001881, +0.005749] | 9/9 |
| `texture leak` | -0.007255 | [-0.011311, -0.002564] | 7/9 |
| `endpoint median` | +0.003777 | [-0.002959, +0.011604] | 6/9 |
| `endpoint hit@5` | +0.006068 | [+0.004112, +0.008273] | 9/9 |
| `boundary endpoint hit@5` | +0.007431 | [+0.004997, +0.010337] | 9/9 |

The endpoint-median difference is not statistically separable from zero.
`w050` is therefore a dense-priority arm; it substantially improves
endpoint hit@5 but does not beat `ace02` on endpoint median.

## Comparison With Original 600-Step Baseline

```text
dense_score_clean:       0.29358 -> 0.28412
scaled_abs_rel:          0.63577 -> 0.61028
visible boundary AbsRel: 0.18335 -> 0.17486
occluded boundary AbsRel:0.28241 -> 0.26605
endpoint hit@5:          0.94108 -> 0.95838
```

`w050` improves dense score by `0.00946` and occluded boundary by
`0.01637` relative to the original raw baseline.

## Decision

- Promote `baseline_long_temporal_w050` as the final dense
  pair-only stereo method.
- Keep `ace02` as the endpoint-median specialist.
- Present the mechanism as spatially coherent training-only track-depth
  supervision; do not claim that exact same-frame temporal
  correspondence is required.
- The next methodological priority is clean cross-scene LOSO
  verification, not another within-scene weight search.

## Artifacts

- `temporal_w050_summary.json`
- Seed-19 control evaluation files under this directory.
- Paired CI:
  `../PAIRED_TEMPORAL_EVAL_20261222/paired_w050_summary.json`

