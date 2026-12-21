# Cross-Line Complementarity Audit - 2026-12-21

## Question

Can the old monocular-temporal Stereo line (HUPF / P8 / AGDD+grad)
and the current calibrated raw-stereo matcher be combined without
training?

## Protocol

- Scenes: `canyon1`, `canyon2`, `rock_garden2`.
- Frames: 32 evenly spaced evaluation frames per scene.
- Current models: balanced within-scene raw-stereo matcher,
  `within3_balanced_20261221`, seed `20261219`, arms `baseline` and
  `ace02`.
- Old models: frozen HUPF, P8, and AGDD+grad checkpoints selected by
  held-out scene.
- Dense evaluation: common `360x640` grid, per-frame median scale for
  scale-ambiguous old depth.
- Endpoint evaluation: 16,902 prepared SIFT anchors, including 3,285
  GT-boundary anchors. Current raw matcher uses its calibrated
  prediction scale. Old models receive a favorable per-frame median
  scale alignment to the SIFT anchors.
- Fusion: median-log scale alignment of old depth to current depth
  followed by log-depth mixtures at `alpha = 0.25, 0.5, 0.75`.
- No training was run. Results come from completed CPU jobs
  `5266089`, `5266090`, and `5266091` (about 1m50s each).

## Main Result

The two lines split cleanly by output family:

- P8 wins every dense metric in every scene.
- The current raw matcher wins every endpoint metric in every scene;
  `ace02` is the best endpoint model.
- Neither dense fusion nor endpoint fusion improves the better
  component. On these frozen outputs, the apparent metric
  complementarity is not directly ensemblable.

## Dense Depth (3-Scene Macro)

Lower is better. `scaled_abs_rel` includes non-projectable regions and
is therefore less informative than the region-specific columns.

| Model | scaled | visible all | occluded all | projectable | smooth | visible boundary | occluded boundary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HUPF | 0.1931 | 0.1857 | 0.1809 | 0.1922 | 0.1839 | 0.1894 | 0.1894 |
| P8 | **0.1205** | **0.1029** | **0.1397** | **0.1099** | **0.0937** | **0.1195** | **0.1441** |
| AGDD+grad | 0.1577 | 0.1527 | 0.1718 | 0.1605 | 0.1475 | 0.1624 | 0.1775 |
| raw baseline | 0.6230 | 0.1619 | 0.2481 | 0.1703 | 0.1529 | 0.1778 | 0.2599 |
| raw `ace02` | 0.6145 | 0.1690 | 0.2483 | 0.1764 | 0.1624 | 0.1807 | 0.2601 |

P8 beats the best current raw arm by roughly 0.060 projectable
AbsRel and 0.116 occluded-boundary AbsRel. There are zero
scene-by-metric cells where a current raw arm beats P8.

## SIFT Endpoint Geometry (3-Scene Macro)

Lower median error and higher hit rate are better.

| Model | median px | hit@2px | hit@5px | boundary median px | boundary hit@2px | boundary hit@5px |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HUPF | 10.571 | 7.62% | 26.02% | 10.975 | 6.75% | 25.29% |
| P8 | 4.553 | 18.59% | 55.39% | 5.161 | 16.14% | 50.88% |
| AGDD+grad | 8.453 | 9.03% | 30.83% | 9.041 | 7.64% | 27.73% |
| raw baseline | 2.184 | 43.82% | 93.33% | 2.245 | 42.51% | 90.32% |
| raw `ace02` | **1.987** | **50.73%** | **94.96%** | **2.043** | **48.74%** | **92.64%** |

The endpoint advantage is consistent in all three scenes. Even
though old models are scale-aligned to the same SIFT anchors, P8's
endpoint median error is still more than twice that of `ace02`.

## Fusion Failure

For the best dense fusion (`P8 + ace02`, `alpha = 0.75`), every dense
metric degrades relative to P8:

| Metric | P8 | P8 + `ace02` (0.75) |
| --- | ---: | ---: |
| scaled AbsRel | 0.1205 | 0.1519 |
| visible all AbsRel | 0.1029 | 0.1042 |
| occluded all AbsRel | 0.1397 | 0.1638 |
| projectable AbsRel | 0.1099 | 0.1114 |
| smooth AbsRel | 0.0937 | 0.0948 |
| visible boundary AbsRel | 0.1195 | 0.1212 |
| occluded boundary AbsRel | 0.1441 | 0.1690 |

Endpoint fusion is also monotonically harmful. The least harmful
endpoint blend (`P8 + ace02`, `alpha = 0.25`) reaches 2.471 px median
and 86.47% hit@5, worse than `ace02` alone at 1.987 px and 94.96%.

## Protocol Caveat

This is a frozen-output audit, not a controlled architecture
comparison:

- Current raw checkpoints were trained on a scene-balanced temporal
  split inside the same three scenes. They therefore saw other frames
  from the evaluation scenes.
- Old P8/HUPF/AGDD checkpoints come from leave-one-scene-out training.
  Each evaluated scene was absent from the corresponding training
  fold.
- Current raw checkpoints also used a much shorter training budget
  than the old models, so neither protocol familiarity nor training
  budget is matched.

Consequently, the endpoint lead of the current raw matcher should not
be attributed to architecture or extrapolated to unseen scenes. A
fair causal comparison would require retraining the raw matcher on
matched leave-one-scene-out folds.

## Decision

1. Do not add pixel-level or endpoint-level ensembling between P8 and
   the current raw matcher. Both tested fusion families are strictly
   worse than their stronger component.
2. For the immediate dense boundary-smoothing/compression problem,
   P8 remains the stronger frozen source. The current raw output adds
   no usable dense improvement.
3. The useful remaining information in the raw stereo line is its
   calibrated sparse geometry and occlusion-aware cost-volume signal,
   not its final dense depth map. If this line is revisited, it should
   enter as an internal geometric prior or anchor-cost signal in a
   structurally aligned architecture, not as an output blend.
4. Before spending compute on that architecture, first decide whether
   a matched leave-one-scene-out raw-stereo checkpoint is required for
   a defensible claim. Under the current audit, no such claim is
   justified.

## Artifacts

- Updated audit script:
  `scripts/audit_crossline_complementarity.py`
- Raw results:
  `results/CROSSLINE_COMPLEMENTARITY_20261221/results/CROSSLINE_COMPLEMENTARITY_20261221/<scene>/seed20261219/audit.json`
- HPC jobs: `5266089`, `5266090`, `5266091`
