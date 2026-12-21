# P8 位姿坐标修复报告

日期：2026-12-01  
范围：FLSea-Stereo，P8 temporal tracks

## 1. 修复内容

旧实现把归一化平面点的深度写成了常数 1：

```text
points_3d = [x * z, y * z, 1]
```

修复后：

```text
points_3d = [x * z, y * z, z]
```

这会影响：

```text
PnP RANSAC 的三维点
relative_transform
source-view depth cycle consistency
所有依赖 relative_transform 的稠密多视点投影
```

P8 训练损失只读取 `track_depth_map`，不直接使用
`relative_transform`。因此旧 P8 主结果可作为历史轨迹深度结果保留，
但不能再引用旧缓存证明“独立 PnP 位姿有效”。

## 2. 50 帧修复 Probe

| Metric | Value |
|---|---:|
| attempted | 50 |
| saved | 48 |
| tracks median | 109.5 |
| reprojection median | 0.221 px |
| PnP inlier ratio median | 0.861 |

同一批诊断中，旧位姿在轨迹点自身上的重投影中位数为 7.87 px，
修复后低于 0.25 px。

## 3. 四折 Test 验收

验收时重新应用缓存中的 `relative_transform`，与源视图匹配点计算误差，
而不是直接信任缓存里保存的 PnP reprojection。

| Fold | Usable | Tracks median | Stored reproj | Reapplied-transform reproj |
|---|---:|---:|---:|---:|
| fold0 | 63/64 | 337.0 | 0.196 px | 0.198 px |
| fold1 | 44/64 | 111.5 | 0.245 px | 0.236 px |
| fold2 | 64/64 | 312.5 | 0.351 px | 0.358 px |
| fold3 | 61/64 | 260.0 | 0.211 px | 0.213 px |

结果：

```text
pose gate: 3/4 folds passed
all four transform reprojection medians < 0.36 px
fold1 coverage 68.75%，略低于 70% coverage gate
```

因此位姿修复成立。fold1 的问题是覆盖率，而不是位姿方向或尺度错误。

## 4. 深度一致性

| Fold | Depth Spearman | Affine AbsRel |
|---|---:|---:|
| fold0 | 0.977 | 0.0177 |
| fold1 | 0.811 | 0.0253 |
| fold2 | 0.967 | 0.0194 |
| fold3 | 0.959 | 0.0212 |

轨迹深度排序和仿射相对误差均稳定。

## 5. Confidence 仍然失败

`track_confidence` 与深度误差的 Spearman：

```text
fold0: -0.084
fold1: -0.050
fold2: -0.054
fold3: -0.021
```

四折均为负，因此：

```text
不把 track_confidence 作为可靠性权重；
训练继续使用 reprojection error × PnP inlier ratio；
confidence 校准失败与 transform 修复是两件独立的事。
```

## 6. 下游修复

全量修复缓存：

```text
sparse_anchors/P8_TEMPORAL_TRACKS_FIXED/
```

四折 test 修复缓存：

```text
sparse_anchors/P8_TEMPORAL_TRACKS_FIXED_TEST/
```

等全量缓存完成后，使用新的输出目录重跑 P8 四折：

```text
runs/P8_TEMPORAL_TRACKS_FIXED/
```

不覆盖旧 `runs/P8_TEMPORAL_TRACKS/`，以便区分：

```text
旧结果：错误位姿下的轨迹深度损失；
新结果：修复位姿和多源轨迹筛选后的完整复验。
```

全量缓存完成结果：

| Metric | Value |
|---|---:|
| attempted | 7329 |
| saved | 6787 |
| saved fraction | 92.60% |
| tracks median | 143 |
| reprojection median | 0.209 px |
| PnP inlier ratio median | 0.867 |

下游烟测：

```text
P8 smoke: 4/4 steps completed
cache: P8_TEMPORAL_TRACKS_FIXED_PROBE
output: runs/P8_TEMPORAL_TRACKS_FIXED_SMOKE
```

四折正式复验已启动：

```text
Slurm job: 4728175
cache: sparse_anchors/P8_TEMPORAL_TRACKS_FIXED
output: runs/P8_TEMPORAL_TRACKS_FIXED
```

最终四折结果：

| Metric | Old P8 | Fixed P8 |
|---|---:|---:|
| Val mean | 0.17579 | **0.16944** |
| Test mean | 0.18226 | **0.16748** |
| Val improved folds | n/a | 4/4 |
| Test improved folds vs control | 4/4 | 4/4 |
| Edge recall | 0.1448 | 0.1224 |
| Gate accepted | false | false |

结论：

```text
主指标修复成功，四折稳定改善；
边界指标没有修复，geometry gate 仍失败。
```

完整结果见：

```text
results/P10_INDEPENDENT_GEOMETRY/P8_FIXED_FOURFOLD_REPORT_20261201.md
```

## 7. 产物

```text
results/P10_INDEPENDENT_GEOMETRY/P8_FIXED_TRACK_AUDIT.json
results/P10_INDEPENDENT_GEOMETRY/P8_FIXED_FULL_CACHE_SUMMARY.json
scripts/audit_temporal_tracks.py
scripts/build_temporal_tracks.py
scripts/build_temporal_tracks_test_cpu_hpc.sbatch
scripts/audit_temporal_tracks_cpu_hpc.sbatch
```
