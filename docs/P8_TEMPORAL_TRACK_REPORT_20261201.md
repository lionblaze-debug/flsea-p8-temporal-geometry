# P8 多帧轨迹与独立位姿实验报告

日期：2026-12-01  
范围：FLSea-Stereo，scene-isolated 四折，严格自监督

> 2026-12-01 修正：本文使用的旧 P8 缓存中，PnP 三维点第三维误写为
> `1`，导致 `relative_transform` 不是合法相机位姿。轨迹深度损失只读取
> `track_depth_map`，因此旧训练损失路径不直接使用该 transform；但轨迹筛选
> 和“独立 PnP 位姿”结论必须等修复版全量缓存重跑后再引用。修复版 50 帧
> probe 的重投影中位数为 0.221 px，内点率中位数为 0.861。

## 1. 结论

```text
P8 独立轨迹深度信号：成立。
P8 confidence 校准：失败。
P8 四折主指标：4/4 改善，但略差于 P6。
P8 边缘结构：没有恢复。

最终判定：
P8 不晋级，不扩 seed；
多帧轨迹提供的是与 P6 冗余的相对分布信息，
而不是边界定位信息。
```

## 2. 离线轨迹构造

流程：

```text
SIFT bidirectional matching
semi-dense depth backprojection
PnP RANSAC
source-view depth cycle consistency
reprojection and inlier weighting
```

Test 四折审计：

| Fold | Usable | Tracks | Reprojection | Affine AbsRel | Spearman |
|---|---:|---:|---:|---:|---:|
| fold0 | 56/64 | 116 | 1.33 px | 0.00945 | 0.927 |
| fold1 | 36/64 | 67 | 0.91 px | 0.01183 | 0.795 |
| fold2 | 64/64 | 94 | 0.98 px | 0.01045 | 0.870 |
| fold3 | 56/64 | 76 | 1.23 px | 0.01278 | 0.903 |

关键发现：

```text
轨迹深度相对精度非常高，affine AbsRel 约 0.01；
fold1 覆盖率和 Spearman 略低于预注册阈值；
track confidence 与误差 Spearman 为负，
因此训练时改用 reprojection error × PnP inlier ratio，
不使用 stereo confidence。
```

## 3. 全量训练缓存

```text
attempted: 7329
saved: 6111
saved fraction: 83.39%
tracks median: 45
reprojection median: 1.26 px
inlier ratio median: 0.2647
```

## 4. P8 四折结果

训练目标：

```text
P6 global + 3x3 stratified quantile
+ centered temporal-track log-depth loss
+ geometry gradient projection at ratio 0.25
```

| Fold | Control Val | P8 Val | ΔVal | Control Test | P8 Test | ΔTest |
|---|---:|---:|---:|---:|---:|---:|
| fold0 | 0.18755 | 0.14245 | -0.04510 | 0.22802 | 0.20639 | -0.02163 |
| fold1 | 0.23170 | 0.20552 | -0.02618 | 0.19761 | 0.19711 | -0.00049 |
| fold2 | 0.24580 | 0.18286 | -0.06294 | 0.21838 | 0.14886 | -0.06952 |
| fold3 | 0.20386 | 0.17232 | -0.03154 | 0.25291 | 0.17666 | -0.07625 |
| Mean | 0.21723 | 0.17579 | -0.04144 | 0.22423 | 0.18226 | -0.04197 |

```text
Val improved: 4/4
Test improved: 4/4
```

## 5. 几何守卫

| Metric | P8 | P6 | Control |
|---|---:|---:|---:|
| Std ratio | 0.5559 | 0.5448 | 0.5189 |
| Edge recall | 0.1448 | 0.1463 | 0.6353 |
| Texture leak | 0.6959 | 0.7969 | 1.4051 |
| GT grad rho | +0.2461 | +0.1856 | -0.0502 |

P8 相对 P6：

```text
Test mean: 0.1801 -> 0.1823，略差；
Val mean: 0.1776 -> 0.1758，略好；
edge recall: 0.1463 -> 0.1448，没有改善。
```

## 6. 科学解释

```text
多帧独立位姿和轨迹深度确实提供了新的几何观测；
但这些轨迹主要覆盖连续表面和纹理区域，
其信息与 P6 的全局/区域深度分布高度冗余。

轨迹点在遮挡和物体边界处更容易失配或被 PnP 剔除，
因此 PnP inlier 越高的静态连续区域反而越受监督，
边界处的独立支持更少。
```

这说明不能把“轨迹深度可靠”直接等同于“边界监督有效”。

## 7. 当前方法排序

| Method | Val mean | Test mean | Test folds | Edge recall |
|---|---:|---:|---:|---:|
| P6 stratified 3x3 | **0.1776** | **0.1801** | **4/4** | **0.1463** |
| P8 temporal track | 0.1758 | 0.1823 | 4/4 | 0.1448 |
| P2 global quantile | 0.1898 | 0.1916 | 4/4 | 0.1477 |
| P4 edge hinge | 0.1910 | 0.1984 | 2/4 | 0.1558 |
| P3 exact local pair | 0.2075 | 0.2077 | 2/4 | 0.1009 |

P8 可作为 P6 的场景互补证据，但不是更强的主方法。

## 8. 后续方向

当前不应继续：

```text
P8 track-depth loss 权重搜索
P8 seed14/15
把 P8 直接作为边界方法
```

若继续多帧方向，应显式研究：

- 轨迹在遮挡前后的出现/消失；
- 双目深度边界附近的 PnP outlier 模式；
- 跨视角 3D 点支持形成的 occlusion boundary；
- 边界两侧分别具有独立轨迹的多视图对比。

这属于新的 P9 occlusion-boundary 假设，不是普通 track-depth 损失。

## 9. 产物

```text
results/P10_INDEPENDENT_GEOMETRY/TEMPORAL_TRACK_AUDIT.json
results/P10_INDEPENDENT_GEOMETRY/P8_TEMPORAL_TRACKS_SUMMARY.json
results/P10_INDEPENDENT_GEOMETRY/P8_TEMPORAL_TRACKS/
sparse_anchors/P8_TEMPORAL_TRACKS/
scripts/build_temporal_tracks.py
scripts/audit_temporal_tracks.py
scripts/run_p8_temporal_hpc.sh
```
