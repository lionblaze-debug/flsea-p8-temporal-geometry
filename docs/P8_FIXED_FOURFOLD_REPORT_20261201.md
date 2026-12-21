# P8 位姿修复后四折复验报告

日期：2026-12-01  
范围：FLSea-Stereo，scene-isolated 四折  
状态：主指标通过，几何多目标门控未通过

## 1. 结论

```text
P8 PnP 坐标修复有效。

修复版成为当前主指标最强方案：
    Val AbsRel:  0.16944
    Test AbsRel: 0.16748

相对旧 P8：
    Val 四折全部改善
    Test 3/4 改善，均值下降 8.11%

相对 P6：
    Val/Test 四折全部改善

但 edge recall 从 0.1448 降到 0.1224，
原多目标 gate 仍为 accepted=false。
```

因此应区分两个结论：

```text
主深度指标修复成功；
边界结构修复失败。
```

## 2. 修复内容

旧 P8 的三维点构造：

```text
[x * z, y * z, 1]
```

修复后：

```text
[x * z, y * z, z]
```

修复版全量轨迹缓存：

| Metric | Value |
|---|---:|
| attempted | 7329 |
| saved | 6787 |
| saved fraction | 92.60% |
| tracks median | 143 |
| reprojection median | 0.209 px |
| PnP inlier ratio median | 0.867 |

## 3. 四折主指标

| Fold | Old P8 Val | Fixed P8 Val | Old P8 Test | Fixed P8 Test |
|---|---:|---:|---:|---:|
| fold0 | 0.14245 | 0.14156 | 0.20639 | 0.19438 |
| fold1 | 0.20552 | 0.19130 | 0.19711 | 0.16928 |
| fold2 | 0.18286 | 0.17419 | 0.14886 | 0.12786 |
| fold3 | 0.17232 | 0.17071 | 0.17666 | 0.17841 |
| Mean | 0.17579 | **0.16944** | 0.18226 | **0.16748** |

相对旧 P8：

```text
Val mean:  0.17579 -> 0.16944，改善 3.61%
Test mean: 0.18226 -> 0.16748，改善 8.11%
Val improved folds: 4/4
Test improved folds: 3/4
```

fold3 test 相对旧 P8 轻微回退 `+0.00175`，但相对 control 仍改善。

## 4. 相对 P6

| Fold | P6 Val | Fixed P8 Val | P6 Test | Fixed P8 Test |
|---|---:|---:|---:|---:|
| fold0 | 0.16161 | 0.14156 | 0.21012 | 0.19438 |
| fold1 | 0.20152 | 0.19130 | 0.18215 | 0.16928 |
| fold2 | 0.17520 | 0.17419 | 0.14942 | 0.12786 |
| fold3 | 0.17188 | 0.17071 | 0.17859 | 0.17841 |
| Mean | 0.17755 | **0.16944** | 0.18007 | **0.16748** |

```text
Val  improved folds: 4/4
Test improved folds: 4/4
Val mean improvement:  0.00811
Test mean improvement: 0.01259
```

## 5. Control 对比

| Split | Control | Fixed P8 | Delta |
|---|---:|---:|---:|
| Val | 0.21723 | 0.16944 | -0.04779 |
| Test | 0.22423 | 0.16748 | -0.05675 |

```text
Val  improved folds: 4/4
Test improved folds: 4/4
```

## 6. 几何指标

| Metric | Old P8 | Fixed P8 | P6 | Control |
|---|---:|---:|---:|---:|
| Std ratio | 0.5559 | 0.5313 | 0.5448 | 0.5189 |
| Edge recall | 0.1448 | 0.1224 | 0.1463 | 0.6353 |
| Texture leak | 0.6959 | 0.7273 | 0.7969 | 1.4051 |
| GT gradient rho | 0.2461 | 0.2611 | 0.1856 | -0.0502 |

解释：

```text
修复版改善了全局范围分布和 GT 梯度相关性；
但 edge recall 没有恢复，且低于旧 P8/P6。
因此修复位姿没有自动解决边界问题。
```

## 7. Gate 判定

```text
val_improved_folds: 4/4
test_improved_folds: 4/4
val_delta_mean < 0: true
test_delta_mean < 0: true
texture_guard_4of4: true
geometry_retained_4of4: false
accepted: false
```

失败只来自 geometry retention，主要是 edge recall。

## 8. 当前方法排序

| Method | Val mean | Test mean | Test improved vs control |
|---|---:|---:|---:|
| Fixed P8 | **0.16944** | **0.16748** | 4/4 |
| P6 stratified | 0.17755 | 0.18007 | 4/4 |
| Old P8 | 0.17579 | 0.18226 | 4/4 |
| P2 global quantile | 0.1898 | 0.1916 | 4/4 |

## 9. 科学判断

本次结果证明：

```text
错误的 relative_transform 确实污染了旧 P8 的轨迹筛选和实验解释；
正确位姿显著提高了多帧轨迹容量；
修复后的轨迹深度监督稳定改善四折主指标。
```

本次结果同时再次证明：

```text
更好的全局/相对深度不等于更好的边界；
P8 的边界信息仍然不足；
P9.1 的稠密 visibility pair 路线继续关闭。
```

## 10. 产物

```text
runs/P8_TEMPORAL_TRACKS_FIXED/
results/P10_INDEPENDENT_GEOMETRY/P8_TEMPORAL_TRACKS_FIXED/summary.json
results/P10_INDEPENDENT_GEOMETRY/P8_FIXED_TRACK_AUDIT.json
results/P10_INDEPENDENT_GEOMETRY/P8_FIXED_FULL_CACHE_SUMMARY.json
```
