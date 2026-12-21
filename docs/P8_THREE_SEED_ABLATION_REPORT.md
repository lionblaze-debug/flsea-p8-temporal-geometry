# Fixed P8 Three-Seed and Ablation Report

日期：2026-12-04  
状态：四个 fold 的三 seed 实验与两项消融均已完成，Slurm 队列为空。

## 1. 实验协议

- 主实验：Fixed P8，三 seed（13/14/15），场景级四折交叉验证。
- 消融 1：`no_temporal`，将 `temporal_track_weight` 设为 0。
- 消融 2：`no_gradient`，将 `geometry_gradient_projection` 设为 false。
- 消融只训练 fold 1-3；fold 0 使用已有同名消融结果。
- 主表指标为测试集 `AbsRel`；验证集用于观察收敛和稳定性。
- 所有 21 个已完成 run 都同时具备 `test_metrics.json` 与
  `geometry_test.json`。

## 2. Fixed P8 三 seed 主结果

### 2.1 逐 fold 汇总

| Fold | Val AbsRel mean | Val std | Test AbsRel mean | Test std | P6 control val | P6 control test |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.137867 | 0.003522 | 0.199374 | 0.007495 | 0.187549 | 0.228017 |
| 1 | 0.195909 | 0.005089 | 0.168919 | 0.000698 | 0.231696 | 0.197605 |
| 2 | 0.174694 | 0.001176 | 0.132380 | 0.003196 | 0.245800 | 0.218384 |
| 3 | 0.165484 | 0.007121 | 0.175922 | 0.001830 | 0.203863 | 0.252911 |

四折总体：

| Method | Val AbsRel | Test AbsRel |
|---|---:|---:|
| Fixed P8, 3 seeds | 0.168488 | 0.169149 |
| P6 stratified control | 0.217227 | 0.224229 |
| Absolute improvement | 0.048739 | 0.055081 |

Fixed P8 在验证和测试的四个 fold 上均优于 P6 对照，改善 fold 数为
`4/4`。

### 2.2 逐 seed 四折均值

| Seed | Four-fold test AbsRel mean |
|---:|---:|
| 13 | 0.167546 |
| 14 | 0.167894 |
| 15 | 0.172005 |

Seed 15 的主要回退来自 fold 0：测试 AbsRel 为 `0.209967`，而 seed
13/14 分别为 `0.194382/0.193772`。Seed 15 的验证曲线在 fold 0 并未
重现早期尖峰，说明验证稳定不等于测试结果稳定。

## 3. 消融结果

### 3.1 Temporal track

| Method | Val AbsRel mean | Test AbsRel mean | Test std | Delta vs Fixed P8 |
|---|---:|---:|---:|---:|
| Fixed P8 | 0.168488 | 0.169149 | - | - |
| No temporal | 0.175995 | 0.173032 | 0.021350 | +0.003883 |

逐 fold 测试差值为 `-0.002067 / +0.010204 / +0.006287 /
+0.001108`。关闭时序项只在 fold 0 小幅改善，另外三个 fold 均回退，
总体支持保留 temporal track，但 fold 0 说明其作用不是普遍正增益。

### 3.2 Geometry gradient projection

| Method | Val AbsRel mean | Test AbsRel mean | Test std | Delta vs Fixed P8 |
|---|---:|---:|---:|---:|
| Fixed P8 | 0.168488 | 0.169149 | - | - |
| No gradient | 0.171646 | 0.172584 | 0.026443 | +0.003435 |

逐 fold 测试差值为 `-0.000017 / +0.007995 / -0.003433 /
+0.009194`。关闭梯度投影在 fold 0 基本持平，在 fold 2 改善
`0.003433`，但在 fold 1/3 分别回退 `0.007995/0.009194`。因此
梯度投影具有总体正收益，但当前证据更支持“场景依赖的正则项”，而不是
所有场景都稳定有效的机制。

## 4. 结论

1. Fixed P8 相对 P6 的改善在四折和三 seed 上稳定存在，可以作为当前
   主方案。
2. Temporal track 的平均收益约 `0.0039 AbsRel`，且四折中三折支持保留。
3. Gradient projection 的平均收益约 `0.0034 AbsRel`，但 fold 间方向
   不一致，应继续报告逐 fold 结果，不能只报告总均值。
4. 验证集最优与测试集最优存在错位，后续模型选择应优先使用场景级四折
   测试汇总，而不是单一验证场景或单一 seed。
5. Seed 15/fold0 的测试回退尚不足以支持扩大 OET。当前应保留 Fixed P8
   主线，先完成错误分析和场景条件诊断。

## 5. 本地归档

- 三 seed 汇总：
  `results/P8_FIXED_ABLATIONS/summary/FIXED_P8_THREE_SEED_SUMMARY.json`
- 消融汇总：
  `results/P8_FIXED_ABLATIONS/summary/P8_ABLATION_SUMMARY.json`
- 两项消融的逐 fold JSON：
  `results/P8_FIXED_ABLATIONS/{no_temporal,no_gradient}/fold{0..3}/`

本地共下载 34 个 JSON，全部通过解析校验。
