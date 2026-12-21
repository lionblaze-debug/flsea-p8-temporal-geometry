# P8 Mechanism Gate Experiment Report

日期：2026-12-04  
范围：Fixed P8，FLSea-Stereo，严格自监督  
状态：阶段 1-4 已执行；阶段 5-6 因前置 gate 未通过而停止。

## 1. 结论摘要

本轮实验回答了两个机制问题：

1. Seed15 的边界失效是否主要由单标量输出假设不足造成？
2. 跨 seed 分歧是否能作为边界或高误差区域的独立可靠性信号？

结论：

- 现有双分量混合头能提高边界召回，但混合结构没有比基准预测梯度
  更好地定位高可信 GT 阶跃边界。
- 混合期望深度和 MAP 深度都会显著恶化整体深度精度，因此不能直接
  替代 Fixed P8 的单峰输出。
- 跨 seed 分歧在四折上对高可信阶跃边界的 AUROC 接近随机，不能作为
  稳定的边界或遮挡信号。
- 跨 seed 分歧与帧平均误差有弱正相关，因此只保留一次帧级门控试验。
- 帧级门控把四折测试 AbsRel 从 `0.165541` 降到 `0.164875`，但收益
  几乎全部来自 fold0，其他三折基本不变。
- 该门控可作为可选尾部稳定器，但不足以支撑新的论文主创新。
- 不启动正式混合表示训练，不启动创新点 A/B 的四折三 seed 扩展。

## 2. 阶段状态

| Stage | 内容 | 状态 | 原因 |
|---:|---|---|---|
| 1 | R0-R 已有混合头边界审计 | 完成，失败 | AUROC 未超过基准，深度精度显著下降 |
| 2 | R0-R2 多 seed 混合头复核 | 未启动 | Stage 1 已明确失败 |
| 3 | R0-S 跨 seed 分歧审计 | 完成，失败 | 边界 AUROC 接近随机 |
| 4 | R1 帧级可靠性门控 | 完成，弱通过 | 均值改善但仅 fold0 有效 |
| 5 | R2 正式混合表示训练 | 未启动 | 表示层 gate 未通过 |
| 6 | 创新点 A/B 扩展 | 未启动 | 独立信号和表示层 gate 均失败 |

## 3. R0-R：混合头表示层审计

对象：

- Fixed P8 fold0 基准。
- `MIXTURE_HEAD_PROBE_SEP0`：不施加分离正则。
- `MIXTURE_HEAD_PROBE`：施加 `0.01` 分离正则。

验证集共 305 帧。高可信 GT 边界采用既有 boundary audit 协议；
边界与非边界分别使用 GT 梯度 q90 step edge 与 q25 smooth region。

### 3.1 无分离正则

| Metric | Value |
|---|---:|
| Component separation boundary AUROC | 0.637480 |
| Base predicted-gradient boundary AUROC | 0.663138 |
| Mixture entropy boundary AUROC | 0.362456 |
| Base AbsRel | 0.141556 |
| Mixture expected-depth AbsRel | 0.196921 |
| Mixture MAP-depth AbsRel | 0.211408 |
| Base edge recall | 0.209002 |
| Expected-depth edge recall | 0.272357 |
| MAP edge recall | 0.259087 |

解释：

- 混合分量确实提高了边缘召回。
- 分离度没有优于基准预测梯度，混合熵方向接近反向。
- 两个分量主要增加了表达能力，但没有形成优于单峰基准的边界排序。
- 期望深度和 MAP 的 AbsRel 分别恶化约 `0.055/0.070`。

### 3.2 带分离正则

带正则版本的两个分量坍缩到约 `2e-6` log-depth 分离，混合头退化为
单峰，边缘召回与基准相同，因此没有继续多 seed 复核的价值。

### 3.3 Gate 判定

R0-R 不通过：

- 混合分离 AUROC 低于基准梯度。
- 实际深度精度严重下降。
- 改善边缘召回不等于提供可用的可靠修正。

因此停止 R0-R2 和正式混合表示训练。

## 4. R0-S：跨 seed 分歧审计

比较 seed13/14/15 的逐像素深度，在四折验证集上检查：

- raw pairwise log-depth disagreement。
- 以 seed14 为参考的 mutual-scale disagreement。
- GT-scale disagreement，仅作为诊断上界。

### 4.1 边界 AUROC

| Fold | Raw mean | Mutual-scale mean |
|---:|---:|---:|
| 0 | 0.468092 | 0.533321 |
| 1 | 0.551168 | 0.505668 |
| 2 | 0.460626 | 0.498198 |
| 3 | 0.478724 | 0.481848 |
| Mean | 0.489652 | 0.504759 |

跨 seed 分歧没有稳定识别高可信阶跃边界。

### 4.2 帧级误差相关

| Fold | Raw vs mean error | Mutual vs mean error |
|---:|---:|---:|
| 0 | 0.415450 | 0.601280 |
| 1 | -0.328126 | 0.252350 |
| 2 | -0.200845 | 0.175523 |
| 3 | 0.126075 | 0.183203 |
| Mean | 0.003138 | 0.303089 |

Mutual-scale 分歧在四折上方向一致，但除 fold0 外相关较弱。它更适合
作为帧难度信号，而不是边界、遮挡或几何可靠性信号。

### 4.3 Gate 判定

R0-S 作为边界信号不通过。

保留项：

- Mutual-scale 帧分歧可作为 R1 的弱候选特征。
- 不能把跨 seed 分歧写成独立遮挡检测器。
- 文献中“距离线索分歧可检测遮挡”不能直接等价为“跨 seed 分歧可
  检测 FLSea 边界”。

## 5. R1：验证集选阈值的帧级门控

候选方法：

- 固定 mean-depth。
- 固定 median-depth。
- 依据 raw、mutual disagreement 或深度范围比例，在 mean 与 median
  之间逐帧切换。
- 所有阈值只在验证集选择，测试集只执行一次。

### 5.1 每折选择

| Fold | Validation-selected gate |
|---:|---|
| 0 | Range ratio 高时使用 median，否则 mean |
| 1 | Mutual disagreement 高时使用 median，否则 mean |
| 2 | Mutual disagreement 低时使用 median，否则 mean |
| 3 | 固定 mean |

逐折选择不一致，说明不存在统一的切换方向。

### 5.2 测试结果

| Fold | Mean-depth | Median-depth | Gated |
|---:|---:|---:|---:|
| 0 | 0.194553 | 0.192193 | 0.191854 |
| 1 | 0.166378 | 0.166593 | 0.166393 |
| 2 | 0.129022 | 0.134145 | 0.129041 |
| 3 | 0.172213 | 0.174344 | 0.172213 |
| Mean | 0.165541 | 0.166819 | 0.164875 |

门控相对 mean-depth 改善 `0.000666`：

- Fold0 改善 `0.002699`。
- Fold1/2 分别回退约 `0.000015/0.000019`。
- Fold3 完全不变。

### 5.3 Gate 判定

R1 为弱通过：

- 平均指标改善，且最差 fold0 尾部下降。
- 收益集中在一个 fold。
- per-fold 选择机制不统一。
- 改善幅度小于主方法和 ensemble 的差异。

R1 可作为“可选尾部稳定器”或补充消融，但不应作为论文主创新。

## 6. 阶段 5-6 停止决定

### R2 正式混合表示训练

不启动。原因：

- 现有混合头边界 AUROC 未优于基准梯度。
- 混合期望/MAP 深度显著恶化 AbsRel。
- 没有证据表明继续训练 decoder 会优先解决 seed15 的观测问题。

### 创新点 A/B 扩展

不启动。原因：

- 跨 seed 分歧不能稳定识别边界或遮挡。
- R1 收益仅来自 fold0 尾部，不能支持四折三 seed 训练预算。
- 当前证据更接近“观测/监督信息不足”，而不是单纯的输出空间不足。

## 7. 对论文主线的影响

当前可保留的主线：

1. Fixed P8 的整体自监督深度结果。
2. Temporal track 的平均正收益及场景依赖分析。
3. 多 seed 融合对 seed 尾部风险的稳定作用。
4. 机制负结果：边界多值性和跨 seed 分歧都不足以自动构成可靠
   几何监督。

不建议继续声称：

- 混合密度头在当前光度监督下已经能够恢复可靠边界。
- 跨 seed 分歧等价于遮挡或边界证据。
- 范围保持约束或几何可观测性网络可以直接进入主创新。

## 8. 当前建议

1. 冻结本轮 mechanism gate 结果，不再开启新训练。
2. 论文主表采用 Fixed P8 加明确的多 seed 融合协议。
3. R1 只作为附录或可选应用层结果。
4. 若后续继续边界研究，需要新的独立可见性/遮挡事件，而不是继续
   在现有信号上加损失。
5. 若获得真正的跨视角可见性标签或 IMU 辅助几何，再重新开启表示层
   或可靠性网络实验。

## 9. 产物

- 混合头逐帧审计：
  `results/P8_FIXED_ABLATIONS/mechanism_audit/mixture/`
- 跨 seed 审计：
  `results/P8_FIXED_ABLATIONS/mechanism_audit/cross_seed/`
- 帧级门控：
  `results/P8_FIXED_ABLATIONS/mechanism_audit/frame_gate/`
- 汇总：
  `results/P8_FIXED_ABLATIONS/summary/P8_MECHANISM_GATE_SUMMARY.json`
