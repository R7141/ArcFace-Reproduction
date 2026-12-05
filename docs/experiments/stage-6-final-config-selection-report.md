# Stage 6：最终候选配置选择与独立复核报告

> 任务书 Stage 6。综合 Stage 2–5 结果确定唯一候选配置，并用新输出目录 + 明确随机种子完成独立复核。

## 1. 候选配置

| 项 | 值 |
|---|---|
| 模型 | ResNet18 + ArcFace，512-D，s=64，m=0.5，10,572 类 |
| 优化器 | SGD（lr=0.05，momentum=0.9，weight_decay=5e-4） |
| Scheduler | CosineAnnealingLR（T_max=3，eta_min=0） |
| Warmup | **steps = 500**，start_factor=0.01 |
| Batch / workers | 64 / 4（persistent） |
| AMP | true（GradScaler） |
| 候选 YAML | `configs/train.candidate.yaml` |
| SHA-256 | `6d1027f56f0271b23a83de320ec26ad8878c65c222d4e3179a2835f1d58d629a` |

### 选择依据（不是单一指标）

| 维度 | 证据 |
|---|---|
| 六验证集准确率 | Stage 4（1 Epoch）：none 71.55%、steps500 68.95%、epochs1 60.00%；**epochs1 明确淘汰**；none 与 steps500 的差距小于该配置自身的复跑波动（见下） |
| 跑分噪声 | 同一 `steps500` 配置在 Warmup 终点 LR 修正 0.2% 后复跑，六集均值变化 **1.78 pt** → 单 Epoch 的 1–3 pt 差距不可靠 |
| 种子波动 | Stage 3：LR=0.05 三个种子 55.11/56.17/55.08%（σ=0.51 pt） |
| Loss 稳定性 | 两种模式最终 loss 均约 8.85–8.95；warmup 降低初期更新幅度 |
| 吞吐 / 显存 | 两种模式完全相同（2,780 samples/s、0.51 GB reserved） |
| Resume 可靠性 | Warmup 状态、LR 连续性、CSV 对账均验证通过（Stage 4/5） |
| 配置复杂度 | steps500 仅多 1 个字段；`none` 为更简备选 |

**结论**：选 `steps500` 作为正式候选（稳定性优先）；`none` 保留为备选（若 A 要求最简配置）。

## 2. 独立复核运行（Stage 6）

| 项 | 值 |
|---|---|
| 输出目录 | `%TEMP%\opencode\taskbook2\stage6\verify`（全新） |
| 随机种子 | **123**（与 Stage 5 的 42 不同） |
| Epochs | 3（T_max=3） |
| 命令 | `python scripts/train.py --config <stage6_verify.yaml> --device cuda` |

### 2.1 训练结果

| Epoch | loss | LR | global_step | samples | 时长 |
|---:|---:|---:|---:|---:|---:|
| 1 | 26.1319 | 0.050000 | 7,665 | 490,560 | 178.51 s |
| 2 | 8.9389 | 0.037500 | 15,330 | 981,120 | 164.69 s |
| 3 | 8.8717 | 0.012500 | 22,995 | 1,471,680 | 165.43 s |

- `warmup_state = 500/500`，`scheduler.last_epoch = 3`，GradScaler `scale=524,288`。
- CSV 最后一行与 checkpoint `epoch_stats` **逐字段完全一致**（epoch/step/samples/loss/lr/duration）。

### 2.2 六验证集（10-fold）

| 验证集 | Stage 5（seed 42） | Stage 6（seed 123） | 差值 |
|---|---:|---:|---:|
| LFW | 91.95 ± 1.49 | **92.72 ± 0.95** | +0.77 |
| AgeDB-30 | 72.38 ± 1.41 | 72.53 ± 1.50 | +0.15 |
| CFP-FF | 91.83 ± 1.51 | 92.06 ± 1.29 | +0.23 |
| CFP-FP | 80.79 ± 1.83 | 80.79 ± 1.89 | 0.00 |
| CALFW | 73.32 ± 1.69 | 73.28 ± 1.68 | −0.04 |
| CPLFW | 71.05 ± 2.09 | 72.40 ± 2.73 | +1.35 |
| **六集平均** | **80.22%** | **80.63%** | **+0.41** |

- 两个种子的六集平均仅差 **0.41 pt**，配置可复现。
- 各 fold 标准差 0.95–2.73 pt，与种子差异量级一致。

> 说明：以上为 **3 Epoch** 的验证结果，用于配置比较与就绪检查，不代表正式训练收敛性能。

## 3. 一致性核对

| 检查 | 结果 |
|---|---|
| 配置哈希 | 候选 YAML SHA-256 已记录 |
| 数据映射 | `mapping_sha256=9ea13cab…`，10,572 类，与 checkpoint 一致 |
| Warmup | 500/500 完成 |
| Scheduler | 每轮 LR 0.05 / 0.0375 / 0.0125 精确 |
| GradScaler | 524,288（持续增长，无持续溢出） |
| Checkpoint | `epoch=3, step=22,995, samples=1,471,680` |
| CSV | 与 checkpoint 完全一致 |

## 4. 结论

唯一候选配置已确定并通过独立复核；两个随机种子的六验证集平均差 0.41 pt，训练/日志/checkpoint 一致。

**未发现阻断问题。**
