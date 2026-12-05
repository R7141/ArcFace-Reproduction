# Stage 5：Scheduler、Resume 与稳定性验证报告

> 任务书 Stage 5。候选配置：LR=0.05、500 steps Warmup、CosineAnnealingLR（T_max=3, eta_min=0）、bs=64、AMP、nw=4。

## 1. 候选配置

| 字段 | 值 |
|---|---|
| optimizer | SGD（momentum=0.9，wd=5e-4） |
| learning_rate | 0.05 |
| scheduler | cosine，**T_max=3**，eta_min=0.0 |
| warmup | steps，500，start_factor=0.01 |
| batch / workers / AMP | 64 / 4（persistent）/ true |
| epochs | 3 |
| seed | 42 |
| 输出 | `%TEMP%\opencode\taskbook2\stage5\run3`（连续）、`stage5\resume3`（恢复） |

## 2. 连续 3 Epoch（实测）

| Epoch | average_loss | 本 Epoch 实际 LR | global_step | samples_seen | 时长 | 吞吐 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 26.7584 | **0.050000** | 7,665 | 490,560 | 176.41 s | 2,781/s |
| 2 | 8.9242 | **0.037500** | 15,330 | 981,120 | 164.89 s | 2,975/s |
| 3 | 8.8500 | **0.012500** | 22,995 | 1,471,680 | 163.83 s | 2,994/s |

- 三轮回合全部完成，无 OOM、无 NaN/Inf、无 worker 错误。
- 峰值显存 **0.463 GB allocated / 0.512 GB reserved**。
- 最终 checkpoint：`epoch=3, global_step=22,995, samples_seen=1,471,680`，`scheduler.last_epoch=3`。

### 2.1 Cosine 数值核对

T_max=3、eta_min=0、base=0.05：

| 位置 | 公式 | 期望 | 实测 |
|---|---|---:|---:|
| Epoch 2 使用 | 0.05·(1+cos(π/3))/2 | 0.0375 | **0.037500** |
| Epoch 3 使用 | 0.05·(1+cos(2π/3))/2 | 0.0125 | **0.012500** |
| Epoch 3 结束后 | 0.05·(1+cos(π))/2 | 0.0 | 下次 step 生效（`last_epoch=3`） |

> 说明：CSV/日志记录的是**本 Epoch 实际使用**的 LR（在 `scheduler.step()` 之前读取）；`step()` 之后的 LR 是下一轮值，两者已区分。

## 3. Warmup 与 Cosine 衔接

| 检查 | 实测 |
|---|---|
| Warmup 起点（第 1 步） | 0.000797（= 0.05 × 0.01 附近） |
| 第 500 步 | **0.050000**（精确到达目标 LR） |
| 第 501–7,665 步 | 恒为 0.050000（Warmup 已结束，Cosine 未介入） |
| Epoch 1 末 `scheduler.step()` | 0.050000 → 0.037500 |
| 是否重复覆盖 | 否（Warmup 完成前不调用 `scheduler.step()`） |

Warmup 结束边界明确：第 500 步使用最后一段 ramp 值后，控制器把 LR **精确吸附到 base_lr**，再交由 Cosine 在 epoch 边界接管。

## 4. Epoch 边界 Resume（候选配置）

从 `run3/checkpoints/checkpoint_epoch_0002.pt` 恢复到独立输出目录：

| 检查 | 结果 |
|---|---|
| 恢复起点 | `epoch=2 step=15330 → next epoch=3` ✅ |
| Warmup 状态 | `step_count=500 / 500`（已完成，不重新 warmup）✅ |
| Epoch 3 实际 LR | 0.012500（与连续运行一致）✅ |
| global_step | 15,330 → **22,995** ✅ |
| samples_seen | 981,120 → **1,471,680** ✅ |
| Epoch 3 loss | 8.8502（连续运行为 8.8500，差 2e-4） |
| CSV | epoch 2 行与源目录逐字段一致；epoch 3 追加；无重复/遗漏 ✅ |
| 时长 | 175.31 s（略高于连续的 163.83 s，含恢复与预热开销） |

**loss 的 2e-4 差异原因**：checkpoint 保存了 Python/NumPy/Torch CPU/CUDA RNG，但 **DataLoader 的 generator 状态未保存**，恢复后 epoch 3 的 shuffle 顺序不完全相同。任务书允许，但必须说明：*Resume 不保证样本顺序逐条一致*。

## 5. RNG 与状态

| 状态 | 保存 | 恢复 |
|---|---|---|
| Python `random` | ✅ | ✅ |
| NumPy | ✅ | ✅ |
| Torch CPU | ✅ | ✅ |
| **CUDA RNG** | ✅（1 设备） | ✅（`set_rng_state_all`） |
| Model / Optimizer / Scheduler | ✅ | ✅ |
| GradScaler | ✅（scale） | ✅ |
| **Warmup** | ✅（mode/total/step_count/base_lrs） | ✅ |
| DataLoader generator | ❌ | ❌（顺序不保证） |

## 6. 稳定性与限制

- 连续 3 Epoch 无异常；Loss 从 26.76 降至 8.85 并趋于平稳。
- 吞吐 2,781–2,994 samples/s，显存恒定在 0.51 GB reserved。
- 验证损失/指标见 Stage 4 与 Stage 6；本阶段不重复评估。
- 限制：仅 3 Epoch（任务书要求的下限），不足以判断最终收敛；`T_max` 必须与正式训练的 `epochs` 一致，否则 LR 曲线会改变。

## 7. 结论

候选 Scheduler/Warmup 组合（Cosine T_max=3 + 500-step Warmup）在连续 3 Epoch 与 Epoch 边界 Resume 中表现一致：LR 数值精确、Warmup/Cosine 无重叠、状态与 CSV 对齐。

**未发现阻断问题。**
