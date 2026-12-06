# Stage B1：A2 CUDA 监控专项验证报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-06 |
| 代码 | `main` @ `0474092`（工作区干净，与远端一致） |
| 环境 | Python 3.13.18 / torch 2.9.1+cu130 / CUDA 13.0 / RTX 5070 Laptop |
| 范围 | 仅验证 A2 新增监控；不重跑完整 Epoch、BS 矩阵、LR/Warmup/Scheduler 实验与完整 Resume |
| 结论 | **通过**（8 项均有证据；未发现监控缺陷） |

## 1. 证据映射

| # | 监控项 | 已有证据 | 类型 | 缺失 | 处理 |
|---|---|---|---|---|---|
| 1 | Peak Allocated / Reserved | `tests/test_training_monitor.py::test_cuda_peak_memory_is_recorded` | **真实 CUDA 单元** | 真实 Trainer 路径无 CUDA 证据 | **新增**真实数据 CUDA 运行 |
| 2 | `unscale_` 后、裁剪前梯度范数 | `test_amp_norm_is_measured_after_unscale`（CPU GradScaler）；`test_monitoring_does_not_change_parameter_updates`（CPU Trainer + clip） | CPU | 真实 CUDA 无 | **新增**真实 CUDA 运行 |
| 3 | 正常 optimizer update 计数 | `test_monitoring_does_not_change_parameter_updates`（CPU） | CPU | 真实 CUDA 无 | **新增**真实 CUDA 运行 |
| 4 | AMP Overflow 跳过计数 | `test_overflow_step_is_skipped_without_parameter_change`（CPU GradScaler 人工填 inf） | CPU | **真实 CUDA Overflow 无** | **新增**真实 CUDA 可控溢出 |
| 5 | `step_attempts = updates + skipped` | `test_count_consistency_requires_sum_equal_to_attempts`（CPU） | CPU | 真实 CUDA 无 | 新增运行中同时核对 |
| 6 | scale 增长/下降不误判为 skip | `test_scale_growth_is_not_counted_as_a_skip`（CPU） | CPU | 真实 CUDA 无 | **新增**真实 CUDA growth |
| 7 | 真实 CUDA AMP Trainer 集成 | 无 | — | **是** | **新增** |
| 8 | Monitor State 的 Checkpoint 保存/恢复 | `test_resume_continues_counters_and_metrics`、`test_legacy_checkpoint_without_monitor_state`、`test_invalid_monitor_state_is_rejected_before_restore` | CPU | 无（证据充分） | 按任务规则**不补测**；仅引用 |

> CPU GradScaler 测试（第 2/4/6 项）只证明逻辑正确，不能替代真实 CUDA 行为；本次已补齐真实 CUDA 证据。

## 2. 复用的历史证据

| 证据 | 位置 |
|---|---|
| Monitor 实现 | `training/monitor.py`（`TrainingMonitor`、`compute_gradient_norm`、`amp_step_skipped`） |
| Trainer 接入 | `training/trainer.py:193-249`（unscale → norm → clip → step → skip 判定 → update） |
| Checkpoint 接入 | `training/checkpoint.py:197/223/464/489`（`monitor_state` 保存/恢复/校验） |
| 测试 | `tests/test_training_monitor.py`（34 个用例） |
| 既有报告 | `docs/reports/gpu-training-validation-report.md`、`docs/experiments/stage-1..7-*.md` |

本次定向回归：`pytest tests/test_training_monitor.py tests/test_training_trainer.py tests/test_training_checkpoint.py -q`
→ **70 passed / 1 skipped / 28 subtests**（跳过的 1 项是"仅无 CUDA 时才有意义"的 CPU 回退用例，属预期）。

## 3. 新增最小 CUDA 测试（本次实际执行）

环境：RTX 5070 Laptop，torch 2.9.1+cu130，CUDA 13.0。脚本与输出在 `%TEMP%\opencode\taskbook3\b1\`。

### 3.1 真实数据 + 真实模型 + 真实 Trainer + AMP + Monitor

真实 CASIA-WebFace 前 64 张（bs=16，4 个 Batch），ArcFace 10,572 类：

| 指标 | 实测 |
|---|---|
| Batch 数 / step_attempts | 4 / 4 |
| optimizer_updates | 2 |
| amp_skipped_updates | 2 |
| 计数恒等式 | ✅ 4 = 2 + 2 |
| gradient_norm_mean / max | 78.03 / 87.20（有限） |
| 非有限梯度计数 | 2（对应 2 次溢出跳过） |
| Peak allocated / reserved | **324.70 / 408.00 MiB** |
| average_loss | 43.28（有限） |
| AMP scale | 16,384 |
| runtime_metrics.json | 已写入 |

> 前几个真实 Batch 出现 2 次溢出跳过，与此前阶段 1/4/5 观察到的"AMP 初期溢出后稳定"一致，属正常行为，不是缺陷。

### 3.2 真实 CUDA 可控溢出（合成模型/数据）

| 指标 | 实测 |
|---|---|
| Batch 数 | 2（第 2 步人工注入 `inf` 梯度） |
| updates / skipped / attempts | 1 / **1** / 2 |
| 恒等式 | ✅ |
| 最终 scale | 8 → **4**（溢出降档） |
| 非有限梯度计数 | 1 |

### 3.3 真实 CUDA scale 增长（不误判 skip）

| 指标 | 实测 |
|---|---|
| Batch 数 | 2（干净步骤，`growth_interval=1`） |
| updates / skipped | 2 / **0** |
| 最终 scale | 8 → 16 → **32** |

→ 证明 scale 翻倍不会被记成 skipped update。

## 4. 未执行项目及原因

| 项 | 原因 |
|---|---|
| 完整 Epoch / BS 性能矩阵 | 任务书明确禁止重复 |
| LR / Warmup / Scheduler 对照 | 已有证据（Stage 3–5） |
| 完整 Resume 实验 | 已有证据（Stage 1/4/5） |
| 全量测试套件 | 代码仅 A2 新增，未改动既有路径；已定向运行相关 70 项 |
| Monitor Resume 的 CUDA 复测 | CPU 证据充分，任务书规定仅在缺失时补测 |

## 5. 发现的问题

- **未发现监控实现缺陷。**
- 观察项：真实数据前 4 步出现 2 次溢出跳过，属于早期 AMP 行为；正式训练需关注 `amp_skipped_updates` 比例（已由 Monitor 记录）。

## 6. 结论

A2 监控在真实 CUDA AMP Trainer 路径中工作正常：显存峰值、unscale 后梯度范数、成功/跳过计数、恒等式、scale 增长区分、Checkpoint 状态均有可复现证据。

**B1：通过。**
