# Stage A1：Warmup 与 Checkpoint/Resume 修复报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-05 |
| 分支 | `main` |
| HEAD | `b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d` |
| 范围 | 仅 Stage A1：Warmup 状态校验、Resume 一致性、学习率轨迹与测试 |
| 未执行 | commit / push / merge / 正式训练 |

---

## 1. 问题原因

### 1.1 Warmup 状态加载不严格

`WarmupController.load_state_dict()` 原实现只检查：

- `mode`
- `total_steps`

存在以下缺陷：

1. 保存了 `start_factor`，但加载时完全忽略，损坏/不一致的状态可能被接受；
2. `step_count` 没有范围校验，负数或大于 `total_steps` 的值可被接受；
3. `base_lrs` 只检查长度，没有检查类型、有限性和正值；
4. 缺少必填字段时使用默认值（`step_count` 默认 0），可能掩盖损坏状态。

### 1.2 Resume 配置一致性

`checkpoint.validate_checkpoint` 已有 Warmup 字段比较：

```text
warmup
warmup_steps
warmup_start_factor
warmup_epochs
```

但缺少 `global_step` 与 Warmup `step_count` 的一致性校验，也缺少 `base_lrs` 与 scheduler/optimizer 保存状态的来源校验；同时 `Trainer.resume` 没有在 optimizer state 恢复前独立验证 Warmup 状态。

### 1.3 学习率轨迹与报告不一致

当前实现的 0 基 global step 公式为：

```text
lr(i) = base_lr * (start_factor + (1 - start_factor) * min(i, total) / total)
```

实际执行顺序：

```text
batch:
  warmup.apply(global_step)       # 使用更新前的 0 基 global_step
  forward / backward
  optimizer.step()                # 使用刚刚设置的 LR
  global_step += 1
  warmup.advance()
epoch end:
  仅当 warmup 为 None 或已 finished 才 scheduler.step()
```

候选配置 `lr=0.05`、`warmup_steps=500`、`start_factor=0.01` 的实际轨迹：

| 优化器更新 | 实际应用 LR |
|---|---:|
| 第 1 步 | **0.000500** |
| 第 100 步 | **0.010301** |
| 第 500 步 | **0.049901** |
| 第 501 步 | **0.050000** |

> 任务书给出的第 100 步示例 `0.010801` 与当前代码公式不一致；当前公式和实测为 `0.010301`。按任务要求，**未修改公式去迎合报告数字**。历史 Stage 4 报告中的 `0.000797` / `0.010598` 也与当前代码不一致，需在 Stage 3 更新该报告，本轮未改。

---

## 2. 修改文件

| 文件 | 修改 |
|---|---|
| `training/optim.py` | `WarmupController` 新增严格状态校验；加载前验证 start_factor、step_count、base_lrs、必填字段 |
| `training/trainer.py` | `Trainer.resume` 在 `restore_checkpoint` 前调用 `warmup.validate_state_dict` |
| `tests/test_training_warmup.py` | 新增 start_factor/step_count/base_lrs/状态损坏、轨迹、Resume 完成后测试 |

未修改：

- `models/`
- `data_pipeline/`
- `training/checkpoint.py` 的格式/保存结构
- 训练参数、Scheduler 实现、AMP 实现、数据集接口

---

## 3. 具体修改内容

### 3.1 `WarmupController` 状态校验

新增 `validate_state_dict()`，`load_state_dict()` 先验证后赋值。

校验内容：

- `state` 必须是 dict；
- 必填字段：
  - `mode`
  - `total_steps`
  - `step_count`
  - `start_factor`
  - `base_lrs`
- `mode` 必须与当前模式一致；
- `total_steps` 必须为正整数且与当前值一致；
- `start_factor` 必须为数值且在 `(0, 1]`，并与当前 controller 的 start_factor 一致（`1e-12` 容差）；
- `step_count` 必须为整数且满足 `0 <= step_count <= total_steps`；
- `base_lrs` 必须与 optimizer 参数组数量一致，所有值有限且 > 0；
- 如果提供 `base_lrs_reference`，`base_lrs` 必须与其一致；`base_lrs` 参考值来自 checkpoint scheduler 的 `base_lrs`，**不是** optimizer 当前 LR（当前 LR 可能是 Warmup 中间值或 Scheduler 已更新值）。

任何不合法状态都会抛 `ValueError`，不会部分修改 controller。

### 3.2 Trainer Resume 前置校验

`Trainer.resume` 在：

```text
validate_checkpoint
    -> warmup.validate_state_dict
    -> global_step / step_count 一致性校验
    -> restore_checkpoint
```

顺序上先验证 Warmup 状态，避免先加载 optimizer state 后才发现 Warmup 状态损坏。

计数规则：

```python
expected_step_count = min(
    checkpoint["global_step"],
    warmup_state["total_steps"],
)
```

- `warmup_state["step_count"]` 必须等于该值；
- 该规则同时适用于 `steps` 和 `epochs` 两种 Warmup 模式；
- Warmup 完成后 `global_step > total_steps` 时仍允许恢复，期望值为 `total_steps`。

### 3.3 行为保持不变

- `warmup="none"` 不创建控制器，旧训练路径不变；
- Warmup 期间仍每 step `apply`，每 step 后 `advance`；
- Warmup 未完成时 scheduler 不 step；
- Warmup 完成后 scheduler 按 epoch step；
- 未改变公式、Scheduler 或 Checkpoint 格式。

---

## 4. 实际学习率轨迹

使用 `WarmupController` 实际执行 501 次 apply/advance：

```text
base_lr=0.05
start_factor=0.01
total_steps=500
```

| 优化器更新 | 实际 LR | 说明 |
|---|---:|---|
| 1 | 0.000500 | 0 基 global_step=0 |
| 100 | 0.010301 | global_step=99 |
| 500 | 0.049901 | global_step=499，最后一段 ramp |
| 501 | 0.050000 | warmup finished，目标 LR |

与任务书表格相比：

- 第 1、500、501 步一致；
- 第 100 步任务书写 `0.010801`，当前代码实际为 `0.010301`；
- 未为了匹配该数字修改公式，按实际公式记录。

---

## 5. Resume 前后状态对比

### 5.1 中途 Resume（Warmup 未完成）

测试场景：`warmup=steps, total=3`，每 epoch 2 step，base lr=0.1。

| 项 | 保存 checkpoint | Resume 后 |
|---|---:|---:|
| warmup.step_count | 2 / 3 | 2 / 3 |
| global_step | 2 | 2 |
| expected_step_count | min(2, 3) = 2 | 2 |
| warmup.base_lrs | [0.1] | [0.1]（来自 scheduler base_lrs） |
| 下一更新 LR | — | `0.1×(0.01+0.99×2/3)=0.067` |
| 下一步 | — | Warmup 完成，LR 0.1 |
| scheduler | 未 step（last_epoch=0） | 保持，待 epoch 结束 |

### 5.2 Warmup 完成后 Resume

测试场景：`warmup=steps, total=3`，每 epoch 2 step，训练 2 epoch 后保存。

| 项 | 保存 checkpoint | Resume 后 |
|---|---:|---:|
| warmup.step_count | 3 / 3 | 3 / 3 |
| global_step | 4 | 4（> total_steps） |
| expected_step_count | min(4, 3) = 3 | 3 |
| warmup.base_lrs | [0.1] | [0.1] |
| warmup.finished | true | true |
| scheduler.last_epoch | 1 | 1 |
| Epoch 3 首个 LR | — | 0.01（StepLR 已 step 后） |
| 是否重复 warmup | — | 否 |

### 5.3 状态不一致

已覆盖：

- start_factor 配置不一致：Resume 拒绝；
- `WarmupController.load_state_dict` start_factor 不一致：拒绝；
- `step_count` 为负数或超过 total：拒绝；
- 缺字段或 base_lrs 不合法：拒绝；
- 损坏 warmup state 在 optimizer restore 前被发现。

---

## 6. 新增测试

`tests/test_training_warmup.py` 新增：

- `test_actual_lr_trace_first_100_500_501`
- `test_base_lrs_reference_single_and_multi_group`
- `test_resume_rejects_start_factor_mismatch`
- `test_resume_rejects_global_step_warmup_count_mismatch`
- `test_resume_rejects_base_lrs_mismatch`
- `test_resume_rejects_corrupt_warmup_state_before_restore`
- `test_resume_after_warmup_completed_keeps_scheduler_lr`
- `test_epochs_warmup_resume_count_consistency`
- `test_multi_group_warmup_resume_preserves_base_lrs`

并扩展：

- `test_state_roundtrip_and_mismatch`：start_factor / step_count / 缺字段 / base_lrs。

实际结果：

```text
tests.test_training_warmup: 21 passed
```

---

## 7. 完整测试结果

执行：

```bash
ARCFACE_DATASET_ROOT="<USER_HOME>\Desktop\机器学习\faces_webface_112x112" \
  A:/Miniconda3/envs/arcface-a/python.exe -m unittest discover -s tests -t .
```

原始日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a1-r1-full-tests.log
```

结果：

```text
Ran 399 tests in 107.224s
OK (skipped=3)
```

| 项 | 数量 |
|---|---:|
| 收集总数 | **400** |
| 执行数（testsRun） | **399** |
| 通过 | **397** |
| 失败 | **0** |
| 跳过 | **3** |
| Error | **0** |

Skip 明细：

1. `DirectoryFactoryRealTest`：A 机没有真实目录版数据（class-level skip，不计入 testsRun）；
2. `test_cuda_amp_smoke`：A 机没有 CUDA；
3. `tests.test_evaluation.DeviceToleranceTest.test_cpu_cuda_embeddings_agree`：A 机没有 CUDA。

统计口径：`400 = 397 passed + 0 failed + 3 skipped + 0 error`。`unittest` 的 `testsRun=399` 不包含 class-level skip。

---

## 8. Git 状态

```text
分支: main
HEAD: b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d
```

本阶段修改：

```text
M training/optim.py
M training/trainer.py
M tests/test_training_warmup.py
```

本阶段新增：

```text
docs/reports/stage-a1-warmup-resume-fix-report.md
```

`git diff --check`：**exit 0**。

工作区中仍有本任务之前已有的未提交文件，全部保留，未清理：

```text
M configs/train.yaml
M docs/training-core.md
M docs/training-data-integration.md
M scripts/train.py
M tests/test_train_script.py
M tests/test_training_config.py
?? configs/train.gpu.yaml
?? docs/experiments/stage-1-config-audit-report.md
?? docs/reports/training-configuration-review.md
?? docs/reports/training-path-config-implementation-report.md
?? tests/test_training_path_config.py
```

保护文件核查：

```text
models/
deploy/local/
docker-compose.override.yml
data_pipeline/dataset.py
data_pipeline/manifest.py
data_pipeline/preprocessing.py
tests/test_data_pipeline.py
```

均无修改；未执行 commit、push、merge。

---

## 9. 结论

Stage A1 完成：

- `WarmupController` 状态加载现在严格校验 `start_factor`、`step_count`、`base_lrs` 和必填字段；
- Trainer Resume 在恢复 optimizer 前验证 Warmup 状态；
- Warmup 中间/完成后的 Resume 连续性有测试覆盖；
- 实际学习率轨迹已实测，并与任务书第 100 步数字存在差异；未修改公式，差异记录在报告中；
- 完整测试：400 collected / 399 testsRun / 397 passed / 0 failed / 3 skipped / 0 error。

本阶段停止，等待成员 A 人工审查；未进入 Stage A2。
