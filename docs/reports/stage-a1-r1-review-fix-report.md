# Stage A1-R1：Warmup Resume 状态一致性修复报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-05 |
| 分支 | `main` |
| HEAD | `b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d` |
| 范围 | global_step / Warmup step_count、base_lrs 来源一致性、测试补充 |
| 未执行 | commit / push / merge / 正式训练 |

---

## 1. 修改文件

| 文件 | 修改 |
|---|---|
| `training/trainer.py` | Resume 前校验 global_step 与 Warmup step_count；校验 Warmup base_lrs 与 scheduler 保存的 base_lrs |
| `training/optim.py` | Warmup 状态严格校验；新增 `base_lrs_reference` 校验；支持多参数组 |
| `tests/test_training_warmup.py` | 新增计数、base_lrs、多参数组、epoch 模式一致性测试；宽泛异常改为 `CheckpointError` |
| `docs/reports/stage-a1-warmup-resume-fix-report.md` | 更新 Stage A1 报告 |
| `docs/reports/stage-a1-r1-review-fix-report.md` | 本报告（新增） |

未修改模型结构、数据管线、Warmup 公式、Scheduler 实现、Checkpoint 格式或训练参数。

---

## 2. Resume 计数一致性修复

`Trainer.resume` 在 `restore_checkpoint` 之前执行：

```python
expected_step_count = min(
    checkpoint["global_step"],
    warmup_state["total_steps"],
)
if int(warmup_state["step_count"]) != expected_step_count:
    raise CheckpointError(...)
```

- 适用于 `warmup="steps"` 和 `warmup="epochs"`；
- Warmup 中途：`global_step < total_steps` 时必须完全一致；
- Warmup 完成后：`global_step > total_steps` 时期望值为 `total_steps`，仍允许 Resume；
- 所有检查发生在模型/optimizer/scheduler 状态恢复之前。

新增测试：

- `test_resume_rejects_global_step_warmup_count_mismatch`
- `test_epochs_warmup_resume_count_consistency`
- 原有 `test_resume_mid_warmup_keeps_lr_continuity`
- 原有 `test_resume_after_warmup_completed_keeps_scheduler_lr`

---

## 3. base_lrs 来源一致性修复

### 3.1 不把当前 LR 当成 base_lr

`WarmupController` 的 `base_lrs` 是优化器在 Warmup 开始时的目标 base LR，不是 checkpoint 保存时的 optimizer 当前 LR：

- Warmup 中途：optimizer 当前 LR 是 ramp 值；
- Warmup 完成后：Scheduler 可能已经将当前 LR 改为下一轮值。

因此检查使用 **scheduler state 的 `base_lrs`** 作为参考，而不是 optimizer `param_groups["lr"]`。

### 3.2 单参数组与多参数组

- `WarmupController.validate_state_dict(state, base_lrs_reference=...)` 新增参考值校验；
- 单参数组：`[0.1]` 必须与 scheduler base LR 一致；
- 多参数组：按组逐一比较，长度、数值均需一致；
- 仍保留有限性/正值/长度基础校验；
- 只有数值合法但不匹配 checkpoint 其他 LR 状态时，同样拒绝。

`Trainer.resume` 从 checkpoint 的 `scheduler_state_dict["base_lrs"]` 获取参考值；scheduler 为 None 时回退到 checkpoint `training_config.learning_rate` 的组数展开。

新增测试：

- `test_base_lrs_reference_single_and_multi_group`
- `test_resume_rejects_base_lrs_mismatch`
- `test_multi_group_warmup_resume_preserves_base_lrs`

---

## 4. 状态校验顺序

```text
checkpoint.load_checkpoint
    -> checkpoint.validate_checkpoint
       (mapping/model/training/cosine/scheduler)
    -> Trainer.resume:
       - warmup.validate_state_dict
       - global_step / step_count consistency
       - base_lrs reference consistency
    -> restore_checkpoint
       - model
       - optimizer
       - scheduler
       - scaler
       - warmup
       - RNG
```

损坏的 Warmup 状态或计数不一致会在模型/optimizer/scheduler 恢复前拒绝。

---

## 5. 测试结果

专项：

```bash
A:/Miniconda3/envs/arcface-a/python.exe -m unittest tests.test_training_warmup -v
```

结果：

```text
Ran 21 tests
OK
```

完整：

```bash
ARCFACE_DATASET_ROOT="<USER_HOME>\Desktop\机器学习\faces_webface_112x112" \
  A:/Miniconda3/envs/arcface-a/python.exe -m unittest discover -s tests -t .
```

日志：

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
| Collected | **400** |
| testsRun / 执行数 | **399** |
| Passed | **397** |
| Failed | **0** |
| Skipped | **3** |
| Error | **0** |

Skip 原因：

1. `DirectoryFactoryRealTest`：A 机无真实目录版数据（class-level skip）；
2. `test_cuda_amp_smoke`：A 机无 CUDA；
3. `DeviceToleranceTest.test_cpu_cuda_embeddings_agree`：A 机无 CUDA。

---

## 6. 学习率轨迹

未修改 Warmup 公式。当前实测：

| 更新 | LR |
|---|---:|
| 第 1 步 | 0.000500 |
| 第 100 步 | 0.010301 |
| 第 500 步 | 0.049901 |
| 第 501 步 | 0.050000 |

任务书第 100 步示例 `0.010801` 与当前代码公式不一致；按要求未改公式，实际值以本报告和 Stage A1 报告为准。Stage 4 历史报告中的 `0.000797` / `0.010598` 也需要在 Stage 3 修正。

---

## 7. Git 状态

```text
分支: main
HEAD: b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d
```

本 R1 修改：

```text
M training/optim.py
M training/trainer.py
M tests/test_training_warmup.py
M docs/reports/stage-a1-warmup-resume-fix-report.md
```

新增：

```text
docs/reports/stage-a1-r1-review-fix-report.md
```

此前未提交文件全部保留，未清理、未覆盖；未 commit、未 push、未 merge。

保护文件无修改：

```text
models/
deploy/local/
docker-compose.override.yml
data_pipeline/dataset.py
data_pipeline/manifest.py
data_pipeline/preprocessing.py
tests/test_data_pipeline.py
```

---

## 8. 结论

- `global_step` 与 Warmup `step_count` 一致性已在恢复前严格校验；
- `base_lrs` 与 scheduler checkpoint base_lrs 一致性已校验，未混用当前 LR；
- 单/多参数组、steps/epochs、Warmup 中途/完成场景均有测试；
- 宽泛异常断言已改为具体 `CheckpointError`；
- Warmup 公式、模型、数据管线、Scheduler、Checkpoint 格式均未改变；
- 完整测试 397 passed / 0 failed / 3 skipped。

本阶段停止，等待成员 A 审查；未进入 Stage A2。
