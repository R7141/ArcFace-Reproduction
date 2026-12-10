# Stage A2-R1：监控数据完整性修复报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-05 |
| 分支 | `main` |
| HEAD | `b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d` |
| 范围 | AMP skip 严格失败、monitor_state 计数一致性、配置快照分类头参数 |
| 未执行 | 正式训练、Stage A3 |
| 提交 | 本地 commit 已完成；push 因网络不可达失败，见第 9 节 |

---

## 1. 修改文件

| 文件 | 修改 |
|---|---|
| `training/monitor.py` | 新增 `MonitorError`；AMP skip 严格失败；计数总量一致性；`effective.scale` / `margin` |
| `tests/test_training_monitor.py` | 新增 AMP 状态异常、计数一致性、分类头参数测试 |
| `scripts/train.py` | 配置快照传入实际模型对象 |
| `tests/test_train_script.py` | 校验 Softmax 快照的 `scale` / `margin` 为 `null` |
| `training/__init__.py` | 导出 `MonitorError` |
| `docs/training-core.md` | 补充严格失败、计数一致性、`scale` / `margin` 说明 |
| `docs/reports/stage-a2-training-monitoring-report.md` | 更新 Stage A2 报告 |
| `docs/reports/stage-a2-r1-review-fix-report.md` | 本报告（新增） |

未修改：

- `models/`；
- 数据管线；
- Warmup 公式；
- Scheduler；
- optimizer 更新逻辑；
- 模型结构或默认参数。

---

## 2. AMP skip 检测严格失败

### 2.1 修改前

`amp_step_skipped()` 在以下情况返回 `False`：

- scaled AMP 未启用；
- `_per_optimizer_states` 不存在；
- 当前 optimizer 没有状态；
- `found_inf_per_device` 不存在或结构异常；
- 标志读取异常。

这会把“无法判断”误报为“没有跳过”。

### 2.2 修改后

新增异常类型：

```python
class MonitorError(RuntimeError):
    """Monitoring state is unavailable or malformed."""
```

`amp_step_skipped()` 的规则：

1. `scaler is None` -> `MonitorError`；
2. `scaler._enabled` 为 false -> `MonitorError`；
3. `_per_optimizer_states` 不是 dict -> `MonitorError`；
4. 当前 optimizer 没有 state -> `MonitorError`；
5. `found_inf_per_device` 缺失、不是 Mapping 或为空 -> `MonitorError`；
6. 任一标志不是标量 tensor -> `MonitorError`；
7. 标志不是有限非负数 -> `MonitorError`；
8. 所有标志明确为 0 -> 返回 `False`；
9. 任一标志 > 0 -> 返回 `True`。

保留原有判定基础：使用 `GradScaler` 内部
`found_inf_per_device` 标志，而不是 scale 变化次数。

### 2.3 调用时机

```text
scaler.scale(loss).backward()
scaler.step(optimizer)
amp_step_skipped(scaler, optimizer)   # 必须在 update 前
scaler.update()
```

`scaler.update()` 会清空 per-optimizer 状态，因此读取必须在其之前。

### 2.4 测试

新增：

- `test_disabled_scaler_raises`；
- `test_missing_internal_state_raises`；
- `test_missing_optimizer_state_raises`；
- `test_missing_found_inf_raises`；
- `test_malformed_found_inf_raises`（object、NaN、负数）；
- `test_missing_per_optimizer_state_mapping_raises`。

保留：

- 正常更新返回 `False`；
- 溢出跳过返回 `True`；
- scale 增长不误判。

---

## 3. monitor_state 计数一致性

### 3.1 规则

`TrainingMonitor.validate_state_dict()` 现在执行：

```python
optimizer_updates + amp_skipped_updates == step_attempts
```

具体：

- 明确提供 `step_attempts`：
  - 必须是 non-negative int；
  - 两个计数之和必须严格等于它；
  - 小于或大于都抛 `ValueError`。
- 缺少 `step_attempts`（旧格式）：
  - 继续按 `optimizer_updates + amp_skipped_updates` 推导；
  - 保持向后兼容。
- 原有非负整数检查保持不变。

### 3.2 为什么需要

`step_attempts` 表示到达 optimizer step 的 batch 数；
`optimizer_updates + amp_skipped_updates` 表示这些尝试的结果总数。
如果两者不相等，说明 checkpoint 计数损坏或来自不兼容的统计逻辑，
继续恢复会污染后续累计数据。

### 3.3 测试

新增 `test_count_consistency_requires_sum_equal_to_attempts`：

- `2 + 1 == 3` 通过；
- `1 + 1 < 3` 拒绝；
- `2 + 2 > 3` 拒绝；
- `2 + 1 < 4` 拒绝；
- 缺少 `step_attempts` 的旧格式 `2 + 1` 推导为 `3`，通过。

已有 `test_state_roundtrip_and_validation` 和
`test_invalid_monitor_state_is_rejected_before_restore` 继续覆盖非负整数
与 restore 前拒绝。

---

## 4. 配置快照补全分类头参数

### 4.1 修改

`write_config_snapshot()` 新增可选参数：

```python
model: Any | None = None
```

`effective` 新增：

```json
"scale": 64.0,
"margin": 0.5
```

取值优先级：

1. 传入实际模型对象时，读取模型的 `scale` / `margin`；
2. 未传入模型时，按配置的 `head_type` 回退：
   - ArcFace：默认 `scale=64.0`、`margin=0.5`；
   - Norm-Softmax：默认 `scale=64.0`、`margin=null`；
   - Softmax：`scale=null`、`margin=null`；
3. YAML 显式配置 `scale` / `margin` 时，使用显式值。

`scripts/train.py` 在模型构建完成后调用：

```python
write_config_snapshot(..., model=model)
```

因此正常训练入口记录的是实际模型对象的值。

### 4.2 未修改模型

- 没有修改 `models/`；
- 没有修改分类头默认参数；
- 没有修改模型结构；
- 没有改变 `FaceRecognitionModel` 的 `scale` / `margin` 属性来源。

### 4.3 测试

新增：

- `test_effective_arcface_defaults`：实际 ArcFace 头，`64.0` / `0.5`；
- `test_effective_arcface_explicit_values`：显式 `32.0` / `0.2`；
- `test_effective_norm_softmax`：`64.0` / `null`；
- `test_effective_softmax`：`null` / `null`；
- `test_effective_head_parameters_fallback_without_model`：
  不传模型时三种头型的回退值。

`tests/test_train_script.py` 增加 Softmax 训练入口快照断言。

---

## 5. 测试结果

### 5.1 监控专项

命令：

```bash
A:/Miniconda3/envs/arcface-a/python.exe -m unittest tests.test_training_monitor -v
```

日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-monitor-tests.log
```

结果：

```text
Ran 34 tests
OK (skipped=1)
```

| 项 | 数量 |
|---|---:|
| testsRun | 34 |
| Passed | 33 |
| Failed | 0 |
| Skipped | 1（CUDA 不可用） |

### 5.2 训练入口专项

命令：

```bash
A:/Miniconda3/envs/arcface-a/python.exe -m unittest tests.test_train_script -v
```

日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-train-script-tests.log
```

结果：

```text
Ran 3 tests
OK
```

| 项 | 数量 |
|---|---:|
| testsRun | 3 |
| Passed | 3 |
| Failed | 0 |
| Skipped | 0 |

### 5.3 训练相关回归

```text
Ran 144 tests
OK (skipped=2)
```

日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-training-regression.log
```

| 项 | 数量 |
|---|---:|
| testsRun | 144 |
| Passed | 142 |
| Failed | 0 |
| Skipped | 2（CUDA 显存、CUDA AMP smoke） |

### 5.4 完整测试

命令：

```bash
ARCFACE_DATASET_ROOT="<USER_HOME>\Desktop\机器学习\faces_webface_112x112" \
  A:/Miniconda3/envs/arcface-a/python.exe -m unittest discover -s tests -t .
```

日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-full-tests-standard.log
```

结果：

```text
Ran 434 tests in 109.584s
OK (skipped=4)
```

详细计数来自同一套件的 instrumented run：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-full-tests.log
```

| 项 | 数量 |
|---|---:|
| Collected / discovered | **435** |
| testsRun | **434** |
| Passed | **431** |
| Failed | **0** |
| Errors | **0** |
| Skipped（进入 testsRun） | **3** |
| Class-level skip（不进入 testsRun） | **1** |
| Skipped 总数 | **4** |

Skip 明细：

1. `tests.test_evaluation.DeviceToleranceTest.test_cpu_cuda_embeddings_agree`
   — A 机无 CUDA；
2. `tests.test_training_monitor.MonitorStateTest.test_cuda_peak_memory_is_recorded`
   — A 机无 CUDA；
3. `tests.test_training_trainer.TrainerTest.test_cuda_amp_smoke`
   — A 机无 CUDA；
4. `tests.test_training_real.DirectoryFactoryRealTest`（`setUpClass`）
   — A 机无真实目录版数据集。

CUDA 测试未报告为通过。

---

## 6. Git 状态

```text
分支: main
HEAD: b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d
git diff --check: exit 0
```

`git status --short`：

```text
 M configs/train.yaml
 M docs/training-core.md
 M docs/training-data-integration.md
 M scripts/train.py
 M tests/test_train_script.py
 M tests/test_training_config.py
 M tests/test_training_warmup.py
 M training/__init__.py
 M training/checkpoint.py
 M training/optim.py
 M training/trainer.py
?? configs/train.gpu.yaml
?? docs/experiments/stage-1-config-audit-report.md
?? docs/reports/stage-a1-r1-review-fix-report.md
?? docs/reports/stage-a1-warmup-resume-fix-report.md
?? docs/reports/stage-a2-r1-review-fix-report.md
?? docs/reports/stage-a2-training-monitoring-report.md
?? docs/reports/training-configuration-review.md
?? docs/reports/training-path-config-implementation-report.md
?? tests/test_training_monitor.py
?? tests/test_training_path_config.py
?? training/monitor.py
```

本阶段直接涉及：

```text
training/monitor.py                                  (?? 新文件，R1 修改)
tests/test_training_monitor.py                       (?? 新文件，R1 修改)
M scripts/train.py
M tests/test_train_script.py
M training/__init__.py
M docs/training-core.md
?? docs/reports/stage-a2-training-monitoring-report.md  (R1 更新)
?? docs/reports/stage-a2-r1-review-fix-report.md        (R1 新增)
```

其余未提交文件均为此前阶段保留，未清理、未覆盖。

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

未执行 commit、push、merge。

---

## 7. 未解决问题与限制

1. A 机无 CUDA，以下测试仍跳过：
   - CUDA 峰值显存实际记录；
   - Trainer CUDA AMP 路径；
   - CPU/CUDA embedding 一致性。
2. `amp_step_skipped` 依赖 `GradScaler._per_optimizer_states` 内部结构；
   PyTorch 升级后需要重新运行 AMP 专项测试。当前环境为
   `torch 2.15.0+cpu`。
3. AMP 内部状态缺失时按设计抛出 `MonitorError` 并中止训练，而不是把
   未知状态当成“未跳过”；这是数据完整性优先的选择。
4. Peak VRAM 仍是训练窗口统计；Resume 恢复的是上次保存的累计最大值，
   不是跨进程精确峰值。
5. 未执行正式训练、长时间 GPU 训练、commit、push、merge。

---

## 8. 结论

Stage A2-R1 完成：

- AMP skip 检测不再静默返回 `False`，状态缺失或异常时明确抛错；
- `monitor_state` 明确提供 `step_attempts` 时强制总量一致；
- 配置快照记录分类头实际生效的 `scale` / `margin`；
- 监控专项 34 tests（33 passed / 1 skipped）；
- 训练入口专项 3 passed；
- 完整套件 431 passed / 0 failed / 0 errors / 4 skipped。

本阶段停止，等待成员 A 审查；未进入 Stage A3。

---

## 9. 提交状态

按用户后续指示，在 Stage A2-R1 完成后执行了本地提交：

```text
feat(training): 完成监控、配置快照与 Warmup/Resume 校验

- 新增 runtime_metrics：峰值显存、梯度范数、AMP skipped updates
- 新增有效配置快照，区分新训练与 Resume
- 严格校验 Warmup 与 monitor checkpoint 状态
- 补充路径/设备覆盖、GPU 配置与阶段 A1/A2 测试报告
- 保持模型、数据管线、Warmup 公式与 Scheduler 不变
```

提交包含本阶段修改、Stage A2 监控实现、Stage A1 Warmup/Resume 修复、
路径/GPU 配置以及对应测试和报告。

push 尝试：

```bash
git push origin main
```

结果：

```text
fatal: unable to access 'https://github.com/R7141/ArcFace-Reproduction.git/':
Recv failure: Connection was reset
```

重试后：

```text
fatal: unable to access 'https://github.com/R7141/ArcFace-Reproduction.git/':
Connection timed out after 300035 milliseconds
```

`curl -I https://github.com` 同样超时，说明当前环境无法访问 GitHub；
提交已在本地完成，push 未成功。网络恢复后可直接执行：

```bash
git push origin main
```
