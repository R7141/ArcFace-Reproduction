# Stage A2：训练监控与日志补全报告

| 项 | 值 |
|---|---|
| 日期 | 2026-12-05 |
| 分支 | `main` |
| HEAD | `b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d` |
| 范围 | Peak VRAM、Gradient Norm、AMP skipped updates、完整配置快照、Checkpoint/Resume 兼容 |
| 未执行 | 正式训练、长时间 GPU 训练、Stage A3 |
| 提交 | 本地 commit 已完成；push 因网络不可达失败，见 A2-R1 报告第 9 节 |

---

## 1. 目标与完成情况

| 任务 | 状态 | 说明 |
|---|---|---|
| Peak VRAM | 已实现 | CUDA 记录 epoch 峰值与全程峰值，CPU 为 `null` |
| Gradient Norm | 已实现 | 裁剪前 / 裁剪后 L2 范数；AMP 先 unscale |
| AMP skipped updates | 已实现 | 基于 `GradScaler` 的 inf 检测标志，不按 scale 下降次数推断 |
| 完整配置快照 | 已实现 | 新训练与 Resume 分别保存最终生效配置 |
| Checkpoint / Resume 兼容 | 已实现 | 新增可选 `monitor_state`，旧 checkpoint 缺字段按 0 处理 |
| 专项测试 | 已执行 | 见第 8 节 |
| 完整回归 | 已执行 | 见第 9 节 |

本阶段没有修改模型结构、前向计算、Warmup 公式、Scheduler 策略、优化器更新策略或数据管线。

---

## 2. 修改和新增文件

### 2.1 本阶段新增

| 文件 | 说明 |
|---|---|
| `training/monitor.py` | `TrainingMonitor`、`compute_gradient_norm`、`amp_step_skipped`、`write_config_snapshot` |
| `tests/test_training_monitor.py` | 显存、梯度范数、AMP skip、配置快照、Resume 计数测试 |
| `docs/reports/stage-a2-training-monitoring-report.md` | 本报告 |

### 2.2 本阶段修改

| 文件 | 修改 |
|---|---|
| `training/trainer.py` | 接入可选 monitor；梯度裁剪前后统计；AMP unscale 后统计；恢复 monitor 状态 |
| `training/checkpoint.py` | 保存/恢复可选 `monitor_state`；格式版本仍为 2 |
| `training/__init__.py` | 导出 `TrainingMonitor` / `write_config_snapshot` |
| `scripts/train.py` | 创建 `runtime_metrics.json` monitor；写入配置快照 |
| `tests/test_train_script.py` | 校验 CLI / 环境变量覆盖后的快照；Resume 快照测试 |
| `docs/training-core.md` | 补充运行时监控、配置快照和 Checkpoint 字段说明 |

### 2.3 工作区中原有未提交文件

以下文件在本任务开始前已存在未提交修改，全部保留，未清理、未覆盖：

```text
M configs/train.yaml
M docs/training-data-integration.md
M tests/test_training_config.py
M tests/test_training_warmup.py
M training/optim.py
?? configs/train.gpu.yaml
?? docs/experiments/stage-1-config-audit-report.md
?? docs/reports/stage-a1-r1-review-fix-report.md
?? docs/reports/stage-a1-warmup-resume-fix-report.md
?? docs/reports/training-configuration-review.md
?? docs/reports/training-path-config-implementation-report.md
?? tests/test_training_path_config.py
```

`training/trainer.py`、`scripts/train.py`、`tests/test_train_script.py`、`docs/training-core.md` 同时包含之前阶段的内容与本阶段修改。

---

## 3. 四项监控能力的实现

### 3.1 Peak VRAM

实现位置：`training/monitor.py`。

- CUDA 可用时使用：
  - `torch.cuda.max_memory_allocated(device)`；
  - `torch.cuda.max_memory_reserved(device)`；
  - `torch.cuda.reset_peak_memory_stats(device)`。
- 单位统一为 **MiB**（`1024 * 1024 bytes`），字段名带 `_mib` 后缀。
- 统计范围：
  - `epoch_peak_memory_allocated_mib` / `epoch_peak_memory_reserved_mib`：
    本 epoch `begin_epoch()` 到 `end_epoch()` 之间的峰值；
  - `peak_memory_allocated_mib` / `peak_memory_reserved_mib`：
    monitor 生命周期内（含 Resume 前恢复值）的累计最大值。
- CUDA 每个 epoch 开始时重置 PyTorch 峰值统计，但累计峰值保存在 monitor
  并写入 checkpoint，因此不会因为逐 epoch 重置而丢失全程最大值。
- CPU 训练时 `_cuda_active()` 为 false，四个显存字段均为 `null`，不报错。
- Resume 时从 checkpoint 恢复上一次已知累计峰值；由于跨进程无法精确重建历史
  峰值，恢复值是“上次保存时的最大值”，不伪造连续曲线。

### 3.2 Gradient Norm

实现位置：`training/trainer.py` + `training/monitor.py`。

- FP32：
  - `loss.backward()` 后、`clip_grad_norm_()` 前计算 `gradient_norm`；
  - 如果启用裁剪，裁剪后再次计算 `gradient_norm_after_clip`；
  - 计算使用 `parameter.grad.detach().double().pow(2).sum()`，不修改梯度。
- AMP：
  - `scaler.scale(loss).backward()` 后先调用 `scaler.unscale_()`；
  - 再计算梯度范数，确保得到真实（未缩放）梯度；
  - 如果启用裁剪，裁剪后再计算 after-clip 范数；
  - `GradScaler.step()` 不会重复 unscale。
- 无梯度：所有参数 `grad is None` 时返回 `None`，不记为 0。
- 非有限值：`inf` / `nan` 由 `record_gradient()` 计入
  `gradient_norm_nonfinite_count`，不加入均值，也不中断训练。
- 只有在 Trainer 显式传入 `monitor` 时才执行额外统计；不传 monitor 时，
  训练路径与原来一致。

### 3.3 AMP Skipped Updates

实现位置：`training/monitor.py` + `training/trainer.py`。

- 判定方法：`GradScaler.step()` 之后、`GradScaler.update()` 之前读取
  `_per_optimizer_states[id(optimizer)]["found_inf_per_device"]`；
  任一设备标志 > 0 表示本次 `optimizer.step()` 被跳过。
- 严格失败语义（Stage A2-R1）：
  - AMP 未启用、`_per_optimizer_states` 缺失、optimizer 状态缺失、
    `found_inf_per_device` 缺失或结构异常、标志不是有限非负标量时，
    抛出 `MonitorError`；
  - 只有明确读到全部标志为 0 才返回 `False`；
  - 不会把“读不到状态”静默当成“没有跳过”。
- 不把 scale 下降次数当作 skip 次数：
  - scale 因 `growth_interval` 到达而增长，不代表 skip；
  - 一次 skip 可能伴随一次 scale 下降，但两者不是一一对应。
- 计数口径：
  - `optimizer_updates`：成功执行的 optimizer 更新数（累计）；
  - `amp_skipped_updates`：被 GradScaler 跳过的更新数（累计）；
  - `step_attempts`：到达 optimizer step 的 batch 数（累计）；
  - `epoch_*` 前缀为当前 epoch 的数。
- FP32：
  - `amp_skipped_updates = 0`；
  - `amp_scale = null`；
  - `amp_enabled = false`；
  - 不产生虚假 AMP skip。
- AMP：
  - `amp_scale` 记录 epoch 结束时的 `GradScaler.get_scale()`。
- Resume：三个累计计数和累计峰值写入 checkpoint 的 `monitor_state`，
  恢复后继续累加。

### 3.4 完整训练配置快照

实现位置：`scripts/train.py` + `training/monitor.py`。

- 保存位置：
  - 新训练：`output_dir/config_snapshot.json`；
  - Resume：`output_dir/config_snapshot_resume_epoch_XXXX.json`。
- 内容来自最终解析后的 `TrainConfig` dataclass，而不是原始 YAML 文本。
- 覆盖来源优先级：

```text
--dataset-root  >  ARCFACE_DATASET_ROOT  >  YAML data.dataset_root
--device        >  YAML training.device
```

- `config` 字段包含：
  - 模型与分类头配置；
  - 数据集路径与 DataLoader 配置；
  - batch size、epochs；
  - optimizer、learning rate；
  - scheduler；
  - Warmup；
  - AMP；
  - gradient clipping；
  - seed、device；
  - 日志和 checkpoint 相关配置。
- `effective` 字段记录运行时才确定的值：
  - 实际 device；
  - `model.num_classes`（YAML 为 null 时取数据集类别数）；
  - Cosine `T_max`（null 时取 epochs）；
  - `pin_memory`（null 时按 CUDA 可用性解析）；
  - 分类头实际生效的 `scale` / `margin`：
    - ArcFace 默认 `scale=64.0`、`margin=0.5`；
    - Norm-Softmax 默认 `scale=64.0`、`margin=null`；
    - Softmax 两者均为 `null`；
    - YAML 显式指定时记录显式值；
  - epochs、optimizer、scheduler、Warmup、AMP、batch size 等最终值。
- `dataset` 字段记录：
  - 数据集根目录；
  - manifest；
  - `dataset_type`；
  - 样本数、类别数；
  - mapping SHA-256；
  - 图像尺寸与通道数。
- 敏感信息：
  - 递归遮蔽键名包含 `password`、`token`、`secret`、`api_key`、
    `access_key`、`credential` 等片段的值；
  - 当前 `TrainConfig` 本身不含密码/Token 字段。
- 冲突处理：
  - 相同内容重复写入是幂等的；
  - 内容不同时写入带序号的文件（如 `config_snapshot_002.json`），
    不覆盖历史，也不阻塞 Resume。

---

## 4. 指标定义、统计时机与统计口径

| 字段 | 定义 | 统计时机 | 范围 | 单位 |
|---|---|---|---|---|
| `epoch_peak_memory_allocated_mib` | 本 epoch allocated 峰值 | epoch 结束 | 当前 epoch | MiB |
| `epoch_peak_memory_reserved_mib` | 本 epoch reserved 峰值 | epoch 结束 | 当前 epoch | MiB |
| `peak_memory_allocated_mib` | allocated 全程最大值 | 每个 epoch 结束更新 | 全程 + Resume 恢复值 | MiB |
| `peak_memory_reserved_mib` | reserved 全程最大值 | 每个 epoch 结束更新 | 全程 + Resume 恢复值 | MiB |
| `gradient_norm_mean` | 裁剪前 L2 范数均值 | backward 后、clip 前 | 当前 epoch | L2 |
| `gradient_norm_max` | 裁剪前 L2 范数最大值 | backward 后、clip 前 | 当前 epoch | L2 |
| `gradient_norm_after_clip_mean` | 裁剪后 L2 范数均值 | clip 后 | 当前 epoch | L2 |
| `gradient_norm_after_clip_max` | 裁剪后 L2 范数最大值 | clip 后 | 当前 epoch | L2 |
| `gradient_norm_nonfinite_count` | inf / NaN batch 数 | backward 后 | 当前 epoch | 个 |
| `epoch_step_attempts` | 到达 step 的 batch 数 | optimizer step 后 | 当前 epoch | 次 |
| `step_attempts` | 到达 step 的 batch 数 | optimizer step 后 | 全程 + Resume | 次 |
| `epoch_optimizer_updates` | 成功更新数 | optimizer step 后 | 当前 epoch | 次 |
| `optimizer_updates` | 成功更新数 | optimizer step 后 | 全程 + Resume | 次 |
| `epoch_amp_skipped_updates` | AMP 跳过数 | scaler.step 后 | 当前 epoch | 次 |
| `amp_skipped_updates` | AMP 跳过数 | scaler.step 后 | 全程 + Resume | 次 |
| `amp_scale` | GradScaler scale | epoch 结束 | 当前 epoch | 数值 |
| `amp_enabled` | 是否启用 AMP | epoch 结束 | 当前 epoch | bool |

说明：

- `optimizer_updates` 不等于 batch 数；被 GradScaler 跳过的 batch
  只增加 `step_attempts` 和 `amp_skipped_updates`。
- FP32 下 `optimizer_updates == step_attempts`，`amp_skipped_updates == 0`。
- CSV 仍保持六个原有字段，新增指标写入 `runtime_metrics.json`，
  避免破坏既有 CSV 表头和 checkpoint `epoch_stats` 兼容性。

---

## 5. AMP skip 判定方法与测试依据

### 5.1 为什么不用 scale 变化次数

`GradScaler` 的 scale 会在两种情况下变化：

1. 检测到 inf / NaN：scale 乘以 `backoff_factor`，本次 update 被跳过；
2. 连续 `growth_interval` 次没有 inf / NaN：scale 乘以 `growth_factor`，
   本次 update 正常执行。

因此 scale 下降次数可能少于 skip 次数（一次下降对应一次 skip），
而 scale 上升次数与 skip 无关。不能用 scale 变化次数计数。

### 5.2 实际判定

`GradScaler.step()` 内部根据
`optimizer_state["found_inf_per_device"]` 的求和结果决定是否调用
`optimizer.step()`。本实现直接读取同一标志：

```python
state = scaler._per_optimizer_states[id(optimizer)]
found = state["found_inf_per_device"]
skipped = any(float(value.item()) > 0.0 for value in found.values())
```

调用顺序必须是：

```text
scaler.scale(loss).backward()
scaler.step(optimizer)
amp_step_skipped(scaler, optimizer)   # 读取 found_inf
scaler.update()                       # 清空 per-optimizer 状态
```

### 5.3 测试依据

`tests/test_training_monitor.py`：

- `test_finite_step_is_not_skipped`：正常 AMP step，scale 不变，不计 skip；
- `test_overflow_step_is_skipped_without_parameter_change`：
  梯度置为 inf，`scaler.step()` 跳过，参数不变，helper 返回 true，
  scale 从 8 降到 4；
- `test_scale_growth_is_not_counted_as_a_skip`：
  `growth_interval=1` 时 scale 从 8 升到 16，helper 仍返回 false；
- `test_amp_norm_is_measured_after_unscale`：
  验证 unscale 后梯度范数是缩放前真实范数；
- `TrainerMonitorTest`：验证 resume 后累计计数不被清零。

---

## 6. 配置快照样例与覆盖优先级

### 6.1 覆盖优先级

```text
dataset root:  --dataset-root  >  ARCFACE_DATASET_ROOT  >  YAML
device:        --device        >  YAML training.device
其他字段:       YAML 解析后的值 + dataclass 默认值
```

### 6.2 样例结构

```json
{
  "format_version": 1,
  "resume": false,
  "checkpoint_epoch": null,
  "dataset_root_source": "cli",
  "config": {
    "data": {
      "dataset_type": "recordio",
      "dataset_root": "<effective root>",
      "batch_size": 64,
      "num_workers": 0,
      "pin_memory": null,
      "drop_last": true
    },
    "model": {
      "num_classes": null,
      "head_type": "arcface",
      "embedding_dim": 512,
      "scale": null,
      "margin": null
    },
    "training": {
      "epochs": 3,
      "optimizer": "sgd",
      "learning_rate": 0.05,
      "scheduler": "cosine",
      "warmup": "steps",
      "warmup_steps": 500,
      "use_amp": true,
      "gradient_clip_norm": null
    }
  },
  "effective": {
    "dataset_root_source": "cli",
    "device": "cuda:0",
    "epochs": 3,
    "optimizer": "sgd",
    "learning_rate": 0.05,
    "scheduler": "cosine",
    "scheduler_t_max": 3,
    "warmup": "steps",
    "warmup_steps": 500,
    "use_amp": true,
    "batch_size": 64,
    "pin_memory": true,
    "head_type": "arcface",
    "embedding_dim": 512,
    "model_num_classes": 10572,
    "scale": 64.0,
    "margin": 0.5
  },
  "dataset": {
    "root": "<effective root>",
    "manifest": null,
    "dataset_type": "recordio",
    "num_samples": 494414,
    "num_classes": 10572,
    "mapping_sha256": "<sha256>",
    "image_size": 112,
    "num_channels": 3
  }
}
```

Resume 快照使用：

```text
config_snapshot_resume_epoch_0001.json
```

其中 `resume=true`，`checkpoint_epoch` 为恢复时的已完成 epoch，
`config` 为本次 Resume 实际使用的配置，原 `config_snapshot.json` 保留。

---

## 7. Checkpoint / Resume 兼容性

### 7.1 新增字段

`save_checkpoint()` 新增可选参数 `monitor`，payload 新增：

```python
"monitor_state": {
    "optimizer_updates": int,
    "amp_skipped_updates": int,
    "step_attempts": int,
    "global_peak_memory_allocated_mib": float | None,
    "global_peak_memory_reserved_mib": float | None,
}
```

- `CHECKPOINT_FORMAT_VERSION` 仍为 `2`，没有升级版本号；
- `_REQUIRED_KEYS` 没有加入 `monitor_state`，旧 checkpoint 可继续加载；
- 旧 checkpoint 缺少 `monitor_state` 时：
  - `load_checkpoint` 不报错；
  - `Trainer.resume` 调用 `monitor.load_state_dict(None)`，计数从 0 开始；
  - 这是明确兼容行为，不伪造历史累计值。
- Stage A2-R1 计数一致性：
  - 明确提供 `step_attempts` 时，必须满足
    `optimizer_updates + amp_skipped_updates == step_attempts`；
  - 小于或大于都拒绝；
  - 旧格式缺少 `step_attempts` 时，继续按前两者之和推导，保持兼容。
- `restore_checkpoint()` 新增可选参数 `monitor`；直接调用时如果
  `monitor_state` 非法会抛 `CheckpointError`。

### 7.2 校验顺序

```text
load_checkpoint
  -> validate_checkpoint
  -> Trainer.resume:
       - Warmup 状态校验（Stage A1）
       - monitor 状态校验
  -> restore_checkpoint:
       - model
       - optimizer
       - scheduler
       - scaler
       - warmup
       - monitor
       - RNG
```

非法 `monitor_state` 在模型/优化器恢复前被拒绝。

### 7.3 统计连续性

- `optimizer_updates`、`amp_skipped_updates`、`step_attempts` 写入 checkpoint；
- Resume 后继续累加；
- `runtime_metrics.json` 在 Resume 时调用 `reconcile(checkpoint_epoch)`，
  删除 checkpoint 尚未完成的 epoch 记录，避免中断后残留超前行；
- 当前 epoch 的 metrics 行在 checkpoint 保存前写入；如果 checkpoint
  保存失败，下次 Resume 会按 checkpoint epoch 删除该超前行。

### 7.4 配置快照与 Resume

- 原始训练快照 `config_snapshot.json` 不被 Resume 覆盖；
- 本次 Resume 使用 `config_snapshot_resume_epoch_XXXX.json`；
- 内容不同时使用带序号的文件，不阻塞 Resume；
- Resume 的配置兼容规则仍由 `validate_checkpoint` 负责，没有因为快照写入
  而放宽或收紧。

---

## 8. 专项测试结果

### 8.1 监控专项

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

覆盖点：

- 无梯度、正常梯度、非有限梯度；
- AMP unscale 后统计；
- 监控不改变参数更新结果；
- CPU 显存字段为 `null`；
- 请求 CUDA 但 CUDA 不可用时不报错；
- AMP 正常更新 / 溢出跳过 / scale 增长不误计；
- AMP 内部状态缺失、optimizer 状态缺失、`found_inf` 缺失或结构异常时
  抛出 `MonitorError`；
- 累计计数 state roundtrip 与总量一致性；
- `optimizer_updates + amp_skipped_updates == step_attempts` 的正例、
  小于、大于和旧格式兼容；
- Resume 后累计计数连续；
- 旧 checkpoint 缺少 `monitor_state`；
- 非法 monitor state 在 restore 前拒绝；
- 配置快照最终值、Resume 文件名、敏感键遮蔽、冲突序号；
- ArcFace / Norm-Softmax / Softmax 的 `effective.scale` / `margin`。

### 8.2 训练入口专项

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

覆盖点：

- CLI `--dataset-root` 覆盖写入快照；
- `ARCFACE_DATASET_ROOT` 覆盖写入快照；
- `--device` 覆盖写入 `effective.device`；
- Resume 写入独立的 `config_snapshot_resume_epoch_0001.json`；
- 原 `config_snapshot.json` 保留。

### 8.3 训练相关回归

命令（合并执行）：

```bash
A:/Miniconda3/envs/arcface-a/python.exe -m unittest \
  tests.test_training_monitor \
  tests.test_train_script \
  tests.test_training_trainer \
  tests.test_training_checkpoint \
  tests.test_training_warmup \
  tests.test_training_optim \
  tests.test_training_logger \
  tests.test_training_config
```

结果：

```text
Ran 144 tests
OK (skipped=2)
```

| 项 | 数量 |
|---|---:|
| testsRun | 144 |
| Passed | 142 |
| Failed | 0 |
| Skipped | 2（CUDA 显存测试、CUDA AMP smoke） |

---

## 9. 完整测试结果

命令：

```bash
ARCFACE_DATASET_ROOT="<USER_HOME>\Desktop\机器学习\faces_webface_112x112" \
  A:/Miniconda3/envs/arcface-a/python.exe -m unittest discover -s tests -t .
```

日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-full-tests-standard.log
```

`unittest` 输出：

```text
Ran 434 tests in 109.584s
OK (skipped=4)
```

详细 passed / skipped 计数来自同一套件的 instrumented run：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-full-tests.log
```

统计口径：

| 项 | 数量 |
|---|---:|
| Collected / discovered | **435** |
| testsRun | **434** |
| Passed | **431** |
| Failed | **0** |
| Errors | **0** |
| Skipped（进入 testsRun 的） | **3** |
| Class-level skip（不进入 testsRun） | **1** |
| Skipped 总数 | **4** |

说明：`unittest` 的 `testsRun` 不包含 `setUpClass` 级别的 skip，但
`skipped` 计数包含它，因此 `435 = 431 passed + 3 test-level skipped
+ 1 class-level skip`，而 `testsRun = 434`。

Skip 明细：

1. `tests.test_evaluation.DeviceToleranceTest.test_cpu_cuda_embeddings_agree`
   — A 机无 CUDA；
2. `tests.test_training_monitor.MonitorStateTest.test_cuda_peak_memory_is_recorded`
   — A 机无 CUDA（本阶段新增，未在 A 机执行）；
3. `tests.test_training_trainer.TrainerTest.test_cuda_amp_smoke`
   — A 机无 CUDA；
4. `tests.test_training_real.DirectoryFactoryRealTest`（`setUpClass`）
   — A 机没有真实目录版数据集，需要
   `ARCFACE_DATASET_DIRECTORY_ROOT` / `ARCFACE_DATASET_DIRECTORY_MANIFEST`。

未把跳过的 CUDA 测试报告为通过。

---

## 10. Git 状态与未提交文件

```text
分支: main
HEAD: b01a0ea0aeede3649cbfb8f228e6ab88e3624c0d
git diff --check: exit 0
```

### 10.1 本阶段新增

```text
?? training/monitor.py
?? tests/test_training_monitor.py
?? docs/reports/stage-a2-training-monitoring-report.md
?? docs/reports/stage-a2-r1-review-fix-report.md
```

### 10.2 本阶段修改

```text
M training/trainer.py
M training/checkpoint.py
M training/__init__.py
M scripts/train.py
M tests/test_train_script.py
M docs/training-core.md
```

### 10.3 工作区中保留的原有未提交文件

```text
M configs/train.yaml
M docs/training-data-integration.md
M tests/test_training_config.py
M tests/test_training_warmup.py
M training/optim.py
?? configs/train.gpu.yaml
?? docs/experiments/stage-1-config-audit-report.md
?? docs/reports/stage-a1-r1-review-fix-report.md
?? docs/reports/stage-a1-warmup-resume-fix-report.md
?? docs/reports/training-configuration-review.md
?? docs/reports/training-path-config-implementation-report.md
?? tests/test_training_path_config.py
```

保护文件检查为空（无修改）：

```text
models/
deploy/local/
docker-compose.override.yml
data_pipeline/dataset.py
data_pipeline/manifest.py
data_pipeline/preprocessing.py
tests/test_data_pipeline.py
```

本阶段交付时未执行 commit、push、merge；后续按用户指示完成本地提交，
push 因当前环境无法访问 GitHub 而失败，详见
`docs/reports/stage-a2-r1-review-fix-report.md` 第 9 节。

---

## 11. 尚存问题与限制

### 11.1 已实现

- Peak VRAM：allocated / reserved，epoch 与全程两种口径，CPU 安全；
- Gradient Norm：裁剪前 / 裁剪后，AMP unscale 后统计，无梯度与非有限值处理；
- AMP skipped updates：基于 GradScaler inf 标志，区分成功更新与跳过；
- AMP 状态缺失或异常时抛出 `MonitorError`，不静默返回 `False`；
- 完整配置快照：新训练 / Resume 分离，CLI / env / YAML 覆盖，敏感键遮蔽；
- `effective` 记录分类头实际生效的 `scale` / `margin`；
- Checkpoint / Resume：`monitor_state` 可选字段，累计统计可恢复，
  且严格校验 `optimizer_updates + amp_skipped_updates == step_attempts`；
- 监控默认关闭；只有显式传入 `TrainingMonitor` 才产生额外统计。

### 11.2 已测试

- CPU 显存字段为 `null`；
- 正常梯度、无梯度、inf / NaN；
- AMP unscale 后范数；
- 梯度裁剪前后统计；
- 监控不改变最终参数；
- AMP 正常更新、溢出跳过、scale 增长不误计；
- AMP 内部状态缺失 / optimizer 状态缺失 / `found_inf` 缺失或异常时抛错；
- FP32 不产生虚假 skip；
- Resume 累计计数连续；
- 计数总量一致性：相等通过，小于 / 大于拒绝，旧格式兼容；
- 旧 checkpoint 缺少 `monitor_state`；
- 配置快照的 CLI / env / Resume / 敏感键 / 冲突序号；
- ArcFace 默认与显式 `scale` / `margin`、Norm-Softmax、Softmax；
- 训练入口、Checkpoint、Warmup、Optimizer、Logger、Config 回归。

### 11.3 未测试（A 机无 CUDA）

- `test_cuda_peak_memory_is_recorded`：CUDA 峰值显存实际记录；
- `test_cuda_amp_smoke`：Trainer CUDA AMP 路径；
- `DeviceToleranceTest.test_cpu_cuda_embeddings_agree`。

AMP skip 逻辑已用 CPU 上的 `GradScaler(enabled=True)` 直接验证，
但没有在 A 机执行 Trainer 的 CUDA AMP 训练循环；需要在 B 机补跑。

### 11.4 已知限制

1. `amp_step_skipped` 依赖 `GradScaler._per_optimizer_states` 内部结构；
   PyTorch 升级后需要重新运行 AMP 专项测试。当前环境为
   `torch 2.15.0+cpu`。
2. Peak VRAM 是训练窗口内的统计；checkpoint 保存等训练区间外的临时分配
   不计入。Resume 后恢复的是上次保存的累计最大值，不是跨进程精确峰值。
3. `runtime_metrics.json` 按 `output_dir` 累积；Resume 会按 checkpoint
   epoch 删除超前行。若在同一 `output_dir` 重新开始一个新训练，建议使用
   新的输出目录，避免与旧 metrics 历史混用。
4. CSV 表头保持六列不变；新增监控指标在 `runtime_metrics.json`，
   不在 CSV 中。
5. 本阶段未执行任何正式训练或长时间 GPU 训练，性能开销未在真实
   WebFace 规模上测量。
6. `amp_step_skipped` 在内部状态不可用时按设计抛出 `MonitorError` 并中止
   训练，而不是把未知状态当作“未跳过”；这是数据完整性优先的选择。
7. 未进入 Stage A3。

---

## 12. 结论

Stage A2 完成：

- 四项监控能力均已实现；
- 监控关闭时训练路径与原来一致；
- 监控开启时通过测试确认最终参数更新不受影响；
- AMP skip 不使用 scale 变化次数推断，并有溢出/增长/正常三类测试；
- 配置快照保存最终生效值，新训练与 Resume 分离；
- Checkpoint 格式版本仍为 2，旧 checkpoint 可加载；
- 专项测试与完整回归通过，CUDA 测试按项目规范跳过并明确说明。

本阶段停止，等待成员 A 审查；未进入 Stage A3。

---

## 13. Stage A2-R1 审查修复摘要

本节记录成员 A 审查后、在本报告基础上追加的修复。

### 13.1 AMP skip 严格失败

- `amp_step_skipped()` 不再在内部状态缺失时返回 `False`；
- AMP 未启用、`_per_optimizer_states` 缺失、optimizer 状态缺失、
  `found_inf_per_device` 缺失或结构异常、标志非有限或为负时，
  抛出 `MonitorError`；
- 只有明确读到全部标志为 0 才返回 `False`，任一标志 > 0 返回 `True`。

### 13.2 monitor_state 计数一致性

- 明确提供 `step_attempts` 时，强制：
  `optimizer_updates + amp_skipped_updates == step_attempts`；
- 小于或大于都拒绝；
- 缺少 `step_attempts` 的旧格式继续按前两者之和推导；
- 非负整数检查保持不变。

### 13.3 配置快照分类头参数

- `effective` 新增 `scale` / `margin`；
- 优先读取实际构建的模型对象；
- 未传入模型时按配置头型回退：
  - ArcFace：`scale=64.0`、`margin=0.5`；
  - Norm-Softmax：`scale=64.0`、`margin=null`；
  - Softmax：`scale=null`、`margin=null`；
- 显式配置值优先于默认值；
- 未修改模型默认参数或模型结构。

### 13.4 R1 测试结果

| 命令 | 结果 |
|---|---|
| `tests.test_training_monitor` | 34 tests, 33 passed, 1 skipped |
| `tests.test_train_script` | 3 tests, 3 passed |
| 完整套件 | 435 discovered / 434 testsRun / 431 passed / 0 failed / 0 errors / 4 skipped |

完整套件日志：

```text
<USER_HOME>\AppData\Local\Temp\stage-a2-r1-full-tests.log
```

`git diff --check`：exit 0。正式训练未执行；本地提交见 A2-R1 报告第 9 节。
