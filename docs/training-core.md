# 训练核心（阶段 3.2.2）

本文档说明 YAML 训练配置、优化器/调度器、训练循环、Checkpoint 与训练入口。
本阶段只做训练，不包含 LFW / CFP-FP / AgeDB-30 验证、TAR@FAR 或实验分析。

---

## 1. 入口

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train.yaml --resume runs/train/checkpoints/last.pt
python scripts/train.py --config configs/train.yaml --device cpu
python scripts/train.py --config configs/train.yaml --dataset-root "<absolute data root>" --device cpu
```

- 从项目根目录运行；
- 导入 `scripts/train.py` 不会启动训练，只有 `main()` / `__main__` 会；
- `--device` 覆盖 YAML 的 `training.device`；
- `--resume` 恢复 checkpoint，并从保存 epoch 的下一个 epoch 继续；
- `--dataset-root` 覆盖数据集根目录，优先级最高。

### 1.1 数据集路径优先级

```text
--dataset-root
    > ARCFACE_DATASET_ROOT
    > YAML data.dataset_root
```

- `--dataset-root` 必须使用绝对路径；
- `ARCFACE_DATASET_ROOT` 必须使用绝对路径，空值或未设置时回退 YAML；
- YAML 相对路径仍以 YAML 文件所在目录为基准；
- 公共 `configs/train.yaml` 只保留相对占位路径，不写入个人机器路径；
- 入口会记录最终使用的数据集根目录及来源（`cli` / `env` / `yaml`）。

### 1.2 CPU / GPU Profile

```powershell
# CPU（成员 A）
$env:ARCFACE_DATASET_ROOT="<faces_webface_112x112 绝对路径>"
python scripts/train.py --config configs/train.yaml --device cpu

# GPU（成员 B）
$env:ARCFACE_DATASET_ROOT="<faces_webface_112x112 绝对路径>"
python scripts/train.py --config configs/train.gpu.yaml --device cuda
```

`configs/train.yaml` 是可移植默认配置；`configs/train.gpu.yaml` 是 B 机临时 GPU
Profile（bs=64、AMP、`num_workers=4`、Cosine）。GPU Profile 中的 `num_workers`
和 `lr=0.1` 仍需在 B 机复测/收敛验证，不代表最终正式参数。

---

## 2. 配置字段

`configs/train.yaml` 的 `training` section：

| 字段 | 默认值 | 说明 |
|---|---|---|
| `epochs` | 10 | 总 epoch 数（>=1） |
| `optimizer` | `sgd` | `sgd` / `adamw` |
| `learning_rate` | 0.1 | >0 |
| `momentum` | 0.9 | SGD 使用，[0,1] |
| `weight_decay` | 5e-4 | >=0 |
| `scheduler` | `step` | `step` / `multistep` / `cosine` |
| `step_size` | 5 | StepLR |
| `gamma` | 0.1 | StepLR / MultiStepLR，>0 |
| `milestones` | `[5, 10]` | MultiStepLR，严格递增正整数 |
| `t_max` | null | CosineAnnealingLR；null 时使用 `epochs` |
| `eta_min` | 0.0 | CosineAnnealingLR |
| `log_interval` | 10 | 每多少个 global step 输出一条控制台日志 |
| `checkpoint_interval` | 1 | 每多少个 epoch 保存周期性 checkpoint |
| `output_dir` | `runs/train` | 相对 YAML 文件目录解析 |
| `device` | `auto` | `auto` / `cpu` / `cuda` / `cuda:<index>` |
| `use_amp` | false | 仅 CUDA 允许 |
| `gradient_clip_norm` | null | null 或正数 |

`model` section 同时扩展为：

```yaml
model:
  num_classes: null       # null -> DatasetInfo.num_classes
  head_type: arcface      # softmax | norm_softmax | arcface
  embedding_dim: 512
  scale: null             # null -> head default
  margin: null            # null -> head default
```

未知字段、未知优化器/调度器、非法设备、CPU 上启用 AMP、非法 milestones 都会
在配置加载或构建阶段明确报错。配置对象保持 frozen dataclass。

---

## 3. 优化器与调度器

`training/optim.py`：

- `build_optimizer(model, config)`：
  - SGD：`lr/momentum/weight_decay`；
  - AdamW：`lr/weight_decay`；
  - 构建后校验 `optimizer` 参数集合与模型全部 `requires_grad=True` 参数完全一致，
    不允许遗漏参数。
- `build_scheduler(optimizer, config)`：
  - `StepLR`、`MultiStepLR`、`CosineAnnealingLR`；
  - scheduler 与 optimizer 绑定；
  - 训练循环在每个 epoch 完成后调用一次 `scheduler.step()`；
  - resume 时先构建 scheduler，再 `load_state_dict`，不会重新初始化后覆盖状态。

---

## 4. 训练循环

`training/trainer.py` 的 `Trainer`：

1. `model.train()`；
2. 每个 batch：`images/labels -> device`；
3. `optimizer.zero_grad(set_to_none=True)`；
4. `logits = model(images, labels)`；
5. `loss = CrossEntropyLoss(logits, labels)`；
6. `loss.backward()` / `optimizer.step()`（AMP 时使用 GradScaler）；
7. 累计按样本数加权的 loss、`global_step`、`samples_seen`；
8. epoch 结束后计算 `average_loss`（`sum(batch_loss * batch_size) / samples`）；
9. 记录学习率、耗时，写 CSV；
10. `scheduler.step()`；
11. 保存 `last.pt` 与周期性 checkpoint。

统计字段：

```
epoch
global_step
average_loss
learning_rate
samples_seen
epoch_duration_seconds
```

---

## 5. Checkpoint

`training/checkpoint.py` 使用 `format_version=2`，包含：

- `epoch`（已完成 epoch，1-based）
- `global_step`
- `samples_seen`
- `model_state_dict`
- `optimizer_state_dict`
- `scheduler_state_dict`
- `epoch_stats`（该 epoch 的统计快照）
- `model_config`（head_type / num_classes / embedding_dim / scale / margin）
- `training_config` 快照
- `class_to_idx` 与 `mapping_sha256`
- Python / NumPy / PyTorch CPU / CUDA RNG 状态
- `grad_scaler_state`（AMP 启用时）
- `warmup_state`（启用 Warmup 时）
- `monitor_state`（阶段 A2：累计 optimizer update / AMP skip / 峰值显存；旧 checkpoint 缺失时按 0 处理）
  - `optimizer_updates + amp_skipped_updates` 必须等于 `step_attempts`；
  - 旧格式缺少 `step_attempts` 时按前两者之和推导。

保存：

- 临时文件 + `fsync` + `os.replace`，失败不破坏旧 checkpoint；
- 每个 epoch 保存 `last.pt`；
- 按 `checkpoint_interval` 保存 `checkpoint_epoch_XXXX.pt`；
- **先保存 checkpoint，成功后才写 CSV**；checkpoint 失败时当前 epoch 不写日志。

恢复：

- `torch.load(..., weights_only=True)`（旧版 PyTorch 不支持该参数时才回退）；
- 严格校验 `format_version`、必需字段、类别映射 SHA-256、`class_to_idx`、
  `model_config`、`training_config` 中的 optimizer/scheduler/AMP 等受保护字段；
- 只支持 `format_version=2`；version 1 旧格式明确拒绝，不补造缺失的
  `epoch_stats`，也不覆盖或删除旧 checkpoint；
- `epochs` 只允许保持不变或增加；减少训练总轮数直接拒绝；
  `log_interval`、`checkpoint_interval`、`output_dir` 允许修改并记录日志；
- CosineAnnealingLR 校验有效 `T_max`（显式 `t_max`，否则 `epochs`），不一致拒绝；
- 恢复 model / optimizer / scheduler / GradScaler / RNG；
- 从 `checkpoint["epoch"] + 1` 继续；
- 不恢复 epoch 内部 sampler 位置（本阶段只保证 epoch 边界恢复）。
- 恢复时以 checkpoint 的 `epoch_stats` 对账 CSV：删除超前记录，补齐缺失记录，
  已存在记录必须与 checkpoint 统计一致；操作幂等。

---

## 6. 日志

`training/logger.py` 使用标准库 CSV，追加写入：

```
runs/train/train_log.csv
```

表头：

```
epoch,global_step,average_loss,learning_rate,samples_seen,epoch_duration_seconds
```

恢复训练时继续追加，不覆盖已有行。控制台使用标准 `logging`，默认每
`log_interval` 个 global step 输出一次，epoch 结束输出汇总。

### 6.1 运行时监控（阶段 A2）

CSV 保持六个字段不变，更丰富的指标写入：

```
runs/train/runtime_metrics.json
```

每个 epoch 一条记录，主要字段：

- 显存（单位 **MiB**）：
  - `epoch_peak_memory_allocated_mib` / `epoch_peak_memory_reserved_mib`：本 epoch 训练区间峰值；
  - `peak_memory_allocated_mib` / `peak_memory_reserved_mib`：本次训练（含 Resume 前已恢复值）的累计最大值；
  - CPU 训练时为 `null`；CUDA 每个 epoch 开始时重置峰值统计，但累计峰值单独保存，不会丢失。
- 梯度范数：
  - `gradient_norm_mean` / `gradient_norm_max`：梯度裁剪前的 L2 范数；
  - `gradient_norm_after_clip_mean` / `gradient_norm_after_clip_max`：启用裁剪时裁剪后的 L2 范数；
  - `gradient_norm_nonfinite_count`：出现 inf / NaN 的 batch 数；
  - AMP 下先 `GradScaler.unscale_()` 再统计，记录的是真实梯度范数。
- 更新计数：
  - `optimizer_updates`：成功执行的 optimizer 更新数（累计）；
  - `amp_skipped_updates`：GradScaler 因 inf / NaN 跳过的更新数（累计）；
  - `step_attempts`：到达 optimizer step 的 batch 数（累计）；
  - `amp_scale`：epoch 结束时的 GradScaler scale；FP32 为 `null`；
  - `epoch_*` 前缀为当前 epoch 的数，无前缀为累计数。

AMP skip 判定读取 `GradScaler` 内部用于决定是否调用 `optimizer.step()` 的
`found_inf_per_device` 标志，而不是用 scale 下降次数推断；scale 正常增长不会
被计为 skip。AMP 已启用但内部状态缺失、结构异常或标志读取失败时，
`amp_step_skipped()` 抛出 `MonitorError`，不会静默返回 `False`。该字段依赖
PyTorch 内部结构，升级 PyTorch 时需重新运行专项测试。

### 6.2 配置快照（阶段 A2）

启动训练时写入最终生效配置：

```
runs/train/config_snapshot.json                         # 新训练
runs/train/config_snapshot_resume_epoch_XXXX.json       # Resume
```

- 内容来自解析后的 dataclass 配置，已包含 YAML 默认值、`--dataset-root` /
  `ARCFACE_DATASET_ROOT` 数据根覆盖、`--device` 覆盖；
- `effective` 字段补充运行时才确定的值，例如实际 device、`model.num_classes`、
  Cosine `T_max`、`pin_memory`、分类头实际生效的 `scale` / `margin`；
- `dataset` 记录根目录、manifest、样本数、类别数、mapping SHA-256；
- Resume 使用独立文件名，原训练快照保持不变；
- 相同内容重复写入是幂等的；内容不同时写入带序号的文件（如
  `config_snapshot_002.json`），不覆盖历史、不阻塞 Resume；
- 自动遮蔽形如 password / token / secret / api_key 的敏感键。

---

## 7. 设备与 AMP

- `auto`：CUDA 可用则使用 `cuda:<current>`，否则 `cpu`；
- 显式 `cuda` 但不可用：报错，不静默回退；
- `use_amp=true` 只在 CUDA 下允许；CPU 明确报错；
- AMP 使用 `torch.autocast(device_type="cuda", dtype=torch.float16)` 和
  `torch.amp.GradScaler("cuda", enabled=True)`；
- 不做 CPU 混合精度。

---

## 8. 非目标

- 不实现验证集评估、LFW 十折、TAR@FAR、CFP-FP/AgeDB-30；
- 不实现实验对比、可视化、Demo；
- 不修改 `models/` 或 Stage 2 冻结接口；
- 不重新分配类别 ID；
- 不新增第三方依赖。
