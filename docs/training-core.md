# 训练核心（阶段 3.2.2）

本文档说明 YAML 训练配置、优化器/调度器、训练循环、Checkpoint 与训练入口。
本阶段只做训练，不包含 LFW / CFP-FP / AgeDB-30 验证、TAR@FAR 或实验分析。

---

## 1. 入口

```bash
python scripts/train.py --config configs/train.yaml
python scripts/train.py --config configs/train.yaml --resume runs/train/checkpoints/last.pt
python scripts/train.py --config configs/train.yaml --device cpu
```

- 从项目根目录运行；
- 导入 `scripts/train.py` 不会启动训练，只有 `main()` / `__main__` 会；
- `--device` 覆盖 YAML 的 `training.device`；
- `--resume` 恢复 checkpoint，并从保存 epoch 的下一个 epoch 继续。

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
