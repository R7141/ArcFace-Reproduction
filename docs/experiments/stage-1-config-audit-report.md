# Stage 1-A 训练配置与实验基础设施只读审查

| 项 | 值 |
|---|---|
| 审查日期 | 2026-12-04 |
| 审查人 | 成员 A |
| 分支 | `main` |
| HEAD | `362806a92f758d6206e53c91b2c17415321bee33` |
| 审查性质 | 只读；未修改代码、配置、测试或数据 |
| 报告文件 | `docs/experiments/stage-1-config-audit-report.md` |

---

## 1. 当前 Git 状态

```text
分支: main
HEAD: 362806a
git diff --check: exit 0
```

当前未提交变更（均为本次审查前已有的工作区内容）：

```text
M  configs/train.yaml
M  docs/training-core.md
M  docs/training-data-integration.md
M  scripts/train.py
M  tests/test_train_script.py
M  tests/test_training_config.py
?? configs/train.gpu.yaml
?? docs/reports/training-configuration-review.md
?? docs/reports/training-path-config-implementation-report.md
?? tests/test_training_path_config.py
```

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

`data/` 下没有原始数据；本次未 commit、push 或 merge。

---

## 2. 配置加载与参数传递审查

### 2.1 GPU Profile 加载结果

实际执行 `load_train_config("configs/train.gpu.yaml")`：

| 参数 | 实际加载值 |
|---|---|
| `data.batch_size` | 64 |
| `data.device`（`training.device`） | cuda |
| `training.use_amp` | true |
| `data.num_workers` | 4 |
| `data.pin_memory` | true |
| `data.persistent_workers` | true |
| `training.optimizer` | sgd |
| `training.learning_rate` | 0.1 |
| `training.momentum` | 0.9 |
| `training.weight_decay` | 0.0005 |
| `training.scheduler` | cosine |
| `training.t_max` | 10 |
| `training.eta_min` | 0.00001 |
| `training.gradient_clip_norm` | null |
| `training.epochs` | 10 |
| `training.log_interval` | 100 |

配置字段名与现有 `DataConfig` / `TrainingConfig` 一致，没有为了示例改变配置契约。

### 2.2 参数传递链

```text
configs/train.gpu.yaml
  -> training.config.load_train_config()
     -> DataConfig (batch_size, num_workers, pin_memory, ...)
     -> TrainingConfig (optimizer, lr, scheduler, ...)
  -> scripts/train.py
     -> build_training_dataloader(config)
     -> FaceRecognitionModel(...)
     -> build_optimizer(model, config.training)
     -> build_scheduler(optimizer, config.training)
     -> Trainer(...)
  -> Trainer.train_epoch()
     -> DataLoader batch -> images/labels
     -> model(images, labels)
     -> CrossEntropyLoss
     -> backward / optimizer.step()
```

逐项确认：

| 参数 | 生效位置 | 是否真正生效 |
|---|---|---|
| `batch_size` | `data_pipeline/factory.py::build_training_dataloader` | 是 |
| `num_workers` / `persistent_workers` / `pin_memory` | 同上 | 是（`pin_memory` 在构建时解析） |
| `device` | `scripts/train.py::resolve_device`、`Trainer` | 是 |
| `use_amp` | `Trainer` 构造与 `train_epoch` | 是；CPU 会明确拒绝 |
| `optimizer` / `lr` / `momentum` / `weight_decay` | `training/optim.py::build_optimizer` | 是 |
| `scheduler` / `t_max` / `eta_min` | `training/optim.py::build_scheduler` | 是 |
| `gradient_clip_norm` | `Trainer.train_epoch` | 是 |
| `epochs` / `log_interval` / `checkpoint_interval` | `Trainer.train` / 日志 / 保存 | 是 |

### 2.3 不同学习率实验

仅通过不同 YAML 即可配置：

```text
configs/exp/lr_0.01.yaml
configs/exp/lr_0.05.yaml
configs/exp/lr_0.1.yaml
```

不需要修改代码。但每个实验必须使用独立的 `training.output_dir`：

- Checkpoint 的 R2 校验会拒绝不同 `learning_rate` 的 Resume；
- `EpochCSVLogger` 对同一 epoch 的重复记录会报错；
- 使用相同输出目录会混用日志/检查点。

---

## 3. Warmup 审查

### 3.1 当前状态

**当前没有 Warmup 实现。**

- `TrainingConfig` 没有 `warmup_*` 字段；
- `training/optim.py::build_scheduler` 只构建 StepLR / MultiStepLR / CosineAnnealingLR；
- `training/trainer.py::train_epoch` 没有 LR warmup 逻辑；
- `training/checkpoint.py` 没有 Warmup 进度字段。

### 3.2 当前调用顺序

`scripts/train.py`：

```text
model.to(device)
build_optimizer
build_scheduler
Trainer(...)
```

`Trainer.train_epoch` 每个 batch：

```text
model.train()
optimizer.zero_grad(set_to_none=True)
forward + CrossEntropyLoss
backward
gradient clip（若配置）
optimizer.step()
global_step += 1
```

每个 epoch 结束后：

```text
计算 average_loss / learning_rate / duration / stats
logger.log_epoch
scheduler.step()   # 每 epoch 一次
保存 Checkpoint
```

### 3.3 500 Steps 线性 Warmup

需要新增/维护：

- `warmup_steps`、`warmup_start_lr`、`warmup_target_lr`；
- 每 batch 根据 `global_step` 设置 `optimizer.param_groups[0]["lr"]`；
- 需要决定是否在 warmup 期间跳过/冻结 scheduler.step；
- Resume 时需要 `global_step` 与 optimizer/scheduler 当前状态一致。

风险：

- 当前 scheduler 是每 epoch step；warmup 是每 step 更新，若同时更新 LR，可能导致 scheduler 覆盖 warmup LR 或重复更新；
- 500 steps 可能在 epoch 中结束；当前 Resumer 只保证 epoch 边界，若保存在 warmup 未结束的 epoch，必须能用 `global_step` 推导；
- 需要把 warmup 应用到 optimizer 的时机放在 forward/backward 之前或 optimizer.step 前，且要保证日志记录的是实际使用的 LR。

### 3.4 1 Epoch 线性 Warmup

需要新增/维护：

- `warmup_epochs=1`、warmup 起止 LR；
- 第一 epoch 内按 batch 线性插值，或按 epoch 设置一个较低 LR（若只做 epoch 级 warmup，则不是 step 级线性）；
- 第一 epoch 结束后进入正常 scheduler；
- epoch 边界 Resume 后能判断 warmup 是否已完成。

风险：

- 若只按 epoch 设 LR，实际不是“每 step 线性 warmup”；
- 若 epoch 内按 batch 线性，仍需 per-step LR 更新，并与 scheduler 的 epoch step 协调；
- 第一 epoch 的 checkpoint 在 warmup 后保存，epoch 边界恢复相对简单，但当前 Checkpoint 没有 Warmup 字段。

### 3.5 是否可在不改模型/数据/Checkpoint 基础结构下接入

- **模型、数据管线**：不需要改；
- **Trainer / config / optimizer**：必须改，至少增加 warmup 配置和每 step 的 LR 控制；
- **Checkpoint**：如果 warmup 进度可从 `global_step` + protected config 推导，理论上不必新增独立 key；但必须把 warmup 配置纳入 `training_config`/保护字段，并处理 Cosine T_max/Step 的暂停语义。若要保存“当前 warmup phase / last applied LR”等，则需要扩展 Checkpoint 字段/格式版本。
- 当前 Checkpoint 已保存 `global_step`、optimizer、scheduler、RNG、scaler，但没有 warmup 专属状态；不能直接区分 warmup 与 Cosine 阶段。

### 3.6 结论

- 500-step 方案更精确但需要更完整的 per-step 状态与 scheduler 协同；
- 1-epoch 方案更简单，但必须明确是“epoch 级”还是“epoch 内 step 级”；
- 当前代码必须先扩展 Trainer/config（并审查 Checkpoint 兼容性），不能仅加 YAML 字段；
- 暂不选择最终方案，等负责人决策。

---

## 4. Optimizer / Scheduler 审查

### 4.1 SGD

`training/optim.py::build_optimizer`：

- `lr=config.learning_rate`；
- `momentum=config.momentum`；
- `weight_decay=config.weight_decay`；
- 使用全部 `requires_grad=True` 参数，并校验参数 ID 覆盖；
- Resume 通过 `optimizer.load_state_dict` 恢复；R2 保护 lr/momentum/weight_decay，改变这些配置会被拒绝。

### 4.2 CosineAnnealingLR

`training/optim.py::build_scheduler`：

```python
t_max = config.t_max if config.t_max is not None else config.epochs
CosineAnnealingLR(optimizer, T_max=t_max, eta_min=config.eta_min)
```

- `T_max`/`eta_min` 正确传入；
- `Trainer.train_epoch` 在 epoch 结束后调用一次 `scheduler.step()`；
- **每 epoch 更新，不是每 batch**；
- Checkpoint 在 scheduler.step 后保存，保存 scheduler state；
- Resume `restore_checkpoint` 在 scheduler 创建后加载 state；
- R2 校验有效 T_max 和 scheduler state T_max，避免静默改变 Cosine 周期；
- 没有重复/漏 step 的代码路径；`Trainer.train` 每个 epoch 只调用一次 `train_epoch`。

### 4.3 学习率记录

`EpochCSVLogger` 的 `learning_rate` 字段记录每个 epoch 的 LR，取值为 `scheduler.step()` 之前的当前 epoch LR。每 epoch CSV 一行；每 batch 只有控制台日志（按 `log_interval`），没有 per-batch CSV。

---

## 5. Checkpoint / Resume 审查

当前 `CHECKPOINT_FORMAT_VERSION = 2`，保存：

| 项 | 保存 | 恢复 |
|---|---|---|
| model state | 是 | 是 |
| optimizer state | 是 | 是 |
| scheduler state | 是（scheduler=None 时为 None） | 是 |
| GradScaler state | AMP enabled 时保存 | 是 |
| epoch | 是 | 是，下一 epoch = epoch + 1 |
| global_step | 是 | 是 |
| samples_seen | 是 | 是 |
| Python / NumPy / Torch CPU / CUDA RNG | 是（CUDA 可用时） | 是 |
| class_to_idx / mapping SHA | 是 | 校验 |
| model_config | 是 | 校验 |
| training_config | 是 | R2 严格校验 |
| epoch_stats | 是 | 用于 CSV 对账 |

Warmup 需要额外状态：

- warmup 阶段是否完成 / 当前 warmup step；
- warmup 起始 LR、目标 LR、总 step 数；
- scheduler 在 warmup 期间是否已 step；
- 当前 optimizer LR（optimizer state 内已有，但需要与 warmup 计算一致）。

当前没有这些字段。Resume 后 Warmup **没有状态可恢复**；若以后用 `global_step` 推导，仍需把 warmup 配置纳入 protected training config，并明确 scheduler 在 warmup 期间的行为。

当前 Checkpoint 的 `training_config` 不包含 `RuntimeConfig.seed`；随机种子不在 checkpoint 中，日志也未记录。RNG 状态保存了，但 seed 本身只存在于 YAML。

---

## 6. 实验日志与可复现性审查

当前 `EpochCSVLogger.CSV_COLUMNS` 只有：

```text
epoch
global_step
average_loss
learning_rate
samples_seen
epoch_duration_seconds
```

| 指标 | 当前状态 | 说明 |
|---|---|---|
| Epoch | **已支持** | CSV |
| Global Step | **已支持** | CSV |
| Training Loss | **已支持（epoch 平均）** | CSV；per-batch 仅控制台，不结构化保存 |
| Learning Rate | **已支持（epoch 级）** | CSV；warmup 下需要确认记录实际 per-step/epoch 值 |
| Samples Seen | **已支持** | CSV 为累计值 |
| Epoch 耗时 | **已支持** | CSV |
| Samples/s | **部分支持** | 可用 samples_seen 增量 / duration 计算，但当前未记录 |
| Peak VRAM | **不支持** | 没有 `max_memory_allocated` 记录 |
| Gradient Norm | **不支持** | 没有梯度范数记录 |
| AMP Skip Updates | **不支持** | GradScaler 可能跳过 step，但 Trainer 不计数 |
| GradScaler Scale | **部分支持** | 只在 checkpoint 的 state 中，不写 CSV/日志 |
| Optimizer 配置 | **部分支持** | checkpoint `training_config` 有，CSV 没有 |
| Scheduler 配置 | **部分支持** | checkpoint `training_config` 有，CSV 没有 |
| 随机种子 | **部分支持** | YAML 有；checkpoint/CSV 不记录 |

结论：当前日志不足以独立记录一次完整实验的全部复现信息，尤其缺少 VRAM、梯度范数、AMP 跳步、GradScaler scale 和 seed/config 快照。

---

## 7. 验证集能力审查

六个验证集文件：

```python
SIX_BINS = ("lfw.bin", "agedb_30.bin", "cfp_ff.bin",
            "cfp_fp.bin", "calfw.bin", "cplfw.bin")
```

当前能力：

| 项 | 状态 |
|---|---|
| 六个 `.bin` 读取 | 已支持：`data_pipeline/verification.py::load_verification_set` |
| pair dataset | 已支持：`VerificationPairDataset`，返回 `(left,right,same)` |
| 完整性检查 | 已支持：`inspect_verification_bins` |
| 模型特征提取 | 已有 `FaceRecognitionModel.extract_features` |
| 相似度计算 | **不支持**（没有评估脚本/相似度实现） |
| 10-fold 验证 | **不支持** |
| Accuracy / 标准差 | **不支持** |
| 每 epoch 验证并关联训练 epoch | **不支持** |
| TAR@FAR / ROC / AUC | **不支持** |

现有 `docs/training-core.md` 明确写明本阶段不实现 LFW/CFP/AgeDB 验证；`docs/reports/dataset-adapter-test-report.md` 也注明只有数据读取，没有 10-fold 评估。

---

## 8. 问题清单

### P0：阻断实验

**P0-1：没有验证/评估入口**

- 位置：`data_pipeline/verification.py` 只有加载器和 `VerificationPairDataset`；`scripts/` 没有评估入口；
- 影响：无法计算六个验证集的 Accuracy/标准差、TAR@FAR、10-fold，也无法把验证结果和 epoch 对应；学习率/Warmup 实验只能看 training loss，不能判断模型质量；
- 建议：如实验验收需要验证指标，先新增独立 `scripts/evaluate_verification.py` 或等价评估模块；本阶段不实现。

**P0-2：Warmup 未实现**

- 位置：`training/config.py`、`training/trainer.py`、`training/optim.py`；
- 影响：无法开展 Warmup 策略对照实验；只能先做无 warmup 的基线；
- 建议：先决策 500-step 或 1-epoch 方案，再实现并补充 checkpoint/resume。

### P1：实验前必须解决

**P1-1：GPU bs64/AMP 完整训练尚未验证**

- `configs/train.gpu.yaml` 可加载，但 B 报告完整 AMP Epoch 是 bs32；
- `num_workers=4`、bs64 在 B 上尚未完整跑通；
- 影响：不能把 bs64 配置当作已验证的正式训练配置；
- 建议：B 机做 bs64 + AMP + nw4 的短跑/1 epoch 验证。

**P1-2：实验指标日志不足**

- 缺 peak VRAM、gradient norm、AMP skip updates、GradScaler scale、seed/config snapshot；
- 影响：无法完整复现/比较实验；
- 建议：扩展日志（可新增字段/单独 JSON）后再开始正式实验。

**P1-3：学习率改变与 Resume 的策略**

- R2 的 `validate_checkpoint` 保护 learning_rate；
- 不同 lr 实验必须使用独立 output_dir，不能复用 checkpoint；
- 影响：不是代码缺陷，但实验 runner 必须保证隔离；
- 建议：为每个实验生成独立目录/配置，记录 lr/config。

### P2：实验后解决

- per-batch CSV 指标（当前只有每 epoch 汇总和间隔控制台日志）；
- samples/s 自动计算并写入 CSV；
- peak VRAM / gradient norm 的独立监控；
- Warmup 专属 phase/step 状态；
- 多次实验的汇总脚本。

### P3：改进建议

- 将 `RuntimeConfig.seed` 写入 checkpoint/实验元数据；
- 启动时输出完整有效配置（optimizer/scheduler/seed/dataset root）；
- 记录 GradScaler 的 scale 变化和跳步计数；
- 为 Cosine 建立短程对照，验证当前 `T_max=10` 的选择；
- 保持当前 6 项基础 CSV 字段不变，额外指标用扩展列或 metadata JSON。

---

## 9. 最终结论

### 是否允许开展 GPU 配置预检？

**允许。**

- `configs/train.gpu.yaml` 能正确加载为 bs64 / cuda / AMP / nw4 / SGD / Cosine；
- 需在成员 B 的 RTX 5070 上做 bs64 + AMP + nw4 的短跑和完整 1 epoch 预检；
- A 机 CPU 不能替代 CUDA 验证。

### 是否允许开展学习率实验？

**仅允许训练损失层面的预实验，不足以作为最终学习率选择。**

- 当前能通过不同 YAML 跑 lr=0.01/0.05/0.1，并记录 epoch loss/LR；
- 但没有六个验证集的 Accuracy/TAR 评估，无法判断泛化质量；
- 应使用独立 `output_dir`，不能跨 lr Resume。

### 是否需要先实现 Warmup？

**若要做 Warmup 策略对照：是，必须先实现。**
当前没有 Warmup 配置、训练逻辑或 checkpoint 状态。若只做无 Warmup 的 lr 基线，可暂不实现。

### 是否需要先补充日志指标？

**是，建议在正式实验前补充。**
当前六字段 CSV 不足以记录 peak VRAM、梯度范数、AMP 跳步、GradScaler scale、完整配置和 seed。

### 是否需要先补充验证评估能力？

**若要得出 Accuracy / TAR@FAR / 10-fold 结论：是。**
当前只有六个 `.bin` 的读取和 pair dataset；没有评估入口、相似度、10-fold、Accuracy/标准差和 epoch 关联。

### 总体判断

- GPU 配置预检：**可以做**；
- 学习率实验：**可以短跑观察训练 loss，但暂不能作为最终实验结论**；
- Warmup 实验：**当前不具备条件**；
- 正式实验记录：**需要补日志指标**；
- 验证指标：**当前不具备评估能力，需要后续实现**。

本报告仅为只读审查，未修改代码、配置、测试、Checkpoint 或数据，也未执行训练、commit、push 或 merge。
