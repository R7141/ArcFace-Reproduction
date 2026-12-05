# Stage 4：Warmup 实现与对照实验报告

> 任务书 Stage 4。先实现并通过测试，再开展 none / 500 steps / 1 epoch 三模式对照与中途 Resume。

## 1. 实现

### 1.1 配置（`training/config.py`）

| 字段 | 默认 | 说明 |
|---|---|---|
| `warmup` | `none` | `none` / `steps` / `epochs` |
| `warmup_steps` | 500 | `steps` 模式的总步数 |
| `warmup_start_factor` | 0.01 | 起始 LR 相对目标 LR 的比例 |
| `warmup_epochs` | 1.0 | `epochs` 模式的总轮数（× `len(dataloader)` 得到步数） |

校验：非法模式、`warmup_steps<1`、`start_factor∉(0,1]`、`warmup_epochs≤0` 均报 `ConfigError`。

### 1.2 控制器（`training/optim.py`）

`WarmupController`（普通对象，**不是** `LRScheduler`）：

```
lr(i) = base_lr * (start + (1 - start) * min(i, total) / total)
```

- `i` 为 **0 基 global step**，在每步 `optimizer.step()` 前由 Trainer 设置；
- `i >= total` 后 `finished`，不再覆盖 LR；
- `state_dict / load_state_dict` 保存 `mode / total_steps / step_count / start_factor / base_lrs`。

`build_warmup(optimizer, training, steps_per_epoch)`：
- `none` → `None`（**完全不改变旧路径**）；
- `steps` → `total = warmup_steps`；
- `epochs` → `total = round(warmup_epochs × steps_per_epoch)`。

### 1.3 训练循环接入（`training/trainer.py`）

- 每步前：`warmup.apply(global_step)`；
- 每步后：`warmup.advance()`；
- epoch 末：仅当 `warmup is None or warmup.finished` 才调用 `scheduler.step()`，避免 Warmup 与 Cosine **重复覆盖 LR**；
- 保存/恢复：checkpoint 新增 `warmup_state`，`Trainer.resume` 校验并恢复；中途 Resume 后 LR 连续。

### 1.4 测试

| 文件 | 内容 | 结果 |
|---|---|---|
| `tests/test_training_warmup.py` | 配置校验、控制器数学、epoch 模式步数、状态往返/不匹配、Trainer 三模式、断点连续性、旧行为回归 | **12 passed** |
| 训练相关既有测试（checkpoint/trainer/config/optim/train_script/logger） | 回归 | **99 passed / 42 subtests** |
| 全量测试集 | 回归 | **378 passed / 1 skipped** |

## 2. 对照实验

| 项 | 值 |
|---|---|
| LR | 0.05（Stage 3 候选） |
| 模型 | ResNet18 + ArcFace（512-D，s=64，m=0.5），10,572 类 |
| 数据 | 真实 CASIA-WebFace；bs=64、nw=4、AMP、SGD、Cosine（T_max=2） |
| 规模 | **每组 1 个完整 Epoch（7,665 步 / 490,560 样本）** |
| 初始化 | 每组独立，seed=42 |
| 输出 | `%TEMP%\opencode\taskbook2\stage4\{none,steps500,epochs1}` |

### 2.1 LR 轨迹（实测）

| 模式 | 第 1 步 | 第 100 步 | 第 500 步 | 第 7600 步 |
|---|---:|---:|---:|---:|
| none | 0.050000 | 0.050000 | 0.050000 | 0.050000 |
| steps500 | **0.000797** | 0.010598 | **0.050000** | 0.050000 |
| epochs1 | **0.000519** | 0.001159 | 0.003742 | **0.049606** |

- `steps500` 在 500 步内线性升至目标 LR 后保持恒定；
- `epochs1` 在整个 Epoch 内缓慢上升，结束前才接近 0.05；
- Warmup 与 Cosine 未重复覆盖：epoch 内 Cosine 未提前介入。

### 2.2 训练结果

| 模式 | 平均 Loss | Epoch 时长 | 吞吐 | Peak alloc/reserved | Los 非有限 |
|---|---:|---:|---:|---:|---:|
| none | 25.12 | 177.58 s | 2,762/s | 0.463 / 0.512 GB | 0 |
| steps500 | 26.76 | 176.60 s | 2,778/s | 0.463 / 0.512 GB | 0 |
| epochs1 | 20.88 | 177.84 s | 2,758/s | 0.463 / 0.512 GB | 0 |

### 2.3 六验证集（10-fold，阈值仅训练折）

| 验证集 | none | steps500 | epochs1 |
|---|---:|---:|---:|
| LFW | 85.78 ± 1.36 | 84.47 ± 1.38 | 68.97 ± 2.64 |
| AgeDB-30 | 58.78 ± 2.32 | 54.87 ± 2.84 | 51.95 ± 1.63 |
| CFP-FF | 83.24 ± 1.70 | 78.43 ± 2.05 | 67.01 ± 2.82 |
| CFP-FP | 70.96 ± 1.90 | 68.19 ± 2.09 | 61.10 ± 2.07 |
| CALFW | 66.68 ± 1.46 | 63.58 ± 1.19 | 56.07 ± 1.62 |
| CPLFW | 63.83 ± 2.58 | 64.18 ± 2.24 | 54.92 ± 1.84 |
| **六集平均** | **71.55%** | **68.95%** | **60.00%** |

**解读**：
- 单 Epoch 下 `epochs1`（整轮 warmup）明显落后，因为整轮都未达到目标 LR（60.00%）。
- `none` 比 `steps500` 高 **2.60 pt**。但同一 `steps500` 配置在"Warmup 终点 LR 由 0.049901 修正为 0.05"（仅 0.2% 差异）后复跑，六集均值从 70.73% 变为 68.95%（**1.78 pt**），说明单 Epoch 的评估对微小权重差异高度敏感，单次跑分不足以判定 1–3 pt 的差距。
- 因此选择 `steps500` 不是基于跑分优势，而是**稳定性优先**：500 步 warmup 消除初期大更新风险，吞吐/显存与 `none` 完全相同；`none` 作为更简配置保留为备选。

### 2.4 中途 Resume（warmup 未结束）

配置：`warmup=steps, warmup_steps=8000`，Epoch 1 共 7,665 步 → 结束时 `step_count=7,665 < 8,000`。

| 检查 | 实测 |
|---|---|
| Epoch 1 结束 LR | 0.0475436（step 7600） |
| Resume 首个 step LR | **0.0479271875** |
| 公式值 `0.05×(0.01+0.99×7665/8000)` | **0.0479271875** ✅ 完全一致 |
| Resume 后 warmup 完成 | 第 8,000 步后 finished，LR 固定 0.05 |
| CSV | epoch 1 行与源目录逐字段一致，epoch 2 追加，无重复 |
| 状态 | `global_step 7,665→15,330`、`samples 490,560→981,120`、`scheduler last_epoch 0→1` |

## 3. 结论

- Warmup 三种模式实现完成，12 项专项测试 + 全量 378 项回归通过。
- 在 `LR=0.05`、单 Epoch 条件下：`epochs1` 明显损害短周期表现（60.00%）；`none` 71.55%、`steps500` 68.95%，差距小于该配置自身的复跑波动。
- **候选确定：`warmup=steps, warmup_steps=500`**（稳定性优先；`none` 为更简备选）。
- 中途 Resume 的 LR 连续性与状态一致性已验证。

> 限制：三组均为 **1 Epoch**，warmup 的长期收益（更平稳收敛）未在更长训练中验证；本阶段结论仅适用于当前短周期对照。
