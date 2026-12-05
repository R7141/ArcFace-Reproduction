# 训练配置审查报告（数据集路径与正式训练方案）

| 项 | 值 |
|---|---|
| 审查日期 | 2026-12-04 |
| 审查人 | 成员 A |
| 当前 HEAD | `362806a`（main） |
| 工作区 | 干净 |
| 审查性质 | 只读配置与报告审查；未修改代码、配置或数据集 |
| 数据集 | InsightFace `faces_webface_112x112` |
| 相关报告 | `gpu-performance-report.md`、`gpu-training-validation-report.md`、`gpu-acceptance-summary.md` |

> 本报告区分「实测证据」与「配置建议」。GPU 性能测试不等同于收敛性验证；单个 Epoch 的 Loss 变化不能单独证明某个学习率一定正确或错误。

---

## 1. 当前配置现状

### 1.1 `configs/train.yaml` 关键字段

| 项 | 当前值 |
|---|---|
| `data.dataset_type` | `recordio` |
| `data.dataset_root` | `../data/raw/faces_webface_112x112` |
| `data.manifest_path` | `null` |
| `data.train_list_path` / `rec_path` / `idx_path` | `null`（使用 `<root>/train.lst/.rec/.idx`） |
| `data.batch_size` | 32 |
| `data.num_workers` | 0 |
| `data.pin_memory` | `null`（CUDA 可用时自动 true） |
| `data.persistent_workers` | false |
| `data.drop_last` | true |
| `model.head_type` | `arcface` |
| `model.embedding_dim` | 512 |
| `model.scale` / `margin` | `null`（head 默认 64 / 0.5） |
| `training.epochs` | 10 |
| `training.optimizer` | `sgd` |
| `training.learning_rate` | 0.1 |
| `training.momentum` | 0.9 |
| `training.weight_decay` | 0.0005 |
| `training.scheduler` | `step` |
| `training.step_size` / `gamma` | 5 / 0.1 |
| `training.log_interval` | 10 |
| `training.checkpoint_interval` | 1 |
| `training.output_dir` | `../runs/train` |
| `training.device` | `auto` |
| `training.use_amp` | false |
| `training.gradient_clip_norm` | `null` |

### 1.2 当前路径实际解析结果

使用当前 `configs/train.yaml` 实际加载：

```text
dataset_root = A:\...\ArcFace-Reproduction\data\raw\faces_webface_112x112
exists        = False
```

即默认配置指向仓库内不存在的占位路径。实际数据位于：

- 成员 A：`A:\桌面\机器学习\faces_webface_112x112`
- 成员 B：`E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112`

### 1.3 现有 GPU 证据摘要

来自成员 B 报告：

| 证据 | 结果 |
|---|---|
| bs32 FP32 性能 | 1,148 samples/s |
| bs32 AMP 性能 | 1,176 samples/s |
| bs64 FP32 性能 | 1,248 samples/s |
| bs64 AMP 性能 | **1,459 samples/s**，峰值 reserved 0.510 GB |
| bs128 AMP 性能 | 1,586 samples/s，但 `num_workers=0` 下数据加载占比约 43% |
| 完整 AMP Epoch | bs32、15,331 批、490,592 样本、583.39 s，平均 Loss 44.805 |
| 初始 Loss | 前 50 批均值 68.7，峰值 79.85；500 批后约 48.8，末期约 43.6 |
| GradScaler | 65536 → 8192，9 次溢出跳步，无 NaN/Inf |
| Resume | epoch、step、samples、Scheduler、GradScaler、CUDA RNG、CSV 均一致 |
| AMP dtype 修复 | 已包含在当前 main 的 `3054e79` / `362806a` 历史中 |

这些结果证明 **功能可用性与性能**，但尚未证明 bs64 或某个学习率的最终收敛质量。

---

## 2. 数据集路径问题及解决方案

### 2.1 当前完整解析流程

1. `scripts/train.py` 调用 `load_train_config(args.config)`；
2. `training/config.py::load_train_config` 取 `config_path.resolve().parent` 作为基准目录；
3. `_as_path` 对 `dataset_root` 执行：
   - `Path(text).expanduser()`；
   - 相对路径拼接 YAML 文件目录；
   - `.resolve()` 归一化；
4. `DataConfig.dataset_root` 保存为绝对 `Path`；
5. `build_training_dataset` 的 `_recordio_dataset` 检查 `root.is_dir()`；
6. 检查 `train.rec`、`train.idx`、`train.lst`；
7. 构造 `WebFaceRecordDataset`。

关键代码位置：

- `training/config.py::_as_path`（约 412-418 行）
- `training/config.py::load_train_config`（约 477-503 行）
- `data_pipeline/factory.py::_recordio_dataset`（约 155-169 行）
- `scripts/train.py::main`（约 80-121 行）

### 2.2 `ARCFACE_DATASET_ROOT` 是否已支持

**没有用于正式训练运行时。**

全仓库搜索表明：

- `tests/test_recordio_real.py`
- `tests/test_training_real.py`
- `docs/...`

使用 `ARCFACE_DATASET_ROOT`；`configs/`、`training/`、`data_pipeline/factory.py`、`scripts/train.py` **均未读取该环境变量**。

因此当前正式训练只能依赖 YAML 中的 `dataset_root`，没有环境变量覆盖能力。

### 2.3 当前优先级

当前实际只有：

```text
YAML data.dataset_root  >  无其他来源
```

- `dataset_root` 是必填字段，没有代码内默认值；
- 环境变量不参与；
- CLI 只有 `--config` 和 `--device`，没有 `--dataset-root`；
- 路径不存在时不会在配置加载阶段报错，而是在 Dataset 工厂阶段报错。

### 2.4 Windows 路径兼容性

- `pathlib.Path` 在 Windows 上可处理 `A:/...` 和 `A:\...`；
- YAML 推荐使用正斜杠或单引号包裹 Windows 反斜杠，避免 YAML 双引号转义；
- `~` 由 `expanduser()` 展开；
- 相对路径以 **YAML 文件所在目录** 为基准，而不是当前工作目录；
- `resolve()` 不要求路径已经存在；
- `dataset_root` 没有经过 `safe_join` 的 POSIX 限制，可使用 Windows 盘符和 UNC；RecordIO 的 `train.lst` 内部源路径不会用于本地打开。

### 2.5 路径不存在时的错误信息

当前 `_recordio_dataset` 明确抛出：

```text
DataPipelineError: dataset root not found: <absolute path>
```

缺失 `train.rec/.idx/.lst` 时抛出：

```text
DataPipelineError: dataset file not found: <path>
```

问题：`scripts/train.py` 的 `__main__` 只捕获：

```python
(CheckpointError, ConfigError, RuntimeError, ValueError)
```

`DataPipelineError` 继承自 `Exception`，不在其中。直接运行默认配置会得到完整 traceback，而不是简洁的配置错误提示。

### 2.6 A/B 两机配置方案

公共 `configs/train.yaml` 继续保留相对占位路径，不写入个人绝对路径。实际路径通过**环境变量或 CLI 覆盖**：

成员 A（CPU）：

```powershell
$env:ARCFACE_DATASET_ROOT = 'A:\桌面\机器学习\faces_webface_112x112'
python scripts/train.py --config configs/train.yaml --device cpu
```

成员 B（RTX 5070）：

```powershell
$env:ARCFACE_DATASET_ROOT = 'E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112'
python scripts/train.py --config configs/train.gpu.yaml --device cuda
```

其中 `configs/train.gpu.yaml` 是建议新增的 B 机器训练 profile；`configs/train.yaml` 保持可移植默认。

---

## 3. 数据集路径优先级设计

### 3.1 推荐优先级

建议正式实现为：

```text
CLI --dataset-root
    > ARCFACE_DATASET_ROOT
    > YAML data.dataset_root
    > 无默认路径（缺失则明确报错）
```

理由：

- CLI 适合临时单次实验；
- 环境变量适合 A/B 两机各自的本地数据位置，不需要修改公共 YAML；
- YAML 保留可复现的默认/模板路径；
- 不设置内置个人绝对路径，避免隐私路径进入仓库。

### 3.2 相对路径语义

推荐明确约定：

- YAML 内部相对路径：相对 **YAML 文件目录**；
- `ARCFACE_DATASET_ROOT` / `--dataset-root`：建议使用绝对路径；
- 若允许相对值，统一按进程当前工作目录或 YAML 目录解析必须在文档中二选一并测试。建议**要求绝对路径**，避免 A/B 机器工作目录不同导致歧义。

### 3.3 实现建议

当前无运行时环境变量支持，需要在入口层增加：

- `scripts/train.py`：
  - 新增 `--dataset-root`；
  - 读取 `ARCFACE_DATASET_ROOT`；
  - 在 `load_train_config` 之后、`build_training_dataset` 之前用 `dataclasses.replace` 覆盖 `DataConfig.dataset_root`；
  - 记录最终生效路径到日志；
  - 将 `DataPipelineError` 加入顶层异常捕获，输出简洁错误。
- `configs/train.yaml`：
  - 保留 `../data/raw/faces_webface_112x112` 作为公共占位；
  - 不写入 A/B 绝对路径。
- 文档：
  - 更新 `docs/training-core.md`、`docs/training-data-integration.md` 的优先级和 A/B 示例。
- 测试：
  - 环境变量覆盖；
  - CLI 优先级高于环境变量；
  - YAML 相对路径仍以 YAML 目录为基准；
  - 无覆盖且路径不存在时错误可读；
  - `rec_path/idx_path/train_list_path` 保持相对 YAML 目录语义（如果 env 只覆盖 root，需明确这些字段不自动重定位）。

> 注意：如果只覆盖 `dataset_root`，而 YAML 中显式设置了相对 `rec_path/idx_path/train_list_path`，这些路径不会自动跟随新的数据集根目录；推荐将这三个字段保持 `null`。

---

## 4. 推荐 Batch Size

| 场景 | 推荐 | 依据 |
|---|---:|---|
| 成员 A CPU | 32 | CPU 吞吐有限；与现有配置一致，便于 smoke/回归 |
| 成员 B GPU 默认 / 稳妥 | 32 | 已有完整 AMP Epoch 实测；显存最低 |
| 成员 B GPU 正式起点（推荐） | **64** | 1,459 samples/s（AMP），0.510 GB reserved；相对 bs32 明显提升 |
| 极限吞吐 | 128（仅 AMP） | 1,586 samples/s，但 nw=0 下数据加载占比高，且完整训练未验证 |

推荐 **B 正式训练使用 bs=64 + AMP**，A 使用 bs=32；不建议直接把 bs=128 作为默认，因为：

- bs128 只有有限批次性能数据，没有完整 Epoch / 收敛数据；
- `num_workers=0` 时数据加载占 43%，GPU 利用率并不高；
- 需要先开启多 worker 复测后再决定。

---

## 5. 推荐初始学习率

### 5.1 对当前 `lr=0.1` 的判断

可用证据：

- B 的完整 AMP Epoch（bs32）使用 `lr=0.1` 完成，无 NaN/Inf；
- 初始 50 批平均 Loss 68.7、峰值 79.85，500 批后约 48.8，末期约 43.6；
- GradScaler 9 次溢出跳步后稳定；
- 没有第二个学习率或更长训练的对照。

结论：

- **不能仅凭一个 Epoch 断言 `lr=0.1` 不适合**；
- 但初始 Loss 较高、存在早期波动，说明 `.1` 对 bs32/64 的起始阶段偏激进；
- 正式训练应优先考虑 **短 warmup**，而不是直接断言需要把 `.1` 永久减半。

### 5.2 推荐

**首选目标方案（需要新增 warmup 支持）**：

```text
SGD
learning_rate = 0.1
warmup_epochs = 1（或 ~500 steps 线性 warmup）
momentum = 0.9
weight_decay = 0.0005
```

**如果本轮不改 Trainer，仅使用当前能力**：

```text
SGD
learning_rate = 0.1
无 warmup
CosineAnnealingLR（或保留 StepLR）
```

并把前 500–1000 step 作为稳定性观察窗口；若出现持续发散/非有限 Loss，再降到 `0.05` 作为保守 fallback。当前数据不足以证明 `0.05` 一定优于 `0.1`，因此不能把它写成已验证结论。

---

## 6. 推荐 Optimizer

推荐继续使用 **SGD**：

```text
optimizer = sgd
learning_rate = 0.1
momentum = 0.9
weight_decay = 0.0005
```

依据：

- 现有 `training/optim.py` 已覆盖全部可训练参数并验证覆盖关系；
- B 的三种 head / AMP / Resume 验证均基于现有 SGD 路径；
- 没有 AdamW 的收敛对照，不应把 AdamW 作为默认。

AdamW 可保留为后续消融选项，不建议本阶段切换正式基线。

---

## 7. 推荐 Scheduler 及参数

| Scheduler | 特点 | 当前证据 |
|---|---|---|
| StepLR（当前） | 简单，step=5、gamma=0.1；10 epoch 仅少数台阶 | 可运行，但台阶较粗 |
| MultiStepLR | 可在 [5, 8] 等位置降 LR，控制更细 | 无收敛对照 |
| CosineAnnealingLR | 平滑衰减，超参少，适合固定 epoch | 无收敛对照；当前实现已支持 |

**推荐正式基线使用 CosineAnnealingLR**：

```yaml
scheduler: cosine
t_max: 10
eta_min: 0.00001
```

理由：

- 10 epoch 较短，Cosine 比 StepLR 的单一台阶更平滑；
- 不需要额外里程碑搜索；
- 当前 `build_scheduler` 和 R2 的 Cosine Resume 校验已经支持；
- 但必须强调：**这是配置选择，不是已完成的收敛对比结论**。如课程要求保留简单基线，可继续 StepLR，但建议把 step_size 调整为更适合 10 epoch 的值（例如 6）并做短对照。

---

## 8. Warmup 是否必要

**建议正式训练加入短 warmup；但不是当前证据能证明的“必须项”。**

支持 warmup 的证据：

- 初始 Loss 68.7 / 峰值 79.85，前期波动明显；
- AMP 早期 9 次 GradScaler 溢出跳步；
- ArcFace margin/scale 在随机初始化早期梯度较大，短 warmup 通常能降低早期不稳定。

不支持强制 warmup 的证据：

- 完整 Epoch 没有 NaN/Inf；
- Loss 已从高位回落；
- 只有一个学习率和一次完整 Epoch，缺乏消融。

当前实现限制：

- `training/config.py` 没有 warmup 字段；
- `training/optim.py` 没有 warmup scheduler/wrapper；
- `training/trainer.py` 没有 per-step warmup 逻辑；
- 若新增 warmup，Checkpoint 的保护字段、scheduler 状态和 R2 的 Cosine T_max 校验都需要同步扩展，可能需要 checkpoint format 版本升级。

因此：

- 若本阶段允许小范围新增功能：实现 1 epoch 或 500-step 线性 warmup，并纳入 checkpoint；
- 若不允许改 Trainer：先使用当前 `.1` + Cosine/StepLR，观察前 500–1000 step；不要把“无 warmup”写成已验证最优。

---

## 9. AMP 是否作为正式训练默认选项

推荐按机器分档：

| 机器 | AMP | 理由 |
|---|---|---|
| 成员 A（CPU） | **false** | 当前 Trainer 明确拒绝 CPU AMP |
| 成员 B（RTX 5070，bs>=64） | **true** | B 实测 bs64 AMP 1,459 samples/s、0.510 GB；AMP 修复已进入 main |
| bs16 | 不建议 | B 实测 AMP 反而比 FP32 慢约 8.4% |

`configs/train.yaml` 当前 `use_amp: false` 适合作为 CPU 可移植默认；B 正式 profile 建议 `use_amp: true`。

注意：AMP 修复在当前 main 已包含（`3054e79 fix(model): AMP 下分类头保持 FP32 计算`）；B 报告中“未提交”的描述对应历史状态，正式训练前仍应确认 B 机器使用当前 main。

---

## 10. 推荐完整 YAML 配置示例

### 10.1 成员 B 正式训练 profile（建议新增 `configs/train.gpu.yaml`）

```yaml
# B: RTX 5070 Laptop / 8 GB, Windows 11
# 数据路径由 ARCFACE_DATASET_ROOT 或 --dataset-root 覆盖，不写个人绝对路径。
data:
  dataset_type: recordio
  dataset_root: "../data/raw/faces_webface_112x112"  # 公共占位
  manifest_path: null
  train_list_path: null
  rec_path: null
  idx_path: null

  batch_size: 64
  num_workers: 4          # 需在 B 机复测 nw=2/4/8；persistent 降低启动成本
  pin_memory: true
  persistent_workers: true
  drop_last: true

image:
  image_size: 112
  mean: [0.5, 0.5, 0.5]
  std: [0.5, 0.5, 0.5]

model:
  num_classes: null
  head_type: arcface
  embedding_dim: 512
  scale: null
  margin: null

runtime:
  seed: 42

training:
  epochs: 10
  optimizer: sgd
  learning_rate: 0.1
  momentum: 0.9
  weight_decay: 0.0005

  scheduler: cosine
  t_max: 10
  eta_min: 0.00001

  log_interval: 100
  checkpoint_interval: 1
  output_dir: "../runs/train-b"
  device: cuda
  use_amp: true
  gradient_clip_norm: null
```

> `warmup_epochs` 未放入上述可执行示例，因为当前 `TrainingConfig` 不支持该字段；见 §8 和 §11。若实现 warmup，应新增字段、实现、checkpoint 校验和测试，不能只加到 YAML。

### 10.2 成员 A CPU profile

```yaml
data:
  dataset_type: recordio
  dataset_root: "../data/raw/faces_webface_112x112"  # 由环境变量覆盖
  batch_size: 32
  num_workers: 0
  pin_memory: false
  persistent_workers: false
  drop_last: true

training:
  epochs: 10
  optimizer: sgd
  learning_rate: 0.1
  momentum: 0.9
  weight_decay: 0.0005
  scheduler: cosine
  t_max: 10
  eta_min: 0.00001
  log_interval: 100
  checkpoint_interval: 1
  output_dir: "../runs/train-a"
  device: cpu
  use_amp: false
  gradient_clip_norm: null
```

A 机的正式全量训练时间会远高于 B 机；此 profile 主要用于 CPU smoke、短跑验证和流程一致性，不建议作为性能基线。

---

## 11. 需要修改的文件清单

### 立即需要的配置/入口改动

| 文件 | 改动 |
|---|---|
| `scripts/train.py` | 新增 `--dataset-root`；读取 `ARCFACE_DATASET_ROOT`；按优先级覆盖 `dataset_root`；记录最终路径；捕获 `DataPipelineError` |
| `configs/train.yaml` | 保持公共占位路径；补充优先级说明 |
| 新增 `configs/train.gpu.yaml` | B 正式训练 profile；不含个人绝对路径 |
| `docs/training-core.md` / `docs/training-data-integration.md` | 更新路径优先级、A/B 用法和正式训练建议 |

### 若采用 warmup（推荐但需要功能扩展）

| 文件 | 改动 |
|---|---|
| `training/config.py` | 新增 `warmup_epochs` / `warmup_steps` 字段与校验 |
| `training/optim.py` 或 `training/trainer.py` | 实现线性 warmup / scheduler wrapper |
| `training/checkpoint.py` | 保护 warmup 配置、scheduler 状态；可能需要格式版本升级 |
| `training/trainer.py` | per-step 或 per-epoch warmup 逻辑；checkpoint 一致性 |
| `configs/train.gpu.yaml` | 增加 warmup 字段（仅在实现后） |
| 训练/Resume 测试 | warmup 状态保存与恢复、Cosine T_max 校验 |

### 不建议本阶段修改

- `data_pipeline/factory.py` 核心实现：路径检查已足够；入口层覆盖即可；
- `models/`；
- 原始数据；
- `deploy/local/`、`docker-compose.override.yml`；
- `data_pipeline/dataset.py`、`manifest.py`、`preprocessing.py`。

---

## 12. 测试计划

### 12.1 路径优先级测试（代码实现后）

1. 只设置 YAML 路径 → 使用 YAML 相对 YAML 文件目录的解析结果；
2. 设置 `ARCFACE_DATASET_ROOT` → 覆盖 YAML；
3. 同时设置 CLI `--dataset-root` 和环境变量 → CLI 优先；
4. 环境变量为不存在的路径 → 在 Dataset 工厂阶段给出明确错误；
5. Windows 绝对路径（盘符、正/反斜杠、空格、中文路径）；
6. `rec_path/idx_path/train_list_path` 保持 YAML 目录语义；
7. `DataPipelineError` 经入口转换为简洁错误，不输出裸 traceback。

### 12.2 正式训练前 GPU 复测（由 Member B）

1. bs64 + AMP + `num_workers` 0/2/4/8 的短跑吞吐；
2. bs64 完整 Epoch 或至少 1,000 step 的 Loss / 非有限值 / GradScaler 统计；
3. 若采用 `persistent_workers=true`，Windows spawn 启动/关闭行为；
4. 前 500–1000 step 的 Loss 曲线，用于判断 warmup 是否必要；
5. Resume 后 epoch/step/samples/CSV 与 checkpoint 一致；
6. CUDA AMP、CUDA RNG、optimizer state 设备迁移。

### 12.3 正式训练前配置冒烟

```powershell
# 只做 1–2 个短 epoch 或小样本配置，不直接开完整 10 epoch
$env:ARCFACE_DATASET_ROOT = '<实际数据根目录>'
python scripts/train.py --config configs/train.gpu.yaml --device cuda
```

必须先确认：

- 数据路径最终解析正确；
- 输出目录/CSV/checkpoint 路径正确；
- AMP 在本机当前 main 上正常；
- 首批 Loss 有限；
- checkpoint `last.pt` 可被 `--resume` 读取。

---

## 13. 尚未确定的问题和风险

| 项 | 状态/风险 | 建议 |
|---|---|---|
| 运行时 `ARCFACE_DATASET_ROOT` | 当前未实现 | 在 `scripts/train.py` 增加覆盖，写入测试 |
| 默认 `dataset_root` | 指向不存在的仓库内路径 | 保留公共占位，正式运行必须 env/CLI 覆盖 |
| `DataPipelineError` 入口处理 | 顶层未捕获，默认配置会 traceback | 加入 `scripts/train.py` 捕获并输出简洁错误 |
| bs64 完整训练 | B 只有性能测试；完整 Epoch 是 bs32 | 正式前做 bs64 短跑/完整 1 epoch |
| `num_workers=4` | B 性能数据主要是 nw=0 | 复测 2/4/8；Windows spawn 启动成本 |
| `lr=0.1` | 可用但早期偏激进；无对照 | 推荐 warmup；无 warmup 时监控前 500–1000 step |
| Warmup | 当前实现不支持 | 若采用，需改 config/trainer/optim/checkpoint 并测试 |
| Cosine vs Step | 无收敛对照 | Cosine 作为推荐起点；保留 Step 作为对照 |
| AMP | B 已实测，但 A CPU 不可用 | B `use_amp=true`；A false |
| Gradient Clipping | 没有梯度爆炸证据；GradScaler 溢出是缩放问题 | 先 `null`；出现梯度异常再评估 1.0 |
| 10 epochs 收敛性 | B 只验证 1–2 epoch | 先短跑观察，必要时延长到 20 epochs 并重新配置 |
| 数据路径个人隐私 | 公共默认不得写 A/B 绝对路径 | 仅用 env/CLI；不提交本地路径 |
| Checkpoint 格式 | Warmup 若新增状态，可能触发版本升级 | 实现 warmup 时同步 bump/校验 |

---

## 结论

1. **当前配置不能直接启动正式训练**：`dataset_root` 指向不存在的仓库内占位路径；运行时没有 `ARCFACE_DATASET_ROOT` 支持。
2. **推荐路径优先级**：`CLI --dataset-root` > `ARCFACE_DATASET_ROOT` > YAML `data.dataset_root` > 无默认；公共 YAML 保持相对占位，A/B 使用环境变量，禁止提交个人绝对路径。
3. **推荐正式 B 配置**：bs=64、AMP=true、SGD `lr=0.1/momentum=0.9/wd=5e-4`、Cosine `T_max=10/eta_min=1e-5`、`num_workers=4`、`log_interval=100`；A 使用 bs=32、CPU、AMP=false。
4. **`lr=0.1` 不能仅凭一个 Epoch 判定好坏**；当前证据支持“可运行但早期偏激进”，优先建议加入 1 epoch/短 step warmup，若不改 Trainer 则先监控前 500–1000 step，必要时再降到 0.05。
5. 当前实现**不支持 warmup**；若采用推荐的首选方案，需要明确修改 `training/config.py`、Trainer/Optim、Checkpoint 和测试，不能只改 YAML。
6. 正式训练前需要完成路径覆盖、短跑、bs64/nw 复测和 B 机 CUDA AMP 验证；GPU 性能数据不能替代收敛性结论。

本报告仅为审查与方案，未修改代码、配置或数据集。
