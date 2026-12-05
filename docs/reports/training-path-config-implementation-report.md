# 数据集路径配置与 GPU Profile 实施报告

| 项 | 值 |
|---|---|
| 实施日期 | 2026-12-04 |
| 分支 | `main` |
| HEAD | `362806a` |
| 实施范围 | 数据集路径 CLI/环境变量覆盖、路径错误提示、GPU Profile、文档与测试 |
| 未修改 | `models/`、`data_pipeline/` 核心、`training/` 核心、优化器/调度器/Checkpoint/AMP 实现、原始数据 |
| Git | 未 commit、未 push、未 merge |

---

## 1. 修改文件清单

### 修改

| 文件 | 修改 |
|---|---|
| `scripts/train.py` | 新增 `--dataset-root`、`ARCFACE_DATASET_ROOT`、路径优先级、路径错误包装 |
| `configs/train.yaml` | 仅更新路径说明和覆盖方式，未改动训练参数 |
| `docs/training-core.md` | 增加路径优先级、CPU/GPU Profile 使用说明 |
| `docs/training-data-integration.md` | 增加路径覆盖、Windows 示例、A/B 配置说明 |
| `tests/test_train_script.py` | 训练入口测试显式传 `--dataset-root`，避免环境变量影响测试 |
| `tests/test_training_config.py` | 增加 GPU Profile 字段校验 |

### 新增

| 文件 | 内容 |
|---|---|
| `configs/train.gpu.yaml` | 成员 B 的临时 GPU Profile |
| `tests/test_training_path_config.py` | 路径优先级、环境变量、CLI、Windows 路径、缺失路径测试 |
| `docs/reports/training-path-config-implementation-report.md` | 本报告 |

已有未提交文件 `docs/reports/training-configuration-review.md` 原样保留，未清理、未覆盖。

---

## 2. 每个文件的具体修改

### 2.1 `scripts/train.py`

- 新增常量：

```python
DATASET_ROOT_ENV = "ARCFACE_DATASET_ROOT"
```

- 新增 `_absolute_override(value, source)`：
  - `expanduser()`；
  - 要求绝对路径；
  - 相对路径明确报错，不静默依赖 cwd；
  - 返回 `.resolve()`。
- 新增 `resolve_dataset_root(cli_value, yaml_root, env_value=None)`：
  - CLI 优先；
  - 其次环境变量；
  - 环境变量为空/未设置回退 YAML；
  - 返回 `(effective_root, source)`。
- `--dataset-root` 参数加入 argparse。
- 主流程在 `load_train_config` 后覆盖 `DataConfig.dataset_root`，仍然通过现有 `build_training_dataset` / Dataset 工厂读取数据。
- 启动日志输出：

```text
dataset root: <path> (source=cli|env|yaml)
```

- `build_training_dataset` 的 `DataPipelineError` 被包装为 `ConfigError`，消息包含：
  - 原始异常原因；
  - 实际使用的 dataset root；
  - `--dataset-root` / `ARCFACE_DATASET_ROOT` 提示。
- 不影响 `--config`、`--resume`、`--device`。

### 2.2 `configs/train.yaml`

仅修改 `dataset_root` 注释：

- 保留公共相对占位路径 `../data/raw/faces_webface_112x112`；
- 说明 CLI > env > YAML；
- 不写入 A/B 个人绝对路径；
- 未修改 batch size、lr、scheduler 等训练参数。

### 2.3 `configs/train.gpu.yaml`（新增）

按批准基线创建：

| 字段 | 值 |
|---|---|
| `data.batch_size` | 64 |
| `data.num_workers` | 4 |
| `data.pin_memory` | true |
| `data.persistent_workers` | true |
| `training.device` | cuda |
| `training.use_amp` | true |
| `training.optimizer` | sgd |
| `training.learning_rate` | 0.1 |
| `training.momentum` | 0.9 |
| `training.weight_decay` | 0.0005 |
| `training.scheduler` | cosine |
| `training.t_max` | 10 |
| `training.eta_min` | 0.00001 |
| `training.gradient_clip_norm` | null |
| `training.log_interval` | 100 |
| `training.epochs` | 10 |

文件内明确说明：

- `dataset_root` 是公共占位；
- `num_workers=4` 需 B 机复测；
- `lr=0.1` 尚无收敛性验证；
- 不包含 Warmup；
- 不代表最终正式参数。

### 2.4 文档

`docs/training-core.md` 增加：

- `--dataset-root` 示例；
- 路径优先级；
- 环境变量和 CPU/GPU Profile 使用方式；
- `configs/train.gpu.yaml` 的临时性质。

`docs/training-data-integration.md` 增加：

- 优先级：CLI > env > YAML；
- CLI/env 必须使用绝对路径；
- YAML 相对路径仍相对 YAML 目录；
- Windows PowerShell A/B 示例；
- 覆盖只改变 `dataset_root`，`rec_path/idx_path/train_list_path` 推荐保持 null。

---

## 3. 最终路径优先级实现

```text
--dataset-root
    > ARCFACE_DATASET_ROOT
    > YAML data.dataset_root
```

具体行为：

| 场景 | 生效来源 |
|---|---|
| 只设置 YAML | YAML |
| 只设置环境变量 | env |
| CLI + 环境变量 | CLI |
| CLI + YAML | CLI |
| 环境变量 + YAML | env |
| 三者同时设置 | CLI |
| 环境变量为空/未设置 | YAML |
| 环境变量为空白字符串 | YAML |
| CLI 为空字符串 | `ConfigError` |
| CLI/env 相对路径 | `ConfigError`（要求绝对路径） |
| 路径不存在 | 明确 `ConfigError`，包含实际路径和覆盖提示，不自动创建目录 |

覆盖值通过 `dataclasses.replace` 写入现有 `TrainConfig.data.dataset_root`，然后继续走：

```text
build_training_dataset(config)
    -> _recordio_dataset
    -> WebFaceRecordDataset
```

没有绕过 Dataset 工厂，也没有修改数据读取接口。

---

## 4. CLI 使用示例

```powershell
# CPU
python scripts/train.py `
    --config configs/train.yaml `
    --dataset-root "A:\桌面\机器学习\faces_webface_112x112" `
    --device cpu

# GPU
python scripts/train.py `
    --config configs/train.gpu.yaml `
    --dataset-root "E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112" `
    --device cuda
```

CLI 参数兼容性：

- `--config` 保持必填；
- `--resume` 保持原语义；
- `--device` 保持原语义；
- 新增 `--dataset-root` 仅覆盖数据根目录。

---

## 5. Windows 环境变量使用示例

```powershell
# 成员 A
$env:ARCFACE_DATASET_ROOT = "A:\桌面\机器学习\faces_webface_112x112"
python scripts/train.py --config configs/train.yaml --device cpu

# 成员 B
$env:ARCFACE_DATASET_ROOT = "E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112"
python scripts/train.py --config configs/train.gpu.yaml --device cuda
```

说明：

- PowerShell 中建议使用单/双引号包裹完整路径；
- 反斜杠路径由 `pathlib.Path` 处理；
- 相对路径不会写入公共 YAML；CLI/env 覆盖要求绝对路径；
- 清除环境变量：

```powershell
Remove-Item Env:ARCFACE_DATASET_ROOT
```

---

## 6. CPU / GPU Profile 配置说明

### CPU（`configs/train.yaml`）

- `batch_size=32`
- `num_workers=0`
- `use_amp=false`
- `device=auto`（A 机解析为 CPU）
- 保持原训练参数：SGD、lr=0.1、StepLR、10 epochs

### GPU（`configs/train.gpu.yaml`）

- `batch_size=64`
- `num_workers=4`
- `pin_memory=true`
- `persistent_workers=true`
- `device=cuda`
- `use_amp=true`
- SGD、lr=0.1、momentum=0.9、wd=5e-4
- Cosine、`t_max=10`、`eta_min=1e-5`
- `gradient_clip_norm=null`
- `log_interval=100`
- `epochs=10`
- 不含 Warmup

GPU Profile 是临时基线，不代表已完成收敛验证。

---

## 7. 测试命令及完整统计

执行：

```bash
ARCFACE_DATASET_ROOT="A:\桌面\机器学习\faces_webface_112x112" \
  A:/Miniconda3/envs/arcface-a/python.exe -m unittest discover -s tests -t .
```

结果：

```
Ran 363 tests in 192.833s
OK (skipped=2)
```

完整原始日志：

```text
C:\Users\郭\AppData\Local\Temp\training-path-final-tests.log
```

统计：

| 项 | 数量 |
|---|---:|
| 收集总数 | **364** |
| 执行数（testsRun） | **363** |
| 通过 | **362** |
| 失败 | **0** |
| 跳过 | **2** |
| Error | **0** |

### 统计口径说明

Python `unittest` 的 `testsRun` 不统计 class-level `setUpClass` 跳过：

- 收集总数：`364`（TestLoader 统计）；
- `DirectoryFactoryRealTest` 通过 `setUpClass` 跳过：计入 `skipped`，但不增加 `testsRun`；
- `test_cuda_amp_smoke` 是普通 per-test skip：计入 `skipped`，同时计入 `testsRun`；
- 因此 `testsRun = 364 - 1 = 363`；
- `passed = testsRun - per-test skipped = 363 - 1 = 362`；
- 等式：`364 = 362 passed + 0 failed + 2 skipped + 0 error`。

`unittest` 命令行只显示 `Ran 363`，不能直接理解为收集数量。


### 路径专项测试

`tests/test_training_path_config.py`：**11 passed**

覆盖：

- 仅 YAML；
- 仅环境变量；
- CLI + 环境变量；
- CLI + YAML；
- 环境变量 + YAML；
- 三者同时；
- 环境变量空/空白回退 YAML；
- CLI 为空报错；
- 相对覆盖路径报错；
- Windows 绝对路径；
- 缺失路径错误包含实际路径和覆盖提示。

### 新增 GPU Profile 测试

`test_gpu_profile_matches_approved_baseline`：passed

验证 batch size、workers、pin_memory、persistent_workers、device、AMP、SGD、lr、momentum、weight_decay、Cosine、T_max、eta_min、epochs、log_interval、gradient clipping。

### 训练入口兼容性

`tests/test_train_script.py`：**2 passed**

- 原有 `--config`、`--device` 路径；
- 原有 `--resume` 路径；
- 新增 `--dataset-root` 显式传入合成 bundle，CLI 优先级生效。

---

## 8. 测试失败和跳过原因

- **Failed：0**
- **Skipped：2**
  1. `DirectoryFactoryRealTest`：A 机没有真实目录版数据（class-level skip）；
  2. `test_cuda_amp_smoke`：A 机没有 CUDA，明确跳过。

CUDA AMP、CUDA RNG 和 optimizer state 设备迁移仍由 Member B 后续验证，未用 CPU 测试替代。

---

## 9. Git 分支、HEAD 和工作区状态

```text
分支: main
HEAD: 362806a
```

当前未提交变更（实施后）：

- 修改：`scripts/train.py`
- 修改：`configs/train.yaml`
- 修改：`docs/training-core.md`
- 修改：`docs/training-data-integration.md`
- 修改：`tests/test_train_script.py`
- 修改：`tests/test_training_config.py`
- 新增：`configs/train.gpu.yaml`
- 新增：`tests/test_training_path_config.py`
- 新增：`docs/reports/training-path-config-implementation-report.md`
- 已有未提交文件保留：`docs/reports/training-configuration-review.md`

未 commit、未 push、未 merge。

---

## 10. 保护文件核查

以下文件/目录无修改：

```
models/
deploy/local/
docker-compose.override.yml
data_pipeline/dataset.py
data_pipeline/manifest.py
data_pipeline/preprocessing.py
tests/test_data_pipeline.py
```

未修改：

- `training/config.py` 核心契约；
- `training/trainer.py`；
- `training/optim.py`；
- `training/checkpoint.py`；
- `training/logger.py`；
- AMP 计算逻辑；
- Optimizer / Scheduler / Checkpoint 实现；
- 原始数据。

`data/` 下没有新增原始数据。

---

## 11. 尚未解决的问题

1. **CLI/env 覆盖目前要求绝对路径**：
   - 这是为了避免不同机器 cwd 造成歧义；
   - 如果团队希望支持相对路径，需要明确基准目录并补充测试。

2. **环境变量只覆盖 `dataset_root`**：
   - 若 YAML 显式设置相对 `rec_path/idx_path/train_list_path`，它们仍按 YAML 目录解析；
   - 推荐保持这三个字段为 `null`，让它们使用 `<dataset_root>/train.*`。

3. **GPU Profile 仍需 B 机验证**：
   - `num_workers=4` 未在 B 机复测；
   - `lr=0.1` 尚无收敛性验证；
   - `batch_size=64` 的完整 Epoch 尚未执行（B 报告完整 Epoch 是 bs32）。

4. **Warmup 未实现**：
   - 本次按要求未加入；
   - 若后续采用 warmup，需要修改 Trainer/Optimizer/Checkpoint 与配置契约，并补充 Resume 测试。

5. **CUDA 验证仍未由 A 机完成**：
   - CUDA AMP、CUDA RNG、optimizer state 设备迁移由 Member B 验证。

6. **`rec_path/idx_path/train_list_path` 未做环境变量覆盖**：
   - 当前任务只要求数据集根目录覆盖；这三个字段保持现有 YAML 语义。

7. **正式训练尚未执行**：
   - 本次没有运行全量训练，只运行路径/入口/配置测试。

---

## 12. R3 最终核查结果

### 12.1 完整测试统计

- 测试框架：Python 标准库 `unittest`；
- 完整命令见 §7；
- 原始日志：`C:\Users\郭\AppData\Local\Temp\training-path-final-tests.log`；
- `Ran 363 tests ... OK (skipped=2)`；
- 收集 364、执行/testsRun 363、通过 362、失败 0、跳过 2、error 0。

Skip 原因实测：

```text
setUpClass (tests.test_training_real.DirectoryFactoryRealTest) ... skipped 'no real directory dataset on this machine: set ARCFACE_DATASET_DIRECTORY_ROOT and ARCFACE_DATASET_DIRECTORY_MANIFEST; ...'
test_cuda_amp_smoke (tests.test_training_trainer.TrainerTest.test_cuda_amp_smoke) ... skipped 'CUDA is not available on this machine'
```

两项 skip 与报告一致，未计入 passed。

### 12.2 Windows 路径核查

使用 `scripts.train.resolve_dataset_root` 的实际解析结果；中文/空格目录在临时目录中真实创建后测试：

| 场景 | 输入 | 解析结果 | 结论 |
|---|---|---|---|
| 盘符路径 | `A:\datasets\faces` | `A:\datasets\faces` | 解析为绝对路径，通过 |
| 中文路径 | `...\桌面\人脸数据集` | 同输入绝对路径 | 相等，通过 |
| 空格路径 | `...\face datasets\webface` | 同输入绝对路径 | 相等，通过 |
| 中文+空格 | `...\桌面\人脸 数据集` | 同输入绝对路径 | 相等，通过 |
| 不存在绝对路径 | `...\not_exists\faces` | 解析为绝对 Path；Dataset 工厂报 `DataPipelineError: dataset root not found: ...` | 明确报错，通过 |
| 相对 CLI 路径 | `..\data\faces` | 拒绝：`ConfigError --dataset-root must be an absolute path...` | 符合当前约束 |

补充：Windows 中文输出在默认控制台代码页下会显示乱码，但 `pathlib.Path` 的相等判断为 `True`；使用 `PYTHONIOENCODING=utf-8` 可正常显示中文。

### 12.3 RecordIO 根目录覆盖核查

用临时合成 RecordIO bundle 验证（未使用真实数据集）：

| 来源 | 最终 root | 实际 rec / idx / lst | 是否全部位于 root |
|---|---|---|---|
| CLI `--dataset-root` | `<temp>\bundle` | `<temp>\bundle\train.rec`、`train.idx`、`train.lst` | 是 |
| ENV `ARCFACE_DATASET_ROOT` | `<temp>\bundle` | `<temp>\bundle\train.rec`、`train.idx`、`train.lst` | 是 |
| YAML fallback | `<temp>\bundle` | `<temp>\bundle\train.rec`、`train.idx`、`train.lst` | 是 |

三种来源均得到 `num_samples=4`，且测试用 `property` 文件位于 `<temp>\bundle`。

### 12.4 显式文件路径行为

当前 `data_pipeline/factory.py::_recordio_dataset` 使用：

```python
rec_path = data.rec_path or (root / "train.rec")
idx_path = data.idx_path or (root / "train.idx")
lst_path = data.train_list_path or (root / "train.lst")
```

实测：当 YAML 显式设置 `rec_path/idx_path/train_list_path` 到另一个 bundle 时，Dataset 使用显式文件，`dataset_root` 仍为配置的根目录。也就是说：

- **默认/公共配置（三个字段为 null）**：CLI/env 覆盖 root 后，所有 RecordIO 文件正确从新 root 解析；
- **显式设置三个路径**：显式路径优先，不自动随 root 覆盖而重定位；这是现有工厂契约，不是本次引入的回归。

`property` 文件：当前 Dataset 工厂不读取 `property`，只检查 `train.rec/train.idx/train.lst`；真实 bundle 中的 `property` 不参与训练路径解析。

### 12.5 发现的问题

- 无阻断问题；
- 默认配置（三个文件字段为 null）下，CLI/env/YAML 路径行为正确；
- 若用户显式设置相对 `rec_path/idx_path/train_list_path`，它们仍按 YAML 目录解析，不会随 root 覆盖自动变化；文档已说明推荐保持 null；
- CLI/env 相对路径被明确拒绝，符合当前“绝对路径”设计约束。

---

## 结论

已完成数据集路径 CLI/环境变量覆盖、路径错误提示、公共配置注释和 GPU Profile。

当前实现满足：

```text
--dataset-root > ARCFACE_DATASET_ROOT > YAML data.dataset_root
```

并保持现有 Dataset 工厂、训练核心、AMP、Checkpoint、Optimizer 和 Scheduler 不变。

未 commit、未 push、未 merge，等待项目负责人审查。
