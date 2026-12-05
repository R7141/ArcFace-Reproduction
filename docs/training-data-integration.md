# 训练数据入口：配置、工厂与类别映射（阶段 3.2.1）

本文档说明 Stage 3.2.1 新增的训练数据入口。它**不包含训练循环**，也不修改
`models/`、目录版数据契约或 RecordIO 返回契约；Stage 3.2.2 直接在
`build_training_loader()` 的产出上实现训练。

相关文档：

- 目录版 manifest / 类别映射：[`data-pipeline.md`](./data-pipeline.md)
- RecordIO 格式与验证集：[`insightface-recordio.md`](./insightface-recordio.md)
- 冻结的预处理与模型接口：[`model-interface-contract.md`](./model-interface-contract.md)

---

## 1. 文件与接口

| 文件 | 作用 |
|---|---|
| `configs/train.yaml` | 默认训练数据配置模板 |
| `training/config.py` | YAML → frozen dataclass，字段/类型/范围校验 |
| `training/class_mapping.py` | 带 SHA-256 envelope 的映射持久化（原子写入） |
| `data_pipeline/factory.py` | `DatasetInfo`、`build_training_dataset`、`build_training_dataloader`、`build_training_loader` |

```python
from data_pipeline import build_training_loader
from training import load_train_config

config = load_train_config("configs/train.yaml")
loader, info = build_training_loader(config)

for images, labels in loader:
    # images: [B,3,112,112] float32, [-1,1]
    # labels: [B] int64, 0 <= label < info.num_classes
    ...
```

也可以分开构建：

```python
from data_pipeline import build_training_dataloader, build_training_dataset

dataset, info = build_training_dataset(config)
loader = build_training_dataloader(dataset, config, shuffle=True)
```

两种数据源都直接复用已有实现：

| 模式 | Dataset | 类别映射来源 |
|---|---|---|
| `directory` | `CasiaWebFaceDataset` | `<manifest 同目录>/class_to_idx.json`（`load_class_to_idx`） |
| `recordio` | `WebFaceRecordDataset` | `dataset.class_to_idx`（**不重排、不重分配**） |

工厂不复制读取逻辑，也不增加额外的 Dataset 包装层。

---

## 2. 配置字段

`configs/train.yaml`：

```yaml
data:
  dataset_type: recordio        # directory | recordio
  dataset_root: "../data/raw/faces_webface_112x112"
  manifest_path: null           # directory 必填
  train_list_path: null         # recordio 可选，默认 <root>/train.lst
  rec_path: null                # recordio 可选，默认 <root>/train.rec
  idx_path: null                # recordio 可选，默认 <root>/train.idx
  batch_size: 32
  num_workers: 0
  pin_memory: null              # null -> 构建 DataLoader 时按 CUDA 可用性解析
  persistent_workers: false
  drop_last: true
image:
  image_size: 112
  mean: [0.5, 0.5, 0.5]
  std: [0.5, 0.5, 0.5]
model:
  num_classes: null             # null -> 使用 DatasetInfo；非 null 必须一致
runtime:
  seed: 42
```

### 2.1 路径基准与覆盖优先级

**YAML 中的相对路径一律相对于该 YAML 文件所在目录解析**，与启动进程的当前
工作目录无关。`configs/train.yaml` 的 `../data/raw/...` 因此指向仓库根下的
`data/raw/...`。绝对路径原样保留。

正式训练支持按机器覆盖数据集根目录，优先级为：

```text
CLI --dataset-root
    > ARCFACE_DATASET_ROOT
    > YAML data.dataset_root
```

- `--dataset-root` 与 `ARCFACE_DATASET_ROOT` 必须使用绝对路径；
- 环境变量为空或未设置时回退 YAML；
- 公共 `configs/train.yaml` / `configs/train.gpu.yaml` 只保留公共占位路径，
  不写入成员 A/B 的个人绝对路径；
- 入口会记录最终路径和来源（`cli` / `env` / `yaml`）；
- 覆盖只改变 `dataset_root`；`rec_path/idx_path/train_list_path` 仍按 YAML
  目录解析，推荐保持 `null`，让它们跟随 `<root>/train.*`。

Windows 示例：

```powershell
# 设置数据集目录（绝对路径）
$env:ARCFACE_DATASET_ROOT="A:\桌面\机器学习\faces_webface_112x112"

# CPU（成员 A）
python scripts/train.py --config configs/train.yaml --device cpu

# GPU（成员 B）
$env:ARCFACE_DATASET_ROOT="E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112"
python scripts/train.py --config configs/train.gpu.yaml --device cuda

# 单次 CLI 覆盖，优先级高于环境变量和 YAML
python scripts/train.py --config configs/train.yaml --dataset-root "C:\data\faces_webface_112x112" --device cpu
```

路径不存在时入口会报出实际使用的 dataset root，并提示使用
`--dataset-root` 或 `ARCFACE_DATASET_ROOT`；不会自动创建目录或静默回退。

加载配置**不检查文件是否存在**；存在性、文件类型与 RecordIO 对齐由
`build_training_dataset()` 检查，便于在数据未挂载时先审查配置。

### 2.2 校验规则

| 字段 | 规则 |
|---|---|
| 未知字段 | 顶层或任意 section 内出现未知键 → `ConfigError`（不静默忽略） |
| `dataset_type` | 只允许 `directory` / `recordio` |
| `dataset_root` | 必填；可被 `--dataset-root`（最高）或 `ARCFACE_DATASET_ROOT` 覆盖 |
| `manifest_path` | `directory` 模式必填 |
| `batch_size` / `num_workers` | 整数；`batch_size >= 1`，`num_workers >= 0`；拒绝 bool |
| `pin_memory` | `true` / `false` / `null` |
| `persistent_workers` | bool；为 `true` 时要求 `num_workers > 0` |
| `image_size` | 只能是 112 |
| `mean` / `std` | 只能是 `[0.5, 0.5, 0.5]` |
| `model.num_classes` | `null` 或正整数；非 null 时必须等于数据集类别数 |
| `runtime.seed` | 非负整数；同时用于 DataLoader generator 与 worker 内 RNG |

配置对象全部是 `frozen=True` dataclass；嵌套 section 也是 frozen，训练过程中
不能被意外改写。

---

## 3. `DatasetInfo`

```python
@dataclass(frozen=True)
class DatasetInfo:
    dataset_type: str          # "directory" | "recordio"
    root: Path
    manifest: Path | None
    num_samples: int
    num_classes: int
    class_to_idx: Mapping[str, int]   # MappingProxyType
    mapping_sha256: str
    image_size: int = 112
    num_channels: int = 3
```

- `class_to_idx` 用 `MappingProxyType` 包装，外部不能增删改，也不会影响
  Dataset 自身的映射；
- 自定义 `__reduce__` 让 `DatasetInfo` 仍可 pickle（`MappingProxyType` 本身
  不可 pickle），反序列化后仍是只读视图；
- `mapping_sha256` 只对 `class_to_idx` 的 canonical JSON 计算（`sort_keys=True`、
  紧凑分隔符、UTF-8），与文件路径、缩进、换行无关。

### 3.1 目录版映射

1. 从 manifest 同目录读取裸 `class_to_idx.json`（`load_class_to_idx` 校验连续）；
2. 用 `validate_manifest(..., check_files=False)` 校验表头、身份与标签一致性；
   **不逐张 stat / 解码图片**，完整图片检查仍由 `scripts/inspect_casia_manifest.py` 负责；
3. `num_classes = len(mapping)`（不使用 `max(label)+1`）。

> **图片存在性边界**：工厂只检查 `dataset_root`、manifest 和 `class_to_idx.json`
> 是否存在；不保证 manifest 中每一张图片都存在。缺失图片在
> `CasiaWebFaceDataset.__getitem__` 访问时抛出 `ImageLoadError`，错误信息包含
> 缺失文件的完整路径。需要构建期全量检查时，运行
> `scripts/inspect_casia_manifest.py`（默认逐图检查存在性）。

### 3.2 RecordIO 映射

1. 直接使用 `WebFaceRecordDataset.class_to_idx`（由 `train.lst` 身份名排序生成）；
2. 工厂只做 `dict(...)` 拷贝与 SHA 计算，**不重新排序、不重新分配标签**；
3. 验证集 `.bin` 不进入训练类别映射。

---

## 4. 类别映射持久化

`training/class_mapping.py` 写训练输出目录时使用带完整性信息的 envelope：

```json
{
  "format_version": 1,
  "class_to_idx": {"alice": 0, "bob": 1},
  "sha256": "<canonical class_to_idx 的 SHA-256>"
}
```

```python
from training import load_class_mapping, save_class_mapping

digest = save_class_mapping(mapping, "runs/exp1/class_to_idx.json")
mapping = load_class_mapping("runs/exp1/class_to_idx.json", expected_sha256=digest)
```

规则：

- 写入采用**同目录临时文件 + `flush` + `fsync` + `os.replace`**，中断不会留下
  半截文件；
- 目标不存在：写入；
- 目标已存在且映射相同：幂等返回同一 SHA，不重写；
- 目标已存在但映射不同：`MappingConflictError`，**拒绝覆盖**，原文件字节不变；
- 加载时同时校验 envelope 结构、连续性、存储 SHA（以及可选的期望 SHA）；
- 数据源的裸 `class_to_idx.json` 仍由 `data_pipeline.manifest.load_class_to_idx`
  读取，本模块**不修改数据源映射**。

---

## 5. DataLoader 与 Windows 多进程

`build_training_dataloader()` 复用 `data_pipeline.dataset.build_dataloader()`：

- `drop_last` 来自 YAML，训练模板默认 `True`；
- **旧的 `build_dataloader()` 默认值仍是 `False`**，本阶段未改变旧接口行为；
- `pin_memory: null` 在**构建 DataLoader 时**解析为 `torch.cuda.is_available()`，
  模块导入阶段不查询 CUDA；
- `persistent_workers` 仅在 `num_workers > 0` 时启用；
- `num_workers > 0` 时设置 `prefetch_factor=2`；
- `generator` 使用 `runtime.seed`；`worker_init_fn` 在 worker 内设置
  `random` / NumPy / PyTorch 种子。

默认值建议：

| 项 | 成员 A（CPU） | 成员 B（RTX 5070） |
|---|---|---|
| `num_workers` | 0 | 4 或 8 |
| `pin_memory` | `false`（或 `null` 自动为 false） | `null` 自动为 true，或显式 `true` |
| `persistent_workers` | false | 可按显存/启动成本开启 |

Windows 使用 `num_workers > 0` 时，**入口脚本必须**：

```python
def main() -> None:
    ...

if __name__ == "__main__":
    main()
```

否则 spawn 子进程会重新执行入口脚本。

---

## 6. RecordIO 序列化优化（Windows spawn）

### 6.1 优化前

`WebFaceRecordDataset` 直接持有 494,149 个 `LstEntry` 与 501,196 个
`IndexEntry`，每个 worker 都会收到完整对象图：

| 指标 | 优化前（main） |
|---|---:|
| `pickle.dumps(dataset)` | **129,001,491 B ≈ 123.0 MiB** |
| 序列化耗时 | ≈ 1.88 s |
| 4 workers 额外内存 | ≈ 492 MiB |

### 6.2 优化后

- `RecordIOReader` 只持久化紧凑列：`_keys`（int32）、`_offsets`（int64）、
  `_line_nos`（int32）；`IndexEntry` 视图在 `entry()` / `entries` 首次访问时惰性重建；
- `WebFaceRecordDataset` 只持久化每样本 `_labels`（int32）、身份名元组、
  `class_to_idx` 与 reader 紧凑列；`entries` / `image_entries` 从 pickle 中移除，
  首次访问时从 `train.lst` 重建；数据集初始化时记录 `train.lst` 的 SHA-256，
  重建前校验指纹与条目数，文件变化时抛 `WebFaceAlignmentError`；
- 文件句柄在 pickle 时丢弃，worker 首次读取时按 PID 惰性打开（当前实现用
  `seek/read` 而非 mmap，但同样是每进程惰性初始化）；
- `__getitem__` / `__len__` / DataLoader 训练路径**不需要**重建 `LstEntry`；
  `sample_record()`、`entries`、`image_entries` 等调试/元数据 API 才触发重建。

同一台 A 机、同一份真实数据实测：

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| `pickle.dumps(dataset, protocol=5)` | 129,001,491 B（123.0 MiB） | **10,172,830 B（9.70 MiB）** |
| 序列化耗时 | ≈ 1.88 s | ≈ 0.008 s |
| `pickle.loads` 耗时 | — | ≈ 0.005 s |
| 其中 reader 部分 | — | 8,019,547 B（7.65 MiB） |
| 其中 label 列 | — | 1.87 MiB（490,623 × int32） |

体积下降约 **92%**，低于 32 MiB 目标。真实数据回归测试
`tests/test_training_real.py::test_pickle_stays_under_32_mib` 直接断言该上限；
合成数据测试还检查 pickle 后 `_entries` / `_image_entries` 为 `None`、功能输出
与优化前一致。

### 6.3 已知代价

- pickle 后首次访问 `entries` / `image_entries` / `sample_record` 会重新解析
  `train.lst`（真实数据约 2–3 s，仅在调试路径发生）；
- 训练 `__getitem__` 不触发该解析，worker 启动成本显著降低；
- 未引入 mmap 或第三方缓存，避免增加不可靠的复杂优化。

---

## 7. 测试

```bash
# 配置 / 映射 / 工厂（合成数据）
python -m unittest tests.test_training_config tests.test_class_mapping tests.test_data_factory -v

# 完整套件
python -m unittest discover -s tests -t .

# 真实 RecordIO（必须实际执行）
set ARCFACE_DATASET_ROOT=A:\桌面\机器学习\faces_webface_112x112
python -m unittest tests.test_training_real -v
```

真实目录版数据在成员 A 上不存在。`DirectoryFactoryRealTest` 会以明确原因
**skipped**；合成目录数据由 `tests/test_data_factory.py` 完整覆盖。skip 不计入
passed。

---

## 8. 非目标

- 不实现训练循环、优化器、checkpoint（Stage 3.2.2）；
- 不修改 `models/`；
- 不修改目录版 `dataset.py` / `manifest.py` / `preprocessing.py` 的既有行为；
- 不修改 `.rec` / `.idx` / `.lst` / `.bin` 或任何原始数据；
- 不新增第三方依赖（PyYAML / NumPy 已在 `requirements.txt`）。
