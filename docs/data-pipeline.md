# CASIA-WebFace 数据管线说明（阶段 3.1）

本文档说明目录约定、manifest 格式、构建/校验命令、划分策略与损坏文件处理。
预处理参数以 [`model-interface-contract.md`](./model-interface-contract.md) §2.2 为准。

---

## 1. 目录约定

```text
data/
├── raw/
│   └── casia-webface/          # 原始数据，不入 Git
│       ├── <identity_1>/
│       │   ├── 001.jpg
│       │   └── ...
│       └── <identity_2>/
├── processed/                  # 预留，不入 Git
└── manifests/                  # 仅清单，可入 Git（不含人脸图像）
    ├── class_to_idx.json
    ├── casia_train.csv
    ├── casia_val.csv           # 可选
    ├── corrupt_files.csv       # 可选
    └── inventory.json
```

数据集根目录下**每个子目录是一个身份**，图片放在身份目录内（不再嵌套）。
所有路径通过命令行参数传入，代码中不写死任何机器路径。

## 2. Manifest 格式

`casia_train.csv` / `casia_val.csv`：

```csv
path,identity,label
alice/001.jpg,alice,0
alice/002.jpg,alice,0
bob/001.jpg,bob,1
```

| 列 | 规则 |
|---|---|
| `path` | 相对数据集根的 POSIX 路径（`/` 分隔）；禁止绝对路径与 `..` |
| `identity` | 身份目录名（区分大小写） |
| `label` | `class_to_idx.json` 中的整数标签 |

### 2.1 路径安全（Windows / Linux 行为一致）

`path` 的校验是**纯词法**的，不依赖当前操作系统的 `Path` 语义：

- 只允许 `/` 分隔符；出现 `\` 一律拒绝（含 `..\`、`C:\`、UNC）；
- 拒绝 POSIX 绝对路径（`/...`）、Windows 盘符（`C:...`）、UNC（`//server/share`）；
- 拒绝 `..` 路径穿越与空路径；
- 打开文件前还会 `resolve()` 并断言结果仍在数据集根目录内，**防止符号链接逃逸**。

### 2.2 类别映射冻结

- `class_to_idx.json` 不存在：首次构建，正常创建；
- 已存在且与当前扫描结果**完全一致**：允许继续（不重写文件，SHA-256 不变）；
- 已存在但**不一致**（新增或删除身份）：抛出 `MappingConflictError`，**拒绝覆盖**。

错误信息会提示：使用新的数据输出目录或新的实验目录，或显式删除旧映射。
失败时不会写入任何新清单，原映射内容与 SHA-256 保持不变。

`class_to_idx.json`：

```json
{
  "alice": 0,
  "bob": 1,
  "carol": 2
}
```

- 键按 Unicode 码点升序；
- 标签从 0 开始连续编号；
- 文件采用 `sort_keys=True`、LF 换行，保证字节级可复现；
- `inventory.json` 记录该文件的 SHA-256，供 checkpoint 引用。

## 3. 构建命令

```bash
A:\Miniconda3\envs\arcface-a\python.exe scripts/build_casia_manifest.py \
    --raw data/raw/casia-webface \
    --out-dir data/manifests \
    --val-image-ratio 0.05 \
    --seed 42
```

输出：

- `class_to_idx.json`：身份映射；
- `casia_train.csv`：训练清单；
- `casia_val.csv`：仅在 `--val-image-ratio > 0` 时生成；
- `corrupt_files.csv`：仅在发现损坏图片时生成；
- `inventory.json`：身份数、图片数、每类分布、损坏/忽略计数、映射哈希。

**残留清理**：输出目录中只保留本次生成的 `casia_val.csv` 与 `corrupt_files.csv`。
若本次未划分验证集、或本次没有损坏图片，上次遗留的同名文件会被删除，
避免误用过期数据。

## 4. 校验与抽查

```bash
A:\Miniconda3\envs\arcface-a\python.exe scripts/inspect_casia_manifest.py \
    --root data/raw/casia-webface \
    --manifest data/manifests/casia_train.csv \
    --class-to-idx data/manifests/class_to_idx.json \
    --limit 5 --seed 42
```

校验内容：表头、标签与映射一致性、文件是否存在、路径是否相对、是否有重复路径。
`--no-check-files` 可在数据未挂载时仅做格式校验。

`--limit` 为抽样数量，`--seed` 默认 42。抽样会：

1. 用固定种子随机抽取（同种子结果可复现，按路径排序输出）；
2. **真正加载**抽样图片，检查 RGB、`[3,112,112]`、`float32`、取值范围 `[-1,1]`；
3. 任一图片失败时打印其路径并以非零码退出。

每类样本数的中位数使用 `statistics.median` 计算（偶数个类别时取中间两值均值），
不使用「排序后取中间元素」的近似。

## 5. 划分策略

- 默认 `--val-image-ratio 0`：**CASIA 全部用于训练**，验证使用 LFW（阶段 3.4）。
- 可选 `--val-image-ratio > 0`：在**每个身份内部**按图片划分，保证每个身份至少
  保留 1 张训练图；同一张图片不会同时出现在 train/val。
- **局限**：该划分中训练与验证共享身份，只适合监控过拟合/分类 loss，
  **不能**作为开集人脸验证指标；验证结论一律以 LFW 官方 10-fold 为准。
- 划分使用固定 `--seed`，结果可复现。

## 6. 损坏文件策略

1. 构建时用 PIL `verify()` 检查每个图片；
2. 无法解码的文件**不写入 manifest**，同时写入 `corrupt_files.csv`（路径 + 异常）；
3. `inventory.json` 记录 `corrupt_images` 与 `ignored_files`（非图片文件）数量；
4. 若训练时某文件变得不可读，`Dataset.__getitem__` 抛出 `ImageLoadError` 并带上
   完整路径，**不会静默跳过**。

### 6.1 身份目录分类统计

`inventory.json` 的 `identity_dirs` 给出四个**互斥**分类：

| 字段 | 定义 |
|---|---|
| `normal` | 至少有一张可解码图片 |
| `empty` | 除隐藏条目外，目录内没有任何条目 |
| `corrupt_only` | 有图片文件，但没有一张可解码 |
| `non_image_only` | 没有图片后缀文件；可能只有非图片文件或子目录 |
| `total` | 上述四类之和 |

只有 `normal` 目录会进入 `class_to_idx`；其余三类只出现在统计中，不会静默计入身份数。

## 7. Dataset / DataLoader

```python
from data_pipeline import CasiaWebFaceDataset, build_dataloader

dataset = CasiaWebFaceDataset(
    root="data/raw/casia-webface",
    manifest="data/manifests/casia_train.csv",
)
loader = build_dataloader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    drop_last=True,   # 训练用：避免最后一个 batch 为 1（BatchNorm1d 限制）
)

images, labels = next(iter(loader))
# images: [B,3,112,112] float32, range [-1,1]
# labels: [B] int64
```

`drop_last` 是显式参数：

- **训练** DataLoader 建议 `True`，确保不会出现 `B=1` 的尾批（训练模式 BN 不接受）；
- **验证/评估** DataLoader 必须保持默认 `False`，不能丢弃样本。

`CasiaWebFaceDataset(..., return_identity=True)` 会额外返回身份名，便于抽样核查。

## 8. 预处理现状与五点对齐缺口

### 8.1 当前代码实现（已冻结，不得改动）

1. `Image.open(...).convert("RGB")`（灰度/调色板图强制转 RGB）；
2. `Resize((112,112))`；
3. `ToTensor()` → `[0,1]`；
4. `Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))` → `[-1,1]`。

该流程固定在 `data_pipeline/preprocessing.py`，3.2 训练、3.4 评估、3.5 演示必须复用。
**RGB、112×112、`/255`、mean/std 均已冻结，不得修改。**

### 8.2 尚未实现：五点对齐

论文 §3.1 使用 5 个面部关键点生成 `112×112` 的归一化裁剪。当前代码**只做缩放**，
不包含人脸检测、关键点定位或相似变换（similarity transform）。

### 8.3 核实状态与处理规则

本机尚未取得 CASIA-WebFace 数据（见 `docs/dataset-sources.md`），因此**无法确认**
数据本身是否已在上游完成五点对齐：

| 情况 | 处理 |
|---|---|
| B 核实数据已对齐 | 在 `dataset-sources.md` 记录来源与依据；本阶段只负责读取已对齐图片，预处理仍只做缩放 |
| 数据未对齐 | **不得声称当前预处理满足完整接口契约**；需新增对齐模块（检测器 + 5 点相似变换），属于新增依赖与范围变更，须经人工确认后再实施 |
| 暂时无法核实 | 保持「未核实」状态；训练/评估结论必须注明「对齐质量未验证」 |

在确认之前，本阶段不实现、也不假装实现了五点对齐。

### 8.4 不可改动项

RGB 通道顺序、`112×112`、`/255`、`mean=std=0.5` 与归一化公式保持不变；
即使将来加入对齐，也只改变「如何得到 112×112 裁剪」，不改变像素归一化。

## 9. 未完成项

- 本机没有 CASIA-WebFace 数据，**未执行真实数据扫描**；
- `docs/dataset-sources.md` 中的来源/许可/校验值需由 B 在真实数据上回填；
- 身份数、图片数、每类分布以 B 生成的 `inventory.json` 为准；
- **五点对齐未实现、数据是否已对齐未核实**（见 §8），在确认前不得声称满足完整契约；
- 空身份目录等统计只描述本次样本，不能替代真实数据扫描结论。

## 10. 训练数据工厂（阶段 3.2.1）

训练入口不再直接拼装 Dataset，而是通过 YAML 配置 + 统一工厂：

```python
from data_pipeline import build_training_loader
from training import load_train_config

loader, info = build_training_loader(load_train_config("configs/train.yaml"))
```

- 目录版与 RecordIO 版都走同一接口，返回契约均为 `(tensor[3,112,112], label)`；
- 目录版类别映射来自 manifest 同目录的 `class_to_idx.json`，RecordIO 版直接使用
  现有 `class_to_idx`，不重排标签；
- 配置路径以 YAML 文件所在目录为基准；字段校验与 Windows 多进程说明见
  [`training-data-integration.md`](./training-data-integration.md)。

旧接口 `CasiaWebFaceDataset`、`WebFaceRecordDataset` 与 `build_dataloader`
保持不变；`build_dataloader` 的 `drop_last` 默认值仍为 `False`。

目录模式的工厂只校验 manifest 与映射，不逐张检查 manifest 引用图片；缺失图片在
`CasiaWebFaceDataset.__getitem__` 抛出包含路径的 `ImageLoadError`。需要构建期
逐图检查时使用 `scripts/inspect_casia_manifest.py`。
