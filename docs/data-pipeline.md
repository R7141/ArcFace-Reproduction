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

## 4. 校验与抽查

```bash
A:\Miniconda3\envs\arcface-a\python.exe scripts/inspect_casia_manifest.py \
    --root data/raw/casia-webface \
    --manifest data/manifests/casia_train.csv \
    --class-to-idx data/manifests/class_to_idx.json \
    --limit 5
```

校验内容：表头、标签与映射一致性、文件是否存在、路径是否相对、是否有重复路径。
`--no-check-files` 可在数据未挂载时仅做格式校验。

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

## 7. Dataset / DataLoader

```python
from data_pipeline import CasiaWebFaceDataset, build_dataloader

dataset = CasiaWebFaceDataset(
    root="data/raw/casia-webface",
    manifest="data/manifests/casia_train.csv",
)
loader = build_dataloader(
    dataset, batch_size=64, shuffle=True, num_workers=4, pin_memory=True
)

images, labels = next(iter(loader))
# images: [B,3,112,112] float32, range [-1,1]
# labels: [B] int64
```

`CasiaWebFaceDataset(..., return_identity=True)` 会额外返回身份名，便于抽样核查。

## 8. 预处理（与契约一致）

1. `Image.open(...).convert("RGB")`（灰度/调色板图强制转 RGB）；
2. `Resize((112,112))`；
3. `ToTensor()` → `[0,1]`；
4. `Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))` → `[-1,1]`。

该流程固定在 `data_pipeline/preprocessing.py`，3.2 训练、3.4 评估、3.5 演示必须复用。

## 9. 未完成项

- 本机没有 CASIA-WebFace 数据，**未执行真实数据扫描**；
- `docs/dataset-sources.md` 中的来源/许可/校验值需由 B 在真实数据上回填；
- 身份数、图片数、每类分布以 B 生成的 `inventory.json` 为准。
