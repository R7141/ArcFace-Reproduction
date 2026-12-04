# InsightFace `faces_webface_112x112` 数据适配层

> 本文记录 `data_pipeline` 中 RecordIO 适配层的**实际文件格式**、使用方式与获取说明。
> 数据集本体不入 Git（`.gitignore` 已排除 `*.rec / *.idx / *.lst / *.bin`）。

---

## 1. 目录结构

解压后应为：

```text
faces_webface_112x112/
├── train.rec        2.6 GB   MXNet-ish RecordIO 容器（非标准格式，见 §3.1）
├── train.idx        8.3 MB   文本索引 <key>\t<byte offset>
├── train.lst         70 MB   文本清单：路径 / 标签 / bbox / 5 点关键点
├── property                  10572,112,112
├── lfw.bin          12,000 图 / 6,000 对
├── agedb_30.bin     12,000 图 / 6,000 对
├── cfp_ff.bin       14,000 图 / 7,000 对
├── cfp_fp.bin       14,000 图 / 7,000 对
├── calfw.bin        12,000 图 / 6,000 对
└── cplfw.bin        12,000 图 / 6,000 对
```

训练集为 CASIA-WebFace 的 5 点对齐裁剪版（112×112 RGB），**不含原始未裁剪图像**。

---

## 2. 训练集清单 `train.lst`

494,149 行，制表符分隔，两种形态：

```text
# 17 列（490,623 行）：标记列 / 源路径 / 标签 / bbox(4) / 关键点(10)
0	/raid5data/dplearn/CASIA-WebFace/0000045/001.jpg	0	57	59	187	212	93.36	151.56	... 

# 3 列（3,526 行）：缺 bbox 与关键点，且与 17 列行交错分布
0	/raid5data/dplearn/CASIA-WebFace/0000099/181.jpg	1
```

| 列 | 含义 | 备注 |
|---|---|---|
| 1 | 标记列 | 恒为 `0`，本项目不使用 |
| 2 | 源路径 | `/raid5data/...` 服务器路径，**本地不存在**；身份名取倒数第二段 |
| 3 | 标签 | 0..10571，等于「身份名排序编号」，见 §2.1 |
| 4–7 | bbox | `x0 y0 x1 y1` |
| 8–17 | 关键点 | 5 点 × (x, y) |

### 2.1 标签一致性（已验证）

`build_class_mapping()` 使用 `docs/model-interface-contract.md` §6 的规则：
身份名按 Unicode 码点排序后从 0 连续编号。对 `train.lst` 全部 494,149 行逐行比对，
第 3 列与映射结果**零处不一致**，因此该映射就是数据集自带的标签定义。

---

## 3. 二进制格式

### 3.1 `train.rec` / `train.idx`

`train.rec` **不是**标准 MXNet RecordIO（magic 不是 `0x00000001`），
不能直接用 `mx.recordio` 读取。实际布局（小端）：

| 偏移 | 大小 | 字段 |
|---:|---:|---|
| 0 | 4 | magic，恒为 `0xCED7230A` |
| 4 | 4 | 载荷长度 + 24（即 `JPEG 长度 = 该值 - 24`） |
| 8 | 8 | 保留，置 0 |
| 16 | 4 | 记录序号，从 1 开始 |
| 20 | 4 | 保留，置 0 |
| 24 | 4 | 保留，置 0 |
| 28 | 4 | 保留，置 0 |
| 32 | N | JPEG 载荷（`FF D8 … FF D9`），尾部补 `0x00` 到 4 字节对齐 |

`train.idx` 为文本：每行 `<key>\t<byte offset>`。偏移严格递增；但 key 不保证有序
（随包文件中后段有一块 key 从 0 重新开始），因此读取时只使用文件顺序。
读取器保留 `key ↔ offset` 对应关系；完整性检查会在图像记录上比对
`header sequence` 与 idx key，尾部占位块的 key 重启不参与该比对。

### 3.2 尾部占位记录

501,196 条记录中：

| 区间 | 数量 | 内容 |
|---|---:|---|
| 前段 | **490,623** | 正常 JPEG |
| 尾部 | **10,573** | 40 字节空记录（8 字节无效载荷，无图像） |

因此**可用训练图片是 490,623 张**，不是 501,196，也不是 `train.lst` 的 494,149 行。
`WebFaceRecordDataset` 用「第 `N-1` 条是图像、第 `N` 条不是图像」两条探针确认边界，
`strict_alignment=True`（默认）不满足即抛 `WebFaceAlignmentError`。

### 3.3 验证集 `.bin`

`pickle` 序列化的 `(images, issame)`：

- `images`：每张人脸一个 JPEG blob。`lfw.bin` 存 `bytes`（Python 2 pickle），
  其余 5 个存 `numpy.uint8` 数组（shape `(N, 1)`，同样是 JPEG 字节）。
- `issame`：每对一个 `bool`，`True` 表示同一身份。

**安全提示**：`.bin` 是 Python `pickle`，反序列化可能执行任意代码。只允许读取
官方数据集分发渠道获得的文件，**不得**加载用户上传或来源不明的 `.bin`。
读取器只支持 JPEG 字节（`bytes` 或承载 JPEG 的 uint8 数组），不支持原始 RGB 像素数组。

第 `i` 对 = `images[2i]` 与 `images[2i+1]`。验证集标签是「同/不同」，**不得**并入
训练分类头的 `class_to_idx`。

---

## 4. 使用方式

```python
from data_pipeline import WebFaceRecordDataset, build_dataloader
from models import FaceRecognitionModel

dataset = WebFaceRecordDataset(r"<...>/faces_webface_112x112")
print(len(dataset), dataset.num_classes)      # 490623 10572

loader = build_dataloader(dataset, batch_size=64, shuffle=True, num_workers=4)
images, labels = next(iter(loader))           # [64,3,112,112] float32, int64

model = FaceRecognitionModel(num_classes=dataset.num_classes)
logits = model(images, labels)                # [64,10572]
```

与 `CasiaWebFaceDataset` 完全同构：同样的 `(tensor, label)`、同样的
`build_transform()`（RGB → 112×112 → `/255` → `(x-0.5)/0.5`）、同样的
`build_dataloader()`，因此训练器不需要区分数据来源。

验证集：

```python
from data_pipeline import VerificationPairDataset

pairs = VerificationPairDataset(r"<...>/lfw.bin")
left, right, same = pairs[0]                  # [3,112,112], [3,112,112], int
```

---

## 5. 完整性检查

```bash
python scripts/check_insightface_dataset.py --root <...>/faces_webface_112x112 \
    --scan boundary --sample 2000 --json report.json
```

- `--scan boundary`：逐条走完记录头，给出**准确**图像数（约 30–60 秒），并逐条核对
  `header sequence` 与 idx key；
- `--scan sample`：探测边界附近记录并抽样解码（秒级，用于 CI）。若索引记录数少于
  `train.lst` 标注图像数，直接判定对齐失败；越界探针不会被当作成功；
- **空清单**：`train.lst` 为空，或没有任何 17 列标注行时，报告明确写入 `problems`
  并令 `alignment_ok=False`，不会构造 record 0 / record -1 探针，也不会被当作有效数据集；
- 退出码：0 = 未发现结构问题，1 = 有问题（可直接作为训练前闸门）。

---

## 6. 环境与依赖

| 项 | 成员 A（CPU） | 成员 B（RTX 5070） |
|---|---|---|
| Python | 3.13.18 | 3.13.18 |
| PyTorch | 2.15.0+cpu | 2.9.1+cu130 |
| torchvision | 0.29.2+cpu | 0.24.1+cu130 |
| CUDA | 不可用 | 13.0（sm_120） |

适配层本身只用到 `struct` / `PIL` / `torch`，不依赖 CUDA、conda 或 torch 具体版本，
两边可运行同一份代码。

---

## 7. 获取与合规

1. 从 **InsightFace 官方数据集页**（<https://github.com/deepinsight/insightface/tree/master/recognition/_datasets_>）
   获取 `faces_webface_112x112` 压缩包，按该页面说明解压；
2. CASIA-WebFace 仅限**非商业研究**用途，使用前请阅读渠道方条款；
3. 数据本体、压缩包、解压目录**一律不入 Git**，也不通过 PR 传递；
4. 记录实际获取日期、渠道与 SHA-256，回填 `docs/dataset-sources.md`。

> 本机实测的目录指纹（用于核对是否为同一版本）见
> `docs/reports/dataset-adapter-test-report.md`。

---

## 8. 已知限制

| 限制 | 说明 |
|---|---|
| 无原始未裁剪图 | 包内只有 112×112 对齐结果，无法重新做人脸检测/对齐 |
| 源路径不可用 | `train.lst` 的 `/raid5data/...` 在本机不存在，只能按序号对齐 |
| 逐条内容比对未做 | 没有原始 JPEG 可供逐张比对，对齐只能靠数量 + 边界 + 标签一致性 |
| `.bin` 无身份名 | 只有 `issame` 标签，无法按身份统计 |
| 空清单 | `train.lst` 为空或无 17 列标注行时判为无效；不得据此启动训练 |
| `.bin` 为 pickle | 仅可读取可信来源；不支持原始 RGB 像素数组 |
| LFW 10-fold 评估 | 本分支只提供数据读取，未实现或声称已完成十折评估 |
| GPU 吞吐 | 未做基准测试，报告中不提供吞吐结论 |
| Dataset 序列化 | Windows spawn 下每 worker 传输紧凑状态（实测 9.70 MiB，原 123.0 MiB）；`entries` / `sample_record` 首次访问会校验 `train.lst` 指纹并重新解析，详见 `docs/training-data-integration.md` §6 |
