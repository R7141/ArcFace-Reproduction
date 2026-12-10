# 数据集适配层测试报告（`feature/dataset-adapter`）

| 项 | 值 |
|---|---|
| 报告日期 | 2026-12-02（B 首轮）/ 2026-12-03（A RC2 复核） |
| 分支 | `feature/dataset-adapter`（基于 `2219f76`） |
| 机器 | 成员 B：Windows 11 + RTX 5070；成员 A RC2：Windows 11 + CPU（`arcface-a`） |
| 数据集 | InsightFace `faces_webface_112x112`（B：`<USER_HOME>\Desktop\...`；A RC2：`<USER_HOME>\Desktop\机器学习\faces_webface_112x112`） |
| 结论 | 成员 B 首轮：58 项新增、192 项全量通过；**成员 A RC2：合成 57 项，全量 200 项 passed（设置 `ARCFACE_DATASET_ROOT` 时 0 skipped）** |

> 本报告区分「**实测结果**」与「**未验证事项**」。未实测的内容一律列入 §7，不臆测。
>
> **RC1 修订（2026-12-03）**：新增 idx key 与 header sequence 校验、`sample` 模式记录数不足检测、
> 空 `train.lst` / 无标注行处理、`.bin` pickle 安全说明。合成测试增至 57 项；本次只在成员 A
> 机器运行合成测试，真实数据 9 项因未设置 `ARCFACE_DATASET_ROOT` 而 **skip（不是 pass）**。
> 当前分支全量为 **200 项：191 passed、9 skipped**。§3–§6 为成员 B 上一轮真实数据实测记录，
> 本次未重跑。
>
> **RC2 修订（2026-12-03）**：成员 A 已取得同一份数据并完成真实数据复核，结果见 §5.1；
> `property` 的 SHA-256 已补入 §4.1。真实数据 9 项全部 passed，全量 200 项 passed
> （设置 `ARCFACE_DATASET_ROOT` 时，0 skipped）。

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| 操作系统 | Windows 11 26200 |
| Python | 3.13.18（`D:\ANACONDA\envs\mygame`） |
| PyTorch | 2.9.1+cu130 |
| torchvision | 0.24.1+cu130 |
| CUDA | 13.0（sm_120） |
| pytest | 9.2.0 |

本轮所有数据读取测试均走 **CPU 路径**；GPU 只用于模型前向冒烟（§6），不参与数据解码。

---

## 2. 测试范围与执行方式

```powershell
# 合成数据 + 真实数据全量
$env:ARCFACE_DATASET_ROOT="<...>\faces_webface_112x112"
python -m pytest tests -q

# 单独跑新增测试
python -m pytest tests/test_recordio_synthetic.py -v
python -m pytest tests/test_recordio_real.py -v

# 完整性检查
python scripts/check_insightface_dataset.py --root "<...>" --scan boundary --sample 2000
```

未设置 `ARCFACE_DATASET_ROOT` 时，真实数据测试自动 skip，其他机器仍可跑通。

---

## 3. 测试结果

### 3.1 全量回归

```text
192 passed, 31 subtests passed in 43.51s
```

> 该 192 项为成员 B 首轮结果；成员 A 的 RC2 复核结果（200 项，0 skipped）见 §5.1。

| 测试文件 | 通过数 | 来源 |
|---|---:|---|
| `test_backbone.py` | 23（+4 subtests） | 既有（Stage 2） |
| `test_heads.py` | 45（+4） | 既有 |
| `test_factory.py` | 16（+9） | 既有 |
| `test_interface_contract.py` | 6 | 既有 |
| `test_model.py` | 22（+5） | 既有 |
| `test_model_smoke.py` | 5（+9） | 既有 |
| `test_data_pipeline.py` | 17 | 既有（Stage 3.1） |
| **`test_recordio_synthetic.py`** | **49** | **本分支新增** |
| **`test_recordio_real.py`** | **9** | **本分支新增** |

新增 58 项；既有 134 项全部保持通过，未改动 `models/` 与既有测试。

### 3.2 新增测试覆盖

| 类别 | 覆盖点 |
|---|---|
| RecordIO 读取 | 索引解析、头部字段、JPEG SOI/EOI、4 字节补零、占位记录、越界/负索引、pickle 复制 |
| 异常路径 | 错误 magic、非递增偏移、非零起始偏移、缺文件、截断 |
| `train.lst` | 17/3 列解析、身份提取、bbox/关键点、排序映射、标签一致性、非法数值 |
| Dataset | 形状/dtype/数值范围、标签正确性、`return_identity`、确定性、尺寸校验、对齐失败 |
| DataLoader | `num_workers=0` 与 `num_workers=2`（Windows spawn 各自重开句柄） |
| 模型接口 | 真实 `FaceRecognitionModel` 前向 `[B,10572]`、特征 `[B,512]` 单位范数 |
| 验证集 | bytes / ndarray 两种存储、pair 切分、非法 pickle、形状 |
| 完整性报告 | 计数、边界、抽样解码率、缺失文件标记 |

---

## 4. 训练集实测结果

### 4.1 文件指纹

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `train.rec` | 2,726,043,620 | `55006b18e9ed4b28e11ecbe23dc8bdf6b463b47cf07abf22d2f2e291742e143d` |
| `train.idx` | 8,707,814 | `ff504de074012d93ee0a08f660dba209aacf5f8c379b7c097f85917dc2e524f9` |
| `train.lst` | 73,167,925 | `1993f07950ab1118d7f0b1ce80445659edcff28d2be4875fa4e5bf38a85bcb6a` |
| `property` | 14 | `835cd9603d65bf38aa2631ab50a212df3049908a1918aa56d028b55a06b3bd7a` |

### 4.2 规模与结构

| 指标 | 实测值 |
|---|---:|
| 索引记录数（`train.idx` 行数） | 501,196 |
| 清单行数（`train.lst`） | 494,149 |
| 带完整标注（17 列）行数 | **490,623** |
| **可用图像记录数** | **490,623** |
| 尾部占位记录数 | 10,573 |
| **身份数量** | **10,572** |
| 标签与冻结映射一致 | **是（零处不一致）** |
| rec / lst 对齐 | **是** |
| 每身份图片数 min / median / max | 2 / 27 / 802 |

### 4.3 图片尺寸与读取成功率

| 指标 | 实测值 |
|---|---:|
| 抽样数量 | 2,000 |
| 解码成功 | **2,000** |
| 解码失败 | 0 |
| **读取成功率** | **100.00%** |
| 解码尺寸分布 | **112×112 × 2,000（100%）** |

> 「读取成功率」= 随机抽取 2,000 条记录，成功解码为 112×112 RGB JPEG 的比例。

---

## 5. 验证集实测结果

| 文件 | 图片数 | 配对数 | 抽样解码 | 成功率 | 尺寸 |
|---|---:|---:|---:|---:|---|
| `lfw.bin` | 12,000 | **6,000** | 2,000/2,000 | 100.00% | 112×112 |
| `agedb_30.bin` | 12,000 | **6,000** | 2,000/2,000 | 100.00% | 112×112 |
| `cfp_ff.bin` | 14,000 | **7,000** | 2,000/2,000 | 100.00% | 112×112 |
| `cfp_fp.bin` | 14,000 | **7,000** | 2,000/2,000 | 100.00% | 112×112 |
| `calfw.bin` | 12,000 | **6,000** | 2,000/2,000 | 100.00% | 112×112 |
| `cplfw.bin` | 12,000 | **6,000** | 2,000/2,000 | 100.00% | 112×112 |

六个数据集均满足 `图片数 = 配对数 × 2`，未发现缺失或尺寸不符。

### 5.1 成员 A RC2 真实数据复核（2026-12-03）

环境：Windows 11、`A:\Miniconda3\envs\arcface-a\python.exe`、Python 3.13.18、
PyTorch 2.15.0+cpu、CUDA 不可用。
数据目录：`<USER_HOME>\Desktop\机器学习\faces_webface_112x112`；`train.rec / .idx / .lst / property`
的 SHA-256 与 §4.1 完全一致。

| 指标 | 实测值 |
|---|---:|
| `train.idx` 记录数 | 501,196 |
| `train.lst` 行数（17 列 / 3 列） | 494,149（490,623 / 3,526） |
| 实际图像记录 | 490,623 |
| 占位记录 | 10,573 |
| 身份数 | 10,572 |
| `alignment_ok` | **True** |
| `sequence_checked` | 490,623 |
| `sequence_mismatches` | **0** |
| `problems` | **[]** |
| boundary 模式解码抽样 | 2,000 / 2,000（112×112） |
| Dataset 抽样（含标签） | 2,000 / 2,000，标签 0 处不一致 |
| 真实数据测试 | 9 项 passed（30.85 s） |
| 全量测试（设置环境变量） | 200 项 passed（47.89 s，0 skipped） |

六个 `.bin` 的存储类型与单图数组形状（实测）：

| 文件 | 元素类型 | 单图数组形状 |
|---|---|---|
| `lfw.bin` | `bytes` | — |
| `agedb_30.bin` | `numpy.ndarray` | `(5156, 1)` |
| `cfp_ff.bin` | `numpy.ndarray` | `(6866, 1)` |
| `cfp_fp.bin` | `numpy.ndarray` | `(7948, 1)` |
| `calfw.bin` | `numpy.ndarray` | `(5488, 1)` |
| `cplfw.bin` | `numpy.ndarray` | `(6942, 1)` |

**CPLFW 的最终记录为 `(6942, 1)`**，与 §5 的 12,000 图 / 6,000 对一致；本节表格为准。

---

## 6. 接口适配验证（实测）

| 接口 | 验证方式 | 结果 |
|---|---|---|
| `WebFaceRecordDataset.__getitem__` | 返回 `(tensor[3,112,112] float32, int label)` | 通过 |
| 预处理一致性 | 复用 `data_pipeline.preprocessing.build_transform()`，数值范围 `[-1,1]` | 通过 |
| `build_dataloader` | `batch_size=8`，输出 `[8,3,112,112]`、`int64` | 通过 |
| `FaceRecognitionModel(num_classes=10572)` | `model(images, labels)` → `[8,10572]`，有限值 | 通过 |
| 特征提取 | `extract_features(normalize=True)` → `[8,512]`，范数 1 | 通过 |
| Windows 多进程 | `num_workers=2` 下每个 worker 独立重开 `.rec` 句柄 | 通过 |
| `VerificationPairDataset` | `(left[3,112,112], right[3,112,112], same:int)` | 通过 |

**未改动** `models/` 下任何文件，也未改动既有测试。

---

## 7. 未验证事项

| 项 | 原因 | 影响 |
|---|---|---|
| 逐张图像内容与原始 JPEG 比对 | 包内无原始未裁剪图，`train.lst` 的源路径（`/raid5data/...`）在本机不存在 | 序号对齐只能靠「数量一致 + 边界 + 标签一致」间接证明，**无法逐张证明** |
| idx key 与 header sequence 的全量一致性 | RC1 新增检查；本次未在真实数据上执行（9 项真实测试 skip） | `--scan boundary` 会逐条比对，需在 B 机对 490,623 条图像记录复跑确认 |
| GPU 数据加载吞吐（img/s） | 本轮只做正确性测试，未做基准测试 | 训练前需单独测 `num_workers` 与 `pin_memory` 组合 |
| LFW 官方 10-fold 评估流程 | 本分支只提供数据读取，评估逻辑属 Stage 3.4 | 阈值选择、ROC/AUC/EER 未验证 |
| 成员 A 机器上的复跑 | 本报告仅覆盖成员 B 的机器 | 需 A 侧按 §2 命令复跑一次 |
| `.bin` 的身份名与身份分布 | 该格式只存 `issame`，不含身份字段 | 无法按身份做分层统计 |
| `class_to_idx.json` 的 SHA-256 | 数据集目录内没有该文件，需由 manifest 阶段生成 | checkpoint 追溯字段待 Stage 3.2 回填 |
| 尾部 10,573 条占位记录的语义 | 载荷为 8 字节无效数据，无法判断用途 | 已按"非图像"跳过，不影响训练 |

---

## 8. 复现步骤

```powershell
# 1. 环境
conda activate mygame
python -V                     # 3.13.18

# 2. 依赖
python -m pip install -r requirements-dev.txt

# 3. 全量测试（含真实数据）
$env:ARCFACE_DATASET_ROOT="<...>\faces_webface_112x112"
python -m pytest tests -q

# 4. 完整性报告
python scripts/check_insightface_dataset.py --root $env:ARCFACE_DATASET_ROOT `
    --scan boundary --sample 2000 --json report.json
```

---

## 9. 已知限制

1. `train.rec` 不是标准 MXNet RecordIO，`mx.recordio` / `gluoncv` 的读取器无法直接使用。
2. 可用训练图片为 **490,623**，不是 501,196（含占位记录），也不是 494,149（含 3 列行）。
3. `train.lst` 的 3 列行与 17 列行**交错**分布，不能简单按行号截断。
4. 数据集不入库：`.gitignore` 已排除 `*.rec / *.idx / *.lst / *.bin` 与图片后缀。
5. `.bin` 为 Python pickle，只允许读取可信来源；读取器不支持原始 RGB 像素数组。
6. 本分支**不包含** LFW 官方 10-fold 评估结果，也**不包含** GPU 吞吐结论；相关条目见 §7。
