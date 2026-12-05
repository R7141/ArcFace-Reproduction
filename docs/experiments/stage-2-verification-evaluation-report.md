# Stage 2：验证评估能力补齐报告

> 任务书《成员 B 训练前实验验证与准备任务书》Stage 2。
> 目标：为六个 `.bin` 验证集提供 10-fold 评估能力，并给出基线结果。

## 1. 复用与新增

| 已有 | 处理 |
|---|---|
| `data_pipeline/verification.py`：`.bin` 读取、JPEG 解码、`VerificationPairDataset` | **直接复用**，未重写 |
| `data_pipeline/preprocessing.build_transform()` | 复用（RGB → 112×112 → /255 → mean=std=0.5） |
| `models.FaceRecognitionModel.extract_features(normalize=True)` | 复用 |
| 10-fold / 阈值 / 准确率 | **本阶段新增** |

新增文件：

```
evaluation/
├── __init__.py
├── metrics.py         fold 切分、阈值选择、准确率（O(n log n) 排序扫描）
└── verification.py    Embedding 提取、余弦相似度、单集/单文件评估、checkpoint 加载
scripts/evaluate_verification.py   评估 CLI
tests/test_evaluation.py           15 项测试
```

## 2. 评估协议

| 项 | 说明 |
|---|---|
| Fold 切分 | 有序 pair 列表按 **连续 10 折** 切分（LFW 为 600/折，CFP 为 700/折），覆盖全部 pair 且互不重叠 |
| 阈值选择 | 每折仅用**其余 9 折（训练折）**，最大化准确率；候选为相邻唯一分数中点及上下界 |
| 测试 | 用训练折选出的阈值评估该折，逐折记录 Accuracy |
| 汇总 | 10 折 Accuracy 的 **mean / std / min / max** |
| 可复现 | 无随机性（连续切分 + 确定性 tie-break：同准确率取更接近 0 的阈值） |
| 协议声明 | **采用标准 LFW 10-fold 连续切分**；`.bin` 的 pair 顺序与官方 `pairs.txt` 一致（本实现不额外打乱） |

> 泄漏检查：测试折的 pair 不参与该折阈值选择；测试 `test_inverting_test_labels_does_not_change_threshold` 验证翻转测试折标签不会改变其阈值。

## 3. 测试（15 项，全部通过）

| 类别 | 用例 |
|---|---|
| Fold | 覆盖性/互斥性、非法规模 |
| 阈值 | 已知可分数据、长度不匹配、空输入、**排序扫描与暴力搜索等价**（20 组随机数据） |
| 10-fold | 完全可分准确率=1、阈值仅来自训练折、翻转测试标签不改变阈值 |
| Embedding | 维度/有限性/归一化、pair 分数 = 手算点积、未归一化拒绝、合成集准确率=1、从文件评估 |
| CPU/CUDA | 同一模型双端 embedding 最大差 < 1e-3（CUDA 实机执行） |

命令：
```powershell
python -m pytest tests/test_evaluation.py -q
# 15 passed
```

## 4. 性能修正（过程中发现）

初版 `best_threshold` 为 O(候选数 × pair 数) 暴力搜索，单次六集评估约 **10 分钟**。
已改为排序前缀扫描的 **O(n log n)** 实现，并保留暴力对照测试；单次六集评估降至 **43 s**（含 72k 张图 Embedding 提取）。

## 5. 基线结果

**权重来源（重要）**：`%TEMP%\opencode\taskbook2\stage1\resume\checkpoints\last.pt`
—— 阶段 1 的 **Epoch 2** checkpoint（`epoch=2, global_step=15330, samples_seen=981120`）。
**该权重只训练了 2 个 Epoch，不代表收敛性能**；仅用于打通评估链路与提供参考基线。

命令：
```powershell
python scripts/evaluate_verification.py \
  --checkpoint <stage1/resume/checkpoints/last.pt> \
  --bins-dir <faces_webface_112x112> --device cuda --batch-size 256 \
  --json <stage2/baseline_epoch2.json>
```

| 验证集 | pair 数 | Mean Accuracy | Std | Min | Max |
|---|---:|---:|---:|---:|---:|
| LFW | 6,000 | **89.58%** | 1.10% | 87.83% | 91.17% |
| AgeDB-30 | 6,000 | **66.38%** | 1.90% | 62.83% | 68.83% |
| CFP-FF | 7,000 | **89.30%** | 1.11% | 88.00% | 91.43% |
| CFP-FP | 7,000 | **77.23%** | 1.88% | 75.14% | 81.14% |
| CALFW | 6,000 | **70.87%** | 1.23% | 68.67% | 72.33% |
| CPLFW | 6,000 | **67.57%** | 2.18% | 64.00% | 71.00% |

六集平均：**76.82%**（仅作链路验证参考）。

## 6. 元数据记录

- 评估 CLI 的 JSON 输出包含：checkpoint 路径、`format_version`、`epoch`、`global_step`、`samples_seen`、`model_config`、`training_config`、device、batch_size、每集协议与逐折结果。
- **未修改** 现有 CSV Logger（保持原有 6 列兼容），实验元数据写入独立 JSON。

## 7. 限制

| 项 | 说明 |
|---|---|
| 权重未收敛 | 2 个 Epoch，指标偏低属预期；不得作为最终性能 |
| Fold 顺序假设 | 采用 `.bin` 内的 pair 顺序做连续切分；若某版本 `.bin` 曾被打乱，需重新对齐 |
| 阈值策略 | 仅最大化准确率；未实现 EER 阈值或 TAR@FAR（任务书未要求） |
| CPU/CUDA | 仅验证 embedding 容差，未做全流程 CPU 评估 |

## 8. 结论

评估链路（读取 → 预处理 → Embedding → 归一化 → 余弦 → 10-fold → 阈值 → 指标）已打通并通过 15 项测试；六验证集基线可复现。

**未发现阻断问题。**
