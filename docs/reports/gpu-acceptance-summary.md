# 成员 B GPU 验收总结报告

| 项 | 值 |
|---|---|
| 结论 | **有条件通过** |
| 日期 | 2026-12-04 |
| 机器 | Windows 11 / RTX 5070 Laptop GPU（8 GB） |
| 环境 | `D:\ANACONDA\envs\mygame` / Python 3.13.18 / torch 2.9.1+cu130 |
| 项目 | `E:\E盘桌面\机器学习\大作业\ArcFace-Reproduction`（main @ `ec18f79`） |
| 阶段 | 0–7 全部执行完毕 |

---

## 一、八个必答问题

### 1. GPU 环境是否可用？

**是。** RTX 5070 Laptop（sm_120）被 PyTorch 正确识别；CUDA 前向/反向/梯度/同步实测通过；`arch_list` 含 `sm_120`；驱动 582.05、CUDA 运行时 13.0、cuDNN 91200。

### 2. 三种分类头是否通过 GPU 训练验证？

**是。** Softmax / Norm-Softmax / ArcFace 均在真实数据上完成 `forward → CE → backward → optimizer.step`：
logits `[16,10572]` fp32 有限、梯度 67–68 个参数全部有限且更新、loss 分别为 9.341 / 13.330 / 43.980。

### 3. FP32 和 AMP 是否通过？

**是（AMP 需先应用一处修复）。**

- FP32：100 批实测 41.20 ms/batch、769.7 samples/s、峰值 0.482/0.539 GB、loss 与梯度全有限。
- AMP：完整 1 Epoch（15,331 批 / 490,592 样本 / 583.39 s / loss 44.805）通过；GradScaler 65536→8192，9 次溢出跳步后稳定。
- 前提：`models/face_recognition.py` 的「分类头强制 FP32」修复。**该修复目前仅为本地未提交改动**。

### 4. Checkpoint 是否能够保存和恢复？

**是。** 阶段 4 保存 `last.pt` + periodic；阶段 5 用 `--resume` 恢复并再跑 1 个 Epoch：模型校验和一致、优化器 67 项（`momentum_buffer` 在 cuda:0）、Scheduler 1→2、GradScaler 8192→16384、CUDA RNG 恢复成功。

### 5. CSV、Epoch、global_step、samples_seen 是否一致？

**是。**

| 指标 | 阶段 4 | 阶段 5 |
|---|---|---|
| epoch | 1 | 2 |
| global_step | 15,331 | 30,662 |
| samples_seen | 490,592 | 981,184 |
| CSV 行数 | 1 | 2（epoch 1 对账重建 + epoch 2 追加） |

CSV 与 checkpoint 的 `epoch_stats` 逐字段一致，无重复/遗漏。

### 6. 推荐的 Batch Size 是多少？

| 场景 | 推荐 |
|---|---|
| 默认 / 稳妥 | **bs=32** |
| 推荐起点（吞吐优先） | **bs=64**（AMP 下 1,459 samples/s、0.51 GB） |
| 极限吞吐 | bs=128 + AMP（1,586 samples/s、0.83 GB） |
| 小 batch（16） | 不建议开 AMP（吞吐 −8.4%） |

依据为阶段 6 实测，且测试条件为 `num_workers=0`。

### 7. 是否存在需要成员 A 修复的问题？

**有一项必须先处理，其余为建设性建议。**

| 优先级 | 问题 | 需要谁 | 说明 |
|---|---|---|---|
| **必须** | AMP dtype 修复未合入 | 成员 A 评审并提交 | 改动仅 `models/face_recognition.py`（`autocast(enabled=False)` + `features.float()`），当前只存在于成员 B 本地工作区；未合入则 main / 其他机器 AMP 仍失败 |
| 建议 | 缺少 AMP dtype 回归测试 | 成员 A | 防止修复被回退 |
| 建议 | `lr=0.1` 初期 loss 冲高至 ~80 | 双方决策 | 前 500 批从 43 冲高到 ~80 后回落；可考虑 warmup 或降低初始 lr |
| 建议 | 默认 `configs/train.yaml` 的 `dataset_root` 指向不存在的 `data/raw/...` | 双方 | 正式训练前确定数据目录约定 |

### 8. 是否具备进入后续正式训练的条件？

**具备（有条件）。** 环境、数据、三种头、FP32/AMP、断点恢复、CSV 一致性均已验证通过；只需满足下列条件即可开始正式训练：

1. 合入 AMP 修复并通过评审；
2. 明确正式训练使用的数据根目录配置；
3. 确定初始学习率 / warmup 策略；
4. 若采用 bs>64 或需要更高吞吐，先开启 `num_workers>0` 并复测（阶段 6 为 nw=0 条件）。

---

## 二、自动化测试统计（阶段 7）

### 指定重点文件

| 文件 | 通过 |
|---|---:|
| `test_training_optim.py` | 10 |
| `test_training_logger.py` | 9 |
| `test_training_checkpoint.py` | 26（+17 subtests） |
| `test_training_trainer.py` | 11（+3 subtests） |
| `test_train_script.py` | 2 |
| `test_data_factory.py` | 23 |
| `test_recordio_synthetic.py` | 64（+6 subtests） |
| **合计** | **145 passed / 0 failed，26 subtests** |

### 完整测试集

| 运行 | 结果 |
|---|---|
| 默认 | **338 passed, 14 skipped**, 104 subtests |
| 设 `ARCFACE_DATASET_ROOT` | **351 passed, 1 skipped**, 104 subtests |

Skip 明细：

- 9 项 `test_recordio_real.py`：未设 `ARCFACE_DATASET_ROOT`；
- 4 项 `test_training_real.py`：同上；
- 1 项目录数据集测试：本机无 `<root>/<identity>/<image>` 原始目录数据。

> 设置数据集变量后前 13 项**实际执行并通过**，仅保留 1 个合理跳过。

### CUDA 专项确认

```
tests/test_training_trainer.py::TrainerTest::test_cuda_amp_smoke   PASSED (1 passed)
```

该用例带 `skipUnless(torch.cuda.is_available())`，本机 CUDA 可用 → **真实执行，未计入 skip**。

---

## 三、本次验收产生的报告

| 文件 | 内容 |
|---|---|
| `docs/reports/gpu-environment-report.md` | 硬件、驱动、CUDA、环境版本、模块导入、数据集路径 |
| `docs/reports/gpu-training-validation-report.md` | 三种头、FP32、AMP、断点恢复、测试统计 |
| `docs/reports/gpu-performance-report.md` | bs16/32/64(/128) × FP32/AMP 实测与推荐 |
| `docs/reports/gpu-acceptance-summary.md` | 本文件 |

历史报告 `docs/reports/dataset-adapter-test-report.md` 未改动。

---

## 四、关键命令

```powershell
# 测试（带真实数据）
$env:ARCFACE_DATASET_ROOT="E:\E盘桌面\机器学习\大作业\faces_webface_112x112\faces_webface_112x112"
python -m pytest tests -q

# AMP 完整 Epoch（阶段 4）
python scripts/train.py --config <temp>\train.amp_full.yaml --device cuda

# 断点恢复（阶段 5）
python scripts/train.py --config <temp>\train.resume.yaml `
    --resume <phase4>\amp_full\checkpoints\last.pt --device cuda
```

---

## 五、结论

**有条件通过。**

成员 B 侧的 GPU 验证已完成：环境可用、三种分类头可训练、FP32 与 AMP 均可完整跑通、checkpoint 可保存与恢复、CSV/epoch/step/samples 一致、性能数据完整。

进入正式训练前需完成：**合入 AMP 修复**、确认数据路径配置、确定学习率策略；如需更高吞吐，先开启多进程数据加载并复测。
