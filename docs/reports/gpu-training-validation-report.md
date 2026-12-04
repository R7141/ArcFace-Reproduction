# GPU 训练验证报告（三种分类头 / FP32 / AMP / 断点恢复）

> 对应阶段 3–5 与阶段 7 自动化测试；全部数据为本机实测。

## 1. 三种分类头 GPU 单步验证（阶段 3）

真实数据一个 Batch（bs=16），项目现有 `FaceRecognitionModel` + `F.cross_entropy`：

| 分类头 | 实测类 | logits | loss | 梯度 | 参数更新 | 峰值显存 | 单步耗时 |
|---|---|---|---:|---|---|---|---:|
| Softmax | `SoftmaxHead` | `[16,10572]` cuda fp32 有限 | 9.341 | 68/68 有限 | 68/68 变化 | 0.339/0.404 GB | 427.9 ms\* |
| Norm-Softmax | `NormSoftmaxHead` | 同左 | 13.330 | 67/67 有限 | 67/67 变化 | 0.337/0.402 GB | 149.1 ms |
| ArcFace | `ArcFaceHead` | 同左 | 43.980 | 67/67 有限 | 67/67 变化 | 0.337/0.402 GB | 173.8 ms |

\* 首个头含 CUDA kernel 预热。

- 输入均为 `cuda:0`、`[16,3,112,112]`、float32；标签 `int64`，范围 1,241–10,223 < 10,572。
- 三种头独立构建模型与优化器，互不影响。

## 2. AMP dtype 问题与修复

**问题**：`use_amp=true` 时首个前向即失败：

```
TypeError: ArcFaceHead: expected features dtype torch.float32, got torch.float16;
           inputs are not converted automatically.
```

三种头均复现（`SoftmaxHead` / `NormSoftmaxHead` / `ArcFaceHead`），官方 `scripts/train.py` 退出码 1。

**根因**：autocast 使 backbone 输出 float16，`FaceRecognitionModel.forward` 直接传入分类头，而 `models/heads.py` 的 `_validate_features` 要求 float32 且不自动转换；与接口契约 §9「AMP 下分类头保持 FP32」不符。

**修复**（仅一个文件，`models/face_recognition.py`）：

```python
features = self._backbone_features(images)

# Keep classification-head calculations in FP32 when AMP is enabled.
# The backbone can still benefit from autocast mixed precision.
with torch.autocast(device_type=features.device.type, enabled=False):
    features = features.float()
    ...
```

修复后三种头 AMP 小规模验证（各 5 批）：头输入与 logits 均为 **float32**、loss 有限、参数均更新。

## 3. FP32 基线（阶段 4，100 Batch）

| 指标 | 实测 |
|---|---|
| 配置 | bs=32、nw=0、cuda、`use_amp=false` |
| Batch 数 | 100（3,200 样本） |
| 平均 Batch 耗时 | 41.20 ms |
| 吞吐 | 769.7 samples/s |
| 峰值显存 | 0.482 / 0.539 GB |
| Loss | 平均 74.92，范围 42.92–82.02，**全部有限** |
| 梯度 | 6,700 次累积，非有限 **0** |
| 参数更新 | 67/67 变化 |

## 4. AMP 完整 Epoch（阶段 4）

| 指标 | 实测 |
|---|---|
| 入口 | `python scripts/train.py --config <临时> --device cuda` |
| 退出码 | 0 |
| Epoch | 1/1 完成 |
| Batch 数 | **15,331** |
| 样本数 | 490,592 |
| 时长 | **583.39 s** |
| Loss | 平均 **44.805**，非有限 **0** |
| autocast | 15,331 次，float16 |
| 分类头输入 / logits | float32 / float32 |
| GradScaler | 65536 → 8192；9 次溢出跳步 |
| 实际参数更新 | **15,322 次**（15,331 − 9） |
| 吞吐 | 841.5 samples/s |
| 产物 | `last.pt` + `checkpoint_epoch_0001.pt`（各约 135 MB）；CSV 1 行 |

Loss 轨迹：前 50 批均值 68.7（峰值 79.85），500 批后回落至 ~48.8，末期 ~43.6 —— 属 `lr=0.1` 初期偏激进的正常现象，不是 AMP 缺陷。

## 5. 断点恢复（阶段 5）

使用阶段 4 的 `last.pt`，官方 `--resume`，`epochs=2`：

| 检查项 | 结果 |
|---|---|
| 恢复后 epoch | 1 → **2**（只跑 epoch 2） |
| global_step | 15,331 → **30,662** |
| samples_seen | 490,592 → **981,184** |
| 模型参数 | 校验和 `-671.7631` == checkpoint ✅ |
| 优化器状态 | 67 项，`momentum_buffer` 在 **cuda:0** ✅ |
| Scheduler | `last_epoch` 1 → 2 ✅ |
| GradScaler | 8192 恢复 → 结束 16,384 ✅ |
| CUDA RNG | 1 个设备，保存/恢复成功 ✅ |
| CSV | epoch 1（对账重建，数值与阶段 4 完全一致）+ epoch 2 ✅ |
| Epoch 2 时长 / Loss | 554.29 s / 平均 43.084（非有限 0） |
| 阶段 4 产物 | 未被覆盖（时间戳保持 14:01:37） |

## 6. 自动化测试（阶段 7）

### 6.1 指定重点文件

| 测试文件 | 结果 |
|---|---|
| `test_training_optim.py` | 10 passed |
| `test_training_logger.py` | 9 passed |
| `test_training_checkpoint.py` | 26 passed + 17 subtests |
| `test_training_trainer.py` | 11 passed + 3 subtests |
| `test_train_script.py` | 2 passed |
| `test_data_factory.py` | 23 passed |
| `test_recordio_synthetic.py` | 64 passed + 6 subtests |
| **合计** | **145 passed + 26 subtests，0 failed** |

### 6.2 完整测试集

| 运行方式 | 结果 |
|---|---|
| 默认（未设数据集环境变量） | **338 passed, 14 skipped**, 104 subtests, 46.90 s |
| 设置 `ARCFACE_DATASET_ROOT` 后 | **351 passed, 1 skipped**, 104 subtests, 95.35 s |

**Skip 明细**：

| 数量 | 原因 |
|---:|---|
| 9 | `test_recordio_real.py`：`set ARCFACE_DATASET_ROOT to run against the real dataset` |
| 4 | `test_training_real.py`：同上 |
| 1 | `test_training_real.py`（目录数据集）：`no real directory dataset on this machine` |

> 前 13 项在设置数据集变量后**实际执行并通过**；剩余 1 项需要 `<root>/<identity>/<image>` 原始目录数据（本机只有 RecordIO 包），属合理跳过。

### 6.3 CUDA 专项测试是否真正执行

```
tests/test_training_trainer.py::TrainerTest::test_cuda_amp_smoke   PASSED
1 passed, 8 warnings in 4.98s
```

- 该测试带有 `@unittest.skipUnless(torch.cuda.is_available(), ...)`，本机 CUDA 可用 → **实际执行并通过**，未计入 skipped。
- 其余 CUDA 相关断言（`test_device_resolution`、`pin_memory` 解析）在同一环境下按 GPU 分支执行。

## 7. 已知问题

| # | 问题 | 影响 | 建议 |
|---|---|---|---|
| 1 | AMP 修复（`models/face_recognition.py`）目前仅为**本地未提交改动** | 其他机器 / main 分支上 AMP 仍会失败 | 提交并评审合入，同时补一条 AMP dtype 回归测试 |
| 2 | `lr=0.1` 在 bs=32 时初期 loss 冲高至 ~80 | 训练稳定性 | 正式训练前评估 warmup 或降低初始 lr（团队决策） |
| 3 | 默认配置 `dataset_root` 指向不存在的路径 | 直接运行会失败 | 确定数据目录约定或改用绝对路径配置 |
| 4 | GradScaler 早期有 9 次溢出跳步 | 正常现象（已自动恢复） | 无需修改；如需更平稳可调整初始 scale |

## 8. 结论

三种分类头均完成真实数据 GPU 训练更新；FP32 与 AMP 均通过（AMP 需修复后，且修复已实测有效）；checkpoint 可保存、可恢复，CSV/Epoch/step/samples 完全一致。
