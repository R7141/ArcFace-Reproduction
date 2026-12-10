# 阶段 2.4：CPU 端到端 Smoke 验证报告

> 目的：验证已验收的 Backbone + 三种分类头在**真实张量尺寸**下能完成
> `zero_grad → forward → loss → backward → optimizer.step` 与推理路径。
>
> **本报告不是训练实验，也不代表任何准确率。** 数据为固定种子的随机张量，
> 不涉及 CASIA-WebFace / LFW，不下载任何数据集。

---

## 1. 环境

| 项 | 值 |
|---|---|
| 操作系统 | Windows 11（`Windows-11-10.0.26300-SP0`） |
| 解释器 | `A:\Miniconda3\envs\arcface-a\python.exe` |
| Python | 3.13.18 |
| PyTorch | 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| CUDA | `False`（CPU-only） |
| torch 线程数 | 16 |
| GPU 显存 | **N/A**（CPU 环境，无 CUDA 显存可记录） |

> 注意：必须使用上面的完整解释器路径。本机 PATH 上还存在另一份
> `A:\新建文件夹\python.exe`（torch 2.14.1 / torchvision 0.29.1），不属于项目环境。

## 2. 运行命令

```bash
A:\Miniconda3\envs\arcface-a\python.exe -m unittest tests.test_model_smoke -v
```

结果：

```
Ran 5 tests in 4.437s
OK
```

全量回归：

```bash
A:\Miniconda3\envs\arcface-a\python.exe -m unittest discover -s tests -t . -v
```

见第 6 节。

## 3. 优化步骤结果

配置：`B=4`、`C=8`、`112×112`、SGD `lr=0.01`、`CrossEntropyLoss`、连续 3 步。
随机种子 `1234`，输入由 `torch.Generator(seed=0)` 生成。

| head | 参数量 | 参数张量 | 更新张量 | loss（step1→3） | 梯度范数（step1→3） | 单步耗时 | 推理耗时 |
|---|---|---|---|---|---|---|---|
| softmax | 11,445,320 | 68 | **68 / 68** | 2.0771 → 1.6494 → 0.5946 | 295.63 → 146.34 → 47.62 | 165.5 ms | 46.8 ms |
| norm_softmax | 11,445,312 | 67 | **67 / 67** | 4.9225 → 5.7060 → 0.0044 | 2920.31 → 667.35 → 1.67 | 134.5 ms | 35.1 ms |
| arcface | 11,445,312 | 67 | **67 / 67** | 35.4217 → 34.3583 → 29.6582 | 2536.61 → 723.12 → 350.07 | 146.2 ms | 39.6 ms |

说明：

- **参数量差异 8**：Softmax 头部带 `bias`（8 个类别 → 8 个参数），余弦头无 bias。
- **全部可训练参数张量都被更新**：断言为 `changed == trainable_count`，不是抽样。
- `loss` 与梯度范数是 3 步的**参考值**：`lr=0.01` 只是 smoke 用的固定值，未调参；
  `norm_softmax` 第 2 步 loss 短暂上升属于正常噪声，3 步不足以说明收敛性。
- ArcFace 初始 loss 明显更大（35.4），因为初始夹角接近 90° 且 `s=64`、`m=0.5`，
  这是该损失的正常量级，不是数值异常。
- 耗时为本机（CPU、16 线程）参考值，随机器负载波动，**不能作为 GPU 性能结论**。

## 4. 推理路径

`model.eval()` + `extract_features` 验证结果：

| 检查 | 结果 |
|---|---|
| 原始 embedding | `[4, 512]`，范数不为 1（未归一化） |
| `normalize=True` | `[4, 512]`，每行范数与 1 的偏差 < 1e-5 |
| 余弦矩阵 `E·Eᵀ` | 对角线 `[1.000000, 1.000000]`，对称，元素 ∈ [-1, 1] |
| 分类 logits | `[4, 8]`，finite |

推理路径与分类路径严格分离：`extract_features` 不经过分类头，logits 不用于验证。

## 5. batch size = 1

| 模式 | 结果 |
|---|---|
| `train()` + ArcFace + labels | 抛出 PyTorch 原生 `ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 512])` |
| `eval()` + 无 labels | 正常：logits `[1, 8]`、归一化特征 `[1, 512]`，均 finite |

结论：这是 `nn.BatchNorm1d` 在训练模式下无法用单样本估计统计量的**既定行为**，
不是模型缺陷。训练必须使用 `B > 1`；单样本推理使用 `eval()`。
测试显式断言了该异常，没有吞掉它。

## 6. 全量测试

```bash
A:\Miniconda3\envs\arcface-a\python.exe -m unittest discover -s tests -t . -v
```

| 文件 | 用例数 |
|---|---|
| `tests/test_backbone.py` | 23 |
| `tests/test_heads.py` | 45 |
| `tests/test_factory.py` | 16 |
| `tests/test_model.py` | 22 |
| `tests/test_model_smoke.py` | 5 |
| **合计** | **111** |

（执行时 `Ran 111 tests ... OK`，与 discover 计数一致。）

## 7. 可重复性

- 所有输入由固定 `torch.Generator` 生成；
- 模型初始化、Dropout 使用固定 `torch.manual_seed(1234)`；
- `test_smoke_is_repeatable_with_fixed_seed` 断言：同一 head 两次独立运行的
  首步 loss **完全相等**；
- 同一机器、同一环境、同一种子下结果可复现。

## 8. 限制与未覆盖项

1. 仅 CPU、随机数据，不构成任何识别精度结论；
2. 未启用 AMP、未启用多卡、未做长训练；
3. 未测量内存峰值（CPU 环境，报告以 N/A 标注）；
4. `lr=0.01` 只用于稳定地完成一次优化步骤，不是训练阶段采用的超参；
5. 时序数据受系统负载影响，仅作工程记录。

## 9. 复现方式

```bash
cd <USER_HOME>\Desktop\ArcFace-Reproduction
A:\Miniconda3\envs\arcface-a\python.exe -m unittest tests.test_model_smoke -v
```
