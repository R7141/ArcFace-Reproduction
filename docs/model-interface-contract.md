# 模型接口契约（阶段 2.5 冻结）

| 项 | 值 |
|---|---|
| 契约版本 | **1.0** |
| 冻结阶段 | 2.5（2026-12-02） |
| 适用代码 | `models/backbone.py`、`models/heads.py`、`models/factory.py`、`models/face_recognition.py` |
| 契约测试 | `tests/test_interface_contract.py`（6 项） |
| 状态 | A 端（CPU）已验证；**B 端（RTX 5070）待验证**，见 §11 |

> 本文件冻结张量形状、预处理、调用语义与 checkpoint 字段。任何影响这些内容的改动
> 都必须先回到对应阶段评审，不能在各成员机器上各自解释。

---

## 1. 不可变常量

| 常量 | 值 | 来源 |
|---|---|---|
| 输入尺寸 | `112 × 112` | 论文 / 项目约定 |
| 输入通道 | 3（RGB） | 项目约定 |
| 特征维度 | 512 | 论文 / 项目约定 |
| `scale`（s） | 64.0 | 论文（沿用 CosFace 设置） |
| `margin`（m） | 0.5 rad（≈28.65°） | 论文在 CASIA 上的最优值 |
| 骨干 | ResNet18 + GAP + BN1d(512) + Dropout(0.4) + Linear(512,512) + BN1d(512) | 项目工程选择（GAP 非论文要求） |
| 损失 | `torch.nn.functional.cross_entropy`，头只输出 logits | 项目约定 |

`num_classes` 由数据集决定，不是常量；它在训练开始时固定并写入 checkpoint。

---

## 2. 输入契约

### 2.1 张量

| 项 | 要求 |
|---|---|
| 形状 | `[B, 3, 112, 112]`，`B >= 1` |
| dtype | `torch.float32`，必须与模型参数 dtype 一致（不自动转换） |
| 通道顺序 | **RGB**（禁止 BGR） |
| 设备 | 与模型同一设备（由调用方 `.to(device)` 保证） |

### 2.2 预处理（本项目约定，A/B 共同遵守）

论文只说明使用 5 点对齐后的 `112×112` 归一化人脸裁剪，**未规定**像素归一化参数。
因此由本项目冻结如下流程，数据管线（3.1）、训练（3.2）、评估（3.4）、演示（3.5）
必须完全一致：

1. 解码为 RGB 三通道；
2. 人脸检测/关键点对齐后裁剪并缩放到 `112×112`（上游完成）；
3. `uint8 [0,255]` → `float32`，除以 `255.0`；
4. 逐通道归一化：`mean = (0.5, 0.5, 0.5)`，`std = (0.5, 0.5, 0.5)`；
5. 结果范围 `[-1, 1]`，形状 `[3,112,112]`，批处理后 `[B,3,112,112]`。

```python
# 参考实现（数据管线中必须与此一致）
x = x.float().div_(255.0)
x = (x - 0.5) / 0.5
```

> 该参数是**工程约定**，不是论文数值；报告中不得写成「论文预处理」。

---

## 3. 输出契约

| 输出 | 形状 | 是否归一化 | 是否含 margin | 用途 |
|---|---|---|---|---|
| 分类 logits | `[B, C]` | — | ArcFace 训练时目标类含 margin | 训练 / 闭集打分 |
| 原始 embedding | `[B, 512]` | 否 | 否 | 特征提取（阶段 2.1 契约） |
| 归一化 embedding | `[B, 512]` | 是（L2） | 否 | 余弦相似度、验证、检索 |

- logits **未经 softmax**，直接送入 `cross_entropy`；
- 归一化只在 `extract_features(normalize=True)` 中发生，Backbone 输出永远不归一化；
- 分类 logits 与验证 embedding 是两条不同路径，禁止混用。

---

## 4. 模型 API 契约

```python
from models import FaceRecognitionModel

model = FaceRecognitionModel(
    num_classes: int,              # >= 2
    head_type: str = "arcface",    # "softmax" | "norm_softmax" | "arcface"
    embedding_dim: int = 512,
    scale: float | None = None,    # None -> 64；softmax 传值报错
    margin: float | None = None,   # None -> 0.5；仅 arcface 可传
)
```

| 调用 | 行为 |
|---|---|
| `model(images, labels)` | 返回 `[B,C]` logits；ArcFace 目标类加 margin |
| `model(images)` + `eval()` | ArcFace 返回 `s·cosθ`（无 margin）；Softmax/Norm 正常返回 logits |
| `model(images)` + `train()` + ArcFace | **抛 `ValueError`**（训练必须给 labels） |
| `model.extract_features(images)` | `[B,512]` 原始特征 |
| `model.extract_features(images, normalize=True)` | `[B,512]` 单位范数特征 |
| `model.to(device)` | 支持 CPU/GPU 迁移，模型内部无设备硬编码 |

公开属性（可追溯配置）：`head_type`、`num_classes`、`embedding_dim`、
`scale`、`margin`（Softmax 的 `scale`/`margin` 为 `None`）。

### 4.1 异常契约

| 情况 | 异常 |
|---|---|
| 图像不是 4D / 通道数不为 3 / 尺寸不是 112×112 / dtype 不匹配 | `ValueError` / `TypeError`，由 Backbone 抛出 |
| `B == 0` | `ValueError: images batch size must be >= 1` |
| ArcFace 训练态缺 labels | `ValueError: ... requires labels in training mode` |
| ArcFace labels dtype 非 `torch.long` | `TypeError` |
| ArcFace labels 形状不是 `[B]` / 数量不匹配 / 越界 `[0,C)` | `ValueError` |
| 未知 `head_type` | `ValueError` |

Softmax / Norm-Softmax 前向接受并忽略 `labels`（便于统一训练循环），不对其做校验。

---

## 5. 分类头契约

| head | logits | bias | scale | margin | labels |
|---|---|---|---|---|---|
| `softmax` | `W x + b` | 有 | 无 | 无 | 忽略 |
| `norm_softmax` | `s · ⟨x̂, ŵ⟩` | 无 | 64 | 0 | 忽略 |
| `arcface` | 目标类 `s·cos(θ+m)`，其余 `s·cosθ` | 无 | 64 | 0.5 | 训练必需 |

- 权重布局：余弦头为 `[512, C]`（逐列归一化，`dim=0`）；Softmax 使用 `nn.Linear` 的 `[C,512]`。
- ArcFace 使用三角展开，不调用 `arccos`；`sqrt` 输入裁剪到 `[-1+1e-7, 1-1e-7]`；
  `θ+m > π` 时返回**原始**余弦（工程保护，不是论文 Algorithm 1 原样实现）。
- `margin=0` 时 ArcFace 与 Norm-Softmax 数值完全一致（含边界）。

---

## 6. 身份标签与类别映射

1. 类别映射文件固定为 `data/manifests/class_to_idx.json`（3.1 生成）；
2. 键按身份目录名做**固定排序**（Unicode 码点升序），值从 0 开始连续编号；
3. 映射一旦用于训练即冻结，不得在训练中途重新生成；
4. checkpoint 必须记录映射文件的 **SHA-256**，用于反查；
5. LFW 是验证协议数据，只使用身份名与 pairs 标签，**不进入** CASIA 分类头的 `num_classes`；
6. 训练标签与验证标签语义不同：前者是分类索引，后者是 same/different。

---

## 7. 训练循环调用方式（3.2 实现）

```python
model.train()
logits = model(images, labels)          # [B,C]，ArcFace 已加 margin
loss = F.cross_entropy(logits, labels)  # 标量
loss.backward()
optimizer.step()
```

```python
model.eval()
with torch.no_grad():
    emb = model.extract_features(images, normalize=True)  # [B,512]
    sim = emb @ emb.t()                                   # 余弦相似度
```

模型内部**不创建** optimizer、scheduler、loss 或 dataloader。

---

## 8. Checkpoint 契约（3.2 实现）

推荐保存一个字典，而不是裸 `state_dict`：

```jsonc
{
  "format_version": 1,
  "model": {
    "state_dict": "<torch state_dict>",
    "head_type": "arcface",
    "num_classes": 10575,
    "embedding_dim": 512,
    "scale": 64.0,
    "margin": 0.5
  },
  "class_mapping": {
    "path": "data/manifests/class_to_idx.json",
    "sha256": "<hex>"
  },
  "preprocessing": {
    "input_size": [112, 112],
    "color": "RGB",
    "scale": "1/255",
    "mean": [0.5, 0.5, 0.5],
    "std": [0.5, 0.5, 0.5]
  },
  "training": {
    "epoch": 0,
    "global_step": 0,
    "optimizer": "<state_dict or null>",
    "scheduler": "<state_dict or null>",
    "amp_scaler": "<state_dict or null>",
    "seed": 42,
    "experiment_id": "<id>"
  }
}
```

规则：

- **推理导出**至少需要 `model.state_dict` + 模型超参 + 类别映射 + 预处理配置；
- **恢复训练**还必须包含 optimizer / scheduler / epoch / global_step / AMP scaler；
- 只保存 `state_dict`、缺少映射或预处理信息的权重**不允许**作为交付物；
- 同一实验的配置、日志、checkpoint 必须能通过 `experiment_id` 互相追溯。

---

## 9. 设备与精度

- 模型代码不含 `.cuda()`、`device='cuda'` 等硬编码；设备迁移由调用方完成；
- CPU 推理必须可用（已验证）；
- 训练模式下 `B=1` 会因 `BatchNorm1d` 抛 `ValueError`，这是既定行为，不是缺陷；
- AMP 由训练器管理（3.2）：若启用，分类头的 margin 计算保持在 fp32，且不得悄悄改变
  其他模块 dtype；该策略需在 3.2 实测确认；
- 阈值、相似度、评估均在 CPU/GPU 上数值一致（浮点误差范围内）。

---

## 10. 环境与版本

| 项 | 值 |
|---|---|
| 解释器 | `A:\Miniconda3\envs\arcface-a\python.exe` |
| Python | 3.13.18 |
| PyTorch | 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| CUDA | 本机不可用（CPU-only） |

> 本机 PATH 上另有 `A:\新建文件夹\python.exe`（torch 2.14.1 / torchvision 0.29.1），
> **不属于项目环境**，所有命令必须使用完整路径。

---

## 11. A/B 联调记录

### A 端（Windows 11，CPU）

| 项 | 结果 |
|---|---|
| import / 实例化 | 通过 |
| 三种 head 组合前向 | 通过 |
| forward → CE → backward → optimizer.step | 通过（`tests/test_model_smoke.py`） |
| 特征提取 + L2 归一化 + 余弦相似度 | 通过 |
| 全量测试 | **117 项通过** |
| 命令 | `A:\Miniconda3\envs\arcface-a\python.exe -m unittest discover -s tests -t . -v` |

### B 端（RTX 5070）

**状态：未执行。** 当前会话没有该设备，无法代替 B 验证。B 需执行：

```bash
python -m unittest tests.test_interface_contract -v
python -m unittest tests.test_model_smoke -v
```

并确认：

1. 使用同一 `head_type` / `num_classes` / `embedding_dim` / `scale` / `margin` 可实例化；
2. 随机 batch 完成一次 forward/backward/optimizer step；
3. 输出形状与 §3 一致；
4. 设备为 `cuda` 时数值 finite，且无需改动模型代码。

在 B 回填结果之前，本契约的「A/B 双端一致」一项**未完成**。

---

## 12. 变更管理

1. 本契约冻结后，改变输入尺寸、预处理、输出形状或头语义，必须先回到对应阶段
   （2.1 / 2.2 / 2.3）评审并升级契约版本；
2. 允许的增量变更（新增可选方法、日志字段）需升版本号并在本文件记录；
3. 任何成员不得在自己的机器上私自修改预处理或标签映射；
4. 契约测试 `tests/test_interface_contract.py` 是回归门槛，修改契约必须同步修改测试。
