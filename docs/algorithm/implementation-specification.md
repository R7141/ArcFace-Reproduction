# ArcFace 复现实现规范（阶段二编码依据）

> 本文档对应阶段一任务 A4。**本阶段不写任何 Python 文件**，只固定接口、契约与约束，
> 供阶段二编码和验收直接照做。
>
> 公式依据：[`arcface-formula-derivation.md`](./arcface-formula-derivation.md)
> （下称「推导文档」）。算法对比依据：[`softmax-comparison.md`](./softmax-comparison.md)。

---

## 0. 范围与版本

| 项 | 值 |
|---|---|
| 框架 | PyTorch 2.15.0+cpu / TorchVision 0.29.2+cpu（conda 环境 `arcface-a`，不新增依赖） |
| Python | 3.13.18（conda 环境 `arcface-a`） |
| 骨干 | ResNet18 |
| 输入 | $[B, 3, 112, 112]$ RGB，float32 |
| 嵌入维度 | 512 |
| 核心损失 | ArcFace，$s=64$，$m=0.5$（弧度） |
| 对照损失 | Softmax（含 bias，不归一化） |
| 训练集 / 验证集 | CASIA-WebFace / LFW |
| 本阶段状态 | 仅规范，未实现 |

**代码须与本文档一致**。若阶段二发现规范有误，应先改本文档再改代码，并在提交说明中
记录变更原因。

---

## 1. 总体数据流

```
图像 [B,3,112,112]
   │
   ▼
ResNet18Backbone
   │  原始特征 f_raw [B,512]（未归一化）
   ▼
┌──────────────────┬───────────────────────┐
│ SoftmaxHead      │ ArcFaceHead           │
│  Linear(512→C)   │  归一化 f、归一化 W    │
│  含 bias         │  cos → 目标类加 m → ×s │
│  → logits [B,C]  │  → logits [B,C]        │
└──────────────────┴───────────────────────┘
   │
   ▼
CrossEntropyLoss(logits, labels) → 标量
```

关键约定：**归一化发生在 head 内部，backbone 输出始终是未归一化的原始特征**。
这样两个 head 共享同一 backbone 接口，切换损失不需要改 backbone。

---

## 2. 模块接口契约

### 2.1 张量契约表

| 模块 | 输入 | 输出 | 形状 | dtype |
|---|---|---|---|---|
| `Backbone` | `images` | `features` | `[B,3,112,112] → [B,512]` | float32 |
| `SoftmaxHead` | `features` | `logits` | `[B,512] → [B,C]` | float32 |
| `ArcFaceHead` | `features, labels` | `logits` | `[B,512], [B] → [B,C]` | float32 |
| `Loss`（交叉熵） | `logits, labels` | `loss` | `[B,C], [B] → []`（0 维标量） | float32 |
| 推理特征 | `images` | `embedding` | `[B,3,112,112] → [B,512]` | float32 |

### 2.2 接口签名（规范，非实现）

```python
class ResNet18Backbone(nn.Module):
    def forward(self, images: Tensor) -> Tensor:
        """images: [B,3,112,112] -> features: [B,512]（未 L2 归一化）"""

class SoftmaxHead(nn.Module):
    def __init__(self, embedding_dim: int = 512, num_classes: int = None, bias: bool = True): ...
    def forward(self, features: Tensor) -> Tensor:
        """features: [B,512] -> logits: [B,C]"""

class ArcFaceHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 512,
        num_classes: int = None,
        s: float = 64.0,
        m: float = 0.5,
        eps: float = 1e-7,
        use_condition_margin: bool = True,
    ): ...
    def forward(self, features: Tensor, labels: Tensor) -> Tensor:
        """features: [B,512], labels: [B] (int64) -> logits: [B,C]"""
```

设计取舍说明：

- **head 只输出 logits，不输出 loss**。损失由 `F.cross_entropy` 计算，这样：
  (a) 可以直接对 logits 做单元测试；(b) 便于后续替换成带 label smoothing 的交叉熵；
  (c) 与 PyTorch 惯例一致。
- **`labels` 只传给 `ArcFaceHead`**。`SoftmaxHead` 不需要 label，保持签名最小。
- 若阶段二希望统一训练循环，可再加一层 `CombinedModel`，但**不得改变**上述三个
  基础模块的签名与语义。

---

## 3. Backbone 规范

### 3.1 结构

```
ResNet18（ImageNet 风格，stride 配置按 112×112 输入调整）
  └─ 全局平均池化 → [B, 512]
  └─ BN1d(512)
  └─ Dropout(p)
  └─ Linear(512, 512)
  └─ BN1d(512)
  └─ 输出 features [B, 512]
```

依据：论文 §3.1 明确写「最后一层卷积后使用 BN–Dropout–FC–BN 结构得到 512-D 嵌入」。

**Dropout 比率**：论文未给出该值。本规范**暂定 $p=0.4$**，并**明确标记为工程参数
（project-defined hyperparameter）**，不得作为论文数值引用。

- 配置项：`dropout_p = 0.4`，默认值固定，阶段二可做一次小规模敏感性验证后定稿；
- 一致性：Softmax 与 ArcFace 两组实验**必须使用同一个 $p$**，否则破坏控制变量；
- 记录要求：报告与训练日志中写成「$p=0.4$（工程参数，论文未给出）」，不得简写为
  「论文设置」；
- 影响面：$p$ 同时影响两个模型，因此不改变二者对比的公平性，但会影响与本项目
  之外结果的横向可比性。

### 3.2 输入预处理（由 dataloader 负责，不属于 backbone）

- 尺寸：$112\times112$；
- 通道：RGB；
- 归一化：ImageNet 均值/方差，或 ArcFace 常用的 $0.5/0.5$ 缩放；
- **阶段二必须在配置中固定一种，并在报告中写明**，两种模型必须一致。

### 3.3 输出约束

- 输出**不得**在 backbone 内部做 L2 归一化；
- 输出 dtype 为 float32；
- 输出不得含 NaN/Inf（训练循环需断言）。

### 3.4 为什么输出不归一化

归一化是损失的一部分，不是特征提取的一部分。若在 backbone 内归一化，推理时
`embedding` 的语义会与训练时不一致（虽然数值上等价），且 `SoftmaxHead` 会意外获得
归一化输入，破坏对照实验的控制变量。

---

## 4. SoftmaxHead 规范

### 4.1 定义

$$
z = f_{\text{raw}} W^{\top} + b,
\qquad W \in \mathbb{R}^{C \times 512},\ b \in \mathbb{R}^{C}.
$$

- `nn.Linear(512, C, bias=True)`；
- **不做**特征归一化、**不做**权重归一化、**不乘** $s$、**不加** margin；
- 初始化：PyTorch 默认（Kaiming uniform + bias uniform）。

### 4.2 不变量

| 不变量 | 检查方式 |
|---|---|
| 输出形状 `[B, C]` | `assert logits.shape == (B, C)` |
| 无 NaN | `assert torch.isfinite(logits).all()` |
| 与 `nn.Linear` 数值一致 | 单元测试对比手工 `F.linear` |

### 4.3 与 ArcFaceHead 的参数对齐

两者权重量级相同（$512\times C$）。ArcFaceHead **没有 bias**，因此参数量少 $C$ 个。
报告中需说明这一点，避免「ArcFace 参数更多所以更好」的误读。

---

## 5. ArcFaceHead 规范（核心）

### 5.1 前向步骤（必须按此顺序）

```
输入: features [B,512] (float32), labels [B] (int64), s=64.0, m=0.5, eps=1e-7

1.  x_hat = F.normalize(features, p=2, dim=1, eps=1e-12)      # [B,512]，(D1)
2.  W_hat = F.normalize(self.weight, p=2, dim=0, eps=1e-12)  # [512,C]，(D2)
3.  cos   = x_hat @ W_hat                                    # [B,C]，(D3)
4.  cos_y = cos.gather(1, labels.view(-1,1)).squeeze(1)      # [B]，只取目标类
5.  cos_y = cos_y.clamp(-1+eps, 1-eps)                       # 防 NaN/梯度爆炸
6.  sin_y = torch.sqrt(1 - cos_y**2)                         # [B]，>=0
7.  phi_y = cos_y*cos(m) - sin_y*sin(m)                      # (D5')，等价 cos(θ+m)
8.  if use_condition_margin:                                 # 推导文档 §5.3
        phi_y = torch.where(cos_y >= -cos(m), phi_y, cos_y)
9.  logits = cos.scatter(1, labels.view(-1,1), phi_y.unsqueeze(1))  # 只替换目标类
10. logits = s * logits                                      # 尺度
11. return logits                                            # [B,C]
```

### 5.2 逐条约束

| 步骤 | 约束 | 违反后果 |
|---|---|---|
| 1 | 必须 `dim=1`，`eps=1e-12` | `dim=0` 会跨样本归一化，语义错误 |
| 2 | 必须 `dim=0`（逐列） | `dim=1` 会跨类归一化，类中心被错误耦合 |
| 2 | **不得原地修改** `self.weight` | 优化器状态失配、weight decay 失效 |
| 3 | 用矩阵乘而非逐类循环 | 性能差一个数量级 |
| 4 | 用 `gather` 而非 one-hot 乘法 | one-hot 产生 $[B,C]$ 中间量，显存浪费 |
| 5 | 必须夹紧 | `arccos`/`sqrt` 在 $\lvert c\rvert=1$ 处 `NaN` |
| 7 | 优先用 $z\cos m-\sqrt{1-z^2}\sin m$ | 直译 `arccos→+m→cos` 梯度爆炸风险更高 |
| 8 | 条件间隔默认开启 | $\theta+m>\pi$ 时目标 logit 反向上升 |
| 9 | 只替换目标类 | 若对所有类加 margin，几何语义完全错误 |
| 10 | $s$ 只乘一次 | 重复乘会放大到 $\pm4096$，softmax 完全饱和 |

### 5.3 与论文 Algorithm 1 的等价性说明

Algorithm 1 的写法是 `theta=arccos(cos_y)` → `cos(theta+m)`。本规范用 (D5') 的
三角展开替代，二者**数学恒等**（推导文档 §5.2 已证明），差异仅在数值路径：

- 论文写法在前向引入 $\arccos$，其导数在 $\lvert c\rvert\to1$ 处无界；
- 展开式只引入 $\sqrt{1-c^2}$，配合夹紧后梯度有界，且少一次超越函数调用。

**必须在报告中说明这是等价实现，不是算法改动。**

### 5.4 条件间隔的判定式

$\theta + m > \pi$ 等价于 $\cos\theta < \cos(\pi-m) = -\cos m$（$\cos$ 在 $[0,\pi]$
上单调递减）。因此无需计算 $\arccos$ 即可判断，避免额外的数值风险。
该分支触发时应累加计数器 `margin_skipped`，训练日志中输出。

> 该等价式要求 $0 < m \le \pi$。本项目 $m=0.5$ 满足；若将来把 $m$ 开放为可调，
> 需在配置校验中拒绝 $m \le 0$ 或 $m > \pi$，否则判定式失效。

### 5.5 不变量

| 不变量 | 期望 | 检查 |
|---|---|---|
| 特征单位化 | $\lVert \hat{x}_i\rVert_2 = 1 \pm 10^{-5}$ | 测试 |
| 权重单位化 | $\lVert \hat{W}_j\rVert_2 = 1 \pm 10^{-5}$ | 测试 |
| logit 有界 | $\lvert z\rvert \le s + 10^{-3}$ | 测试 |
| 目标类被替换 | $z_{i,y_i} \ne \cos_{i,y_i}$（$m>0$ 时） | 测试 |
| 非目标类不变 | $z_{i,j} = s\cos_{i,j}$（$j\ne y_i$） | 测试 |
| $m=0$ 退化 | 与 Norm-Softmax 输出差 $<10^{-5}$ | 测试 |
| 无 NaN | 全有限 | 断言 |

---

## 6. Loss 规范

### 6.1 定义

$$
\mathcal{L} = \frac{1}{B}\sum_{i=1}^{B}\mathrm{CE}\!\left(z_i, y_i\right),
\qquad \mathrm{CE}(z,y) = -\log\frac{e^{z_y}}{\sum_j e^{z_j}} .
$$

实现：

```python
loss = F.cross_entropy(logits, labels)   # reduction='mean'，返回 0 维标量
```

### 6.2 为什么必须用 `F.cross_entropy`

$s=64$ 时 $\lvert z\rvert \le 64$，任意两 logit 之差最大 $128$，
$\exp(128)\approx 3.9\times10^{55}$ 超过 float32 上限 $3.4\times10^{38}$。
手写 `exp` 后再归一化会溢出为 `inf`，`inf/inf` 得到 `NaN`。
`F.cross_entropy` 内部使用 log-sum-exp（先减最大值），不会溢出。

### 6.3 约束

- `reduction` 固定为 `'mean'`（与论文 Eq.3 的 $\frac{1}{N}\sum$ 一致）；
- 不得对 logits 再做 `softmax` 或 `log`；
- 不得在 logits 上做 `detach`；
- 返回值为 0 维张量（`loss.dim() == 0`），可反向传播。

---

## 7. 归一化规范汇总

| 对象 | 维度 | eps | 位置 | 是否原地 |
|---|---|---|---|---|
| 特征 `features` | `dim=1` | $10^{-12}$ | head 内部 | 否 |
| 权重 `weight` | `dim=0` | $10^{-12}$ | 每次前向 | **否** |
| 推理特征 | `dim=1` | $10^{-12}$ | 评测脚本 | 否 |

补充要求：

1. 归一化必须可微，**禁止 `with torch.no_grad()` 包裹**；
2. 禁止在参数上原地归一化（见推导文档 §2.3）；
3. 推理期与训练期必须使用**同一个**归一化函数，避免分布在细节上漂移；
4. 建议把归一化封装为 `normalize_features()` / `normalize_weight()` 两个工具函数，
   由 head 与评测脚本复用。

---

## 8. Margin 与 Scale 规范

| 超参 | 值 | 是否可学习 | 是否随 epoch 变化 | 说明 |
|---|---|---|---|---|
| $s$ | 64.0 | 否 | 否 | 论文固定值，沿用 CosFace 设置 |
| $m$ | 0.5（rad） | 否 | 否 | 论文在 CASIA 上的最优值 |
| `eps` | $10^{-7}$ | 否 | 否 | 夹紧边界 |
| `use_condition_margin` | `True` | 否 | 否 | 工程约定，见 §5.4 |

约束：

- $s$、$m$ 必须来自配置文件，**不得硬编码在 head 内部**；
- 不得使用 `nn.Parameter` 包装 $s$（否则会进入优化器）；
- 不得实现 warm-up 式 margin 递增（论文未使用，且会引入额外超参）；
- 若阶段二要做 $m$ 敏感性实验，通过配置切换，不改代码。

---

## 9. 梯度传播规范

| 要求 | 说明 |
|---|---|
| 全链路可微 | backbone → head → loss 不得有 `detach`、`.data`、`torch.no_grad()` 断点 |
| 归一化可微 | `F.normalize` 自带反向，不需特殊处理 |
| margin 不回传 | $s$、$m$ 是 Python 标量，不产生梯度 |
| `gather/scatter` 可微 | 索引操作的反向是 `scatter_add`，PyTorch 已支持 |
| 条件间隔可微 | `torch.where` 两支均可微，但被选中支之外的分支梯度为 0，属预期行为 |
| 梯度检查 | 阶段二对小型张量做 `torch.autograd.gradcheck`（float64，$10^{-6}$ 容差） |

已知的梯度风险点：

1. $\lvert\cos\theta\rvert \to 1$ 时 $\sqrt{1-c^2}$ 导数发散 —— 靠 §5.1 第 5 步夹紧；
2. $p_y \to 1$ 时目标类梯度消失（$1-p_y\to0$）—— 这是 softmax 的固有性质，
   不是 bug；若训练后期 loss 长期贴 0 且 $\theta$ 不再下降，应考虑增大 $m$ 或减小 $s$；
3. 若 $s$ 与 $m$ 同时过大，梯度幅值近似按 $s$ 放大（推导文档 §9.3），需配合梯度裁剪。

---

## 10. 数值稳定性规范

| 编号 | 规则 | 理由 |
|---|---|---|
| N1 | `cos_y` 夹紧到 $[-1+\epsilon, 1-\epsilon]$，$\epsilon=10^{-7}$ | 防 `arccos`/`sqrt` 域外与导数爆炸 |
| N2 | 用 (D5') 展开式，不直译 `arccos` | 减少一次超越函数，梯度更稳 |
| N3 | 损失用 `F.cross_entropy` | log-sum-exp 防溢出（§6.2） |
| N4 | head 计算强制 float32 | AMP 下 fp16 的 `sqrt`/`arccos` 精度不足 |
| N5 | 归一化 eps 不小于 $10^{-12}$ | 防除零 |
| N6 | 前向结束断言 `torch.isfinite(logits).all()` | 早发现 NaN，避免污染参数 |
| N7 | 监控零范数特征数量、`margin_skipped` 数量 | 静默失效的样本需要可见 |
| N8 | 若使用梯度裁剪，阈值需在报告中记录 | 影响可复现性 |
| N9 | 固定随机种子并记录 | 对照实验的前提 |

**AMP 约定**：若阶段二启用 `torch.cuda.amp`，backbone 可在 fp16 下前向，但
`ArcFaceHead` 的输入必须 `.float()`，输出 logits 再交回损失函数（损失内部按 fp32 计算）。
这是工程约定，论文未涉及。

---

## 11. 推理期规范

训练与推理的**接口不同**，这是最容易出错的地方：

| 阶段 | 使用模块 | 是否加 margin | 是否乘 $s$ | 输出用途 |
|---|---|---|---|---|
| 训练 | backbone + head + CE | 是 | 是 | 反向传播 |
| 推理/评测 | **仅 backbone** | **否** | 否（可乘用于打分） | 512-D 嵌入 |

评测流程：

```
images → backbone → features [B,512]
       → L2 normalize(dim=1) → e [B,512]
       → 余弦相似度矩阵 S = e_a @ e_b.T
       → 按验证协议搜索阈值 → 准确率 / TAR@FAR
```

约束：

1. **验证集绝不参与训练**，也不用于选择 $m$、$s$；
2. 阈值必须在验证集上搜索，且报告搜索方式（10 折、每折独立或全局统一）；
3. 两个模型的评测脚本必须是**同一份**，只切换权重路径；
4. LFW 使用标准 6000 对、10 折协议，报告均值 ± 标准差；
5. 训练集与验证集的身份重叠必须检查并去重（论文 §3.1 明确要求）。

---

## 12. 配置项规范

建议用 `dataclass` 或 YAML，字段如下（名称固定，便于脚本复用）：

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `backbone` | str | `"resnet18"` | 固定 |
| `embedding_dim` | int | `512` | 固定 |
| `input_size` | int | `112` | 固定 |
| `num_classes` | int | 由数据集决定 | CASIA-WebFace 身份数 |
| `dropout_p` | float | `0.4` | **工程参数**，论文未给出；两模型必须一致 |
| `loss_type` | str | `"arcface"` | `"softmax"` / `"arcface"` |
| `s` | float | `64.0` | 仅 arcface |
| `m` | float | `0.5` | 仅 arcface，单位弧度 |
| `margin_eps` | float | `1e-7` | 夹紧边界 |
| `use_condition_margin` | bool | `True` | 退化区间防御 |
| `seed` | int | `42` | 记录到日志 |
| `batch_size` | int | 待定 | 论文 512 |
| `epochs` / `iters` | int | 待定 | 论文 32K 迭代 |
| `lr` | float | 待定 | 论文 0.1 |
| `weight_decay` | float | `5e-4` | 论文值 |
| `momentum` | float | `0.9` | 论文值 |

**约束**：`loss_type` 是唯一允许改变分类头行为的开关；除此之外两个实验的配置必须
逐字段相同（除输出目录、日志名）。

---

## 13. 阶段二验收测试清单

以下为**规范**，阶段二需逐条实现为单元测试：

| 编号 | 测试 | 通过标准 |
|---|---|---|
| T1 | 形状 | backbone `[2,3,112,112]→[2,512]`；两个 head `→[2,C]` |
| T2 | 特征单位化 | 归一化后每行范数与 1 的偏差 $<10^{-5}$ |
| T3 | 权重单位化 | 归一化后每列范数与 1 的偏差 $<10^{-5}$ |
| T4 | logit 有界 | $\lvert z\rvert \le s + 10^{-3}$ |
| T5 | 仅目标类被修改 | 非目标列与 $s\cos$ 完全一致（`allclose`） |
| T6 | $m=0$ 退化 | 与 Norm-Softmax 输出差 $<10^{-5}$ |
| T7 | 展开式等价 | 与 `cos(arccos(c)+m)` 在 $c\in[-0.99,0.99]$ 上差 $<10^{-6}$ |
| T8 | 边界不产生 NaN | 令 features 与某行权重完全相同，输出全有限 |
| T9 | 梯度检查 | `gradcheck`（float64）通过 |
| T10 | 置换不变性 | 打乱 batch 顺序，loss 不变（容差 $10^{-6}$） |
| T11 | 零特征防御 | 全零输入不产生 NaN，并触发计数告警 |
| T12 | 损失为标量 | `loss.dim() == 0` 且 `requires_grad` |
| T13 | 推理不施加 margin | 推理脚本输出与 `F.normalize(backbone(x))` 一致 |
| T14 | 确定性 | 固定种子两次运行，loss 序列完全一致 |

---

## 14. 与论文的差异清单（须写入报告）

| 编号 | 差异 | 原因 |
|---|---|---|
| D1 | ResNet18 替代 ResNet50/100 | 算力限制，课程规模 |
| D2 | 仅 CASIA-WebFace 训练 | 数据可得性 |
| D3 | 仅 LFW 验证 | 范围收敛 |
| D4 | Dropout 比率暂定 0.4，**标记为工程参数** | 论文未给出；两模型共用同一值 |
| D5 | $(\text{D5}')$ 展开式替代 `arccos` 直译 | 数值稳定，数学等价 |
| D6 | 条件间隔处理 $\theta+m>\pi$ | 论文未讨论的退化区间 |
| D7 | 推理特征统一 L2 归一化 + 余弦 | 对人脸验证是标准做法，对 Softmax 略不利，需注明 |
| D8 | 不实现 SphereFace/CosFace/Triplet | 任务范围限定 |

---

## 15. 尚未解决的问题（阶段二开工前需确认）

| 编号 | 问题 | 影响 | 建议 |
|---|---|---|---|
| Q1 | CASIA-WebFace 的具体版本与身份数 | 决定 `num_classes`、类别不平衡程度 | 阶段二统计并写入报告 |
| Q2 | 训练轮次：按 epoch 还是按迭代 | 与论文 32K 迭代不可直接对齐 | 建议按 epoch，并记录总迭代数 |
| Q3 | 数据增强策略（随机裁剪/翻转/颜色抖动） | 显著影响小数据下的结果 | 两模型必须完全一致 |
| Q4 | LFW 10 折的具体实现（是否每折重搜阈值） | 影响指标可比性 | 建议固定：每折独立搜阈值，报告均值±std |
| Q5 | 单卡显存是否支持 batch 512 | 影响 BN 统计与收敛 | 不支持则减小 batch 并记录 |
| Q6 | 是否启用 AMP | 影响数值稳定性 | 建议先关闭，跑通后再开 |
| Q7 | 是否做 $m$ 敏感性实验 | 影响工作量 | 非必需，资源允许再做 |
| Q8 | 预训练权重是否加载（ImageNet） | 小数据下影响很大 | 若加载，两模型必须同样加载 |

---

## 16. 规范自检清单

- [x] Backbone / SoftmaxHead / ArcFaceHead / Loss 四类接口的形状与 dtype 已固定
- [x] 归一化维度、eps、是否原地、是否可微已明确
- [x] Margin 只作用于目标类、只乘一次 $s$ 已明确
- [x] 梯度传播的断点禁令与 `gradcheck` 要求已明确
- [x] 数值稳定性 9 条规则已给出（含 `F.cross_entropy` 的必要性论证）
- [x] 推理期「丢弃分类头、不加 margin」已明确
- [x] 配置字段、默认值、唯一变量原则已明确
- [x] 14 条验收测试已列
- [x] 与论文的 8 项差异已列
- [x] 8 个待确认问题已列
