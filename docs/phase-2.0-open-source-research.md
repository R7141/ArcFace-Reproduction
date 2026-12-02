# 阶段 2.0 开源代码调研报告

> 任务性质：**只读调研**。本报告不修改任何源代码，不安装依赖，不执行训练。
>
> 调研时间：2026-12-01。所有结论均来自本次实际读取的文件；未能读取或未能验证的内容
> 在第 9 节单独列出，不做推测性陈述。
>
> **修订记录（2026-12-02）**：更正 TorchVision 环境记录。原文「0.29.2+cpu 本机未
> 安装」为错误推断——该版本实际安装在 conda 环境 `A:\Miniconda3\envs\arcface-a`，
> 调研时 PATH 上的 `python` 指向了另一份 0.29.1+cpu 安装。阶段 2.2 起全部测试已在
> `arcface-a`（Python 3.13.18 / PyTorch 2.15.0+cpu / TorchVision 0.29.2+cpu）下复跑
> 通过；两者 `resnet.py` 同为 39,905 B，关键行号一致。

---

## 0. 调研方法与版本信息

| 项目 | 仓库 | 读取版本 | 读取方式 |
|---|---|---|---|
| InsightFace | `deepinsight/insightface` | `master` 分支（2026-12-01 抓取） | GitHub Raw / API（经代理） |
| arcface-pytorch | `ronghuaiyang/arcface-pytorch` | `master` 分支，tree SHA `47ace80b128042cd8d2efd408f55c5a3e156b032` | 同上 |
| TorchVision | `pytorch/vision` | **调研读取：0.29.1+cpu**（调研时 PATH 上的独立安装）；**项目实际环境：0.29.2+cpu**（`A:\Miniconda3\envs\arcface-a`） | 本地文件读取 |

说明：

1. `raw.githubusercontent.com` 在本机直连失败（`WinError 10054`），本次通过
   `ghproxy.net` 代理读取原始文件，内容与 Raw 一致；GitHub API 用于获取目录树与
   blob 元数据。
2. 远程文件以**符号定位**（文件 + 类/函数名）而非行号引用，因为代理读取未保留行号。
   本地 TorchVision 文件给出行号。
3. 各仓库 README 中提到的额外模块（如 InsightFace 的 MXNet 实现、ONNX 导出、
   `recognition/arcface_mxnet/`）**本次未阅读**，报告中不涉及。
4. **TorchVision 版本区分（重要）**：本报告实际读取的是 **0.29.1+cpu**（调研时
   PATH 上的 `python` 指向独立安装 `A:\新建文件夹`）；项目实际环境是 conda 环境
   `A:\Miniconda3\envs\arcface-a` 中的 **0.29.2+cpu**。二者**不是同一版本**，但
   `torchvision/models/resnet.py` 同为 39,905 B，`BasicBlock` / `ResNet` /
   `avgpool` / `fc` / `resnet18` 的行号完全一致（59 / 166 / 205 / 206 / 684）。
   阶段 2.2 起已在 0.29.2 下复跑全部测试并通过。

---

## 1. 实际阅读的文件清单

### 1.1 InsightFace（`deepinsight/insightface`）

| # | 路径 | 大小 | 阅读程度 | 关键位置 |
|---|---|---|---|---|
| 1 | `recognition/arcface_torch/backbones/iresnet.py` | ~10 KB | 全文 | `IBasicBlock`、`IResNet.__init__`、`IResNet.forward`、`iresnet18` |
| 2 | `recognition/arcface_torch/backbones/__init__.py` | ~1.7 KB | 全文 | `get_model()` 的 `r18 → iresnet18` 映射 |
| 3 | `recognition/arcface_torch/losses.py` | 3,397 B | 全文 | `CombinedMarginLoss.forward`、`ArcFace.forward`、`CosFace.forward` |
| 4 | `recognition/arcface_torch/partial_fc_v2.py` | 8,925 B | 全文 | `PartialFC_V2.forward`、`DistCrossEntropyFunc` |
| 5 | `recognition/arcface_torch/train_v2.py` | 9,483 B | 全文 | `main()` 中模型/损失/优化器/AMP 的组织 |
| 6 | `recognition/arcface_torch/configs/ms1mv3_r50.py` | ~700 B | 全文 | `margin_list=(1.0, 0.5, 0.0)`、`batch_size`、`lr` |
| 7 | `README.md`（仓库根） | 16,825 B | 全文 | `## License` 一节 |
| 8 | `recognition/arcface_torch/README.md` | 18,134 B | 全文 | 训练命令、Model Zoo 许可说明 |
| 9 | `python-package/setup.py` | ~5 KB | 全文 | 包元数据（`license` 字段缺失，见 §6） |

### 1.2 arcface-pytorch（`ronghuaiyang/arcface-pytorch`）

| # | 路径 | 大小 | 阅读程度 | 关键位置 |
|---|---|---|---|---|
| 1 | `models/metrics.py` | 6,385 B | 全文 | `ArcMarginProduct.forward`、`AddMarginProduct`、`SphereProduct` |
| 2 | `models/resnet.py` | 11,030 B | 全文 | `ResNetFace`、`ResNet`、`resnet18`、`model_urls` |
| 3 | `models/focal_loss.py` | 509 B | 全文 | `FocalLoss.forward` |
| 4 | `models/__init__.py` | 67 B | 全文 | `from resnet import *` 等 |
| 5 | `train.py` | 4,400 B | 全文 | 主训练循环、`metric_fc` 构造、优化器分组 |
| 6 | `config/config.py` | 1,366 B | 全文 | `input_shape=(1,128,128)`、`s/m/num_classes` |
| 7 | `README.md` | 493 B | 全文 | 无许可证声明 |

### 1.3 TorchVision（本地安装 0.29.1+cpu）

| # | 路径 | 阅读程度 | 关键位置 |
|---|---|---|---|
| 1 | `A:\新建文件夹\Lib\site-packages\torchvision\models\resnet.py` | 结构段精读 | 第 59 行 `BasicBlock`、166 行 `ResNet`、197 行 `conv1`、200 行 `maxpool`、205 行 `avgpool`、206 行 `fc`、684 行 `resnet18` |
| 2 | `...\torchvision-0.29.1+cpu.dist-info\LICENSE` | 全文（1,546 B） | BSD 3-Clause |

补充：`pytorch/vision` 的 `test/test_models.py` 经 API 确认存在（37,841 B），
但内容以 base64 返回、**未完整阅读**，故本报告不引用其内部断言细节。

> 版本提示：本节所有代码位置与行为描述来自 **0.29.1+cpu**（调研时 PATH 上的
> 独立安装）。项目实际环境为 **0.29.2+cpu**（`A:\Miniconda3\envs\arcface-a`），
> 其 `resnet.py` 同为 39,905 B、关键行号一致；阶段 2.2 起已在 0.29.2 下复跑通过。
> 许可证文件的路径属于 0.29.1+cpu 的 `dist-info`。

---

## 2. 各项目的实现特点

### 2.1 InsightFace（`arcface_torch`，官方 PyTorch 实现）

**定位**：面向百万级身份的大规模分布式训练框架，是论文作者团队维护的官方实现。

#### 2.1.1 Backbone

`IResNet` 与 torchvision ResNet 有明显差异，属于「人脸识别专用 ResNet」：

| 组件 | InsightFace `IResNet` | torchvision `ResNet` |
|---|---|---|
| 首层卷积 | `3×3, stride=1, padding=1` | `7×7, stride=2, padding=3` |
| 首层后池化 | **无 maxpool** | `3×3, stride=2` maxpool |
| BasicBlock 结构 | **pre-activation**：BN→Conv→BN→PReLU→Conv→BN，残差相加后再由下一 block 的 BN 处理 | post-activation：Conv→BN→ReLU→Conv→BN→Add→ReLU |
| 激活函数 | `PReLU` | `ReLU` |
| 四个 stage 的 stride | 全部为 2 | layer1 为 1，layer2–4 为 2 |
| 112×112 输入的空间尺寸 | 112→56→28→14→**7**（最终 7×7） | 112→56→28→28→14→7→**4**（最终 4×4） |
| 特征聚合 | **flatten 7×7 空间** → `Linear(512·7·7, 512)` | GAP → `fc` |
| 嵌入后处理 | `BatchNorm1d(512)`，且 **weight 被冻结**（`requires_grad=False`） | 无 |
| Dropout | 默认 `p=0`，`inplace=True` | 无 |
| 精度 | `forward` 内部用 `torch.cuda.amp.autocast(self.fp16)` 包裹主干 | 无 |

关键结论：

- **官方实现不用 GAP**。它把 7×7×512 展平后接一个大 FC，`fc_scale = 7 * 7` 是硬编码的，
  意味着该实现**只支持 112×112 输入**（若换输入尺寸会维度不匹配）。
- 冻结的 `BN1d` 只冻结了 `weight`，`bias` 仍可训练，running stats 仍会更新。
- 代码中 `self.features.weight.requires_grad = False` 之后**没有**重新设置
  `bias.requires_grad`，这是有意为之的「固定尺度」设计。
- Backbone 输出**未做 L2 归一化**，归一化发生在损失侧（`PartialFC_V2.forward`）。

#### 2.1.2 损失与分类头

`losses.py` 中的 `CombinedMarginLoss` 并不自己算余弦，它接收**已经算好的余弦矩阵**
`logits`（由 `PartialFC_V2` 产出）和标签，返回缩放后的 logits：

- 统一公式：`cos(m1·θ + m2) − m3`，由 `margin_list` 三个数控制；
- 官方配置 `configs/ms1mv3_r50.py` 取 `(1.0, 0.5, 0.0)`，即纯 ArcFace，$m=0.5$；
- `s` 不在 config 里，而是 `train_v2.py` 中硬编码传入 `CombinedMarginLoss(64, ...)`，
  即 $s=64$；
- 分支逻辑：
  - `m1 == 1.0 and m3 == 0.0` → ArcFace 路径；
  - `m3 > 0` → CosFace 路径（直接在余弦上减 $m_3$）；
  - 其他组合 → `raise`（不支持的组合直接抛异常，注意是裸 `raise`）。

ArcFace 路径的实现细节（**本报告重点**）：

```python
with torch.no_grad():
    target_logit.arccos_()
    logits.arccos_()
    final_target_logit = target_logit + self.m2
    logits[index_positive, labels[index_positive].view(-1)] = final_target_logit
    logits.cos_()
logits = logits * self.s
```

三个事实：

1. **原地修改**（`arccos_`、`cos_`、索引赋值）直接改写了传入的 `logits` 张量；
2. 整个 margin 变换在 `torch.no_grad()` 内完成；
3. 之后才 `* s`，只有缩放这一步在计算图中。

另外，`__init__` 中计算的 `self.theta`、`self.sinmm`、`self.easy_margin` 在
`forward` 中**从未被引用**（`ArcFace` 类同样如此），属于遗留／未启用的代码，
不要误以为它做了「easy margin」保护。

#### 2.1.3 PartialFC 与交叉熵

`PartialFC_V2.forward` 的流程：

```
normalize(embeddings) → normalize(weight) → linear(...) → clamp(-1, 1)
→ margin_softmax(logits, labels) → DistCrossEntropy(logits, labels)
```

- `labels == -1` 表示「本 rank 不负责该类」，是 Partial FC 的分布式稀疏更新约定；
- 余弦在进入 margin 之前统一 `clamp(-1, 1)`；
- `DistCrossEntropyFunc` 自己实现了数值稳定的交叉熵：
  先 `max(dim=1)` 并 `all_reduce(MAX)`，减最大值后 `exp`，再 `all_reduce(SUM)` 归一化，
  最后 `clamp_min_(1e-30).log_()`——**先 clamp 再取 log**，防止 `log(0)`；
- 反向传播手写了 `softmax − one_hot` 的梯度。

#### 2.1.4 工程组织

- Backbone 与损失头完全解耦：`get_model(cfg.network, ...)` 与
  `PartialFC_V2(margin_loss, ...)` 是两个独立模块；
- 优化器使用两个 param group（backbone / partial_fc），注释明确要求
  「partial fc 的参数必须放在最后」；
- DDP + `fp16_compress_hook` + 梯度裁剪（`clip_grad_norm_(..., 5)`）+ GradScaler；
- 强依赖 CUDA/NCCL：`torch.cuda.set_device(local_rank)`、`distributed.init_process_group("nccl")`、
  `PartialFC_V2` 内部断言分布式已初始化、`.cuda()` 随处可见；
- **没有单元测试目录**（`arcface_torch/` 下只有训练、评测、转换脚本）。

### 2.2 arcface-pytorch（`ronghuaiyang`，第三方教学向实现）

**定位**：单机、小规模、代码量极小的 ArcFace 教学实现，配套 CASIA-WebFace 与 LFW。

#### 2.2.1 Backbone

`models/resnet.py` 自行实现了 ResNet，而不是调用 torchvision：

| 组件 | 该实现 | 说明 |
|---|---|---|
| 输入通道 | **1**（灰度） | `Conv2d(1, 64, 3, stride=1, padding=1)` |
| 首层后池化 | 无 | 注释掉了 maxpool |
| BasicBlock | 标准 post-activation | 与 torchvision 一致 |
| 空间尺寸 | 128→64→32→16→**8**（仅当输入 128） | `conv1` 为 stride=1，四处 stride=2 均在 block 内 |
| 特征聚合 | `x.view(B, -1)` → `fc5 = Linear(512*8*8, 512)` | **无 GAP**，且 `8*8` 是硬编码 |
| 嵌入后处理 | `ResNetFace` 有 `Dropout()` + `fc5` + `bn5`；`ResNet` 版本**没有** BN | 两个类的行为不一致 |
| 预训练加载 | `pretrained=True` 时 `load_state_dict(model_zoo.load_url(...))` | 见 §5 的风险说明 |

**结构硬编码问题**：`fc5` 的输入维度是 `512 * 8 * 8`，只有当输入为 128×128 时
特征图才是 8×8。若按本项目 112×112 输入，展平后是 `512*7*7`，会维度不匹配。
`config/config.py` 中 `input_shape = (1, 128, 128)` 印证了这一点。

#### 2.2.2 分类头

`models/metrics.py` 提供三个头：`ArcMarginProduct`、`AddMarginProduct`（CosFace）、
`SphereProduct`（SphereFace）。ArcFace 头：

```python
cosine = F.linear(F.normalize(input), F.normalize(self.weight))
sine = torch.sqrt((1.0 - torch.pow(cosine, 2)).clamp(0, 1))
phi = cosine * self.cos_m - sine * self.sin_m
if self.easy_margin:
    phi = torch.where(cosine > 0, phi, cosine)
else:
    phi = torch.where(cosine > self.th, phi, cosine - self.mm)
one_hot = torch.zeros(cosine.size(), device='cuda')
one_hot.scatter_(1, label.view(-1, 1).long(), 1)
output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
output *= self.s
```

要点：

- 用**三角展开**实现 `cos(θ+m)`，全链路可微；
- 权重形状为 `(out_features, in_features)`，因此 `F.normalize(self.weight)` 默认
  `dim=1` 恰好是「逐类归一化」（与项目规范中 `(512, C)` 布局 + `dim=0` 等价）；
- `sine` 内部有 `.clamp(0, 1)`，可以避免 `sqrt` 负数，但 `cosine` 本身**没有**夹紧；
- 默认 $s=30$、$m=0.5$；
- `easy_margin=False` 分支用 `th = cos(π−m)`、`mm = sin(π−m)·m` 做线性回退；
- **`one_hot` 的 `device='cuda'` 是硬编码的**，CPU 上直接报错。

#### 2.2.3 训练脚本与配置

- `train.py`：`resnet_face18()` + `ArcMarginProduct(512, num_classes, s=30, m=0.5)`，
  两个模块分别 `DataParallel`，但参数放在同一个优化器的两个 param group 里；
- 默认损失是 **`FocalLoss(gamma=2)`**，只有 `opt.loss != 'focal_loss'` 时才用
  `nn.CrossEntropyLoss()`；
- 优化器 SGD，`lr=0.1`，`weight_decay=5e-4`，`StepLR(step_size=10, gamma=0.1)`；
- `config.py`：`num_classes=13938`、`max_epoch=50`、`batch=16`，LFW 路径写死；
- 每个 epoch 结束调用 `lfw_test(...)` 做验证。

### 2.3 TorchVision

- `resnet18` 是 `_resnet(BasicBlock, [2,2,2,2], weights, progress, **kwargs)` 的薄封装；
- `weights` 是**仅关键字参数**，默认 `None`——即默认不下载任何预训练权重；
- `ResNet.forward` 的标准顺序：`conv1 → bn1 → relu → maxpool → layer1..4 →
  avgpool → flatten → fc`；
- `avgpool = nn.AdaptiveAvgPool2d((1, 1))`（第 205 行），`fc = nn.Linear(512*expansion, num_classes)`
  （第 206 行）；把 `fc` 换成 `nn.Identity()` 即可得到 [B,512] 的 GAP 特征；
- 输入尺寸不固定（自适应池化），但 `fc` 的存在使其默认输出 1000 类；
- 许可证为 BSD 3-Clause（本地 `dist-info/LICENSE` 全文确认）。

**与本项目的关系**：本项目采用「torchvision ResNet18 + `fc=Identity`（即 GAP）
+ `BN1d(512) → Dropout(0.4) → Linear(512,512) → BN1d(512)`」。其中
**BN-Dropout-FC-BN 的顺序来自论文 §3.1 原文**（p.4694）；**GAP 属于本项目的工程选择，
论文并未提及**，详见 §2.4「GAP 的论文依据核实」。官方 InsightFace 用「flatten + 大 FC」，与本项目不同，
但这不构成「偏离论文」——论文本身没有规定卷积特征如何聚合成向量。

---

### 2.4 GAP 的论文依据核实（专项）

**结论：论文没有明确描述或要求 GAP。此前「与论文 §3.1 的 GAP 描述一致」的表述不成立，
已在本修订中改正。**

#### 2.4.1 检索方法与结果

对论文 PDF 全文（10 页）检索 `pooling`、`Pooling`、`GAP`、`global`、`Global`、
`average`、`Average`：

- 未出现 `pooling` / `GAP` / `global` 任何一次；
- `average` 仅出现 2 处，均为 iQIYI-VID 评测指标 **MAP（Mean Average Precision）**
  的解释（§3.3，p.4697），与网络结构无关。

#### 2.4.2 论文唯一相关的原文

位置：**§3.1 Implementation Details → Experimental Settings 段落**，
**印刷页码 p.4694（PDF 第 5 页）**。原文：

> "After the last convolutional layer, we explore the BN [11]-Dropout [29]-FC-BN
> structure to get the final 512-D embedding feature."

该句只界定了三件事：① 位置在「最后一层卷积之后」；② 模块顺序为
**BN → Dropout → FC → BN**；③ 输出为 **512-D**。它**没有**说明中间是否经过
全局平均池化。

#### 2.4.3 三层事实必须分开表述

| 层级 | 内容 | 依据 |
|---|---|---|
| **论文明确写出** | 最后一层卷积之后使用 BN–Dropout–FC–BN，得到 512-D 嵌入 | §3.1，p.4694 原文（上引） |
| **论文未写出** | 卷积特征图如何变成向量：GAP 还是 flatten | 全文无 pooling/GAP 表述；该句对两者都「字面兼容」 |
| **参考实现 A** | InsightFace：最后一层卷积 → `BN2d(512)` → flatten `7×7×512` → `Linear(25088,512)` → `BN1d(512)`（weight 冻结） | `recognition/arcface_torch/backbones/iresnet.py` 实际代码 |
| **参考实现 B** | TorchVision ResNet：`AdaptiveAvgPool2d((1,1))` → flatten → `fc` | 本地 `resnet.py` 第 205–206 行（0.29.1+cpu；0.29.2 行号一致） |
| **本项目选择** | GAP → `BN1d(512)` → `Dropout(0.4)` → `Linear(512,512)` → `BN1d(512)` | 工程决策，见 §2.4.4 |

#### 2.4.4 为什么本项目仍选 GAP（工程理由，不归因于论文）

1. **参数量**：112×112 输入经 ResNet18 后为 7×7 空间。若照搬 flatten：
   $7\times7\times512\times512 \approx 1.28\times10^{7}$ 个参数；改用 GAP 后为
   $512\times512\approx2.6\times10^{5}$，约为前者的 1/49，更适合课程级 CPU 环境。
2. **接口契约**：项目规范要求 backbone 输出 `[B,512]` 且与输入空间尺寸解耦；
   GAP 天然满足，flatten 则把 112 写死在 FC 的输入维度里。
3. **与 TorchVision 兼容**：`fc=Identity` 即可复用现成实现，无需改网络层。
4. **代价**：GAP 与 flatten 是**不同的特征聚合方式**，会改变模型容量与最终指标。
   因此本项目结果只能与「同为本项目 GAP 结构」的对照实验相比，不能与论文数值或
   官方 flatten 实现的数值直接对比。

**写作要求**：报告中凡涉及该结构，只能写「本项目采用 GAP（工程选择）」，
不得写「论文要求 GAP」「论文使用 GAP」或「与论文 GAP 描述一致」。

---

## 3. 三种分类头的公式与实现差异

### 3.1 公式（统一记号）

设特征 $x\in\mathbb{R}^{512}$、权重 $W\in\mathbb{R}^{C\times512}$、标签 $y$、
夹角 $\theta_j=\arccos(\hat W_j^\top\hat x)$。

| 头 | logit | 损失 |
|---|---|---|
| Softmax | $z_j = W_j^\top x + b_j$ | $\mathrm{CE}(z,y)$ |
| Norm-Softmax | $z_j = s\cos\theta_j$ | $\mathrm{CE}(z,y)$ |
| ArcFace | $z_y = s\cos(\theta_y+m)$，$z_j=s\cos\theta_j\ (j\neq y)$ | $\mathrm{CE}(z,y)$ |

三个头**共用同一个 CrossEntropyLoss**，差异只在「logits 怎么构造」。

### 3.2 实现对照

| 维度 | InsightFace `CombinedMarginLoss` | arcface-pytorch `ArcMarginProduct` | 本项目规范 |
|---|---|---|---|
| 余弦计算位置 | 外部 `PartialFC_V2`：`normalize → linear` | 头内部：`F.linear(F.normalize(x), F.normalize(W))` | 头内部 |
| 权重布局 | `(num_local, 512)`，`normalize` 默认 `dim=1` | `(C, 512)`，`normalize` 默认 `dim=1` | `(512, C)`，显式 `dim=0` |
| cos 夹紧 | `clamp(-1, 1)`（进 margin 前） | 无（只在 `sqrt` 内 `clamp(0,1)`） | `clamp(-1+ε, 1-ε)` |
| margin 数学路径 | `arccos → +m → cos` | 三角展开 `c·cos m − √(1−c²)·sin m` | 三角展开 |
| margin 梯度 | **不记录**（`no_grad` + 原地） | **记录**（可微） | 记录 |
| 是否原地改输入 | **是**（`arccos_`/`cos_`/索引赋值） | 否 | 否 |
| 标签使用 | `labels != -1` 过滤 + 高级索引赋值 | one-hot 矩阵 `(B,C)` | `gather` / `scatter` |
| scale | 外层 `* 64` | 外层 `* 30` | `* 64` |
| 退化区处理 | **无** | `easy_margin` 分支（`th`/`mm`） | 条件间隔（θ+m>π 不施加） |
| 损失 | 自研分布式 CE | `CrossEntropyLoss` / `FocalLoss` | `F.cross_entropy` |
| 设备 | 仅 CUDA | 仅 CUDA（`device='cuda'`） | CPU/CUDA |

### 3.3 两处关键分歧（直接影响本项目实现）

#### 分歧一：margin 段的梯度语义不同

- **arcface-pytorch**：`phi` 是 `cosine` 的可微函数，
  $\dfrac{\partial \phi}{\partial c}=\dfrac{\sin(\theta+m)}{\sin\theta}$（当 $|c|\to1$ 时发散），
  再乘以 $s$；
- **InsightFace**：margin 变换在 `no_grad` 内完成，目标值被替换但**导数未被记录**，
  等效于 $\partial z_y/\partial c = s$（梯度因子恒为 1）。

两者在数值上前向一致（都得到 $\cos(\theta+m)$），但**反向不同**。这解释了为什么
官方实现敢直接用 `arccos` 而不做夹紧——它压根不通过 `arccos` 反传。
本项目规范选择「可微 + 夹紧」，理由是：

1. 可微路径与推导文档 §9.3 的梯度分析一致，可做 `gradcheck`；
2. 夹紧后梯度有界，不依赖 `no_grad` 这种「隐式截断」；
3. 不原地修改调用方张量，便于单元测试与复用。

> 该分歧属于**实现选择**，不是谁对谁错；但报告中必须写明，否则「ArcFace 实现一致」
> 的说法不成立。

#### 分歧二：`easy_margin` 的线性回退不连续

arcface-pytorch 在 `cosine <= th`（即 $\theta+m>\pi$）时用 `cosine - mm` 替代
`phi`，其中 `th = cos(π−m)`、`mm = sin(π−m)·m`。在分界点：

- 真实值（边界上 $\theta=\pi-m$）：$\cos(\theta+m)=\cos\pi=-1$；
- 回退值：$\cos(\pi-m)-m\sin(\pi-m)=-\cos m-m\sin m$。代入 $m=0.5$：
  $-\cos 0.5-0.5\sin 0.5=-0.877583-0.239713\approx-1.117295$；
- 绝对差：$\left|-1.117295-(-1)\right|\approx0.117295$，闭式可写为
  $m\sin m-(1-\cos m)$。

即该回退在分界点**不连续**（跳变约 $0.117$），但两侧均保持单调递减
（回退段斜率为 $-\sin\theta\le0$）。本项目规范采用
「条件间隔」：一旦 $\theta+m>\pi$ 就不施加 margin，避免这一不连续，也避免目标 logit
随夹角增大而反向上升。两种做法都只影响极端难样本，需要在阶段 2.2 的实现说明中写明。

---

## 4. 可以复用的实现思路

以下为**思路层面**的借鉴，不是代码复制：

1. **`resnet18(weights=None)` + `fc=Identity`**：TorchVision 的标准做法，本项目阶段 2.1
   已采用；`weights` 关键字默认 `None`，天然满足「不自动下载」的要求。
2. **`F.normalize` + `F.linear` 求余弦**：两边都用同一函数、同一 `eps` 语义，避免手写
   除法。注意权重布局与 `dim` 必须匹配（`(C,d)` 用 `dim=1`；`(d,C)` 用 `dim=0`）。
3. **三角展开替代 `arccos`**：`cos(θ+m)=c·cos m−√(1−c²)·sin m`，前向少一次超越函数，
   与 arcface-pytorch 的做法一致。
4. **先夹紧再开方**：arcface-pytorch 的 `(1 - c²).clamp(0, 1)` 是必要的下限保护，
   本项目进一步把 `c` 夹到 `[-1+ε, 1-ε]`，同时保护 `sqrt` 的导数。
5. **用索引而非 one-hot**：InsightFace 用 `logits[rows, labels] = value` 直接替换目标列；
   本项目用等价的 `gather`/`scatter`，显存从 $O(BC)$ 降到 $O(B)$（ArcFace 头内）。
6. **log-sum-exp 形式的交叉熵**：InsightFace 自研的 `DistCrossEntropy` 明确做了
   「减最大值 → exp → 归一化 → clamp → log」，这正是 `F.cross_entropy` 内部做的事；
   说明本项目直接用 `F.cross_entropy` 是正确的，不必自己写。
7. **头与 backbone 解耦 + 优化器 param group**：两个参考实现都这么做，本项目规范
   （head 只输出 logits、损失在外部算）与之吻合。
8. **`labels == -1` 的忽略约定**：本项目不需要（无 Partial FC），但设计标签校验时
   应明确拒绝非法标签，而不是静默当成 -1。

---

## 5. 不应直接照搬的代码及原因

| # | 代码 / 做法 | 出处 | 不应照搬的原因 |
|---|---|---|---|
| 1 | `logits.arccos_()` / `logits.cos_()` 在 `no_grad` 内原地改输入 | InsightFace `losses.py` | ① 静默改变梯度语义（§3.3）；② 破坏调用方张量，无法安全复用；③ 违反本项目「不原地修改」规范 |
| 2 | 无 `θ+m>π` 保护 | InsightFace `losses.py` | 目标 logit 在退化区会随夹角增大而上升；本项目规范要求显式条件间隔 |
| 3 | `IResNet` 的 `flatten 7×7 → Linear(25088, 512)` | InsightFace `iresnet.py` | 吃显存（约 1.28×10⁷ 参数）且硬编码 112 输入；本项目契约是 GAP → 512。**注意**：论文未提 GAP，此处的取舍是工程选择，不能写成「论文要求」（见 §2.4「GAP 的论文依据核实」） |
| 4 | 冻结 `BN1d.weight` | InsightFace `iresnet.py` | 属于其大规模训练的工程技巧，论文未要求；课程规模下会让 BN 只剩平移，改变可训练参数集合，干扰对照实验 |
| 5 | `train_v2.py` 的 DDP/NCCL/PartialFC | InsightFace | 依赖多卡与 `distributed` 初始化，CPU 单机无法运行；本项目是课程级单机训练 |
| 6 | `one_hot = torch.zeros(..., device='cuda')` | arcface-pytorch `metrics.py` | CPU 上直接抛 `RuntimeError`；本项目开发环境是 CPU |
| 7 | 单通道 128×128 + `Linear(512*8*8, 512)` | arcface-pytorch `resnet.py` | 与本项目 3×112×112、GAP、512-D 契约全部冲突 |
| 8 | `s=30`、默认 `FocalLoss(gamma=2)` | arcface-pytorch `train.py` | 项目规范锁定 $s=64$ 与 `CrossEntropyLoss`；改损失会污染「Softmax vs ArcFace」对照 |
| 9 | `pretrained=True` 时直接 `load_state_dict(ImageNet 权重)` | arcface-pytorch `resnet.py` | 自定义结构的 `conv1`（1 通道）与 `fc5` 与 ImageNet 权重键不匹配，按代码字面会 strict 加载失败；本项目默认 `weights=None`，无需该路径 |
| 10 | `easy_margin` 的 `cosine - mm` 回退 | arcface-pytorch `metrics.py` | 在分界点不连续（§3.3），且与论文 Algorithm 1 的语义不同；本项目用条件间隔 |
| 11 | 仓库内任何整段代码 | arcface-pytorch | **该仓库未声明许可证**（§6），默认版权保留，不可复制 |

---

## 6. 许可证与使用注意事项

| 仓库 | 许可证 | 依据 | 使用注意 |
|---|---|---|---|
| InsightFace | **代码 MIT**；**数据/模型仅限非商业研究** | 仓库根 `README.md` 的 `## License` 一节；根目录**无 `LICENSE` 文件**（GitHub contents API 未列出，`/license` 返回 404） | ① MIT 允许商用与修改，但需保留版权与许可声明；② README 明确「训练数据标注及由此训练的模型仅限非商业研究」；③ 2025-11-24 更新指出，开源人脸识别模型（如 buffalo_l）需联系 `recognition-oss-pack@insightface.ai` 获取授权；④ inswapper 系列另有授权要求 |
| arcface-pytorch | **未声明** | 根目录无 `LICENSE`（contents API 404）；`README.md` 493 B 全文无许可字样 | 默认适用「保留所有权利」。**只能阅读学习，不得复制代码进本项目**；若确需复用，必须先联系作者取得书面许可 |
| TorchVision | **BSD 3-Clause** | 本地 `torchvision-0.29.1+cpu.dist-info/LICENSE` 全文 | 允许商用与修改；再分发源码须保留版权声明、条件与免责声明；不得用作者名义背书 |

论文代码的引用建议：

- 本项目**不复制**任何参考仓库的源码，只借鉴算法思路，因此不产生许可证传染问题；
- 若阶段 2.2 决定复制 TorchVision 的某段实现，需在文件头保留 BSD 声明；
- 报告中引用 InsightFace 的短代码片段（如 `with torch.no_grad(): ... arccos_()`）
  属于评论性引用，应注明出处与仓库 MIT 许可。

---

## 7. 本项目推荐的代码架构

结合两个参考实现的优缺点与已有规范（`docs/algorithm/implementation-specification.md`）：

```
models/
  __init__.py
  backbone.py        # 阶段 2.1：ResNet18Backbone（GAP → BN → Dropout(0.4) → FC → BN）
  ops.py             # 共享算子：l2_normalize_feature / l2_normalize_weight /
                     #           cosine_logits / arcface_margin（可选）
  heads.py           # SoftmaxHead / NormSoftmaxHead / ArcFaceHead
  factory.py         # build_backbone(cfg) / build_head(cfg)，按 loss_type 分派
tests/
  test_backbone.py
  test_heads.py
```

设计要点：

1. **Backbone 与 Head 物理分离**，`forward` 契约不变：backbone 输出未归一化 `[B,512]`；
2. **三个 Head 共享余弦计算算子**（`ops.py`），避免三份实现各自夹紧、各自出 bug；
3. `NormSoftmaxHead` 与 `ArcFaceHead(m=0)` 必须数值等价——这是最有效的回归测试；
4. Head 只返回 logits，损失统一在训练循环里用 `F.cross_entropy`；
5. 设备无关：不出现 `device='cuda'` 字面量，全部用 `tensor.device` 或 `register_buffer`；
6. 不引入 `easy_margin` 分支，改用显式条件间隔并在日志中计数；
7. 所有超参（$s$、$m$、$\epsilon$、`dropout_p`）走配置，不硬编码在模块内。

---

## 8. 阶段 2.1 – 2.4 实施建议

> 阶段编号按任务书的自然拆分理解（2.1 Backbone / 2.2 分类头 / 2.3 数据与训练 /
> 2.4 评测）。若实际拆分不同，以任务书为准。

### 2.1 Backbone（结构复核要点）

- 结构：torchvision ResNet18 → `fc=Identity` → GAP → `BN1d(512)` → `Dropout(0.4)`
  → `Linear(512,512)` → `BN1d(512)`；
  其中 BN–Dropout–FC–BN 的顺序见论文 §3.1（p.4694），**GAP 为本项目工程选择，
  论文未提及**（§2.4「GAP 的论文依据核实」）；
- 与参考实现的差异要点：**不用** InsightFace 的 flatten+大 FC，**不用**其冻结 BN；
  **不用** arcface-pytorch 的单通道 128 输入；
- 测试注意：训练模式下 `BN1d` 不接受 batch=1，测试至少用 2；推理用 `eval()`；
- 建议补一条「输出未归一化」的断言，防止后续有人把 `F.normalize` 塞进 backbone。

### 2.2 分类头

- 先写 `ops.py`（归一化 + 余弦 + margin），再写三个 head；
- 优先实现 `ArcFaceHead`，然后令 `m=0` 得到 `NormSoftmaxHead` 的对照，最后写
  `SoftmaxHead`（`nn.Linear(512, C, bias=True)`）；
- 必须实现的测试：
  1. 形状 `[B,512] → [B,C]`；
  2. 归一化后范数为 1（容差 $10^{-5}$）；
  3. `m=0` 时 ArcFace 与 Norm-Softmax 输出差 $<10^{-5}$；
  4. 非目标列严格等于 $s\cos\theta_j$；
  5. `cos=±1` 的极端输入不产生 NaN；
  6. `gradcheck`（float64）；
  7. batch 置换不变性。
- **决策点**：margin 段是否可微（§3.3）。建议按规范走可微 + 夹紧；若复现官方数值，
  需另开一个实验分支并标注「梯度语义不同」。

### 2.3 数据与训练

- 不要复用 InsightFace 的 `.rec` 二进制格式与其 `dataset.py`（未读、且与 MXNet 工具链耦合）；
- 建议标准 `torch.utils.data.Dataset` + 文件清单，类别映射固定并落盘；
- 训练循环与官方一致的部分：两个 param group、梯度裁剪、`CrossEntropyLoss`；
- 与官方不同的部分（需在报告注明）：单机 CPU/单卡、无 Partial FC、无 DDP；
- 种子固定、配置落盘、每个 epoch 记录 `θ_y` 均值（对照论文 Table 3 的统计口径）。

### 2.4 评测

- 丢弃分类头，只用 backbone 的 512-D 特征；
- 特征 L2 归一化 → 余弦相似度 → 阈值搜索 → LFW 6000 对 10 折；
- 不要复用 InsightFace 的 `eval_ijbc.py`（未读、依赖其数据格式）；
- 对照实验必须共用同一份评测脚本，只切换权重路径。

---

## 9. 未能核实的内容

| # | 项目 | 状态 |
|---|---|---|
| 1 | InsightFace 仓库顶层 commit SHA | 仅记录到文件级 blob SHA（如 `losses.py` = `7d54414c...`），未取 `git/refs` |
| 2 | `pytorch/vision` 的 `test/test_models.py` 具体断言 | 仅确认存在（37,841 B）；API 返回 base64，未完整解码阅读 |
| 3 | InsightFace MXNet 实现（`recognition/arcface_mxnet/`） | 未阅读，本报告不涉及 |
| 4 | InsightFace `mobilefacenet.py`、`vit.py` 等其它 backbone | 仅通过 `backbones/__init__.py` 得知存在，未读实现 |
| 5 | arcface-pytorch `pretrained=True` 是否真的报错 | 未运行验证；结论来自「键名/通道数不匹配」的静态推断 |
| 6 | `theta`/`sinmm`/`easy_margin` 是否在仓库其它文件被使用 | 未对全仓库做检索，仅确认在 `losses.py` 内部未被 `forward` 引用 |
| 7 | InsightFace 根目录是否存在 `LICENSE` 的其它命名 | contents API 未列出任何 license 文件；`/license` 返回 404。MIT 结论来自 README |
| 8 | 数据集（CASIA-WebFace / LFW）的许可证 | 未调研，本报告不涉及 |
| 9 | 两个参考实现在 Windows + CPU 下的可运行性 | 未运行；仅从代码中的 `device='cuda'`、`nccl` 等字面量判断不可直接运行 |
| 10 | TorchVision **0.29.2+cpu** 的行为 | **已核实**：0.29.2+cpu 安装在 `A:\Miniconda3\envs\arcface-a`；调研读取的是 0.29.1+cpu，二者 `resnet.py` 行号一致，阶段 2.2 已在 0.29.2 下复跑通过 |
| 11 | 论文是否使用 GAP | **已核实：论文未提及 GAP**（全文无 `pooling`/`GAP`/`global`）；此项不再是未核实内容，见 §2.4 |

---

## 10. 参考资料

1. Deng J., Guo J., Xue N., Zafeiriou S. *ArcFace: Additive Angular Margin Loss for Deep
   Face Recognition*. CVPR 2019, pp. 4690–4699.
2. InsightFace 仓库：<https://github.com/deepinsight/insightface>
   - `recognition/arcface_torch/backbones/iresnet.py`
   - `recognition/arcface_torch/losses.py`
   - `recognition/arcface_torch/partial_fc_v2.py`
   - `recognition/arcface_torch/train_v2.py`
   - `recognition/arcface_torch/configs/ms1mv3_r50.py`
3. arcface-pytorch 仓库：<https://github.com/ronghuaiyang/arcface-pytorch>
   - `models/metrics.py`
   - `models/resnet.py`
   - `train.py`
   - `config/config.py`
4. TorchVision 仓库：<https://github.com/pytorch/vision>
   - `torchvision/models/resnet.py`
   - `test/test_models.py`
5. Partial FC 论文：An X. et al. *Killing Two Birds with One Stone: Efficient and Robust
   Training of Face Recognition CNNs by Partial FC*. CVPR 2022.
6. 本项目内部文档：
   - `docs/algorithm/implementation-specification.md`
   - `docs/algorithm/arcface-formula-derivation.md`
