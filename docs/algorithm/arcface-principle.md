# ArcFace 原理与论文研究

> 本文档对应阶段一任务 A1，内容基于论文原文（CVPR 2019，pp. 4690–4699）整理。
> 公式的完整推导见 [`arcface-formula-derivation.md`](./arcface-formula-derivation.md)，
> 与 SphereFace / CosFace 的对比见 [`softmax-comparison.md`](./softmax-comparison.md)。

---

## 0. 文档定位（请先读这一节）

本项目是**课程级的核心算法复现**，不是原论文实验的完整复现。

| 维度 | 原论文 | 本项目 |
|---|---|---|
| 骨干网络 | ResNet50 / ResNet100 | **ResNet18** |
| 训练数据 | CASIA（0.5M）／VGGFace2（3.3M）／MS1MV2（5.8M 图像、85K 身份） | **CASIA-WebFace** |
| 评测 | 10 个基准（LFW、YTF、CFP-FP、AgeDB-30、MegaFace、IJB-B/C、Trillion-Pairs、iQIYI-VID 等） | **LFW** |
| 目标 | 刷新 SOTA | **理解并验证 ArcFace 的核心机制** |

因此：论文中 ResNet100 + MS1MV2 在 LFW 上报告的 **99.83%** 不能作为本项目指标预期；
本项目任何结果只能与「同骨干、同数据、同训练配置下的 Softmax 对照」相比。

---

## 1. 论文信息

- 标题：*ArcFace: Additive Angular Margin Loss for Deep Face Recognition*
- 作者：Jiankang Deng, Jia Guo, Niannan Xue, Stefanos Zafeiriou（Imperial College London / InsightFace / FaceSoft）
- 发表：CVPR 2019，正文 pp. 4690–4697，参考文献 pp. 4698–4699
- 代码：`https://github.com/deepinsight/insightface`

### 1.1 章节结构与任务映射（重要）

论文**没有**独立的 "Related Work" 章节。实际结构为：

| 论文章节 | 内容 | 对应的阶段一任务 |
|---|---|---|
| §1 Introduction | 研究动机、相关工作综述、四项优势 | A1（Related Work 的主要来源） |
| §2 Proposed Approach | 2.1 ArcFace、2.2 与 SphereFace/CosFace 对比、2.3 与其他损失对比 | A1、A2、A3 |
| §3 Experiments | 3.1 实现细节、3.2 损失消融、3.3 评测结果 | A1、A3 |
| §4 Conclusions | 总结 | A1 |

任务书中「Related Work」的要求，由 §1 + §2.2 + §2.3 覆盖；本文档在引用时会注明出处章节，
不虚构不存在的章节号。

---

## 2. 研究背景与动机

### 2.1 两条技术路线及其缺陷（§1）

论文将深度人脸识别的方法分为两类：

**路线一：多类分类器（softmax 系）**。用 softmax 把身份当作闭集分类问题训练。
论文指出其两个缺陷：

1. 分类层权重 $W \in \mathbb{R}^{d \times n}$ 的参数量随身份数 $n$ 线性增长；
2. 学到的特征在**闭集**分类上可分，但对**开集**人脸识别（测试身份不在训练集中）
   判别性不足。

**路线二：直接学习嵌入（triplet 系）**。论文指出其两个缺陷：

1. 三元组数量组合爆炸，尤其在大规模数据上，导致迭代步数显著增加；
2. 半困难样本挖掘（semi-hard mining）本身是一个很难做好的问题。

这两条批评构成了本文的出发点：既要保留 softmax 系的可扩展性与训练稳定性，
又要获得度量学习式的判别性。

### 2.2 相关工作脉络（§1 + §2.2 + §2.3）

| 方法 | 核心做法 | 论文对其评价 |
|---|---|---|
| Center Loss [36] | 惩罚特征与其类中心的欧氏距离，获得类内紧凑；类间分离由 softmax 联合保证 | 类中心随身份数剧增难以更新 |
| SphereFace [15,16] | 把最后一层线性变换矩阵视为角空间类中心，用**乘性角度间隔** $\cos(m_1\theta)$ 惩罚夹角 | 需要一系列近似才能计算，训练不稳定；需与 softmax 联合监督，且 softmax 常主导训练 |
| CosFace [35,33] | 直接在目标 logit 上做**加性余弦间隔** $\cos\theta - m_3$ | 性能优于 SphereFace，实现更简单，无需 softmax 联合监督 |
| ArcFace（本文） | 在**角度**上加间隔 $\cos(\theta + m_2)$ | 几何解释精确（对应测地距离），单损失即可稳定收敛 |
| Intra-Loss（Eq.5） | 在 $L_2$ 基础上减小样本与真实类中心的角度 | 能压缩类内差异，但会连带缩小类间角度 |
| Inter-Loss（Eq.6） | 增大不同类中心之间的角度（MHE 的特例） | 仅略微提升 |
| Triplet-Loss | 在角度表示下要求 $\arccos(x_i^{\text{pos}\top}x_i) + m \le \arccos(x_i^{\text{neg}\top}x_i)$ | 类内紧凑性接近 ArcFace，但类间差异更差 |

### 2.3 论文主张的四项优势（§1）

1. **Engaging（几何贴切）**：角度与归一化超球面上的弧长精确对应，因此加在角度上的
   间隔就是测地距离间隔；论文用 512 维空间中特征-权重的角度统计做了直观验证。
2. **Effective（有效）**：在 10 个基准上取得当时最优。
3. **Easy（易实现）**：核心只需数行代码（Algorithm 1），且**不需要**与其他损失联合
   才能稳定，可在任意训练集上收敛。
4. **Efficient（高效）**：训练时只增加可忽略的计算量。

> **注意**：第 3 点的「可在任意数据集上收敛」是论文的经验性表述，论文没有给出收敛性
> 证明。本文档不将其转述为理论保证。

---

## 3. 核心思想：把分类问题搬到超球面上

### 3.1 归一化带来的几何化

论文的关键一步是**同时归一化特征与分类权重**（式 (2) 的推导见
`arcface-formula-derivation.md` §2、§3）：

$$
\lVert W_j \rVert = 1,\qquad \lVert x_i \rVert = s .
$$

此时 logit 为

$$
W_j^{\top}x_i = \lVert W_j \rVert\,\lVert x_i \rVert \cos\theta_{ij} = s\cos\theta_{ij},
$$

**预测只依赖特征与权重之间的夹角**。所有身份被分布在一个半径为 $s$ 的超球面上，
分类问题变成球面上的角度划分问题。

### 3.2 四类测地距离约束（Fig.1）

论文用一张图统一了四类约束，横轴都是超球面上的测地距离（弧长）：

| 记号 | 约束类型 | 几何操作 | 作用 |
|---|---|---|---|
| (A) | Margin-Loss | 在样本与类中心之间**插入**一段测地距离间隔 | 同时增强类内紧凑与类间差异 |
| (B) | Intra-Loss | **减小**样本与自身类中心的测地距离 | 类内紧凑 |
| (C) | Inter-Loss | **增大**不同类中心之间的测地距离 | 类间分离 |
| (D) | Triplet-Loss | 在正负样本对之间**插入**间隔 | 度量学习 |

ArcFace 属于 (A)，且其间隔**精确等于**球面上的弧长间隔 $s\cdot m$ —— 这是论文命名
"Arc"Face 的直接原因。论文的实验结论是：(A) 最有效，且 ArcFace 已经隐式完成了
(B)(C) 的作用，因此再叠加 Intra/Inter 损失没有额外收益（Table 2：
`ArcFace+Intra`、`ArcFace+Inter`、`ArcFace+Intra+Inter` 与 `ArcFace` 基本持平）。

### 3.3 ArcFace 的几何语义

由 `arcface-formula-derivation.md` §8.1，ArcFace 要求对每个样本、每个异类 $j$：

$$
\theta_{i,y_i} + m < \theta_{i,j}.
$$

即：**样本与自身类中心的夹角，必须比与任何异类中心的夹角至少小 $m$（弧度）。**

与另外两种间隔相比（详见 `softmax-comparison.md`）：

- SphereFace 的角度间隔为 $(m_1-1)\theta_y$，随 $\theta_y$ 线性增长，$\theta_y\to0$ 时趋于 0；
- CosFace 的余弦间隔恒为 $m_3$，换算成角度后随 $\theta_y$ 非线性变化；
- **ArcFace 的角度间隔恒为 $m$**，与 $\theta_y$ 无关，是三者中唯一「均匀」的。

论文 Fig.5 用二分类示意了这一点：只有 ArcFace 在整个区间上具有恒定的线性角度间隔。

---

## 4. ArcFace 的训练流程（Fig.2 + Algorithm 1）

论文 Fig.2 与 Algorithm 1 给出了完整流程，逐行解读如下（对应实现见
`implementation-specification.md` §6）：

| 步骤 | Algorithm 1（MxNet 伪代码） | 数学含义 |
|---|---|---|
| 1 | `x = L2Normalization(x)` | (D1) 特征归一化 |
| 2 | `W = L2Normalization(W)` | (D2) 权重逐列归一化 |
| 3 | `fc7 = FullyConnected(x, W, no_bias=True)` | (D3) 得到 $\cos\theta_j$ |
| 4 | `original_target_logit = pick(fc7, gt)` | 取出目标类余弦 $\cos\theta_{y}$ |
| 5 | `theta = arccos(original_target_logit)` | (D4) 反余弦得到夹角 |
| 6 | `marginal_target_logit = cos(theta + m)` | (D5) 加角度间隔 |
| 7–8 | one-hot 掩码，用间隔后的值替换目标类 logit | 仅替换 $j=y_i$ |
| 9 | `fc7 = fc7 * s` | 尺度缩放 |

随后送入标准 softmax 与交叉熵。整个改造只发生在分类头内部，骨干网络不受影响。

> **实现提示**：第 5–6 步是「$\arccos \to +m \to \cos$」的直译写法，在
> $\lvert\cos\theta\rvert \to 1$ 时梯度会爆炸。工程上应改用等价的三角展开
> $\cos(\theta+m)=z\cos m-\sqrt{1-z^2}\sin m$（(D5')），并配合夹紧与条件间隔。
> 这是**实现细节的改进，不改变算法语义**。

### 4.1 一个直观的 2 维示例（Fig.3）

论文在 8 个身份、每类约 1500 张图像上训练 2 维特征网络，对比 softmax 与 ArcFace：

- softmax：特征大致可分，但最近类之间的判决边界存在明显模糊带；
- ArcFace：最近类之间出现**清晰的空隙**，因为间隔惩罚把判决边界向两侧推开。

这个玩具实验说明：**间隔的作用对象是「最近的那一对类」**，而这正是开集识别中最
容易出错的地方。

---

## 5. 论文给出的证据

### 5.1 目标 logit 曲线（Fig.4）

论文把不同损失的「目标 logit 随夹角变化」画成曲线，并指出三个决定性能的因素：
**起点（starting point）、终点（end point）、斜率（slope）**。

- 训练开始时，随机初始化使 $\theta_j$ 分布中心约在 $90^\circ$；
- 训练结束时（ArcFace），$\theta_j$ 分布中心降到约 $30^\circ$；
- 因此曲线只需在 $[20^\circ, 100^\circ]$ 区间内考察。

在同一张图中，SphereFace 的曲线在起始段极陡、末端趋平；CosFace 整体被下移；
ArcFace 呈平滑单调下降。论文据此解释了 SphereFace 需要 softmax 联合监督的原因：
乘性间隔使曲线过陡，阻碍收敛。

### 5.2 角度统计（Table 3）

在 CASIA + ResNet50 上统计（单位：度）：

| 指标 | Norm-Softmax | ArcFace | 含义 |
|---|---|---|---|
| W-EC | 44.26 | **14.29** | 权重 $W_j$ 与对应特征类中心的平均夹角 |
| W-Inter | 69.66 | 71.61 | $W_j$ 之间的最小平均夹角 |
| Intra1（CASIA） | 50.50 | **38.45** | 样本与自身类中心的平均夹角 |
| Inter1（CASIA） | 59.23 | **65.83** | 特征类中心之间的最小平均夹角 |
| Intra2（LFW） | 33.97 | **28.05** | 同上，测试集 |
| Inter2（LFW） | 65.60 | **66.55** | 同上，测试集 |

三条可复用的结论：

1. ArcFace 下 $W_j$ 与特征类中心高度同步（14.29° vs 44.26°），说明「权重即类中心」
   的假设在 ArcFace 下更成立；在 Norm-Softmax 下偏差明显，因此**不能用 $W_j$ 之间的
   夹角代替类间差异**。
2. ArcFace 同时做到类内更紧（38.45 < 50.50）与类间更远（65.83 > 59.23），
   而且这一性质在测试集 LFW 上同样成立（28.05 / 66.55），不是过拟合训练集。
3. Intra/Inter 显式损失虽然能单向改善指标，但会互相牵制（Intra-Loss 压缩类内时
   也缩小了类间），因此不如 ArcFace 的联合隐式约束。

### 5.3 损失消融（Table 2，CASIA + ResNet50，%）

| 损失 | LFW | CFP-FP | AgeDB-30 |
|---|---|---|---|
| Softmax | 99.08 | 94.39 | 92.33 |
| Norm-Softmax (NS) | 98.56 | 89.79 | 88.72 |
| NS + Intra | 98.75 | 93.81 | 90.92 |
| NS + Inter | 98.68 | 90.67 | 89.50 |
| Triplet (0.35) | 98.98 | 91.90 | 89.98 |
| SphereFace (1.35) | 99.11 | 94.38 | 91.70 |
| CosFace (0.35) | 99.51 | 95.44 | 94.56 |
| **ArcFace (0.5)** | **99.53** | **95.56** | **95.15** |

两个必须注意的细节：

1. **Norm-Softmax 低于普通 Softmax**（98.56 vs 99.08）。论文的解释是：仅做归一化
   会丢失模长提供的判别信息，反而使 CFP-FP/AgeDB-30 明显下降。这说明「归一化」
   本身不是万能的，**归一化 + 间隔**才是 ArcFace 的完整贡献。本项目因此把普通
   Softmax 作为主对照（见 `softmax-comparison.md` §10）。
2. ArcFace 在 $m=0.4/0.45/0.5/0.55$ 上分别为
   LFW 99.53/99.46/99.53/99.41、CFP-FP 95.41/95.47/95.56/95.32、
   AgeDB-30 94.98/94.93/95.15/95.05，**$m=0.5$ 综合最优**，与 CosFace 的既有设置一致。

### 5.4 大规模评测（§3.3，仅作背景）

- MS1MV2 + ResNet100 + ArcFace：LFW **99.83%**、YTF 98.02%；
- MegaFace（CASIA + R50）：识别 77.50%、验证 92.34%；
- IJB-B / IJB-C（VGG2 + R50）：TAR@FAR=1e-4 为 0.898 / 0.921；
- Trillion-Pairs（MS1MV2+Asian + R100）：识别 84.840%。

这些数字只用于说明论文的实验规模，**与本项目无关**。

---

## 6. 论文的实验设置（§3.1）

| 项目 | 论文设置 |
|---|---|
| 输入 | 用 5 个面部关键点对齐后裁剪为 $112\times112$ 的归一化人脸 |
| 骨干 | ResNet50 / ResNet100 |
| 嵌入头 | 最后一层卷积后接 **BN–Dropout–FC–BN**，输出 512-D |
| 损失超参 | $s=64$，$m=0.5$（ArcFace）；SphereFace $m_1=1.35$；CosFace $m_3=0.35$ |
| 框架 | MXNet |
| batch size | 512 |
| 优化器 | SGD，momentum 0.9，weight decay $5\times10^{-4}$ |
| 学习率 | CASIA：0.1，在 20K/28K 迭代除 10，32K 结束；MS1MV2：100K/160K 除 10，180K 结束 |
| 硬件 | 4 × NVIDIA Tesla P40 (24GB) |
| 测试 | 丢弃分类层，只保留嵌入网络，提取 512-D 特征；单 crop；去除训练/测试身份重叠 |

数据集规模（Table 1 节选）：

| 数据集 | 身份数 | 图像/视频数 |
|---|---|---|
| CASIA（即 CASIA-WebFace [41]） | 10K | 0.5M |
| VGGFace2 | 9.1K | 3.3M |
| MS1MV2 | 85K | 5.8M |
| LFW（评测） | 5,749 | 13,233 |

---

## 7. 论文结论（§4）

论文的结论可归纳为三条：

1. 加性角度间隔（ArcFace）能有效增强 DCNN 特征嵌入的判别力；
2. 通过当时最广泛的实验（10 个基准）证明其持续优于 SOTA；
3. 代码开源以促进可复现性。

结论部分**没有**提出新的理论结果，也没有讨论失败案例或局限性。这一点在写课程报告
时应如实说明。

---

## 8. 论文到本项目的映射

| 要素 | 论文 | 本项目 | 差异性质 |
|---|---|---|---|
| 损失 | ArcFace，$s=64$，$m=0.5$ | 相同 | 一致 |
| 对照 | Softmax、Norm-Softmax、SphereFace、CosFace、Triplet 等 | **仅普通 Softmax** | 缩减（课程规模） |
| 骨干 | ResNet50/100 | **ResNet18** | 缩减 |
| 嵌入维度 | 512 | 512 | 一致 |
| 输入 | $112\times112$ RGB | 相同 | 一致 |
| 嵌入头 | BN–Dropout–FC–BN | 相同结构；Dropout $p=0.4$（**工程参数**，论文未给出） | 工程取值差异 |
| 训练集 | CASIA / VGGFace2 / MS1MV2 | **CASIA-WebFace** | 缩减（与论文 CASIA 同源） |
| 验证集 | LFW 等 10 个 | **LFW** | 缩减 |
| 训练轮次 | 32K 迭代（CASIA） | 阶段二确定 | 待定 |
| 评测协议 | unrestricted with labelled outside data | 标准 6000 对 10 折 | 需在阶段二明确 |
| 指标预期 | 99.53%（CASIA+R50） | 不设硬指标，只做 Softmax vs ArcFace 对照 | 不可直接比较 |

### 8.1 必须写入课程报告的边界声明

> 本项目使用 ResNet18 与 CASIA-WebFace，在单卡/小规模条件下复现 ArcFace 的**核心
> 算法机制**（特征与权重归一化、加性角度间隔、尺度缩放），并与普通 Softmax 做控制
> 变量对比。受骨干容量、数据规模与算力限制，本项目不复现论文的 IResNet/ResNet100
> 架构与大规模训练实验，所得指标不与论文报告值直接比较。

**工程参数声明**：下表中 Dropout 比率（暂定 $p=0.4$）、训练轮次、数据增强、优化器
细节等，属于**本项目自定义的工程参数（project-defined）**，不是论文给出的数值。
报告中必须逐项标注来源，不得把工程参数写成「论文设置」。

---

## 9. 论文的局限与本项目需注意的点

| 编号 | 局限 / 空白 | 对本项目的影响 |
|---|---|---|
| L1 | 无收敛性证明，「测地距离精确对应」只是几何解释 | 报告中不得写成「理论保证更优」 |
| L2 | 未讨论 $\theta+m>\pi$ 的退化区间 | 实现需加条件间隔（见公式文档 §5.3） |
| L3 | 未给出 Dropout 比率、初始化、数据增强细节 | Dropout 暂定 $p=0.4$ 并标记为工程参数；初始化与增强由阶段二约定并记录 |
| L4 | 未涉及 ResNet18 或小数据场景 | 本项目结果只能内部横比 |
| L5 | 未讨论 $s$、$m$ 的自适应策略（如 AdaFace 一类后续工作） | 本项目固定 $s=64$、$m=0.5$ |
| L6 | 未讨论类别极不平衡、长尾身份 | CASIA-WebFace 存在长尾，阶段二需统计 |
| L7 | 未报告训练失败/不收敛的案例 | 阶段二需自行记录失败模式 |

---

## 10. 本章小结

1. ArcFace 的本质是：**归一化 → 夹角化 → 目标类加角度间隔 → 乘尺度 → 标准交叉熵**。
2. 它的判别性来自「恒定角度间隔」这一几何性质，而不是更复杂的网络或更多的损失项。
3. 论文的证据链是：几何解释（Fig.1/2/5）→ 角度统计（Table 3）→ 损失消融（Table 2）
   → 大规模评测（Table 4–9）。
4. 本项目在保持算法内核不变的前提下，缩小骨干与数据规模，用 Softmax 作对照，
   目标是**验证机制**而非**刷榜**。
