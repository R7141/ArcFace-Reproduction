# Softmax / SphereFace / CosFace / ArcFace 对比与选型

> 本文档对应阶段一任务 A3。公式细节见
> [`arcface-formula-derivation.md`](./arcface-formula-derivation.md)，
> 论文背景见 [`arcface-principle.md`](./arcface-principle.md)。

---

## 1. 对比范围与口径

本文对比四种损失：

1. **Softmax**（论文 Eq.1）：本项目的主对照；
2. **Norm-Softmax**（论文 Eq.2）：归一化但不加间隔，作为附录消融；
3. **SphereFace**（乘性角度间隔）：仅作原理对比，**本项目不实现**；
4. **CosFace / AM-Softmax**（加性余弦间隔）：仅作原理对比，**本项目不实现**；
5. **ArcFace**（加性角度间隔）：本项目核心算法。

所有对比都在「$d=512$ 维嵌入 + 归一化超球面」的同一几何框架下进行，这样差异只来自
**间隔加在哪里**，而不是来自网络结构。

---

## 2. 统一框架（论文 Eq.4）

论文用一个式子统一了三种间隔：

$$
L_4 = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(s\left[\cos\left(m_1\theta_{i,y_i}+m_2\right)-m_3\right]\right)}
{\exp\!\left(s\left[\cos\left(m_1\theta_{i,y_i}+m_2\right)-m_3\right]\right)
 + \sum_{j\neq y_i}\exp\!\left(s\cos\theta_{i,j}\right)}
$$

三个超参分别控制三类间隔：

| 超参 | 名称 | 作用位置 | 数学形式 |
|---|---|---|---|
| $m_1$ | 乘性角度间隔 | 角度上做乘法 | $m_1\theta$ |
| $m_2$ | 加性角度间隔 | 角度上做加法 | $\theta + m_2$ |
| $m_3$ | 加性余弦间隔 | 余弦上做减法 | $\cos\theta - m_3$ |

### 2.1 参数映射表

| 方法 | $m_1$ | $m_2$ | $m_3$ | 论文取值 | 目标 logit |
|---|---|---|---|---|---|
| Softmax | — | — | — | — | $W_y^{\top}x + b_y$（无归一化） |
| Norm-Softmax | 1 | 0 | 0 | — | $s\cos\theta_y$ |
| SphereFace | **1.35** | 0 | 0 | $m_1=1.35$ | $s\cos(1.35\,\theta_y)$ |
| CosFace | 1 | 0 | **0.35** | $m_3=0.35$ | $s\left(\cos\theta_y - 0.35\right)$ |
| **ArcFace** | 1 | **0.5** | 0 | $m_2=0.5$ | $s\cos\left(\theta_y + 0.5\right)$ |
| 组合间隔 CM1 | 1 | 0.3 | 0.2 | 论文尝试 | $s\left[\cos(\theta_y+0.3)-0.2\right]$ |
| 组合间隔 CM2 | 0.9 | 0.4 | 0.15 | 论文尝试 | $s\left[\cos(0.9\theta_y+0.4)-0.15\right]$ |

> 这解释了为什么三种方法的超参**不能直接比较大小**：$m_1=1.35$、$m_2=0.5$、$m_3=0.35$
> 的物理量纲不同（倍率、弧度、余弦值），各自是在自己的最优设置下取的。

---

## 3. Softmax（主对照）

### 3.1 公式

$$
L_1 = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(W_{y_i}^{\top}x_i + b_{y_i}\right)}
{\sum_{j=1}^{n}\exp\!\left(W_j^{\top}x_i + b_j\right)}
$$

### 3.2 性质

- **判决面**：超平面 $W_y^{\top}x + b_y = W_j^{\top}x + b_j$，位置受模长与偏置共同影响。
- **优化捷径**：增大 $\lVert x \rVert$ 即可提升 $z_y$，网络可以「不学判别性、只学模长」
  来降损失。这是论文批评 softmax「闭集可分、开集判别不足」的根源之一。
- **参数量**：$W$ 为 $d\times n$，随身份数线性增长；$b$ 为 $n$。
- **优点**：实现最简单、训练最稳、作为「无间隔、无归一化」的基线，能干净地隔离
  ArcFace 带来的全部改动。

### 3.3 为什么它是本项目唯一合适的对照

ArcFace 从 Eq.(1) 到 Eq.(3) 只做了三件事：去偏置、归一化、加角度间隔。要证明
「ArcFace 有效」，最直接的对照就是**改动前的原始形态**。若改用 Norm-Softmax 作对照，
则归一化这一改动被排除在对比之外，无法说明 ArcFace 的完整贡献。

---

## 4. Norm-Softmax（附录消融）

### 4.1 公式

$$
L_2 = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(s\cos\theta_{i,y_i}\right)}
{\exp\!\left(s\cos\theta_{i,y_i}\right) + \sum_{j\neq y_i}\exp\!\left(s\cos\theta_{i,j}\right)}
$$

即 Eq.(4) 中 $m_1=1, m_2=0, m_3=0$，也等价于 **ArcFace 取 $m=0$**。

### 4.2 为什么必须单独列出

论文 Table 2 显示 Norm-Softmax **低于** 普通 Softmax：

| 数据（CASIA + R50） | LFW | CFP-FP | AgeDB-30 |
|---|---|---|---|
| Softmax | **99.08** | **94.39** | **92.33** |
| Norm-Softmax | 98.56 | 89.79 | 88.72 |
| ArcFace (0.5) | **99.53** | **95.56** | **95.15** |

原因：归一化去掉了模长所携带的判别信息，而间隔还没补上。这个结果非常重要，因为它
说明 **「归一化」本身是负贡献，「归一化 + 间隔」才是正贡献**。

因此本项目采用三段式消融，而不是二段式：

$$
\underbrace{\text{Softmax}}_{A}
\;\xrightarrow{\text{归一化}}\;
\underbrace{\text{Norm-Softmax}}_{B}
\;\xrightarrow{\text{加间隔}}\;
\underbrace{\text{ArcFace}}_{C}
$$

- $A \to B$ 衡量「归一化的代价」；
- $B \to C$ 衡量「间隔的收益」；
- $A \to C$ 是本项目的主结论。

---

## 5. SphereFace（乘性角度间隔）

### 5.1 公式

原始形式为 $L \propto -\log \dfrac{e^{\lVert x\rVert\cos(m_1\theta_y)}}{e^{\lVert x\rVert\cos(m_1\theta_y)} + \sum_{j\neq y}e^{\lVert x\rVert\cos\theta_j}}$，
其中 $m_1$ 为**整数**。

论文在统一框架中采用 $m_1=1.35$（非整数），并用 $\arccos$ 代替原始的双角公式，
以避免整数约束。

### 5.2 性质

- **间隔形式**：$\theta_j - \theta_y = (m_1-1)\theta_y$，**与 $\theta_y$ 成正比**。
- **几何缺陷**：$\theta_y \to 0$ 时间隔也趋于 0（见推导文档 §8.2 表格），
  即「已经很紧凑的样本不再被推得更紧」，这与「持续压缩类内」的目标矛盾。
- **训练缺陷**：$\cos(m_1\theta)$ 在 $\theta$ 较大时进入非单调区，目标 logit 曲线
  极陡（论文 Fig.4b），梯度不稳定；原论文因此需要退火策略 + softmax 联合监督，
  而联合监督下 softmax 往往主导训练。
- **实现复杂度**：需要处理 $m_1\theta$ 的分段/单调性，最复杂。

---

## 6. CosFace / AM-Softmax（加性余弦间隔）

### 6.1 公式

$$
z_y = s\left(\cos\theta_y - m_3\right),
\qquad m_3 = 0.35 .
$$

### 6.2 性质

- **间隔形式**：余弦域恒定 $\Delta\cos = m_3$；换算到角度域后
  $\theta_j-\theta_y = \arccos(\cos\theta_y - m_3) - \theta_y$，**非线性**。
- 在 $\theta_y \to 0$ 处，等效角度间隔约为 $\arccos(1-m_3)$，$m_3=0.35$ 时约
  $49.5^\circ$ —— 远大于 ArcFace 的 $28.65^\circ$；但在 $\theta_y$ 较大时收缩到约
  $20^\circ$。也就是说 CosFace 的「力度」在角度上是**前重后轻**。
- **优点**：实现极简（只需一次减法），训练稳定，不需要 softmax 联合监督。
- **与 ArcFace 的关系**：二者都是「在目标 logit 上做加性惩罚」，区别只在
  惩罚施加于余弦还是角度。这是本项目选择 ArcFace 而非 CosFace 时需要说清的核心点。

---

## 7. ArcFace（加性角度间隔，本项目核心）

### 7.1 公式

$$
z_y = s\cos\left(\theta_y + m\right),
\qquad m = 0.5\ \text{rad} \approx 28.65^\circ .
$$

### 7.2 性质

- **间隔形式**：$\theta_j-\theta_y = m$，**恒定**，与 $\theta_y$ 无关。
- **几何精确性**：角度间隔 $m$ 在半径 $s$ 的球面上对应弧长 $s\cdot m$，与测地距离
  精确对应（论文 Fig.1(A) 与 Fig.5）。
- **训练稳定性**：论文报告无需辅助损失即可收敛；且实现只需数行代码（Algorithm 1）。
- **超参不敏感**：论文 Table 2 中 $m \in [0.4, 0.55]$ 的性能波动很小
  （LFW 99.41–99.53），说明它不是靠精细调参取胜。

### 7.3 为什么本项目选 ArcFace 作为核心算法

| 理由 | 说明 |
|---|---|
| **几何解释最清晰** | 恒定角度间隔 ↔ 测地距离，课程报告中可以完整推导并画图验证 |
| **改动最小、最易实现** | 相对 Norm-Softmax 只改目标 logit 一行（gather → margin → scatter） |
| **训练最稳** | 不需要 softmax 联合监督、不需要退火、不需要难样本挖掘 |
| **计算开销可忽略** | 只多一次 `gather`/`scatter` 与若干逐元素运算，无额外参数 |
| **超参鲁棒** | $m$ 在 0.4–0.55 内性能平坦，$m=0.5$ 为论文最优，直接沿用即可 |
| **可分解** | $m=0$ 严格退化为 Norm-Softmax，天然支持消融实验 |
| **与对照可比** | 与普通 Softmax 共享同一骨干、同一数据、同一训练流程，只换分类头 |

不选 SphereFace 的原因：训练不稳定、实现复杂、间隔在 $\theta\to0$ 处退化。
不选 CosFace 的原因：虽然同样简单稳定，但其角度间隔非线性，削弱了「测地距离精确
对应」这一 ArcFace 的核心教学价值；且两者性能差距在课程规模下难以区分。

---

## 8. 五维总对比

| 维度 | Softmax | Norm-Softmax | SphereFace | CosFace | **ArcFace** |
|---|---|---|---|---|---|
| 特征归一化 | ✗ | ✓ | ✓ | ✓ | ✓ |
| 权重归一化 | ✗ | ✓ | ✓ | ✓ | ✓ |
| 偏置 | ✓ | ✗ | ✗ | ✗ | ✗ |
| 间隔作用域 | 无 | 无 | 角度（乘性） | 余弦（加性） | **角度（加性）** |
| 目标 logit | $W_y^{\top}x+b_y$ | $s\cos\theta_y$ | $s\cos(m_1\theta_y)$ | $s(\cos\theta_y-m_3)$ | $s\cos(\theta_y+m)$ |
| 角度间隔 | — | 0 | $(m_1-1)\theta_y$ | 非线性 | **$m$（恒定）** |
| 余弦间隔 | — | 0 | 非线性 | $m_3$（恒定） | $\cos\theta_y-\cos(\theta_y+m)$ |
| 判决边界 | 超平面 | 角平分面 | 锥面 | 偏移锥面 | **旋转 $m/2$ 的角平分面** |
| 训练稳定性 | 高 | 高 | 低（需联合监督） | 高 | **高** |
| 实现复杂度 | 低 | 低 | 高 | 低 | **低** |
| 额外参数 | — | 0 | 0 | 0 | **0** |
| 本项目 | 对照 | 消融 | 不实现 | 不实现 | **核心** |

---

## 9. 判决边界对比（二分类）

设两类中心夹角为 $\theta_{12}$，判决点位于大圆上，$\theta_1+\theta_2=\theta_{12}$。

| 方法 | 边界条件 | 边界位置 $\theta_1$ | 间隔特性 |
|---|---|---|---|
| Norm-Softmax | $\theta_1=\theta_2$ | $\theta_{12}/2$ | 无间隔，角平分 |
| SphereFace | $m_1\theta_1=\theta_2$ | $\theta_{12}/(1+m_1)$ | 近中心处间隔趋 0 |
| CosFace | $\cos\theta_1-m_3=\cos\theta_2$ | 需数值求解 | 余弦恒定、角度非线性 |
| **ArcFace** | $\theta_1+m=\theta_2$ | $(\theta_{12}-m)/2$ | **恒定角度 $m$** |

数值示例（$m=0.5$, $m_3=0.35$, $m_1=1.35$）见
`arcface-formula-derivation.md` §8.2 的表格。

**结论**：只有 ArcFace 的间隔是「平移」性质的——两类判决面各自内移 $m/2$，
间距恒为 $m$。SphereFace 是「缩放」，CosFace 是「余弦平移」。

---

## 10. 公平性：本项目如何设计对照

### 10.1 控制变量清单

| 变量 | 要求 |
|---|---|
| 骨干网络 | 同一个 ResNet18 定义、同一初始化策略 |
| 初始化 | 相同随机种子；分类头权重初始化方式一致 |
| 数据 | 同一 CASIA-WebFace 子集/全量、同一划分、同一增强 |
| 输入 | $112\times112$ RGB，同一归一化（mean/std） |
| 优化器 | 同一优化器、同一 lr 调度、同一 batch size、同一 epoch 数 |
| 随机性 | 至少 3 个种子，报告均值 ± 标准差 |
| 评测 | 同一 LFW 6000 对协议、同一特征（512-D）、同一距离度量与阈值搜索方式 |
| 唯一变量 | 分类头 + 损失（Softmax vs ArcFace） |

### 10.2 评测期的两个坑

1. **特征是否归一化**。人脸验证的标准做法是 L2 归一化后算余弦相似度。对 ArcFace
   这是训练分布内操作；对 Softmax 则是分布外操作，可能低估 Softmax。
   **约定**：两个模型都做 L2 归一化 + 余弦相似度（保证协议一致），并在报告中注明
   这一不对称性；可额外报告 Softmax 的欧氏距离结果作为补充。
2. **是否使用分类头**。验证时必须**丢弃分类头**，只用 512-D 嵌入。ArcFace 的间隔
   只在训练时作用于 logit，推理时不加 margin。

### 10.3 建议的三段式消融

| 编号 | 配置 | 目的 |
|---|---|---|
| A | ResNet18 + Softmax（含 bias） | 基线 |
| B | ResNet18 + Norm-Softmax（$s=64$, $m=0$） | 隔离归一化 |
| C | ResNet18 + ArcFace（$s=64$, $m=0.5$） | 本项目的核心结果 |

若资源允许，再补 D：$m=0.3$ / $m=0.7$ 的敏感性实验（非必需）。

---

## 11. 常见误读与纠正

| 误读 | 事实 |
|---|---|
| 「ArcFace 在余弦上加间隔」 | 错。ArcFace 加在**角度**上（$m_2$）；加在余弦上的是 CosFace（$m_3$） |
| 「$m=0.5$ 表示 0.5 度」 | 错。单位是**弧度**，约 $28.65^\circ$ |
| 「ArcFace 的 $m=0$ 等于普通 Softmax」 | 错。等于 **Norm-Softmax**（仍有归一化与 $s$） |
| 「归一化总能提升性能」 | 错。论文 Table 2 中 Norm-Softmax 低于 Softmax |
| 「$m$ 越大越好」 | 错。论文中 $m=0.55$ 略低于 $0.5$；过大会不收敛 |
| 「$s$ 和 $m$ 可以学习」 | 错。论文中二者是**固定超参** |
| 「论文 LFW 99.83% 是本项目目标」 | 错。那是 MS1MV2 + ResNet100 的结果 |
| 「ArcFace 的提升来自更多参数」 | 错。分类头参数量与 Softmax 完全相同（甚至少了 bias） |

---

## 12. 小结

1. 四种方法的差异可以完全由「归一化 / 偏置 / 间隔加在哪里」三个维度刻画。
2. ArcFace 的独特性在于**恒定角度间隔**，它与球面测地距离精确对应，且带来最稳定的
   训练行为。
3. 本项目选 ArcFace 作核心，是因为它在「几何可解释性、实现简单性、训练稳定性、
   超参鲁棒性」四项上同时占优，而不是因为它在论文里分数最高。
4. 本项目选普通 Softmax 作主对照，是为了让「归一化 + 间隔」的完整贡献可被测量；
   Norm-Softmax 作为第二段消融，用来分离这两个因素。
