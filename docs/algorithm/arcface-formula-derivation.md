# ArcFace 数学公式推导

> 本文档对应阶段一任务 A2，是 `arcface-principle.md`、`softmax-comparison.md`、
> `implementation-specification.md` 的公式引用源。
>
> **编号约定**：论文原式统一写作「论文 Eq.(k)」；本文档自行推导的式子使用
> 「(D1)…(D7)」编号，便于与论文编号区分。
>
> **事实边界**：凡论文未给出的结论，本文均以「**说明**」或「**工程约定**」标出，
> 不与论文原述混淆。

---

## 0. 符号表

| 符号 | 含义 | 本项目取值 |
|---|---|---|
| $N$ | 一个 mini-batch 内的样本数 | 由配置决定（论文为 512） |
| $n$ | 训练集身份数（分类数） | CASIA-WebFace 的身份数，阶段二统计 |
| $d$ | 嵌入特征维度 | $d=512$ |
| $x_i \in \mathbb{R}^{d}$ | 第 $i$ 个样本的骨干网络原始输出 | 未归一化 |
| $y_i \in \{1,\dots,n\}$ | 第 $i$ 个样本的标签 | — |
| $W \in \mathbb{R}^{d \times n}$ | 分类层权重，$W_j$ 为第 $j$ 列 | — |
| $b_j$ | 第 $j$ 类的偏置 | ArcFace 中恒为 0 |
| $\hat{x}_i$ | $x_i$ 的 L2 归一化结果 | $\lVert \hat{x}_i \rVert_2 = 1$ |
| $\hat{W}_j$ | $W_j$ 的 L2 归一化结果 | $\lVert \hat{W}_j \rVert_2 = 1$ |
| $\theta_j$ | $\hat{x}_i$ 与 $\hat{W}_j$ 的夹角 | $\theta_j \in [0,\pi]$ |
| $s$ | 特征尺度（scale） | $s = 64$ |
| $m$ | 加性角度间隔（margin），单位为弧度 | $m = 0.5$ |
| $z_j$ | 第 $j$ 类的 logit | $z_j \in [-s, s]$ |
| $p_j$ | softmax 后第 $j$ 类的后验概率 | $\sum_j p_j = 1$ |

角度与弧度的换算：$m = 0.5\ \text{rad} = 0.5 \times 180^\circ/\pi \approx 28.65^\circ$。

---

## 1. 特征向量的 L2 归一化 (D1)

### 1.1 定义

对骨干网络输出的原始特征 $x_i \in \mathbb{R}^{d}$，令

$$
\hat{x}_i \;=\; \frac{x_i}{\lVert x_i \rVert_2},
\qquad
\lVert x_i \rVert_2 \;=\; \sqrt{\sum_{k=1}^{d} x_{i,k}^{2}} .
\tag{D1}
$$

归一化后 $\lVert \hat{x}_i \rVert_2 = 1$，即特征被约束在 $\mathbb{R}^{d}$ 中的单位超球面
$S^{d-1}$ 上（$d=512$ 时为 511 维流形）。

### 1.2 为什么这样归一化不会丢失判别信息

设 $x \neq 0$，对任意 $\alpha > 0$ 有

$$
\widehat{\alpha x} = \frac{\alpha x}{\lVert \alpha x \rVert_2} = \frac{\alpha x}{\alpha \lVert x \rVert_2} = \hat{x}.
$$

即归一化只丢弃**径向长度**，保留**方向**。分类所依赖的余弦相似度只与方向有关，
因此径向自由度对本损失是冗余的；但径向长度原本承担了「logit 幅度 / softmax 温度」
的作用，归一化后这一作用被抹掉，必须由常数 $s$ 重新注入（见 §6.2）。这正是
ArcFace 必须同时使用 $s$ 与 $m$ 的原因。

### 1.3 梯度与雅可比

$$
\frac{\partial \lVert x \rVert_2}{\partial x} = \frac{x}{\lVert x \rVert_2} = \hat{x},
\qquad
\frac{\partial \hat{x}}{\partial x}
= \frac{1}{\lVert x \rVert_2}\left( I_d - \hat{x}\hat{x}^{\top} \right).
$$

其中 $I_d - \hat{x}\hat{x}^{\top}$ 是到 $\hat{x}$ 正交补空间上的投影矩阵，秩为 $d-1$。
含义有两点：

1. **沿径向的梯度被完全投影掉**。反向传播时，损失对特征幅值不敏感，只调整方向，
   这与「在超球面上做优化」的几何解释一致。
2. **归一化是可微的**（$x \neq 0$ 时），因此不需要 `detach`，梯度可以正常回传到骨干。

### 1.4 数值实现要求

$$
\lVert x \rVert_2 \;\leftarrow\; \max\!\left(\lVert x \rVert_2,\ \varepsilon\right),
\qquad \varepsilon = 10^{-12}\ (\text{fp32}).
$$

- 若 $x = 0$，上式使 $\hat{x} = 0$，后续 $\cos\theta = 0 \Rightarrow \theta = \pi/2$，
  该样本对损失只贡献 $\log n$，梯度为 0，等价于「该样本不参与训练」且不会被发现。
  因此**必须在训练中监测零范数样本数**，并在骨干末端保留 BN 以降低出现概率。
- 若改用 `clamp_min` 实现，当范数低于阈值时梯度被截断为 0，同样需要告警。

---

## 2. 分类权重的 L2 归一化 (D2)

### 2.1 定义

对分类层权重 $W \in \mathbb{R}^{d \times n}$ 的**每一列**独立归一化：

$$
\hat{W}_j \;=\; \frac{W_j}{\lVert W_j \rVert_2},
\qquad j = 1,\dots,n .
\tag{D2}
$$

注意是「逐列」而非对整个矩阵做 Frobenius 归一化。逐列归一化后每个 $\hat{W}_j$ 都是
单位向量，可以解释为该身份类在超球面上的**类中心方向**（论文 §2.1 与 Fig.2 的表述）。

### 2.2 与偏置项的关系

原始 softmax 的 logit 为 $z_j = W_j^{\top}x + b_j$。偏置 $b_j$ 是与 $x$ 无关的常数平移，
它破坏了「logit 只由夹角决定」的性质：即使 $\theta_y = \theta_j$，只要 $b_y \neq b_j$，
两类 logit 仍不相等。因此论文沿用 SphereFace 的做法**令 $b_j \equiv 0$**。
本项目 ArcFace 头必须设置 `bias=False`；Softmax 对照头保留偏置（见
`softmax-comparison.md` §3）。

### 2.3 实现约束（易错点）

- **不要原地修改参数**。即不能写 `self.weight.data /= norm`。这样做会让优化器
  （尤其带 momentum / weight decay 的 SGD、Adam）维护的是一份与参数不一致的历史，
  且 `weight_decay` 会在归一化后被立即抵消，实际正则强度不可控。
- 正确做法：**每次前向时函数式归一化**，用归一化结果参与计算，参数本身保持自由：

```python
W_hat = F.normalize(self.weight, dim=0, eps=1e-12)   # [d, n]
```

- 归一化后 $\hat{W}$ 的梯度同样被投影到切空间，因此权重更新只改变类中心方向。
- 若某列初始化为零向量，该列将永久无法更新（梯度为 0）。默认初始化即可避免。

---

## 3. 余弦相似度的计算 (D3)

在 (D1)(D2) 成立、且 $b_j = 0$ 的前提下，第 $i$ 个样本对第 $j$ 类的 logit 为

$$
z_{ij} \;=\; \hat{W}_j^{\top}\hat{x}_i
\;=\; \sum_{k=1}^{d} \hat{W}_{jk}\,\hat{x}_{i,k}
\;=\; \cos\theta_{ij}.
\tag{D3}
$$

**有界性证明**：由 Cauchy–Schwarz 不等式，

$$
\left| \hat{W}_j^{\top}\hat{x}_i \right|
\le \lVert \hat{W}_j \rVert_2 \,\lVert \hat{x}_i \rVert_2 = 1 ,
$$

等号当且仅当 $\hat{x}_i$ 与 $\hat{W}_j$ 共线。因此 $z_{ij} \in [-1, 1]$。

这一步是 ArcFace 与普通 softmax 的第一个分水岭：普通 softmax 的 logit
$W_j^{\top}x$ 取值范围无界，其幅度由训练自由决定；归一化后 logit 严格被压在
$[-1,1]$，**判别性完全由角度决定，与特征/权重的模长无关**。

**矩阵形式**（实现时使用）：

$$
Z = \hat{X}\hat{W} \in \mathbb{R}^{N \times n},
\qquad \hat{X} \in \mathbb{R}^{N \times d},\ \hat{W} \in \mathbb{R}^{d \times n}.
$$

---

## 4. 余弦相似度与夹角的关系 (D4)

### 4.1 反余弦映射

$$
\theta_{ij} \;=\; \arccos\!\left(z_{ij}\right),
\qquad \theta_{ij} \in [0, \pi].
\tag{D4}
$$

$\arccos: [-1,1] \to [0,\pi]$ 是严格单调递减的双射，因此「余弦 $\to$ 夹角」是一一对应、
无歧义的。虽然 $\cos$ 是偶函数（$\cos\theta = \cos(-\theta)$），但值域被限定在 $[0,\pi]$
后，夹角唯一确定为非负值，这保证了 (D4) 的良定义性。

### 4.2 导数与数值风险

$$
\frac{\mathrm{d}\arccos(z)}{\mathrm{d}z} = -\frac{1}{\sqrt{1 - z^{2}}} .
$$

- 当 $|z| \to 1$ 时导数趋于 $-\infty$，即**夹角对余弦极其敏感**；
- 当 $|z| > 1$（浮点误差导致，例如 $1 + 10^{-8}$）时 $\arccos$ 返回 `NaN`。

这两点是 ArcFace 实现中最主要的数值风险来源，处理方式见 §10 与
`implementation-specification.md` §11。

### 4.3 角度与弧长的关系（"Arc" 的来源）

半径为 $s$ 的超球面上，夹角 $\theta$ 对应的弧长为 $s\theta$。因此对目标夹角加 $m$，
等价于在球面上加入弧长间隔 $s m$。论文称该间隔与**测地距离（geodesic distance）**
精确对应，正是这一等式。本项目 $s=64$、$m=0.5$ 时，弧长间隔为

$$
s m = 64 \times 0.5 = 32 \quad(\text{单位：特征空间长度}).
$$

**说明**：这是几何解释，不是「ArcFace 保证收敛到更优解」的证明。论文未给出收敛性
或全局最优性定理，本文档也不作此声称。

---

## 5. ArcFace 角度间隔的计算 (D5)

### 5.1 定义

仅对**目标类（真实标签）**的夹角加上间隔：

$$
z_{i,y_i}^{\text{arc}} \;=\; \cos\!\left(\theta_{i,y_i} + m\right),
\qquad
z_{i,j}^{\text{arc}} \;=\; \cos\theta_{i,j}\quad (j \neq y_i).
\tag{D5}
$$

### 5.2 三角展开（数值稳定实现的基础）

$$
\cos(\theta + m) = \cos\theta\cos m - \sin\theta\sin m .
$$

对 $\theta \in [0,\pi]$ 有 $\sin\theta = \sqrt{1-\cos^{2}\theta} \ge 0$，令 $z = \cos\theta$，得

$$
\boxed{\;\cos(\theta+m) \;=\; z\cos m - \sqrt{1 - z^{2}}\,\sin m\;}
\tag{D5'}
$$

(D5') 是 (D5) 的**恒等变形，不是近似**。它把「$\arccos \to +m \to \cos$」三步
合并为一次代数运算，前向不再需要 $\arccos$，从而避开 §4.2 中 $\arccos$ 在
$|z|\to 1$ 处的导数爆炸。但注意 $\sqrt{1-z^2}$ 在 $|z|\to 1$ 处同样不可微，
因此仍需对 $z$ 做夹紧。

### 5.3 单调性分析与退化区间（重要）

$\cos(\theta+m)$ 作为 $\theta$ 的函数，在 $\theta + m \le \pi$ 时严格递减；
一旦 $\theta + m > \pi$，$\cos$ 重新上升，**目标 logit 会随夹角增大而增大**，
间隔惩罚的方向被反转，训练信号错误。

本项目 $m=0.5\ \text{rad}$，因此安全区间为 $\theta \le \pi - m \approx 151.35^\circ$。

论文 Fig.4(a) 显示，训练开始时 $\theta$ 约为 $90^\circ$（随机初始化），训练结束时
收敛到约 $30^\circ$，全程满足 $\theta + m \le 180^\circ$。所以该退化区间在
$m=0.5$ 的常规训练中极少被触发，但**实现上必须防御**，否则个别难样本会污染梯度。

**工程约定**（非论文内容）：若某样本满足 $\theta_{y_i} + m > \pi$，则该样本本次
不施加间隔（即 $z_{i,y_i} = \cos\theta_{i,y_i}$），并计入告警计数。该约定保证
目标 logit 始终随 $\theta$ 单调递减。

### 5.4 余弦域的等效间隔

角度间隔恒为 $m$，但在余弦域并不恒定：

$$
\Delta_{\cos}(\theta) \;=\; \cos\theta - \cos(\theta+m)
= 2\sin\!\left(\theta + \frac{m}{2}\right)\sin\!\left(\frac{m}{2}\right).
$$

代入 $m=0.5$、$\theta=30^\circ$：

$$
\Delta_{\cos}(30^\circ) = 2\sin(44.32^\circ)\sin(14.32^\circ) \approx 0.346,
\qquad s\,\Delta_{\cos} \approx 22.1 .
$$

即在该典型工作点上，目标类与其余类的 logit 至少被拉开约 22.1。这解释了为什么
$s=64$ 是必要的：若 $s=1$，这一间隔只有 0.346，softmax 几乎不可分。

---

## 6. ArcFace 完整损失函数 (D6)

### 6.1 从论文 Eq.(1) 出发

普通 softmax 损失为

$$
L_1 = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(W_{y_i}^{\top}x_i + b_{y_i}\right)}
{\sum_{j=1}^{n}\exp\!\left(W_j^{\top}x_i + b_j\right)} .
$$

做三次替换：

1. $b_j \equiv 0$；
2. $W_j^{\top}x_i = \lVert W_j \rVert\,\lVert x_i \rVert\cos\theta_{ij}$，并令 $\lVert W_j \rVert = 1$；
3. 令 $\lVert x_i \rVert = s$（等价于先归一化再乘 $s$）。

得到论文 Eq.(2)（Norm-Softmax）：

$$
L_2 = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(s\cos\theta_{i,y_i}\right)}
{\exp\!\left(s\cos\theta_{i,y_i}\right) + \sum_{j \neq y_i}\exp\!\left(s\cos\theta_{i,j}\right)} .
$$

### 6.2 加入间隔

把分子（以及分母中对应的那一项）的 $\cos\theta_{i,y_i}$ 换成
$\cos(\theta_{i,y_i}+m)$，即得论文 Eq.(3)：

$$
\boxed{
L_{\text{ArcFace}} = -\frac{1}{N}\sum_{i=1}^{N}\log
\frac{\exp\!\left(s\cos\left(\theta_{i,y_i}+m\right)\right)}
{\exp\!\left(s\cos\left(\theta_{i,y_i}+m\right)\right)
 + \sum_{j \neq y_i}\exp\!\left(s\cos\theta_{i,j}\right)}
}
\tag{D6}
$$

### 6.3 与交叉熵的等价性（实现依据）

令修改后的 logit 向量 $\tilde{z}_i \in \mathbb{R}^{n}$：

$$
\tilde{z}_{i,j} =
\begin{cases}
s\cos\left(\theta_{i,y_i}+m\right), & j = y_i,\\[2pt]
s\cos\theta_{i,j}, & j \neq y_i,
\end{cases}
$$

则 (D6) 恰为

$$
L_{\text{ArcFace}} = \frac{1}{N}\sum_{i=1}^{N} \mathrm{CE}\!\left(\tilde{z}_i,\ y_i\right)
= -\frac{1}{N}\sum_{i=1}^{N}\log \mathrm{softmax}(\tilde{z}_i)_{y_i} .
$$

**结论**：ArcFace 不需要自定义损失，只需「改造目标 logit」再调用标准交叉熵。
这是实现上最重要的简化，也是论文 Algorithm 1 第 6–9 行的含义。工程上应直接调用
`F.cross_entropy(logits, labels)`，由内部 log-sum-exp 保证数值稳定（见 §10.3）。

### 6.4 关键不变量

由 (D6) 可直接读出，供实现自检使用：

| 不变量 | 表达式 | 本项目期望 |
|---|---|---|
| logit 有界 | $\lvert \tilde{z}_{i,j} \rvert \le s$ | $\le 64$ |
| 间隔仅作用于目标类 | 仅 $j = y_i$ 使用 $\theta + m$ | 必须 |
| $m=0$ 退化 | $L_{\text{ArcFace}}(m{=}0) = L_{2}$ | 与 Norm-Softmax 数值一致 |
| 与 $s$ 的耦合 | 所有 logit 同乘 $s$ | softmax 温度由 $s$ 固定 |
| 对批量顺序不变 | 损失对样本下标置换不变 | 必须 |

---

## 7. Softmax 与 ArcFace 的公式差异 (D7)

### 7.1 逐项对照

| 环节 | Softmax（论文 Eq.1） | Norm-Softmax（Eq.2） | ArcFace（Eq.3） |
|---|---|---|---|
| logit | $z_j = W_j^{\top}x + b_j$ | $z_j = s\,\hat{W}_j^{\top}\hat{x}$ | $z_y = s\cos(\theta_y+m)$，$z_j = s\cos\theta_j$ |
| 特征归一化 | 无 | 有 | 有 |
| 权重归一化 | 无 | 有 | 有 |
| 偏置 | 有 | 无 | 无 |
| 尺度 | 由 $\lVert x \rVert,\lVert W_j\rVert$ 隐式决定 | 常数 $s$ | 常数 $s$ |
| 间隔 | 无 | 无（$m=0$） | 目标类角度 $+m$ |
| 决策边界 | $W_y^{\top}x = W_j^{\top}x$ | $\theta_y = \theta_j$ | $\theta_y + m = \theta_j$ |

### 7.2 三个层面的差异

**（1）几何层面**：Softmax 的判决面是超平面 $W_y^{\top}x = W_j^{\top}x$，其位置同时受
模长与偏置影响；ArcFace 的判决面在归一化后是**超球面上的角平分面旋转 $m/2$**，
只由夹角决定。前者是线性分类器，后者是球面度量学习。

**（2）优化层面**：Softmax 可以让「模长变大」来降低损失（$\lVert x \rVert$ 增大使
$z_y$ 增大），因此存在一条与判别性无关的下降捷径；归一化切断了这条捷径，迫使网络
只能通过**缩小类内夹角 / 扩大类间夹角**来降低损失，这正是人脸开集识别需要的性质
（论文 §2.1 对 softmax 的批评即此）。

**（3）间隔层面**：ArcFace 在角度上加常数 $m$，而 CosFace 在余弦上加常数 $m_3$。
两者在 $\theta \to 0$ 附近可局部换算：令 $1 - m_3 = \cos m$，得

$$
m_3 \approx 1 - \cos m .
$$

代入 $m=0.5$ 得 $m_3 \approx 0.1224$。这说明论文中 CosFace 取 $m_3=0.35$，其
「$\theta=0$ 处」的等效角度间隔（$\arccos(0.65)\approx 49.5^\circ$）其实远大于
ArcFace 的 $28.65^\circ$；但 CosFace 的**角度**间隔随 $\theta$ 增大而迅速收缩，
而 ArcFace 的角度间隔恒定。**说明**：该换算为本文档推导，用于解释超参不可直接比较，
论文未给出此式。

---

## 8. 附加推导一：决策边界与间隔的几何意义

### 8.1 正确分类的条件

样本 $i$ 被正确分类且满足间隔，当且仅当对所有 $j \neq y_i$：

$$
\cos\left(\theta_{i,y_i}+m\right) > \cos\theta_{i,j}
\;\Longleftrightarrow\;
\theta_{i,y_i} + m < \theta_{i,j}
\quad(\text{在 } \theta_{y_i}+m \le \pi \text{ 时}) .
$$

用文字表述：**样本与自身类中心的夹角，必须比它与任一异类中心的夹角至少小 $m$**。
这是 ArcFace 最凝练的几何语义，也是「角度间隔」一词的严格含义。

### 8.2 二分类下的恒定间隔

设只有两类，类中心夹角为 $\theta_{12}$，判决面上的点落在大圆上，满足
$\theta_1 + \theta_2 = \theta_{12}$。

**ArcFace**：边界条件 $\theta_1 + m = \theta_2$，解得

$$
\theta_1 = \frac{\theta_{12} - m}{2},
\qquad
\theta_2 = \frac{\theta_{12} + m}{2}.
$$

两类判决面之间相隔**恒定角度 $m$**，且各自向自身一侧内移 $m/2$。

**CosFace**（$z_y = s(\cos\theta_y - m_3)$）：边界条件 $\cos\theta_1 - m_3 = \cos\theta_2$，
角度间隔 $\theta_2 - \theta_1$ 随 $\theta_1$ 变化，**非线性**。

**SphereFace**（$z_y = s\cos(m_1\theta_y)$）：边界条件 $m_1\theta_1 = \theta_2$，得
$\theta_2 = m_1\theta_1$，角度间隔 $(\theta_1,\theta_2)$ 之差为 $(m_1-1)\theta_1$，
**与 $\theta_1$ 成正比**。

三者的角度间隔汇总（$\theta$ 为样本与自身类中心的夹角）：

| 方法 | 角度间隔 $\theta_j - \theta_y$ | 特性 |
|---|---|---|
| SphereFace | $(m_1 - 1)\,\theta_y$ | 与 $\theta_y$ 成正比 |
| CosFace | $\arccos(\cos\theta_y - m_3) - \theta_y$ | 在余弦域恒定，角度域非线性 |
| ArcFace | $m$ | **恒定**，与 $\theta_y$ 无关 |

数值示例（$m=0.5$，$m_3=0.35$，$m_1=1.35$）：

| $\theta_y$ | SphereFace | CosFace | ArcFace |
|---|---|---|---|
| $0^\circ$ | $0^\circ$ | $49.5^\circ$ | $28.65^\circ$ |
| $30^\circ$ | $10.5^\circ$ | $28.9^\circ$ | $28.65^\circ$ |
| $60^\circ$ | $21.0^\circ$ | $21.4^\circ$ | $28.65^\circ$ |
| $80^\circ$ | $28.0^\circ$ | $20.2^\circ$ | $28.65^\circ$ |

> 计算口径：CosFace 取 $\arccos(\cos\theta - 0.35) - \theta$；SphereFace 取
> $(1.35-1)\theta$。表中数值为本项目手算，用于说明趋势，非论文数据。

该表直观解释了论文 Fig.5 的结论：只有 ArcFace 在整个区间上给出**线性且恒定**的
角度间隔，SphereFace 在 $\theta$ 小时间隔趋于 0，CosFace 在 $\theta$ 小时间隔过大、
在 $\theta$ 大时间隔偏小。

---

## 9. 附加推导二：梯度行为

> **说明**：本节为本文档自行推导，论文未作梯度分析。结论用于指导实现与调试，
> 不作为论文结论引用。

### 9.1 对 logit 的梯度

单样本交叉熵 $L = -\log p_y$，其中 $p = \mathrm{softmax}(\tilde{z})$。则

$$
\frac{\partial L}{\partial \tilde{z}_j} = p_j - \mathbf{1}[j = y],
\qquad j = 1,\dots,n .
$$

### 9.2 对夹角的梯度

记 $c = \cos\theta$、$s_\theta = \sin\theta = \sqrt{1-c^2}$。

**目标类（ArcFace）**：

$$
\frac{\partial L}{\partial \theta_y}
= (p_y - 1)\cdot\left(-s\sin(\theta_y + m)\right)
= s\,(1 - p_y)\,\sin(\theta_y + m) \;>\; 0 .
$$

梯度下降使 $\theta_y$ **减小**，方向正确。

**非目标类**：

$$
\frac{\partial L}{\partial \theta_j}
= p_j \cdot\left(-s\sin\theta_j\right)
= -\,s\,p_j\,\sin\theta_j \;<\; 0 ,
$$

梯度下降使 $\theta_j$ **增大**，方向正确。

### 9.3 与 CosFace / Norm-Softmax 的强度对比

把梯度换算到余弦坐标 $c_y = \cos\theta_y$（实现中真正参与反传的量）：

$$
\frac{\partial \tilde{z}_y}{\partial c_y}
= \frac{\partial \tilde{z}_y}{\partial \theta_y}\cdot
  \frac{\partial \theta_y}{\partial c_y}
= \left(-s\sin(\theta_y+m)\right)\cdot\left(-\frac{1}{\sin\theta_y}\right)
= s\cdot\frac{\sin(\theta_y + m)}{\sin\theta_y} .
$$

而对 Norm-Softmax（$m=0$）与 CosFace（$\tilde{z}_y = s(\cos\theta_y - m_3)$），该系数均为

$$
\frac{\partial \tilde{z}_y}{\partial c_y} = s .
$$

因此 ArcFace 对目标余弦的梯度放大因子为

$$
g(\theta_y) = \frac{\sin(\theta_y + m)}{\sin\theta_y},
\qquad m = 0.5 .
$$

| $\theta_y$ | $g(\theta_y)$ | 含义 |
|---|---|---|
| $90^\circ$ | $0.878$ | 略弱于 Norm-Softmax |
| $75.7^\circ$ | $1.000$ | 与 Norm-Softmax 相同 |
| $60^\circ$ | $1.154$ | 开始增强 |
| $30^\circ$ | $1.708$ | 显著增强 |
| $10^\circ$ | $3.597$ | 很强 |

$g(\theta) = 1$ 的临界点由 $\sin(\theta+m) = \sin\theta$ 且 $\theta+m < \pi$ 解得
$\theta = (\pi - m)/2 \approx 75.7^\circ$。

**工程含义**：

1. 训练初期（$\theta \approx 90^\circ$）ArcFace 的梯度略**弱于**普通归一化 softmax；
   随着 $\theta$ 下降，梯度逐步增强，形成「越接近收敛、推力越大」的自适应效果。
   这与 SphereFace 的乘性间隔在 $\theta$ 小时梯度趋于 0（Fig.4b 中目标 logit 曲线
   起始段陡峭、末端平坦）形成对比。
2. $m$ 增大同时放大分子上的 $\sin(\theta+m)$，但若 $\theta+m$ 逼近 $\pi$，
   $\sin(\theta+m) \to 0$，梯度反而消失。这从梯度角度再次说明 §5.3 的
   退化区间必须防御。
3. 若实现中把 $s$ 与 $m$ 同时增大，梯度幅值近似按 $s$ 线性放大，容易导致
   loss 尖峰甚至发散，需相应降低学习率或使用梯度裁剪。

### 9.4 对特征向量的梯度方向

$$
\frac{\partial L}{\partial \hat{x}_i}
= \sum_{j=1}^{n}\frac{\partial L}{\partial \tilde{z}_{i,j}}\cdot
  \frac{\partial \tilde{z}_{i,j}}{\partial \hat{x}_i}
\quad\text{（其中非目标项为 } s\hat{W}_j\text{，目标项为 } s\,\partial\cos(\theta_y+m)/\partial\hat{x} \text{）},
$$

再经 (D1) 的投影矩阵回到 $x_i$。几何上，梯度是各类中心 $\hat{W}_j$ 的切向线性组合，
系数为 $(p_j - \mathbf{1}[j=y])$：目标类方向起**吸引**作用，其余类方向起**排斥**作用，
模长由 $p_j$ 加权。这解释了为何 ArcFace 能同时获得类内紧凑与类间分离（论文 Fig.1
中 (B)(C) 两种约束被同一个损失隐式完成）。

---

## 10. $m$、$s$、$\theta$ 的含义与影响

### 10.1 $\theta$：判别性的度量

- 定义：$\theta_{i,j} = \arccos(\hat{W}_j^{\top}\hat{x}_i) \in [0,\pi]$。
- 越小表示特征越靠近该类的中心方向。
- 论文 Table 3 用角度统计量化判别性：ArcFace 下 $\hat{W}_j$ 与特征类中心的平均夹角
  （W-EC）为 $14.29^\circ$，Norm-Softmax 为 $44.26^\circ$；类内平均夹角（Intra1，
  CASIA）为 $38.45^\circ$ vs $50.50^\circ$；类间最小平均夹角（Inter1）为
  $65.83^\circ$ vs $59.23^\circ$。**类内更紧、类间更远**同时成立。
- 本项目的观察指标：训练中周期性统计 $\theta_{y_i}$ 的均值/分位数，若长期不下降，
  说明 $m$ 过大、$s$ 过大或学习率不匹配。

### 10.2 $m$：间隔强度

- 单位是**弧度**，直接加在目标夹角上，$m$ 越大要求类内越紧凑。
- 几何效果：判决面整体向目标类一侧推 $m/2$，两类间隔为 $m$（§8.2）。
- 优化效果：$m$ 增大提高任务难度，前期收敛变慢；过大会导致欠拟合或发散，
  表现为训练 loss 高位震荡、$\theta_y$ 不降。
- 极限：$m=0$ 时 (D6) 严格退化为 Norm-Softmax，这提供了**统一的消融开关**。
- 论文取值（Table 2，CASIA + ResNet50）：$m=0.4/0.45/0.5/0.55$ 对应
  LFW $99.53/99.46/99.53/99.41$，CFP-FP $95.41/95.47/95.56/95.32$，
  AgeDB-30 $94.98/94.93/95.15/95.05$；论文结论为 $m=0.5$ 最优。
- 本项目固定 $m=0.5$，**不做超参搜索**（课程级复现，控制变量）。

### 10.3 $s$：尺度 / 温度

- 作用一：恢复被 (D1) 抹掉的 logit 幅度，决定 softmax 的「温度」。$s$ 越大，
  分布越尖锐，$p_y$ 越接近 1，梯度 $s(1-p_y)$ 中的 $(1-p_y)$ 变小但 $s$ 变大。
- 作用二：与 $m$ 耦合产生有效 logit 间隔 $s\Delta_{\cos}(\theta)$（§5.4）。
- 过大：logit 范围 $[-s,s]$ 扩大，softmax 过早饱和，$p_y \to 1$ 使梯度消失，
  且对难样本过度惩罚，易过拟合/不稳定。
- 过小：分布过平，判别信号不足，欠拟合。
- 论文沿用 CosFace 的设置取 $s=64$，且**固定不学习**。本项目同样固定 $s=64$。
- 数值边界：$\lvert z \rvert \le 64$，任意两 logit 之差最大 $128$，
  $\exp(128) \approx 3.9\times 10^{55}$ 已超出 fp32 上限 $3.4\times 10^{38}$，
  因此**必须**使用 log-sum-exp（`F.cross_entropy`），不能手写 `exp` 后归一化。

### 10.4 三者的耦合关系

$$
\text{有效判别压力} \;\propto\; s \cdot \left[\cos\theta_y - \cos(\theta_y+m)\right] \cdot (1 - p_y).
$$

- $s$ 放大整体压力（线性）；
- $m$ 放大角度间隔，且在 $\theta$ 小时边际效果更强（$\Delta_{\cos} \approx m\sin\theta$）；
- $\theta$ 越小，$(1-p_y)$ 越小，形成自动的「难易样本加权」。
- 因此**不能**独立调参：固定 $s$ 调 $m$，或固定 $m$ 调 $s$，都会得到不同的有效压力曲线。

---

## 11. 数值稳定性要求汇总

| 风险点 | 成因 | 后果 | 对策 |
|---|---|---|---|
| $\arccos$ 定义域越界 | 浮点误差使 $\lvert z \rvert$ 略大于 1 | 输出 `NaN`，整批 loss 变 `NaN` | 夹紧 $z \in [-1+\epsilon,\,1-\epsilon]$，$\epsilon=10^{-7}$（fp32） |
| $\arccos$ 导数爆炸 | $\lvert z \rvert \to 1$ 时 $-1/\sqrt{1-z^2}\to-\infty$ | 梯度尖峰、训练抖动 | 同上夹紧；或改用 (D5') 避开 $\arccos$ |
| $\sqrt{1-z^2}$ 导数爆炸 | $z \to \pm1$ | 同上 | 同上夹紧 |
| softmax 溢出 | $\lvert z \rvert \le 64$，差值达 128 | `exp` 溢出为 `inf`，`inf/inf = NaN` | 使用 `F.cross_entropy`（内部减最大值） |
| 零范数特征 | 骨干输出全零或极小 | $\hat{x}=0$，梯度为 0，样本静默失效 | $\varepsilon$ 下限 + 监控计数 + 骨干末端 BN |
| 权重列零向量 | 初始化不当 | 该类永久不更新 | 默认初始化，禁止手工置零 |
| 半精度精度不足 | fp16 下 $\arccos$/$\sqrt{}$ 有效位不足 | 夹角误差大、loss 噪声 | margin 计算在 fp32 中进行（AMP 下 cast） |
| 退化区间 | $\theta + m > \pi$ | 目标 logit 随 $\theta$ 增大而增大，惩罚反向 | 条件间隔（§5.3），并计数告警 |
| 原地归一化参数 | `self.weight.data /= norm` | 优化器状态与参数不一致，weight decay 失效 | 前向函数式归一化（§2.3） |

推荐的实现顺序（与论文 Algorithm 1 等价，但更稳）：

```
1. x_hat = normalize(x, dim=1, eps=1e-12)              # (D1)
2. W_hat = normalize(W, dim=0, eps=1e-12)              # (D2)
3. cos   = x_hat @ W_hat                               # (D3)
4. cos_y = gather(cos, labels)                         # 只取目标类
5. cos_y = clamp(cos_y, -1+eps, 1-eps)                 # 防 NaN
6. theta_y = arccos(cos_y)                             # (D4) 仅在调试/统计时使用
7. phi_y = cos_y*cos(m) - sqrt(1-cos_y^2)*sin(m)       # (D5') 等价于 cos(theta+m)
8. 若 theta_y + m > pi：phi_y = cos_y                  # §5.3 条件间隔
9. logits = scatter(cos, labels, phi_y)                # 只替换目标类
10. logits = s * logits                                # 尺度
11. loss = cross_entropy(logits, labels)                # 标量，log-sum-exp 稳定
```

第 6 步的 $\theta_y$ **不参与前向计算**，仅用于退化判断与训练监控；若严格避免
$\arccos$，可用 $\theta_y + m > \pi \iff \cos\theta_y < -\cos m$ 等价判断。

---

## 12. 论文未覆盖 / 需在阶段二确认的问题

| 编号 | 问题 | 当前处理 |
|---|---|---|
| Q1 | 论文未给出收敛性证明，「测地距离精确对应」是几何解释而非最优性定理 | 文档中明确区分「几何解释」与「理论保证」 |
| Q2 | 论文未讨论 $\theta+m>\pi$ 的退化行为 | 采用 §5.3 的条件间隔工程约定 |
| Q3 | 论文未给出 ResNet18 的任何结果 | 本项目结果不可与论文 Table 2/4 直接比较 |
| Q4 | 论文未给出 Dropout 比率 | 暂定 $p=0.4$，**明确标记为工程参数（project-defined）**，不作为论文值引用 |
| Q5 | 论文未说明 $s$、$m$ 是否参与梯度更新 | 按论文「set/fix」的措辞，本项目固定为常量 |
| Q6 | 论文未讨论 fp16/AMP 下的精度问题 | 本文档给出工程约定（margin 用 fp32） |
| Q7 | 论文 Eq.(3) 的分母写作 $\sum_{j=1,j\neq y_i}^{n}$，与分子重复项的处理需注意 | 实现中等价于标准 softmax 的 $\sum_{j=1}^{n}$（目标项已被替换） |

---

## 13. 推导自检清单

- [x] (D1) 归一化定义、尺度不变性、雅可比秩 $d-1$ 已给出
- [x] (D2) 逐列归一化的原因、bias 去除的理由、原地更新风险已说明
- [x] (D3) 余弦定义 + Cauchy–Schwarz 有界性证明
- [x] (D4) $\arccos$ 双射性、导数、奇异点、角度-弧长对应
- [x] (D5) 间隔定义、三角展开恒等式、单调性/退化区间、余弦域间隔
- [x] (D6) 从 Eq.(1) 到 Eq.(3) 的三步替换、与交叉熵的等价性、不变量表
- [x] (D7) 逐项对照表 + 几何/优化/间隔三层差异 + 局部等效换算
- [x] 决策边界（恒定角度间隔 $m$）与三方法对比表
- [x] 梯度推导（含放大因子 $g(\theta)$ 及其临界点）
- [x] $m$/$s$/$\theta$ 的含义、影响、耦合关系与论文取值
- [x] 数值稳定性清单与推荐实现顺序
- [x] 论文未覆盖内容已显式标注
