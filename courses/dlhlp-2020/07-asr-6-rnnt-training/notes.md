# [DLHLP 2020] Speech Recognition (6/7) - RNN-T Training（optional）

- **课程**：李宏毅《Deep Learning for Human Language Processing（DLHLP 2020）》第 07 讲
- **视频**：https://www.youtube.com/watch?v=L519dCHUCog
- **时长**：41:07
- **主题**：RNN-T（Recurrent Neural Network Transducer）如何训练——把所有合法对齐（alignment）的分数加起来，用前向—后向算法（Forward-Backward）高效求和，再用链式法则求梯度；以及训练完成后的解码（decoding）近似方法，最后比较 LAS、CTC、RNN-T。

> 本节标题带 **(optional)**。老师在开头和结尾都强调：**把所有对齐分数加总、以及求梯度这一段比较困难，第一次听没听懂是正常的，你并不孤单**；就算没完全理解，也不影响后面课程的学习。至少要看懂最后的 **LAS / CTC / RNN-T 三者比较**。

---

## 目录

1. [本节在整个语音识别系列中的位置](#1-本节在整个语音识别系列中的位置)
2. [一条对齐路径的分数怎么算](#2-一条对齐路径的分数怎么算)
3. [RNN-T 的关键设计：每个格子的分布与路径无关](#3-rnn-t-的关键设计每个格子的分布与路径无关)
4. [前向变量 $\alpha_{i,j}$：把所有对齐分数加起来](#4-前向变量-alpha_ij把所有对齐分数加起来)
5. [训练：目标函数与链式法则](#5-训练目标函数与链式法则)
6. [参数对单条边上概率的梯度：普通反向传播](#6-参数对单条边上概率的梯度普通反向传播)
7. [某条边的概率对总概率的梯度](#7-某条边的概率对总概率的梯度)
8. [后向变量 $\beta_{i,j}$ 与最终梯度 $\alpha\beta$](#8-后向变量-beta_ij-与最终梯度-alphabeta)
9. [解码（Testing / Inference / Decoding）](#9-解码testing--inference--decoding)
10. [总结：LAS、CTC、RNN-T 的比较](#10-总结lasctc-rnn-t-的比较)
11. [核心直觉与工程经验](#11-核心直觉与工程经验)
12. [公式与数字核对 / 口播勘误](#12-公式与数字核对--口播勘误)

---

## 1. 本节在整个语音识别系列中的位置

![大纲：第 2 步，如何把所有对齐加起来](slides/01_outline_sum_alignments.webp)

上一讲已经讲了 HMM、CTC、RNN-T 的对齐（alignment）是怎么穷举的。这一讲接着处理后面几步。大纲页把 HMM 与 CTC / RNN-T 并列：

- **HMM**（生成式视角）：

$$
P_\theta(X \mid Y) = \sum_{h \in \mathrm{align}(Y)} P(X \mid h)
$$

- **CTC、RNN-T**（判别式视角）：

$$
P_\theta(Y \mid X) = \sum_{h \in \mathrm{align}(Y)} P(h \mid X)
$$

四个步骤是：

1. **Enumerate all the possible alignments**：穷举所有可能的对齐（上一讲已讲）。
2. **How to sum over all the alignments**：**怎么把所有对齐的分数加起来**（本讲前半部分，红框标出）。
3. **Training**：

$$
\theta^{*} = \arg\max_{\theta} \log P_\theta(\hat{Y} \mid X), \qquad \frac{\partial P_\theta(\hat{Y} \mid X)}{\partial \theta} = ?
$$

4. **Testing（Inference, decoding）**：

$$
Y^{*} = \arg\max_{Y} \log P(Y \mid X)
$$

老师说，**比较困难的部分就是怎么把所有对齐的分数通通加起来**。下面的例子**都只用 RNN-T**，但 **CTC 一模一样，HMM 也一样**。

![提示页：This part is challenging](slides/02_part_challenging.webp)

这一页警告：**This part is challenging.** 老师原话：如果你第一次听没有办法听懂，是正常的，你并不孤单。

---

## 2. 一条对齐路径的分数怎么算

在把所有对齐的分数加总之前，**先算一条路径（一个 alignment）的分数**。

### 2.1 例子：对齐 $h = \phi\,\mathrm{c}\,\phi\,\phi\,\mathrm{a}\,\phi\,\mathrm{t}\,\phi\,\phi$

![一条对齐路径：横向插入空符号，纵向输出 token](slides/03_score_computation_path.webp)

- 声学特征是 $x^{1}$ 到 $x^{6}$，共 **$T = 6$** 帧。
- 目标文字是 **cat**，对应的一条对齐是

$$
h = \phi\,\mathrm{c}\,\phi\,\phi\,\mathrm{a}\,\phi\,\mathrm{t}\,\phi\,\phi
$$

- 网格上：**横向箭头表示插入空符号 $\phi$（Insert $\phi$）**，读入下一帧声学特征；**纵向箭头表示输出一个 token（output token）**，不前进时间。
- 路径从左上角出发，依次：$\phi$（右）→ c（下）→ $\phi$（右）→ $\phi$（右）→ a（下）→ $\phi$（右）→ t（下）→ $\phi$（右）→ $\phi$（右），到达右下角。

这条路径的概率按链式法则展开：

$$
P(h \mid X) = P(\phi \mid X) \times P(\mathrm{c} \mid X, \phi) \times P(\phi \mid X, \phi\mathrm{c}) \times \cdots
$$

也就是：**先算 $\phi$ 放在句首的概率，再算给定 $\phi$ 之后产生 c 的概率，再算产生了 $\phi$ 和 c 之后又产生 $\phi$ 的概率……把这些概率全部乘起来**，就是给定声学特征产生这个对齐的概率。

### 2.2 第一步：分布 $p_{1,0}$

![第一步：BOS 产生 l0，h1 与 l0 进入联合网络得到 p1,0](slides/04_first_step_p10.webp)

RNN-T 的实际计算过程：

1. 先读入第一个声学特征 $x^{1}$。它已经通过 **encoder**（可能是很多层，经过很多转换）得到 $h^{1}$。
2. RNN-T 另外有一个 **prediction network**（图左上角那个 recurrent 网络），它**把 RNN-T 已经产生的 token 当作输入**，影响接下来的输出。
3. 一开始还没有任何 token，所以先喂一个 **begin of sentence（$\langle$BOS$\rangle$）**，得到向量 $l^{0}$。
4. 把 $h^{1}$ 和 $l^{0}$ 一起送进 **joint network（decoder）**，得到一个概率分布，记为 **$p_{1,0}$**。

**下标记号**：$p_{t,u}$ 的第一个下标 $t$ 表示**已经读到第 $t$ 个声学特征**（看到 $h^{t}$），第二个下标 $u$ 表示**已经产生了 $u$ 个 token**（prediction network 的状态是 $l^{u}$）。所以 $p_{1,0}$ 就是“吃第一个声学特征、还没产生任何 token”时 RNN-T 输出的分布。

**$\phi$ 放在句首的概率**，就是看 $p_{1,0}$ 这个分布里 $\phi$ 的概率 $p_{1,0}(\phi)$。

### 2.3 空符号不更新 prediction network

![输出空符号后前进一帧，仍用 l0，得到 p2,0 并输出 c](slides/05_blank_then_c.webp)

- 产生 $\phi$ 之后，要计算接下来产生 c 的概率。
- **$\phi$ 对左上角那个 prediction network 不会造成任何影响**。这个 RNN 的特点是：**底下产生的是 $\phi$，它就不动；底下产生真正的 token，它才会动作。**
- 但产生 $\phi$ 意味着**当前声学特征能用的信息已经用尽，要给我下一个声学特征**，所以 encoder 给出 $h^{2}$。
- $l^{0}$ 不变，$h^{2}$ 与 $l^{0}$ 一起产生 **$p_{2,0}$**：已经读到第二个声学特征、还没有产生任何 token 时的分布。
- 给定这个 $\phi$ 之后产生 c 的概率，就是 $p_{2,0}$ 里 c 的概率 $p_{2,0}(\mathrm{c})$。

### 2.4 整条路径展开

![整条对齐展开：prediction network 只在输出 token 时更新](slides/06_full_unrolled_alignment.webp)

接下来一步步走：

| 步骤 | 输出 | encoder 输入 | prediction 状态 | 分布 | 说明 |
|---|---|---|---|---|---|
| 1 | $\phi$ | $h^{1}$ | $l^{0}$ | $p_{1,0}$ | 句首，$\langle$BOS$\rangle$ 产生 $l^{0}$ |
| 2 | c | $h^{2}$ | $l^{0}$ | $p_{2,0}$ | $\phi$ 不更新 prediction network |
| 3 | $\phi$ | $h^{2}$ | $l^{1}$ | $p_{2,1}$ | **c 被读进 prediction network，输出变成 $l^{1}$**；时间不前进，仍是 $h^{2}$ |
| 4 | $\phi$ | $h^{3}$ | $l^{1}$ | $p_{3,1}$ | $\phi$ 不更新 prediction network，encoder 给新的 $h^{3}$ |
| 5 | a | $h^{4}$ | $l^{1}$ | $p_{4,1}$ | 看 $p_{4,1}$ 里 a 的概率 |
| 6 | $\phi$ | $h^{4}$ | $l^{2}$ | $p_{4,2}$ | **a 更新 prediction network，输出变成 $l^{2}$** |
| 7 | t | $h^{5}$ | $l^{2}$ | $p_{5,2}$ | 看 $p_{5,2}$ 里 t 的概率 |
| 8 | $\phi$ | $h^{5}$ | $l^{3}$ | $p_{5,3}$ | **t 更新 prediction network，输出变成 $l^{3}$** |
| 9 | $\phi$ | $h^{6}$ | $l^{3}$ | $p_{6,3}$ | 最后一个 $\phi$ |

规律：

- **输出 $\phi$**：prediction network 不变，时间前进一步，换下一个 $h$。
- **输出真正的 token**：prediction network 读入这个 token 并更新 $l$，时间不前进，仍用同一个 $h$。

所以这条对齐的概率，就是**每一步输出的那个符号在对应分布里的概率全部乘起来**：

$$
\begin{aligned}
P(h \mid X) =\;& p_{1,0}(\phi)\; p_{2,0}(\mathrm{c})\; p_{2,1}(\phi)\; p_{3,1}(\phi)\; p_{4,1}(\mathrm{a}) \\
&\times p_{4,2}(\phi)\; p_{5,2}(\mathrm{t})\; p_{5,3}(\phi)\; p_{6,3}(\phi)
\end{aligned}
$$

### 2.5 把每条边上的概率标回网格

![路径上每条边标注对应概率，全部相乘即 P(h|X)](slides/07_lattice_edge_probabilities.webp)

把刚才的过程画回网格：**路径上每一个箭头都对应一个概率**。把这些箭头上的概率

$$
p_{1,0}(\phi),\; p_{2,0}(\mathrm{c}),\; p_{2,1}(\phi),\; p_{3,1}(\phi),\; p_{4,1}(\mathrm{a}),\; p_{4,2}(\phi),\; p_{5,2}(\mathrm{t}),\; p_{5,3}(\phi),\; p_{6,3}(\phi)
$$

**全部乘起来，就是这一个对齐的概率 $P(h \mid X)$**。

---

## 3. RNN-T 的关键设计：每个格子的分布与路径无关

![网格上的节点对应固定分布 p4,2；prediction network 不考虑空符号](slides/08_grid_p42_phi_not_considered.webp)

老师回顾：RNN-T 有一个神奇的地方，它**特别把 token 和 token 之间的关系，独立地用另外一个 recurrent 网络来表示，而且这个 recurrent 网络不吃 $\phi$**。这样做在训练时有帮助。老师说，你会觉得**这个设计真的是蛮厉害的设计**。

**表格上的每一个格子，都对应一个固定的概率分布。** 例如图中的节点对应 $p_{4,2}$：

- 第一个下标 **4**：已经读了 4 个声学特征，读到 $x^{4}$（实际看到的是 $h^{4}$）。
- 第二个下标 **2**：已经产生了 **2 个 token**，即 **c 和 a** 已经被产生出来，送进 prediction network 产生 $l^{2}$，影响接下来的输出。
- 图右侧写着 **Because $\phi$ is not considered!**：prediction network 只看 $\langle$BOS$\rangle$、c、a、t，不看 $\phi$。

**最关键的一句话（老师重复了两次）：这个格子里的分布，不受到你如何走到这一个格子的影响。**

从起点走到这个位置有很多种走法：可以连续产生三个 $\phi$ 再产生 c、a；也可以先产生 c、a 再连续产生三个 $\phi$。**但只要走到那个格子，分布就是固定的。**

![三条不同路径到达同一节点，之后的 p4,2 完全相同](slides/09_three_paths_same_p42.webp)

图上列出三条到达 $p_{4,2}$ 之前的路径：

| 路径前缀 | 含义 |
|---|---|
| $\phi\;\mathrm{c}\;\phi\;\phi\;\mathrm{a}$ | $\phi$、c 交错，最后输出 a |
| $\mathrm{c}\;\phi\;\phi\;\mathrm{a}\;\phi$ | 先输出 c，再两个 $\phi$，再 a，再 $\phi$ |
| $\phi\;\phi\;\phi\;\mathrm{c}\;\mathrm{a}$ | 先三个 $\phi$，再连续输出 c、a |

三条路径之后的分布都是同一个 **$p_{4,2}$**，后面的 $p_{5,2}$、$p_{5,3}$、$p_{6,3}$ 也一样，它们都由 $l^{2}$ 或 $l^{3}$ 与对应的 $h$ 决定。

**为什么一样？** 关键是把看 token 的 RNN 独立出来，它**只看 token**：

- 如果这个 RNN 会读 $\phi$，那么 $\phi$ 放在不同位置，RNN 的输出就不一样，不同路径到达同一格子得到的分布就不同，**最后根本没有办法用动态规划把所有对齐的分数合在一起**。
- 因为 prediction network 只看 token，c、a 不管夹在哪些 $\phi$ 中间，它都产生同一个 $l^{2}$。
- $h^{4}$ 只取决于前面产生了几个 $\phi$：**产生三个 $\phi$ 才会读到 $h^{4}$**，这三个 $\phi$ 怎么排不重要。

所以 **$p_{4,2}$ 只取决于“前面读了几个声学特征、已经产生了几个 token”，与走过来的路径无关。** 这正是后面能用动态规划的前提。

---

## 4. 前向变量 $\alpha_{i,j}$：把所有对齐分数加起来

老师说：如果你熟悉 Hidden Markov Model，就知道 HMM 用 **forward-backward algorithm** 来算所有对齐的分数。**RNN-T 用来把所有对齐分数加总的方法，和 HMM 的 forward-backward 一模一样。**

### 4.1 定义

![前向变量定义：到达 alpha_4,2 的所有路径](slides/10_alpha_definition.webp)

定义前向变量：

> **$\alpha_{i,j}$：所有“已经读了 $i$ 个声学特征、已经输出了 $j$ 个 token”的对齐（前缀）的分数总和。**

以 $\alpha_{4,2}$ 为例：把所有**读过 4 个声学特征、而且已经产生 2 个 token** 的对齐前缀找出来，把它们的分数加总。图中这些路径从左上角出发，走法各不相同，但**殊途同归**，全部到达 $\alpha_{4,2}$ 这个节点。

### 4.2 递归式

![前向递归：alpha_4,2 由上方输出 a 与左方输出空符号两条边汇入](slides/11_alpha_recursion.webp)

$\alpha_{4,2}$ 可以由 **$\alpha_{4,1}$** 和 **$\alpha_{3,2}$** 算出来。原因是：一个对齐在变成“读了 4 个声学特征、产生 2 个 token”之前，只有两种可能的状态：

1. **从 $(4,1)$ 来**：只读了 4 个声学特征、只产生了 1 个 token（c）。接下来**产生下一个 token a**，就变成产生 2 个 token，到达 $(4,2)$。这条纵向边的概率是 $p_{4,1}(\mathrm{a})$。
2. **从 $(3,2)$ 来**：已经读了 3 个声学特征、已经产生 2 个 token。接下来**读下一个声学特征 $x^{4}$ 并产生 $\phi$**，就到达 $(4,2)$。这条横向边的概率是 $p_{3,2}(\phi)$。

于是：

$$
\alpha_{4,2} = \alpha_{4,1}\, p_{4,1}(\mathrm{a}) + \alpha_{3,2}\, p_{3,2}(\phi)
$$

- $\alpha_{4,1}\, p_{4,1}(\mathrm{a})$：所有**通过产生 a** 而变成 $(4,2)$ 的对齐的分数总和。
- $\alpha_{3,2}\, p_{3,2}(\phi)$：所有**通过产生 $\phi$** 从 $(3,2)$ 变成 $(4,2)$ 的对齐的分数总和。
- 两者相加，就是所有到达 $(4,2)$ 的对齐前缀的分数总和。

一般形式（$y_j$ 表示目标序列的第 $j$ 个 token）：

$$
\alpha_{i,j} = \alpha_{i,\,j-1}\, p_{i,\,j-1}(y_j) + \alpha_{i-1,\,j}\, p_{i-1,\,j}(\phi)
$$

**为什么这里可以直接把“到达前一个节点的所有路径之和”乘上这条边的概率？** 正是因为第 3 节的结论：边上的概率只由格子 $(t,u)$ 决定，与之前怎么走无关，所以同一条边对所有经过它的路径都是同一个因子，可以提出来。

### 4.3 动态规划填满整张表

![动态规划：从左上角填到右下角，右下角的 alpha 就是所有对齐分数之和](slides/13_alpha_dp_fill_table.webp)

- 表格里每一个格子都对应一个 $\alpha_{i,j}$。
- **所有对齐最后都会终结在右下角那个点**，所有对齐都从左上角出发，一直走到右下角。
- 所以**只要算出右下角格子的 $\alpha$，就等于算出所有对齐的分数总和**，也就是 $P(\hat{Y} \mid X)$：

$$
P(\hat{Y} \mid X) = \sum_{h \in \mathrm{align}(\hat{Y})} P(h \mid X) = \alpha_{\text{终点}}
$$

在本例中 $T = 6$、$U = 3$。按课件的画法，所有路径最后都汇入右下角的终点，这个终点的 $\alpha$ 就是所求的总和。

- **怎么算右下角？用动态规划（dynamic programming）的概念，从左上角开始一直算到右下角。** 要算某个格子的 $\alpha_{i,j}$，只需要知道它**上方**的 $\alpha_{i,j-1}$ 和**左方**的 $\alpha_{i-1,j}$，以此类推，把每个格子填满，直到右下角。
- 页面底部：**You can compute summation of the scores of all the alignments.**

复杂度上，格子数是 $T \times (U+1)$，每个格子只做常数次运算，所以**不必穷举指数多条路径**。

### 4.4 课堂问答：这算训练吗？

到这里，我们会做的事情是：已知模型，穷举所有对齐，把所有对齐的分数算出来再加总，得到 $P(Y \mid X)$。

**下课时有同学问老师：这不是 training 吧？要先有一个 model 才能算 $P(Y \mid X)$。**

老师回答：**没错。** 要先有一个 RNN-T、先有一组模型参数，才能算这个东西。**到目前为止都还没有进入训练**，只是知道了“给定 RNN-T 的参数，怎么算 $P(Y \mid X)$”。接下来才开始进入训练。

---

## 5. 训练：目标函数与链式法则

![大纲：第 3 步训练，最大化对数似然并求梯度](slides/14_outline_training.webp)

训练时要优化的目标：给定一段声音讯号 $X$，以及它的正确标注 token 序列 $\hat{Y}$，**希望 $P(\hat{Y} \mid X)$ 越大越好**，也就是找一组参数让它最大：

$$
\theta^{*} = \arg\max_{\theta} \log P_\theta(\hat{Y} \mid X)
$$

用 **gradient descent** 来优化，就必须能计算参数 $\theta$ 对 $P(\hat{Y} \mid X)$ 的偏微分：

$$
\frac{\partial P_\theta(\hat{Y} \mid X)}{\partial \theta} = ?
$$

![每条箭头都是总概率的一个组成部分](slides/16_each_arrow_component.webp)

$P(\hat{Y} \mid X)$ 是**所有对齐的 $P(h \mid X)$ 之和**，而每一个对齐 $h$ 的 $P(h \mid X)$ 又是**一连串概率相乘**得到的。把网格拿出来看：**每一个箭头都代表一个概率**。从左边起点走到右下终点，所经过的每一个箭头上的概率相乘，就是这个对齐的分数。

所以，所有对齐分数的和，就是由这些概率**先相乘、再相加**得到的。页面底部写着：**Each arrow is a component in** $P(\hat{Y} \mid X) = \sum_h P(h \mid X)$。**这些箭头上的概率，是 $P(\hat{Y} \mid X)$ 的基本组成部分（component）。**

![训练目标、依赖关系图与链式法则展开](slides/17_chain_rule.webp)

依赖关系是：

$$
\theta \;\longrightarrow\; \big\{\, p_{4,1}(\mathrm{a}),\; p_{3,2}(\phi),\; \dots \,\big\} \;\longrightarrow\; P(\hat{Y} \mid X)
$$

- 参数 $\theta$ 影响这些 token（或 $\phi$）被产生出来的概率；
- 这些概率影响 $P(\hat{Y} \mid X)$。

按**链式法则（chain rule）**：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial \theta}
= \frac{\partial p_{4,1}(\mathrm{a})}{\partial \theta}\, \frac{\partial P(\hat{Y} \mid X)}{\partial p_{4,1}(\mathrm{a})}
+ \frac{\partial p_{3,2}(\phi)}{\partial \theta}\, \frac{\partial P(\hat{Y} \mid X)}{\partial p_{3,2}(\phi)}
+ \cdots
$$

也就是：**把 $\theta$ 对每一个组成部分的偏微分，乘上这个组成部分对 $P(\hat{Y} \mid X)$ 的偏微分，再对所有组成部分求和。**

![网格上标出 p4,1(a) 与 p3,2(phi) 两条边，对应链式法则的两项](slides/18_chain_rule_lattice.webp)

在网格上，每一个箭头就是一个组成部分。因此要做两件事：

1. 计算参数 $\theta$ 对**每一个箭头上的概率**的影响 $\partial p / \partial \theta$；
2. 计算**每一个箭头**对 $P(\hat{Y} \mid X)$ 的影响 $\partial P(\hat{Y} \mid X) / \partial p$；

然后全部相加。

---

## 6. 参数对单条边上概率的梯度：普通反向传播

![反向传播穿过时间：误差信号回到 prediction network 与 encoder](slides/19_backprop_through_time.webp)

以 $\partial p_{4,1}(\mathrm{a}) / \partial \theta$ 为例。老师说，**这一部分比较直观，和训练一般的神经网络没有什么不同**：

- 用的就是一般的 **backpropagation**；因为有 RNN，所以是 **backpropagation through time（BPTT）**。
- 先跑 **forward pass**，依次算出 $p_{1,0}, p_{2,0}, p_{2,1}, p_{3,1}, p_{4,1}$。
- 再跑 **backward pass**。误差信号会**传进 encoder**（图中向下的箭头，标注 **To encoder**），也会**传到左上角的 prediction network**（图中向左、向上的箭头，经过 $l^{1}$ 回到前面的状态）。
- 过去学反向传播时，已经知道怎么算某个参数对网络输出的偏微分；这里只是把输出换成 $p_{4,1}$ 这个分布。**所以这里不再细讲。**

---

## 7. 某条边的概率对总概率的梯度

接下来要算比较难的一项：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial p_{4,1}(\mathrm{a})}
$$

![把对齐分成含有该边与不含该边两类，求导后只剩含该边的一类](slides/21_derivative_wrt_edge.webp)

**第一步：把所有对齐分成两类。**

$$
P(\hat{Y} \mid X)
= \sum_{h \text{ with } p_{4,1}(\mathrm{a})} P(h \mid X)
+ \sum_{h \text{ without } p_{4,1}(\mathrm{a})} P(h \mid X)
$$

- 第一类：对齐里**含有** $p_{4,1}(\mathrm{a})$ 这个组成部分（路径经过这条纵向边）。
- 第二类：对齐里**没有** $p_{4,1}(\mathrm{a})$。

**第二步：对 $p_{4,1}(\mathrm{a})$ 求偏微分。** 第二类根本不含 $p_{4,1}(\mathrm{a})$，求导后**消失**，只需要考虑第一类。

**第三步：第一类里的每个 $P(h \mid X)$ 都可以写成**

$$
P(h \mid X) = p_{4,1}(\mathrm{a}) \times \text{other}
$$

对 $p_{4,1}(\mathrm{a})$ 求导后，$p_{4,1}(\mathrm{a})$ 消失，只剩 other：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial p_{4,1}(\mathrm{a})}
= \sum_{h \text{ with } p_{4,1}(\mathrm{a})} \text{other}
= \sum_{h \text{ with } p_{4,1}(\mathrm{a})} \frac{P(h \mid X)}{p_{4,1}(\mathrm{a})}
= \frac{1}{p_{4,1}(\mathrm{a})} \sum_{h \text{ with } p_{4,1}(\mathrm{a})} P(h \mid X)
$$

也就是：**把所有经过 $p_{4,1}(\mathrm{a})$ 这条边的对齐的分数全部加起来，再除以 $p_{4,1}(\mathrm{a})$**，就是这一项梯度。

问题变成：**怎么计算所有经过 $p_{4,1}(\mathrm{a})$ 的对齐的分数之和？** 这就需要引入后向变量 $\beta$。

---

## 8. 后向变量 $\beta_{i,j}$ 与最终梯度 $\alpha\beta$

### 8.1 定义与递归

![后向变量：从 beta_4,2 出发，向右输出空符号或向下输出 t，直到终点](slides/22_beta_recursion.webp)

$\beta_{i,j}$ 和 $\alpha_{i,j}$ 很像，是它的**相反方向**：

> **$\beta_{i,j}$：从“已经读了 $i$ 个声学特征、已经产生 $j$ 个 token”这个位置出发，一直走到结尾的所有路径的分数总和。**

$\beta_{4,2}$ 就是：已经读了 4 个声学特征、已经产生 2 个 token，从这个地方作为起始点走到结尾的所有路径的分数总和。

算法和 $\alpha$ 很像，只是方向相反。从 $(4,2)$ 出发有两种走法：

1. **读第五个声学特征 $x^{5}$ 并产生 $\phi$**，向右走到 $\beta_{5,2}$，这条边的概率是 $p_{4,2}(\phi)$；
2. **产生 token t**，向下走到 $\beta_{4,3}$，这条边的概率是 $p_{4,2}(\mathrm{t})$。

所以：

$$
\beta_{4,2} = \beta_{4,3}\, p_{4,2}(\mathrm{t}) + \beta_{5,2}\, p_{4,2}(\phi)
$$

- $\beta_{4,3}$ 乘以从 $(4,2)$ 走到 $(4,3)$ 的概率 $p_{4,2}(\mathrm{t})$；
- 加上 $\beta_{5,2}$ 乘以从 $(4,2)$ 走到 $(5,2)$ 的概率 $p_{4,2}(\phi)$。

一般形式：

$$
\beta_{i,j} = \beta_{i,\,j+1}\, p_{i,j}(y_{j+1}) + \beta_{i+1,\,j}\, p_{i,j}(\phi)
$$

和算 $\alpha$ 一样，用动态规划可以把图上**每一个点的 $\beta$ 都算出来**，只是从右下角往左上角填。

### 8.2 经过某条边的所有对齐之和 = $\alpha \times$ 边概率 $\times \beta$

![经过 p4,1(a) 的路径：前面是 alpha_4,1，后面是 beta_4,2，梯度等于 alpha 乘 beta](slides/24_gradient_alpha_beta.webp)

会算 $\alpha$、也会算 $\beta$ 之后，就可以计算**所有包含 $p_{4,1}(\mathrm{a})$ 的对齐的分数总和**。

考虑这条纵向边 $p_{4,1}(\mathrm{a})$，它从 $\alpha_{4,1}$ 指向 $\beta_{4,2}$。所有经过它的完整路径由三段组成：

1. 从起点走到这条边的起点 $(4,1)$：所有路径分数总和是 **$\alpha_{4,1}$**；
2. 经过这条边本身：乘上 **$p_{4,1}(\mathrm{a})$**；
3. 从这条边的终点 $(4,2)$ 走到终点：所有路径分数总和是 **$\beta_{4,2}$**。

三者相乘：

$$
\sum_{h \text{ with } p_{4,1}(\mathrm{a})} P(h \mid X) = \alpha_{4,1}\, p_{4,1}(\mathrm{a})\, \beta_{4,2}
$$

代回第 7 节的结果，$p_{4,1}(\mathrm{a})$ 与分母上的 $p_{4,1}(\mathrm{a})$ **可以消掉**：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial p_{4,1}(\mathrm{a})}
= \frac{1}{p_{4,1}(\mathrm{a})}\, \alpha_{4,1}\, p_{4,1}(\mathrm{a})\, \beta_{4,2}
= \alpha_{4,1}\, \beta_{4,2}
$$

对横向的空符号边同理，例如从 $(3,2)$ 到 $(4,2)$ 的边：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial p_{3,2}(\phi)} = \alpha_{3,2}\, \beta_{4,2}
$$

### 8.3 合起来的参数梯度

把每一项代回链式法则，页面底部给出：

$$
\frac{\partial P(\hat{Y} \mid X)}{\partial \theta}
= \frac{\partial p_{4,1}(\mathrm{a})}{\partial \theta}\, \alpha_{4,1}\, \beta_{4,2}
+ \frac{\partial p_{3,2}(\phi)}{\partial \theta}\, \frac{\partial P(\hat{Y} \mid X)}{\partial p_{3,2}(\phi)}
+ \cdots
$$

老师总结：**只要会算 $\alpha$、会算 $\beta$，这一项偏微分就能算出来，全部就结束了。** 每一条边对参数的梯度由普通 BPTT 得到，边对总概率的梯度就是这条边起点的 $\alpha$ 乘以终点的 $\beta$。

---

## 9. 解码（Testing / Inference / Decoding）

![大纲：第 4 步测试，找出使对数概率最大的 Y](slides/25_outline_decoding.webp)

知道怎么用 gradient descent 训练出模型之后，就可以做 **testing**，也就是 **inference** 或 **decoding**。

现在已经有了模型参数，可以算 $P(Y \mid X)$。语音识别要做的是：$X$ 已经给定，**找出一个让 $P(Y \mid X)$ 最大的 $Y$**，这个 $Y$ 就是识别结果：

$$
Y^{*} = \arg\max_{Y} \log P(Y \mid X)
$$

但这件事**不太容易**：要穷举的 $Y$ 很多，而每一个 $P(Y \mid X)$ 本身又是一大堆对齐相加的结果。

### 9.1 理想做法与现实近似

![解码：理想是对所有对齐求和，现实用最大的那条对齐近似](slides/26_decoding_ideal_vs_approx.webp)

- **理想（Ideal）**：找一个 $Y$，使它**所有对齐的分数之和**最大：

$$
Y^{*} = \arg\max_{Y} \log \sum_{h \in \mathrm{align}(Y)} P(h \mid X)
$$

  老师说，这个式子并不是完全没有办法用一些近似方法找出近似解，但**有点复杂，这里不再细讲**。

- **现实（Practical）**：一个实现上比较容易的 decoding 做法，是把上面的求和换成**只取分数最高的那一个对齐**：

$$
Y^{*} \approx \arg\max_{Y} \max_{h \in \mathrm{align}(Y)} \log P(h \mid X)
$$

  也就是说，比较不同的 $Y$ 时，**不把每个 $Y$ 的所有对齐分数加起来，只比每个 $Y$ 分数最高的那一个对齐**。

**这个替换什么时候成立？** 如果求和的值与其中最大的那一项差不多，替换就可以成立。可以想成：虽然有很多对齐，但**分数最大的那个对齐比其他的都大很多**，就可以用它代表全部对齐的分数和。

老师接着问：**在真实情况下真的是这样吗？分数最大的对齐会比其他对齐大很多吗？** 然后说：**“我不管你信不信，反正我是信了。”** 于是就采用下面这个近似。

### 9.2 先找最佳对齐，再还原成文字

![最佳对齐 h* 及其概率的链式分解](slides/27_best_alignment_factorization.webp)

实现上：

1. 找一个概率最大的对齐，叫做 $h^{*}$：

$$
h^{*} = \arg\max_{h} \log P(h \mid X), \qquad h = \phi\,\mathrm{c}\,\phi\,\phi\,\mathrm{a}\,\phi\,\mathrm{t}\,\phi\,\phi \dots
$$

2. 看 $h^{*}$ 背后对应的 $Y^{*}$ 是什么。用 $\mathrm{align}^{-1}$ 表示**把对齐转回它对应的文字**：

$$
Y^{*} = \mathrm{align}^{-1}(h^{*})
$$

   例如把 $h = \phi\,\mathrm{c}\,\phi\,\phi\,\mathrm{a}\,\phi\,\mathrm{t}\,\phi\,\phi$ 中的 $\phi$ 去掉，得到 c、a、t。

对齐本身的概率按链式法则分解（$h = h_1 h_2 h_3 \dots$）：

$$
P(h \mid X) = P(h_1 \mid X)\, P(h_2 \mid X, h_1)\, P(h_3 \mid X, h_1, h_2) \cdots
$$

### 9.3 贪心解码与 beam search

![贪心解码：每一步取分布中概率最大的符号，得到 h*](slides/28_greedy_decoding_path.webp)

怎么真的找一个概率最大的对齐？实现上这样做：

- 假设已经训练好一个 RNN-T，拿它来跑识别。
- 每一个 time step，RNN-T 都会输出一个分布 $p_{t,u}$。
- **把每个分布里概率最大的那个符号取出来**，依次得到 $\phi, \mathrm{c}, \phi, \phi, \mathrm{a}, \phi, \mathrm{t}, \phi, \phi$，这就是 $h^{*}$ 的一个近似。图中每个分布上方标着 **max**。

**注意**：之前讲 beam search 时已经说过，**每一个 time step 都取概率最大的符号，最后全部乘起来，不一定让 $P(h \mid X)$ 最大。** 如果想做得更好，可以用 **beam search** 得到更准确的结果，找出分数比较高的 $h^{*}$（图右上角标注 **Beam Search for better approximation**）。

---

## 10. 总结：LAS、CTC、RNN-T 的比较

![总结表：LAS、CTC、RNN-T 在 Decoder、Alignment、Training、On-line 四个维度的比较](slides/29_summary_las_ctc_rnnt.webp)

老师说，RNN-T training 这部分比较困难，前面没听懂没有关系，**至少可以看一下 LAS、CTC、RNN-T 这三个模型的比较**。

|  | LAS | CTC | RNN-T |
|---|---|---|---|
| **Decoder** | dependent | independent | dependent |
| **Alignment** | not explicit (soft alignment) | Yes | Yes |
| **Training** | just train it | sum over alignment | sum over alignment |
| **On-line** | No | Yes | Yes |

逐项解释：

- **Decoder**：LAS 的 decoder 会考虑前面 time step 已经产生的 token；**CTC 不考虑**之前已经产生的东西；**RNN-T 会考虑**之前产生的 token。所以 **CTC 在 decoder 上比较弱，LAS 和 RNN-T 比较强**。
- **Alignment**：CTC 和 RNN-T 都需要明确地做对齐；LAS 没有很明确地考虑对齐，它的对齐可以说是 **soft** 的，**用 attention 机制找出语音和文字之间的对应关系**。
- **Training**：LAS 的训练比较简单，**“just train it”**，直接训练就结束了；**CTC 和 RNN-T 的训练比较麻烦**，训练时都必须把所有对齐加起来，要知道怎么穷举可能的对齐，再把它们的分数加总。
- **On-line**：对语音识别来说，很重要的一件事是 **online recognition**，使用者一边说就要一边输出识别结果。**LAS 做不到**，要把整句话讲完才能开始输出文字；**CTC 和 RNN-T 可以做到 online**。老师之前讲过，**Pixel 4 内建的语音识别系统，其实就是用 RNN-T 做的**。

---

## 11. 核心直觉与工程经验

1. **对齐是隐变量，训练要对所有合法对齐求和。** 训练数据只给 $X$ 和 $\hat{Y}$，不给每一帧对应哪个 token。CTC 和 RNN-T 的做法都是 $P(\hat{Y}\mid X)=\sum_{h\in\mathrm{align}(\hat{Y})}P(h\mid X)$，与 HMM 的 $\sum_h P(X\mid h)$ 结构相同，只是方向相反。
2. **一条对齐的分数 = 路径上所有边的概率之积。** 横向边输出 $\phi$ 并前进一帧，纵向边输出一个真正的 token 而不前进时间。
3. **prediction network 不看 $\phi$，是动态规划成立的关键。** 因此格子 $(t,u)$ 上的分布 $p_{t,u}$ 只由“读了 $t$ 帧、输出了 $u$ 个 token”决定，与到达路径无关。如果 prediction network 也读 $\phi$，同一格子的分布会随路径变化，就不能把到达该格子的所有路径合并成一个 $\alpha$。
4. **$\alpha$ 从左上往右下，$\beta$ 从右下往左上。** $\alpha_{i,j}$ 汇总到达 $(i,j)$ 的所有前缀，$\beta_{i,j}$ 汇总从 $(i,j)$ 到终点的所有后缀。两者都只需 $O(TU)$ 的计算，避免穷举指数多条路径。
5. **梯度 = 边起点的 $\alpha$ × 边终点的 $\beta$。** 因为经过某条边的所有对齐之和是 $\alpha \cdot p \cdot \beta$，再除以这条边的概率 $p$，就剩下 $\alpha\beta$。参数对各条边概率的梯度则用普通的 BPTT，误差会同时传回 encoder 和 prediction network。
6. **先会算似然，才谈得上训练。** 课堂问答说明：forward-backward 求 $P(Y\mid X)$ 本身不是训练；训练是在此基础上对 $\log P(\hat{Y}\mid X)$ 做梯度上升（等价于对负对数似然做梯度下降）。
7. **解码用“最佳对齐”近似“对齐之和”。** 理想目标要对每个候选 $Y$ 的所有对齐求和；实现上改为找概率最大的对齐 $h^{*}$，再去掉 $\phi$ 还原成 $Y^{*}$。贪心每步取最大不一定得到全局最大的对齐，beam search 可以改善。
8. **选型看四个维度。** 需要 online、又希望 decoder 考虑已输出 token 时，RNN-T 同时具备这两点，代价是训练要对齐求和；LAS 训练简单但非 online；CTC 可 online、训练也要对齐求和，但各帧输出相互独立。
9. **关于内存（补充，非本讲内容）。** 本讲没有讨论内存优化。工程上 RNN-T 的 joint network 输出是形状约为 $T\times U\times V$ 的张量（$V$ 为词表大小），长语音、大词表时显存压力很大；常见做法是使用专门的 RNN-T loss 实现，只保存每个格子的分布或在反向时重算，并在对数域做 forward-backward 以避免概率连乘下溢。这些属于实现层面的补充，课堂上没有展开。
10. **数值稳定（补充）。** 概率连乘会迅速变小，实际实现通常在 log 域计算 $\alpha$、$\beta$，用 log-sum-exp 代替“相乘再相加”。

---

## 12. 公式与数字核对 / 口播勘误

以下按课件原文与口播逐项核对。

1. **例子规模**：$X = x^{1},\dots,x^{6}$，$T=6$；目标为 **cat**，$U=3$；示例对齐 $h=\phi\,\mathrm{c}\,\phi\,\phi\,\mathrm{a}\,\phi\,\mathrm{t}\,\phi\,\phi$，共 9 个符号，其中 6 个 $\phi$、3 个 token。与路径上的 9 条边一致。
2. **单条路径概率**（课件第 42 页及展开图）：

$$
P(h\mid X)=p_{1,0}(\phi)\,p_{2,0}(\mathrm{c})\,p_{2,1}(\phi)\,p_{3,1}(\phi)\,p_{4,1}(\mathrm{a})\,p_{4,2}(\phi)\,p_{5,2}(\mathrm{t})\,p_{5,3}(\phi)\,p_{6,3}(\phi)
$$

   口播中“A 在 PC 的几率”“翻在 P4 的几率”是语音识别误差，按课件应为 $p_{4,1}(\mathrm{a})$、$p_{4,2}(\phi)$。
3. **prediction 状态对应关系**：$l^{0}$ 用于 $p_{1,0},p_{2,0}$；$l^{1}$ 用于 $p_{2,1},p_{3,1},p_{4,1}$；$l^{2}$ 用于 $p_{4,2},p_{5,2}$；$l^{3}$ 用于 $p_{5,3},p_{6,3}$。与展开图一致。
4. **前向递归**（课件）：

$$
\alpha_{4,2}=\alpha_{4,1}\,p_{4,1}(\mathrm{a})+\alpha_{3,2}\,p_{3,2}(\phi)
$$

   口播在 18:02、18:27 附近把结果说成“变成 12”“阿尔法 12”，按课件和上下文应为 **$\alpha_{4,2}$**，属于口误。
5. **$\alpha_{i,j}$ 定义**（课件原文）：“the summation of the scores of all the alignments that read i-th acoustic features and output j-th tokens”。
6. **后向递归**（课件）：

$$
\beta_{4,2}=\beta_{4,3}\,p_{4,2}(\mathrm{t})+\beta_{5,2}\,p_{4,2}(\phi)
$$

   课件定义原文有拼写错误 “**staring** from i-th acoustic features”，应为 **starting**。
7. **边梯度**：

$$
\frac{\partial P(\hat{Y}\mid X)}{\partial p_{4,1}(\mathrm{a})}=\frac{1}{p_{4,1}(\mathrm{a})}\sum_{h\ \text{with}\ p_{4,1}(\mathrm{a})}P(h\mid X)=\alpha_{4,1}\,\beta_{4,2}
$$

   口播 33:36 附近说“阿尔法 4 一乘以贝塔 12”，按课件应为 **$\beta_{4,2}$**，属于口误。
8. **目标函数与梯度对象**：大纲写的是 $\theta^{*}=\arg\max_{\theta}\log P_\theta(\hat{Y}\mid X)$，而旁边要求的梯度写的是 $\partial P_\theta(\hat{Y}\mid X)/\partial\theta$。两者最优点相同，但数值上

$$
\frac{\partial \log P(\hat{Y}\mid X)}{\partial \theta}=\frac{1}{P(\hat{Y}\mid X)}\frac{\partial P(\hat{Y}\mid X)}{\partial \theta}.
$$

   课堂推导的是对 $P$ 的梯度；实际最小化负对数似然时要再乘 $1/P(\hat{Y}\mid X)$（或直接在 log 域推导）。这是课件记号上的差别，不影响推导思路。
9. **解码近似**：课件“理想”一行是对 $\sum_{h\in\mathrm{align}(Y)}P(h\mid X)$ 取 $\arg\max_Y$，“现实”一行是 $\approx \arg\max_Y \max_{h\in\mathrm{align}(Y)} \log P(h\mid X)$。理想行右侧还并排写了 $\max_{h\in\mathrm{align}(Y)}P(h\mid X)$，用于对照“求和”与“取最大”。
10. **总结表**：LAS / CTC / RNN-T 的 Decoder 分别为 dependent / independent / dependent；Alignment 为 not explicit (soft alignment) / Yes / Yes；Training 为 just train it / sum over alignment / sum over alignment；On-line 为 No / Yes / Yes。口播“pixo four”指 **Pixel 4**。
11. **截图说明**：源视频分辨率为 **1440×1080（4:3）**，截图均等比缩放后居中补对称黑边，输出为 **1920×1080**，未裁切画面。同一页的动画中间帧（训练目标页的未展开帧、对齐分类页的未展开帧、$\alpha$ 页只多出求和符号的帧、$\beta$ 与梯度页的未展开帧）没有重复收录，只保留完全展开的画面。
