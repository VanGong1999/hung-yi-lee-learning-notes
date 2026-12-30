# Deep Learning Theory 2-4：Geometry of Loss Surfaces (Conjecture)（损失曲面的几何：猜想）完整学习笔记

> **课程信息**：李宏毅（Hung-yi Lee）《Deep Learning Theory》第 07 讲（Optimization 系列第 4 讲）  
> **原视频**：[Deep Learning Theory 2-4: Geometry of Loss Surfaces (Conjecture)](https://www.youtube.com/watch?v=_VuWvQUMQVk)（时长 17:06）  
> **核心主题**：深度学习中的一个著名「传说」——**几乎所有 local minimum 的 loss 都和 global optimum 差不多**；用 Hessian 特征值符号的「抛硬币」模型解释**高维空间中临界点几乎都是鞍点**；进一步假设**负特征值出现的概率 $p$ 随 loss 增大而增大**，从而推出「**鞍点多在高 loss 处，local minima 扎堆在低 loss 处**」的损失曲面图景；Bengio 等人的 Hessian 特征值谱实验、作业要复现的「局部极小程度 vs 训练误差」散点图、Pennington & Bahri（PMLR 2017）的随机矩阵理论证明与 $3/2$ 次方标度、Choromanska 等人的 spin-glass 类比实验，以及 Haeffele & Vidal（CVPR 2017）「网络够大就能用梯度下降找到全局最优」的结果。

![猜想页：几乎所有 local minimum 的 loss 都与 global optimum 非常接近，因此找到一个 local minimum 就足够好](slides/01_conjecture.webp)

---

## 一、开场与本讲要回答的「传说」

### 1.1 课堂背景

- 课程开头老师说明：**剩下的部分其实还是需要讲的**，等一下助教会讲作业，**请容我再讲十分钟**，因为接下来的内容**跟作业有关系**（后面会看到，作业要求大家自己复现 Hessian 特征值分析实验，检验「Bengio 有没有在骗我们」）。

### 1.2 深度学习领域的一个「传说」（Conjecture）

老师开门见山给出本讲的主题——深度学习领域里有这样一个**推论 / 猜想（conjecture）**：

> **Almost all local minimum have very similar loss to the global optimum, and hence finding a local minimum is good enough.**  
> **几乎所有的 local minimum，其 loss 都和 global optimum 非常接近，因此找到一个 local minimum 就已经足够好了。**

逐点展开：

1. **几乎所有的 local minimum，它的 loss 跟 global optimum 都是差不多的。**
2. 也就是说，**做 optimization 的时候，卡到、走到 local minimum 也不用惊慌**，因为 **local minimum 的 loss 和 global minimum 的 loss 应该差距不大**。
3. **Learning 与 Optimization 不一样**：Optimization 只是要找一个**在 training set 上 loss 最小**的东西；但 training loss 最小**搞不好只是 over-fitting 而已**。
4. 因此，**找一个 loss 和 global minimum 差不多的 local minimum，其实搞不好也就够了**——没有必要执着于精确的全局最优。

### 1.3 这个传说是怎么来的？

- 老师回忆，他**第一次听到这个说法**是在 **Yann LeCun 大约 2006 或 2007 年的一个演讲**，距今已经十年甚至超过十年。
- **十年前 Yann LeCun 就已经这么说了**：训练 deep learning 的时候不用害怕，**当你卡在 local minima 的时候，它的值和 global minima 应该是差不多的**。
- 老师说明接下来讲的是一个**简化版本**，但**这些东西现在都已经有证明了**：当年 LeCun 讲的时候应该是**没有证明的，凭着直觉他居然知道这些事情**；而到了 **2017 年有一篇 paper 已经对这样的假说做了一些证明**（即后文的 Pennington & Bahri, PMLR 2017）。

---

## 二、用 Hessian 分析临界点：特征值符号的「抛硬币」假设

### 2.1 训练停在临界点，临界点可能是鞍点或局部极小

![Analyzing Hessian：遇到临界点时，它可能是 saddle point 或 local minima；接下来分析 Hessian H](slides/02_analyzing_hessian.webp)

- 我们训练网络时使用 **gradient descent**，最后会**停在一个 critical point（临界点）**。
- 这个 critical point **可能是一个 saddle point（鞍点），也可能是一个 local minima（局部极小值）**。
- 要判断它到底是鞍点还是局部极小值，**就要分析 Hessian 矩阵 $H$**（上一讲 2-1 已经讲过 Hessian 与临界点分类）。

### 2.2 $N$ 个参数的网络：Hessian 的特征向量与特征值

![If the network has N parameters：N 个互相正交的特征向量 v1 到 vN，对应特征值 λ1 到 λN；假设 λ 有 1/2 的概率为正、1/2 的概率为负](slides/03_hessian_eigen_assumption.webp)

1. 假设 **network 有 $N$ 个参数**，那么 **Hessian $H$ 就是一个 $N \times N$ 的矩阵**。
2. Hessian 是**对称矩阵**。一个 $N \times N$ 的对称矩阵会有 **$N$ 个彼此正交（orthogonal）的特征向量（eigenvector）**，记为
   $$v_1,\; v_2,\; v_3,\; \dots,\; v_N$$
3. 每一个特征向量对应一个**特征值（eigenvalue）**，记为
   $$\lambda_1,\; \lambda_2,\; \lambda_3,\; \dots,\; \lambda_N$$
4. **临界点分类规则**（沿用上一讲）：
   - **所有特征值都是正的** $\Rightarrow$ 这个 critical point 是 **local minima**；
   - **所有特征值都是负的** $\Rightarrow$ 它是 **local maxima**；
   - **特征值有正有负** $\Rightarrow$ 它是 **saddle point**。

> 口播在这里有一处语序含糊：「所有 eigenvalue 都是负的，他跟 local maxima，有正有负，他就是 saddle point」，意思是：**全部为负是 local maxima；有正有负则是 saddle point**。

### 2.3 一个「有点奇怪」的假设：每个特征值正负各半

- 现在问：我们随便走到一个 critical point，它的 Hessian $H$ 到底对应 local minima、saddle point 还是 local maxima？
- 老师引入一个**有点奇怪的假设**：假设这些 $\lambda$ 是**从某一个分布（比如说 Gaussian distribution）采样出来的**，并且
  $$\Pr(\lambda_i > 0) = \frac{1}{2}, \qquad \Pr(\lambda_i < 0) = \frac{1}{2}$$
  PPT 原文：**We assume $\lambda$ has $1/2$ (?) to be positive, $1/2$ (?) to be negative.** 括号里的问号表示**这个假设本身是存疑的**。
- 老师坦言：**你不要问我这个是哪来的**，先假设你相信「拿出一个 $\lambda_1$，它为正还是为负的概率各一半」。

---

## 三、维度计数：参数越多，临界点越不可能是 local minima

![维度计数：N=1、N=2、N=10 时 local minima、local maxima 与 saddle point 的概率；网络很大时几乎不可能遇到 local minima，真正需要担心的是 saddle point](slides/04_dimension_counting.webp)

在「每个特征值正负各一半、且相互独立」的前提下，可以按参数个数 $N$ 做简单的组合计数。一般地：

$$
\Pr(\text{local minima}) = \left(\frac{1}{2}\right)^N, \qquad
\Pr(\text{local maxima}) = \left(\frac{1}{2}\right)^N, \qquad
\Pr(\text{saddle point}) = 1 - 2\left(\frac{1}{2}\right)^N = 1 - 2^{1-N}
$$

### 3.1 $N = 1$：只有一个参数

- 只有一个参数，就只有一个特征向量 $v_1$、一个特征值 $\lambda_1$。
- $\lambda_1$ 有 $1/2$ 的概率为正、有 $1/2$ 的概率为负，意味着：
  - **$1/2$ 的概率是 local minima**；
  - **$1/2$ 的概率是 local maxima**；
  - **除非 $\lambda_1$ 正好是 0，否则不可能是 saddle point**（一维里没有「一边上坡一边下坡」的方向组合）。
- PPT：**If N=1: 1/2 local minima, 1/2 local maxima, Saddle point is almost impossible.**

### 3.2 $N = 2$：两个参数

有两个特征值 $\lambda_1$ 和 $\lambda_2$，四种符号组合：

| $\lambda_1$ | $\lambda_2$ | 概率 | 临界点类型 |
|---|---|---|---|
| $+$ | $+$ | $1/4$ | local minima |
| $-$ | $-$ | $1/4$ | local maxima |
| $+$ | $-$ | $1/4$ | saddle point |
| $-$ | $+$ | $1/4$ | saddle point |

- **两个 $\lambda$ 都是正的**：$1/4$ 的概率，是 **local minima**；
- **两个 $\lambda$ 都是负的**：$1/4$ 的概率，是 **local maxima**；
- **一个正、一个负**：$1/2$ 的概率，是 **saddle point**。
- 所以 **有两个参数的时候，saddle point 发生的概率（$1/2$）就已经大过 local minima（$1/4$）**。
- PPT：**If N=2: 1/4 local minima, 1/4 local maxima, 1/2 Saddle points**，并在旁边用蓝色「$++$」、红色「$-\,-$」以及「$+\,-$、$\,-\,+$」标出符号组合。

### 3.3 $N = 10$：十个参数

- 有 $\lambda_1$ 到 $\lambda_{10}$，**每次掷一个铜板决定它是正的还是负的**（概率 $1/2$）。
- **要全部都是正的，它才是 local minima**，概率为
  $$\left(\frac{1}{2}\right)^{10} = \frac{1}{1024}$$
- **全部都是负的**（local maxima）概率也是 $1/1024$。
- 通常**只要其中有一个正的、有一个负的，它就是 saddle point**，所以**几乎每次走到一个 critical point，它都是一个 saddle point**。
- PPT：**If N=10: 1/1024 local minima, 1/1024 local maxima, Almost every critical point is saddle point.**

### 3.4 结论：网络越大，越该担心的是鞍点

PPT 下方的总结：

> **When a network is very large, It is almost impossible to meet a local minima. Saddle point is what you need to worry about.**  
> **当网络非常大时，几乎不可能遇到 local minima；真正需要担心的是 saddle point。**

- 这整套说法告诉我们：**network 的参数越多，当我们碰到一个 critical point 的时候，它就越不可能是一个 local minima，就越有可能是一个 saddle point**。
- 当参数非常非常多时，走到一个 critical point，**它是 local minima 的概率几乎为零，几乎一定是 saddle point**。

---

## 四、假设的下半部：负特征值概率 $p$ 与 error 有关

![Error v.s. Eigenvalues：把 1/2 改为与 error 有关的概率 p；error 越大 p 越大。四条曲线分别对应 ε = 0.0、0.1、0.5、1.0 时特征值 λ 的分布](slides/05_error_vs_eigenvalue_distribution.webp)

### 4.1 从固定的 $1/2$ 到依赖 loss 的 $p$

- 前面假设 $\lambda$ 有 $1/2$ 的概率为正、$1/2$ 的概率为负。**这个假设还有下半部**。
- 下半部说：**这个概率并不是固定的 $1/2$，而是跟你现在的 loss 有关系**。
- 把「特征值为负的概率」记为 $p$：
  $$p = \Pr(\lambda_i < 0)$$
  PPT 把原来的「$1/2$ (?)」划掉，改写成 $p$，并写明：
  - **$p$ is a probability related to error**（$p$ 是一个与 error 有关的概率）；
  - **Larger error, larger $p$**（**error 越大，$p$ 越大**）。
- 老师说明：PPT 上写的是 **error**，但**意思和 loss 一样**，都是指 loss function 的值。后文用 $\varepsilon$ 代表 loss。

### 4.2 为什么「负特征值」意味着还能往下走？

- **负的 eigenvalue 代表有某一条路（某个特征方向）可以让你往下走**，即沿这个方向移动 loss 会下降。
- 直觉解释：
  - **loss 大，就是训练刚开始的时候**。刚开始你在 loss 比较高的地方，**应该会有很多条路**；你找到一个 critical point，**应该会有很多条路让你再往 loss 更低的地方走** $\Rightarrow$ 负特征值多 $\Rightarrow$ 更像鞍点。
  - **走到一个 loss 很低的地方时，可能已经没有更低的地方了**，所以**所有的路可能都会让 loss 变高** $\Rightarrow$ 特征值几乎都为正 $\Rightarrow$ 更像 local minima。
- 因此这个假设**也是蛮合理的**：
  - 训练刚开始、**loss 很大**时，**比较有可能出现 negative eigenvalue**；
  - **训练到后来、loss 已经很低**时，**出现负 eigenvalue 的概率就很小**。

### 4.3 不同 loss 下的特征值分布曲线

图中横轴是特征值 $\lambda$，纵轴是谱密度，四条曲线对应不同的 loss $\varepsilon$：

| 曲线颜色 | loss $\varepsilon$ | 分布形态 | 负特征值（$\lambda<0$）占比 |
|---|---|---|---|
| 蓝色 | $\varepsilon = 0.0$ | 全部位于 $\lambda>0$，峰值约在 $\lambda \approx 0.4$，高度约 $0.85$，在 $\lambda \approx 2.2$ 处截止 | **几乎为 0** |
| 橙色 | $\varepsilon = 0.1$ | 从略小于 0 处开始，峰值约 $0.5$，延伸到 $\lambda \approx 2.5$ | 很小 |
| 绿色 | $\varepsilon = 0.5$ | 更平坦，从约 $\lambda \approx -1.2$ 延伸到约 $\lambda \approx 3.3$ | 明显增多 |
| 红色 | $\varepsilon = 1.0$ | 最平坦，从约 $\lambda \approx -2$ 延伸到约 $\lambda \approx 4$ | 最多，接近左右对称 |

- **loss 很大**时，分布几乎**一半在正的一边、一半在负的一边**；
- **随着 loss 越来越小**，特征值分布**逐渐往正的那边偏**；
- **loss 真的很小**时，**特征值很容易是正的**，代表这个 critical point **很容易是一个 local minima**。

> 图源：Pennington & Bahri, *Geometry of Neural Network Loss Surfaces via Random Matrix Theory*, PMLR 2017（http://proceedings.mlr.press/v70/pennington17a/pennington17a.pdf）。

### 4.4 小结

> **saddle point 比较容易出现在 loss 大的地方；local minima 比较容易出现在 loss 低的地方。**

---

## 五、对深度学习 Error Surface 的想象

![Guess about Error Surface：鞍点位于高处的平台，global minima 与各个 local minima 位于底部深度相近的尖坑，local minima 旁标注 good enough](slides/06_guess_error_surface.webp)

- 综合前面的推理，**对 deep learning 的 error surface 的想象是这样的**：
  - 图中有一个 **global minima**；
  - **所有的 local minima，它们的 loss 都很低**，**可能就跟 global minima 差不多低**，所以旁边标注 **(good enough)**；
  - **所有的 saddle point 的 loss 都很高**，**鞍点都出现在 loss 比较高的地方**（图中上方平台上的起伏处）。
- 因此：
  - **如果你走到一个 local minima，这个 local minima 的 loss 可能就跟 global minima 的 loss 差不多**；
  - **这件事情可能就已经足够好**，**你也不一定要去找出 global minimum**，**也许 local optimal 的 loss 已经够低了**。
- 图源：https://stats385.github.io/assets/lectures/Understanding_and_improving_deep_learning_with_random_matrix_theory.pdf

---

## 六、实验佐证一：Bengio 等人的 Hessian 特征值谱

![Training Error v.s. Eigenvalues：三个临界点的 Hessian 特征值分布，训练误差分别为 0.32%（红）、23.49%（绿）、28.23%（蓝）](slides/07_training_error_eigenvalue_hist.webp)

老师指出：刚才讲的**只是一个假设**，但**首先在实验上有一些结果可以佐证**。

### 6.1 实验设置

- 这是 **Bengio** 的 paper（老师口播中被字幕识别为「Banjo」）。
- 训练了**三个 network**，分别停在三个 critical point，它们的训练误差不同：
  - **红色**：error 很低，PPT 图例为 **Error 0.32%**；
  - **绿色**：**Error 23.49%**（口播说 23%）；
  - **蓝色**：error 更高，**Error 28.23%**（口播说 28%）。
- 找到 critical point 以后，**把它的 Hessian 的 eigenvalue 解出来**，画出特征值的分布。图中纵轴 $p(\lambda)$ 为对数刻度（$10^{-4}$ 到 $10^{2}$），横轴为 Eigenvalue $\lambda$；**$\lambda = 0$ 处有一条黑色竖线**。

### 6.2 观察结果

- **蓝色的 critical point**（error 28.23%）：特征值**有一部分是负的、有一部分是正的**，而且在较大的正值处（约 $1.55$ 和 $2.15$）还有孤立的峰 $\Rightarrow$ **它是一个 saddle point**。
- **绿色的 critical point**（error 23.49%）：同样**有一部分特征值为负、有一部分为正** $\Rightarrow$ **它是一个 saddle point**。
- **红色的 critical point**（error 0.32%）：**loss 很低，特征值几乎通通都是正的**（分布集中在 0 右侧）$\Rightarrow$ **它是一个 local minima**。
- 结论：**local minima 出现在 loss 很低的地方**，与前面的猜想一致。

---

## 七、实验佐证二：「局部极小程度」与训练误差（作业内容）

![Training Error v.s. Eigenvalues：正特征值的比例称为 Degree of Local Minima；横轴为 1 减 degree of local minima（负特征值的比例），纵轴为 Training error（%）](slides/08_degree_of_local_minima.webp)

### 7.1 作业要做的事

- 上一页**只分析了三个点，当然你可以分析更多的点**。
- 老师说：**这个其实是作业要大家做的一件事**——看看 **Bengio 讲的有没有在骗我们**。

### 7.2 实验流程

1. **纵轴是 training error**。
2. **训练一个 network，训练很多次**，**每次 initialize 的值都不同**，**最后收敛的地方就会不太一样**。
3. 训练很多次，**找到很多组参数，也就是很多个 critical point**，它们**各自有不同的 error**，把这些 error 记录下来。
4. 对**每一个 critical point**，**算出它的 Hessian，再算出 Hessian 的 eigenvalue**。

### 7.3 「Degree of Local Minima」的定义

- 实际中**很难正好所有 eigenvalue 通通都是正的**，通常**有正有负，只是比例不同**。
- 因此用比例来衡量「像不像 local minima」：
  - **positive eigenvalue 越多（比例越高），代表它越像一个 local minima**；
  - **负的 eigenvalue 越多，代表它越像一个 saddle point**。
- PPT 定义：
  $$\text{Portion of positive eigenvalues} \;\longrightarrow\; \textbf{``Degree of Local Minima''}$$
  横轴则是
  $$1 - \text{``degree of local minima''} = \text{portion of negative eigenvalues}$$

### 7.4 散点图的结论

- 把每个 critical point「像 local minima 的程度」画出来，得到散点图：
  - 横轴范围约 $0.00$ 到 $0.25$，纵轴 Training error 从约 $0\%$ 到约 $28\%$；
  - **左下角**聚集了大量点：负特征值比例接近 0（很像 local minima），训练误差也接近 0；
  - 随着负特征值比例增大，训练误差**单调上升**，在横轴约 $0.18$–$0.20$ 处误差约 $7\%$–$10\%$；
  - **右上角**有少数几个点，负特征值比例约 $0.22$–$0.23$，训练误差高达约 $18\%$–$28\%$。
- 结论：**一个 critical point 越像 local minima，它的 error 就越低**。

---

## 八、理论证明：Pennington & Bahri 的随机矩阵理论结果

![theoretical 与 empirical 对比：不同 φ 下 1 减 degree of local minima 随 ε 的变化；底部公式 α 正比于 (ε/c − 1) 的 3/2 次方](slides/09_theoretical_vs_empirical.webp)

### 8.1 从猜想到证明

- 老师说：刚才讲的**其实比较像是猜测**，但实际上**那件事情是有理论证明的**，理论证明放在文献里留给大家参考（Pennington & Bahri, PMLR 2017）。

### 8.2 图的含义

- 图上的**实线（theoretical）**是理论证明给出的结果，**点（empirical）**是实际做实验的结果，**两者其实蛮接近的**。
- 纵轴：$\alpha = 1 - \text{``degree of local minima''}$（**负特征值所占的比例**，即临界点的 index）；
- 横轴：$\varepsilon$（loss / error）；
- 不同颜色对应不同的 $\phi$：$\phi = 2/3,\ 1/2,\ 1/3,\ 1/4,\ 1/8,\ 1/16$。$\phi$ 是**参数个数与数据量之比**（原论文中为 parameters / data points）。
- 左上角的小插图放大了 $\varepsilon \approx 0.36$–$0.46$、$\alpha \le 0.08$ 的区域，显示理论曲线与实验点在小 $\alpha$ 处吻合得很好。
- 每条曲线都从一个**临界值** $\varepsilon_c$ 开始：在 $\varepsilon < \varepsilon_c$ 时 $\alpha = 0$（所有临界点都是 minimizer），超过 $\varepsilon_c$ 后 $\alpha$ 开始上升。$\phi$ 越小，曲线起点越靠右。

### 8.3 标度公式

PPT 给出：

$$
\alpha \propto \left(\frac{\varepsilon}{c} - 1\right)^{3/2}
$$

- $\alpha$：**$1 - $ local minima 的 degree**，也就是**负的 eigenvalue 占的比例**；
- $c$：临界 loss（原论文记为 $\varepsilon_c$），要求 **$c < \varepsilon$**（否则括号内为负，无法取 $3/2$ 次方；含义是只有 loss 高于临界值时才会出现负特征值）；
- 老师说：**你可能想说这个次方哪来的——paper 证出来就是这样子**。
- 这个证明**需要一些假设**，这些假设到底合不合理，是**未来可以继续研究**的问题；但**至少根据这些假设，证出了一个 critical point 像不像 local minima 的程度确实与 $\varepsilon$ 有关**，画出来就是图上的实线。

> **口播勘误**：老师口播说指数是「$2/3$」，但**PPT 上写的是 $3/2$**。对照原论文 Pennington & Bahri (2017) 的式 (20)：$\alpha(\epsilon,\phi) \approx \alpha_0(\phi)\left(\frac{\epsilon - \epsilon_c}{\epsilon_c}\right)^{3/2}$，**正确指数是 $3/2$**。另外图例中的 $\phi = 2/3$ 是参数与数据量之比，不要和指数混淆。

---

## 九、Spin Glass 模型与 Deep Learning 的类比

![Spin Glass v.s. Deep Learning：Deep learning is the same as spin glass model with 7 assumptions；左图为 spin glass model，右图为 network，不同颜色代表不同规模](slides/10_spin_glass_vs_deep_learning.webp)

### 9.1 早年的假说

- 还有其他假说。**早年（2014 年前后），Yann LeCun 等人把 spin-glass model 和 neural network 联系在一起**。
- **Spin-glass model（自旋玻璃模型）**是**物理学上研究得比较透彻的一个模型**。
- 他们假设 **network 和 spin-glass model 非常像**，为此用了 **7 个 assumption**，PPT：**Deep learning is the same as spin glass model with 7 assumptions.**
- 老师评价：**那 7 个 assumption 有很多是不合理的**。论证逻辑是：「network 和 spin-glass model 是一样的；spin-glass model 有这些特质；所以 network 应该也有这些特质」——**但这必须在假设成立的前提下才成立**。
- 老师表示**不打算讲这部分**，**留给大家自己研究**。

### 9.2 实验图：规模越大，最终 loss 越集中

- 论文作者自己做了一些实验：
  - **左边是 spin-glass model**（图例 Lambda：25、50、100、250、500），老师说先不管它；
  - **右边是 train 一个 network**（图例 **nhidden**：25、50、100、250、500）：有比较小的、**只有 25 个 neuron** 的，也有比较大的、**有 500 个 neuron** 的。
- 反复训练，**看最后 loss 卡在哪里**——如果会卡住，就是**走到 local minima 而卡住**。
- 观察：
  - **比较小的 network**（如 25 个 neuron，橙色）：**分布很广**，有可能卡在 loss 很低的地方，也可能停在较高的 loss；
  - **随着 network 越来越大**，分布**变得越来越集中**；
  - **network 非常大时**（500 个 neuron，红色），**loss 几乎都集中在某一个区域**（右侧图最左边的一个窄峰）。
- 所以这**好像显示 local minima 的 loss 通通集中在某一个 value 附近**，与「local minima 的 loss 都差不多」的猜想一致。

---

## 十、更多理论：网络够大时梯度下降可以找到全局最优

![More Theory：网络规模足够大时，可以用 gradient descent 找到 global optimal，且与初始化无关；右侧是多条互不相通的并行支路网络；下方对比 Non-Convex Function 与 Today's Framework](slides/11_more_theory_parallel_branches.webp)

### 10.1 结论

- 这是**最新的 CVPR 2017 的 paper**（Benjamin D. Haeffele, René Vidal, *Global Optimality in Neural Network Training*）。
- PPT：
  > **If the size of network is large enough, we can find global optimal by gradient descent.**  
  > **Independent to initialization.**
- 也就是说：**只要 network 够大**（但论文**没有告诉我们到底要多大**，只说大到某一个程度），**就有一个 global optimization 的方法**，**可以用 gradient descent 找到 global optimal**，而且**与初始化无关**。

### 10.2 不太 practical 的假设：并行支路结构

- 这篇论文有一些**比较不 practical 的假设**：
  - **network 的架构必须是图中的样子**：有**很多条支路**，**支路和支路之间是不相通的**（每条支路是一串独立的子网络，最后汇合到输出）。
  - 而**一般的 network 是 fully-connected 的，并不是长这个样子**。
- 如果把**中间的每一条支路简化成只有一个 neuron**，它就变成**只有一个 hidden layer 的 network**，也就是**正常的 fully-connected network**。
- 但老师指出：**证明只有一个 hidden layer 的 network 可以找到 global optimal，其实没有特别厉害**，因为 **SVM 也可以看作是一个 hidden layer 的 neural network，它已经可以找到 global optimal**。
- 这个算法**看起来有点像 boosting**：**每次加一条支路进去，再加一条支路进去，直到 error 变成 0 为止**。
- 图下方对比了 **Non-Convex Function**（有多个高低不同的局部极小）与 **Today's Framework**（各个局部极小都落在同一条最低水平线上），说明在该框架下局部极小都是全局最优。

---

## 十一、参考文献

![Reference：本讲引用的五篇论文](slides/12_references.webp)

老师在结尾梳理文献：

1. **最早有关 Hessian 的一些猜测**出现在前三篇 paper 中，分别是 **2014 年的两篇**和 **2015 年的一篇**：
   - 上面两篇（2014）讲的是 **saddle point 才是真正的问题所在，local minima 比较不是问题**。它们**里面其实没有证明**，**只是引用一个物理学的文献**告诉你应该是这样，而**物理学的文献和 network 也没有太多关系**，**讲得比较模糊**。
   - 下面一篇 *The Loss Surfaces of Multilayer Networks*（Choromanska 等，含 Yann LeCun）**试图把 spin-glass model 和 network 硬是连在一起**。
2. **Pennington & Bahri（PMLR 2017）**则**直接证明过去的那些猜测是对的**。
3. **CVPR 2017 的 paper**（Haeffele & Vidal）**想了一个算法可以找到 global optimum**。

PPT 上的完整文献列表：

- Razvan Pascanu, Yann N. Dauphin, Surya Ganguli, Yoshua Bengio, **On the saddle point problem for non-convex optimization**, arXiv, 2014
- Yann Dauphin, Razvan Pascanu, Caglar Gulcehre, Kyunghyun Cho, Surya Ganguli, Yoshua Bengio, **Identifying and attacking the saddle point problem in high-dimensional non-convex optimization**, NIPS, 2014
- Anna Choromanska, Mikael Henaff, Michael Mathieu, Gérard Ben Arous, Yann LeCun, **The Loss Surfaces of Multilayer Networks**, PMLR, 2015
- Jeffrey Pennington, Yasaman Bahri, **Geometry of Neural Network Loss Surfaces via Random Matrix Theory**, PMLR, 2017
- Benjamin D. Haeffele, Rene Vidal, **Global Optimality in Neural Network Training**, CVPR, 2017

---

## 十二、核心直觉与工程经验

1. **不要一看到训练停下来就说「卡在 local minimum」**：在高维网络中，临界点**绝大多数是鞍点**。按「特征值正负各半」的模型，$N$ 个参数时临界点是 local minima 的概率只有 $2^{-N}$，$N=10$ 时仅 $1/1024$。
2. **鞍点和局部极小在 loss 轴上的分布不同**：**鞍点倾向于出现在 loss 较高的地方，local minima 倾向于扎堆在 loss 很低的地方**。所以即使真的停在 local minimum，它的 loss 往往也和 global minimum 差不多。
3. **Optimization 不等于 Learning**：训练目标是降低 training loss，但 training loss 最低不一定泛化最好（可能 over-fitting）。**找到一个 loss 足够低的 local minimum 往往就够了**。
4. **用 Hessian 特征值的符号比例诊断临界点**：正特征值比例（Degree of Local Minima）越高越像局部极小；负特征值比例越高越像鞍点。实验上，**负特征值比例越大，训练误差越高**，二者呈单调关系。
5. **多次随机初始化训练并统计收敛点**，是检验损失曲面几何猜想的实用实验手段（本讲对应的作业就是复现这一实验）。
6. **理论结果依赖假设**：随机矩阵理论的 $3/2$ 标度、spin-glass 类比的 7 个假设、并行支路网络的全局最优结论，都建立在特定假设上；**看结论时要同时看假设是否符合真实网络**。
7. **网络规模是关键变量**：无论是「参数越多越难遇到 local minima」，还是 spin-glass 实验中「网络越大最终 loss 越集中」，以及「网络够大可用梯度下降找到全局最优」，都指向**过参数化（大网络）让优化变得更容易**。

---

## 十三、公式与数字核对 / 口播勘误

| 项目 | 口播 / 字幕 | PPT / 原文 | 核对结论 |
|---|---|---|---|
| 标度指数 | 「正比于 $(\varepsilon/c - 1)^{2/3}$」 | $\alpha \propto \left(\frac{\varepsilon}{c} - 1\right)^{3/2}$ | **以 PPT 和原论文为准，指数为 $3/2$**；口播的 $2/3$ 有误（图例中的 $\phi=2/3$ 是参数与数据量之比） |
| 「与 $\varepsilon$ 成正比」 | 「像不像 local minima 的程度确实跟 $\varepsilon$ 是成正比的」 | $\alpha \propto (\varepsilon/c - 1)^{3/2}$ | 严格说是与 $(\varepsilon/c-1)^{3/2}$ 成正比，**随 $\varepsilon$ 单调增大，但不是线性正比** |
| 三个临界点误差 | 红色「很低」、绿色 23%、蓝色 28% | Error 0.32%、23.49%、28.23% | 一致，PPT 给出更精确的数值 |
| 「Banjo」 | 字幕识别为「Banjo」 | Bengio | 指 **Yoshua Bengio** |
| 「Yann Lucan / Lacun」 | 字幕识别 | Yann LeCun | 指 **Yann LeCun** |
| 全部为负的特征值 | 「所有 eigenvalue 都是负的，他跟 local maxima 有正有负，他就是 saddle point」 | — | 语序含糊，正确含义：**全部为负是 local maxima；有正有负是 saddle point** |
| $N=10$ 概率 | $1/1024$ | $1/1024$ | $2^{-10}=1/1024$，正确 |
| $c$ 与 $\varepsilon$ | 「这个 $c$ 一定要小于 $\varepsilon$」 | — | 正确，$c$ 对应论文中的临界值 $\varepsilon_c$ |
| LeCun 演讲年份 | 「07 年的一个，还是在 06 年的一个演讲」 | — | 老师自己也不确定，记为约 2006–2007 年 |

**关键公式汇总**

$$
\Pr(\text{local minima}) = 2^{-N}, \qquad \Pr(\text{saddle point}) = 1 - 2^{1-N}
$$

$$
p = \Pr(\lambda_i < 0), \qquad \text{error 越大} \Rightarrow p \text{ 越大}
$$

$$
1 - \text{``degree of local minima''} = \text{portion of negative eigenvalues} = \alpha
$$

$$
\alpha \propto \left(\frac{\varepsilon}{c} - 1\right)^{3/2}, \qquad c < \varepsilon
$$
