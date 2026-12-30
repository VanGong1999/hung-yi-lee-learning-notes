# 李宏毅《Deep Learning Theory》第 01 讲：Deep Learning Theory 1-1: Can shallow network fit any function?

- 视频：https://www.youtube.com/watch?v=KKT2VkTdFyc
- 时长：36:49
- 讲者：李宏毅（Hung-yi Lee）
- 本讲主题：投影片标题是 **Theory I: Why Deep Structure?**。这一段先回答第一个问题：**只有一个隐藏层的浅层网络，能不能拟合任意函数？** 答案是能，而且可以具体算出：要逼近一个 $L$-Lipschitz 目标函数、把误差压到 $\varepsilon$ 以内，大约需要 **$2L/\varepsilon$ 个 ReLU 神经元**。

![课程标题页 Theory I: Why Deep Structure](slides/01_title.webp)

老师开场说明：今天要讲的是，**为什么要用 deep structure，相较于 shallow structure，deep structure 到底好在哪里**。本讲是这个系列的第一段，先把“浅层网络本身能不能拟合”讲清楚，后面才会比较深和浅。

---

## 1. 复习：一个网络结构定义一个函数空间

![复习：同一结构填入不同参数得到不同函数](slides/02_review_function_space.webp)

之前的机器学习课程讲过：**每一个 network 都是一个 function**。

- 给定一个 network structure，如果里面每一个神经元的 **weight 和 bias** 都确定了，这个网络就代表一个函数。
- **同样的 structure，填入不同的参数，就得到不同的函数。**
- 参数是连续的，可以填的组合无法穷举。因此，给定一个结构后，把所有可能参数填进去，得到的不是一个有限的函数集合，而是一个 **function space（函数空间）**。

投影片上画了两个结构相同、参数不同的网络，都指向同一个椭圆 “network structure”：

| 位置 | 连到上方神经元 | 连到下方神经元 |
|---|---|---|
| 左边这组参数 | $x_1$ 的权重为 $1$，$x_2$ 的权重为 $-2$ | $x_1$ 的权重为 $-1$，$x_2$ 的权重为 $1$ |
| 右边这组参数 | $x_1$ 的权重为 $3$，$x_2$ 的权重为 $-1$ | $x_1$ 的权重为 $-1$，$x_2$ 的权重为 $1$ |

左边写着：**Given structure, each set of parameter is a function.** 右边写着：**The network structure defines a function space.**

老师特别界定本课里 **network structure** 的意思：它指网络架构，也就是神经元怎么连接，**但还没有决定神经元的参数**。给定一个架构，就是在所有可能函数里画出一个范围，这个范围就是该架构对应的函数空间。

---

## 2. 为什么说 deep 比较好：不是因为参数比较多

![同一目标函数下，不同深度网络的拟合误差](slides/03_depth_comparison.webp)

如果有人说 deep 比较好，只是因为参数比较多、资料量比较大，老师认为这是**外行的讲法**。文献里常见的比较方式是：

1. 给定一个固定的目标函数。投影片上的例子是

$$
f(x)=2\bigl(2\cos^2(x)-1\bigr)^2-1.
$$

2. 从目标函数上 sample 一些值当作 training data，训练不同架构的网络，希望网络输出和目标函数越接近越好。
3. 比较的架构包括 **1 个 hidden layer、2 个 hidden layer、3 个 hidden layer**。
4. **比较时要让参数量相同。** 不同架构本身的参数量可以不同，但拿来比较的应该是参数量相当的网络。

老师提到，作业一之一就是要同学做类似的验证。

两张图的横轴不同：

- **左图**：横轴是 **Number of units**，纵轴是拟合误差。黑线是 1 hidden，蓝线是 2 hidden，绿色虚线是 3 hidden。unit 变多时，三条线都下降；同样的 unit 数下，**3 hidden 的误差最低，1 hidden 最高**。
- **右图**：横轴是 **Number of parameters**。结论方向相同：参数量相同时，更深的网络误差更低。

本课后面通常用 **unit 的数目**，也就是 **neuron 的数目**，来表示网络规模。neuron 数目和参数量正相关，所以用 neuron 数或用参数量来分析，结果大同小异。

从图上可以读出两件事：

- **竖着看**：参数量相同（或 unit 数相同）时，**比较深的网络可以 fit 得比较好**。
- **横着看**：如果希望拟合到某一个精确度，**deep 的网络需要的参数量比较少**。

接下来整门课要解释的，就是为什么会这样。

投影片来源写着 Source of image: https://www.aaai.org/ocs/index.php/AAAI/AAAI17/paper/viewPaper/ ，末尾编号被右下角水印挡住一部分。

---

## 3. 本系列大纲，以及本讲的简化设定

![大纲与本讲讨论的网络设定](slides/04_outline.webp)

大纲有五项：

1. **Q1: Can shallow network fit any function?**
2. **Potential of deep**
3. **Q2: How to use deep to fit functions?**
4. **Q3: Is deep better than shallow?**
5. **Review some related theories**

老师按这个顺序说明：

- 先告诉大家，**shallow network 就可以 fit 任何函数**。
- 再说明：虽然浅层网络可以 fit 任何函数，**deep network 仍然有它的优势**。
- 然后看用 deep network 去 fit 一个函数时，和用 shallow network 去 fit，**过程看起来有什么不同**。
- 再说明 **deep 会比 shallow 好**。
- 最后很快回顾 deep learning community 里关于 network structure 已经有的理论。

为了后面说明方便，如果没有特别强调，默认讨论的是 **ReLU network**：网络里的 activation function 都是 ReLU。老师认为这很合理，因为现在大部分网络都用 ReLU，已经很少用 sigmoid 这类平滑的 activation。

进一步简化：

- **输入只有一个 scalar $x$，输出也是一个 scalar $y$。** 中间可以有很多 hidden layer。
- **输入的 domain 落在 $[0,1]$。** 输入是 0 到 1 之间的一个数值，输出是另外一个数值。

投影片下方的框图就是：Scalar $x$，范围 $[0,1]$，进入 NN，输出 Scalar $y$，并注明 **ReLU as activation function**。

![函数空间视角下的三个问题，以及今天不讨论 optimization 和 generalization](slides/05_outline_function_space.webp)

接下来用函数空间的图回答三个问题。目标函数记为 $f$，课堂上常拿 $y=x^2$ 当例子，当然也可以选更复杂的函数。

1. **浅层网络最终能不能 cover 目标函数 $f$？**
   - 如果 shallow network **非常小**，它 cover 的 function space 比较小，没有 cover 到这个 target function。这时在这个 shallow structure 里找最好的参数，**找不到任何一组参数能 fit 目标函数**。
   - 如果把 shallow network **加大**，增加参数量，或者说增加 neuron 数量，让 neuron 越来越多，**最终它一定可以 fit 给定的 target function**。这是本讲要说明的第一件事。
   - 图上浅层空间被画成由内到外的 small、median、large 三层。小的那一层没有包住 $f$；变大之后，问题变成 “Eventually cover $f$?”。

2. **换成 deep structure 去 fit 这个 target function，会有什么不一样？**
   - 图上 deep 对应另一块标成 Deep 的区域，里面写着 Small?，并指向目标函数 $f$。

3. **用 shallow structure 和用 deep structure 去 fit 同一个 target function，差别是什么？**
   - 希望得到的结果是：fit 同样的函数时，**deep 需要的参数量比较少，shallow 需要的参数量比较多**。少和多之间到底差多少，后面再说明。
   - 图上第 3 点写着 **What is the difference?**

投影片右上角有一句提醒：

> Notice: We do not discuss optimization and generation today.

老师当场指出：**这边写错了**，generation 想写的是 **generalization**。

今天只讨论**能不能 fit target function**，有两件事不讨论：

- **Optimization。** 训练网络时用的是 gradient descent。即使 function space 已经包含 target function，gradient descent **也不保证一定找得到**这个函数。今天不讨论怎么做 optimization。假设是：只要 function space 能包含 target function，就当作一定能找到这个 space 里和 target 最接近的那个函数。
- **Generalization。** 训练时会分成 training set 和 testing set。这里说的 target function 是根据 training set 定出来的，**不见得能在 test set 上同样成立**。这件事今天也不讨论。

---

## 4. 进入主题：浅层网络能不能 fit 任何函数？

![章节页：Can shallow network fit any function?](slides/06_section_shallow.webp)

大家可能已经知道 shallow network 可以 fit 任何函数，因为有一个理论叫 **universality theorem（万能逼近定理）**：任何 **continuous function**，都可以用一个**只有一个 hidden layer** 的 network 来 fit。过去的课程强调过这件事，但只是直接告诉大家可以做到，**没有证明怎么办到**。所以有人可能会怀疑这是不是随便说说。这一讲要真正说明：**shallow network 如何 fit 任何 continuous function**。

![只有一个隐藏层、ReLU activation、linear output 的浅层网络](slides/07_shallow_relu_network.webp)

本讲的 shallow network 定义是：

- **只有一个 hidden layer**；
- hidden layer 使用 **ReLU activation**；
- **output 是 linear**，也就是输出层不再接 activation。

投影片标题是 **Universality**，文字是：Given a **shallow** network structure with one hidden layer with ReLU activation and linear output。

图中输入 $x$ 分别进入各个隐藏神经元。每个神经元先做加权求和并加上 bias，bias 在图上画成额外接入的常数 $1$，再经过 ReLU。所有隐藏神经元的输出再加权求和，并加上输出 bias，得到 $y$。中间的输出就是这个网络表示的函数 $f$。

![ReLU 网络表示的函数是 piecewise linear](slides/08_piecewise_linear.webp)

由 ReLU 组成的这种网络，定义出来的函数都是 **piecewise linear（分段线性）** 的。原因是：

- 输入 $x$ 通过一个 ReLU，得到的输出是一条折线：先是平的，过了转折点之后变成斜线。
- 随着 weight 和 bias 不同，**转折的位置可以不一样，斜线的斜率也可以不一样**。
- 图上画出了两个隐藏神经元各自的输出形状：一个先平后向上，一个先向下再转折。
- 输出层没有 activation，只是把这唯一一个 hidden layer 里每个神经元的输出**加权加起来**，再加上 bias。
- 若干条折线加权相加之后，结果仍然是 piecewise linear。

如果不知道 piecewise linear 指什么，老师的说法是：它就是由 ReLU 神经元组成的函数，**由一段一段的线段构成**。

接着提出要定量回答的问题：

- 给定一个 **$L$-Lipschitz function $f^*$**；
- **需要多少个 neuron，才能 approximate $f^*$？**

$L$ 和 approximate 的意思接下来分别定义。

---

## 5. 什么是 $L$-Lipschitz function

![L-Lipschitz 函数的定义与 1-Lipschitz 的直观例子](slides/09_lipschitz.webp)

Lipschitz 函数在观念上就是一个比较 **smooth** 的函数。定义是：对任意两个输入 $x_1$ 和 $x_2$，

$$
\bigl\|f(x_1)-f(x_2)\bigr\| \le L \bigl\|x_1-x_2\bigr\|.
$$

意思是：**output 的变化被限制在某一个范围之内**。输入从 $x_1$ 移到 $x_2$ 时，输出的变化一定小于等于 $L$ 倍的输入变化，所以输出不能变得太剧烈。

- 左边的 $\lVert f(x_1)-f(x_2)\rVert$ 是 **output change**。
- 右边的 $\lVert x_1-x_2\rVert$ 是 **input change**。
- $L=1$ 时叫 **1-Lipschitz**，$L=2$ 时叫 2-Lipschitz，以此类推。投影片写着：L=1 for "1-Lipschitz"。

如果一个函数是 1-Lipschitz，把 $L$ 代入 $1$，就是：**output 的变化不可以大过 input 的变化**，一定小于等于 input 的变化。

图上有两条曲线，旁边都标了 “1-Lipschitz?”：

- **蓝色曲线**变化非常快，起伏很大，它可能**不是** 1-Lipschitz。
- **绿色直线**变化比较慢，输出变化小于输入变化，它**是** 1-Lipschitz。

后面会用到的关键限制是：目标函数 $f^*$ 是 $L$-Lipschitz，所以它不能在很短的输入区间里上下跳得太厉害。这也是后面能给逼近误差一个上界的原因。

---

## 6. 什么叫做 approximate：用最大误差来定义

![用 K 个神经元的函数空间，要求最大误差不超过 epsilon](slides/10_approximation_def.webp)

本课后面说 shallow network，指的就是**只有一个 hidden layer** 的网络。

用 $N(K)$ 表示一个浅层网络架构，其中 **$K$ 是这个 shallow network 的 neuron 数目**。一个架构定义一个 function space，$f$ 是这个 function space 里的其中一个函数：

$$
f \in N(K).
$$

投影片注明：$N(K)$ 是 **The function space defined by the network with $K$ neurons.**

所谓用这个网络去 approximate $f^*$，意思是：

- 给定一个很小的数 $\varepsilon>0$；
- 问 $K$ 要设多大，也就是网络架构要多大；
- 才能使得这个 function space 里**存在**某一个函数 $f$，它和 $f^*$ 的差距小于等于 $\varepsilon$。

只考虑 $x$ 在 $0$ 到 $1$ 之间。形式化地写：

$$
\exists f \in N(K),\qquad \max_{0\le x\le 1}\bigl|f(x)-f^*(x)\bigr|\le \varepsilon.
$$

也就是：找到某一个 $K$，它决定一个 function space；在这个 space 里找得到某一个 $f$，它和目标函数之间的**最大差距**不超过给定的 $\varepsilon$。

图上两条曲线分别标成 $f(x)$ 和 $f^*(x)$，中间的绿色虚线表示它们的差距，旁边写着 $\le \varepsilon$。文字说明是：The difference between $f(x)$ and $f^*(x)$ is smaller than $\varepsilon$。

$\varepsilon$ 是事先给定的。问题是：$K$ 应该有多大，才能让这件事发生。这就是这里 approximation 的意思。

---

## 7. 最大误差条件成立，则 $L_2$ 误差条件也成立

![最大误差不超过 epsilon 可以推出 L2 误差不超过 epsilon](slides/11_linf_implies_l2.webp)

有同学可能会想：这里取的是 **maximum**，只卡住最大的那一个差距，会不会不够？也许更喜欢用 **$L_2$ norm**，也就是 Euclidean norm，要求

$$
\sqrt{\int_0^1 \bigl|f(x)-f^*(x)\bigr|^2\,dx}\le \varepsilon.
$$

老师指出：**如果上面这个最大误差条件被满足，下面这个 $L_2$ 条件会自动被满足。** 所以不必另外讨论 $L_2$ 的情况。

直觉是这样的。把 $\lvert f(x)-f^*(x)\rvert$ 看成一个函数：

- 最大误差条件要求这个函数的**最高点**小于等于 $\varepsilon$。
- 如果改算 $L_2$，关心的是 $0$ 到 $1$ 之间误差平方的积分再开根号。
- 若每一点的绝对误差都不超过 $\varepsilon$，那么误差平方都不超过 $\varepsilon^2$。在长度为 $1$ 的区间 $[0,1]$ 上积分，

$$
\int_0^1 \bigl|f(x)-f^*(x)\bigr|^2\,dx \le \int_0^1 \varepsilon^2\,dx = \varepsilon^2,
$$

开根号后就得到

$$
\sqrt{\int_0^1 \bigl|f(x)-f^*(x)\bigr|^2\,dx}\le \varepsilon.
$$

因此上面的 maximum 条件做到了，下面的 $L_2$ 条件也自动做到。后面只讨论最大误差这一种定义。

投影片右上角把这个蕴含关系画成向下的箭头：

$$
\max_{0\le x\le 1}\bigl|f(x)-f^*(x)\bigr|\le \varepsilon
\quad\Longrightarrow\quad
\sqrt{\int_0^1 \bigl|f(x)-f^*(x)\bigr|^2\,dx}\le \varepsilon.
$$

---

## 8. 用分段线性函数去逼近目标函数

![在目标函数上取点并连成折线，折线与目标之间有误差](slides/12_piecewise_connect.webp)

不管 $K$ 设多少，ReLU 浅层网络得到的函数都是 **piecewise linear**，由很多线段构成。所以用某个 $f$ 去 approximate $f^*$，就是要找到一个 piecewise linear function 去 approximate $f^*$。

证明分成两步：

1. 先看**怎么用 piecewise linear function 去 approximate $f^*$**，以及怎样让误差不超过 $\varepsilon$。
2. 再回头看：要制造这样的 piecewise linear function，**需要多少个 ReLU neuron**，也就是 $K$ 要设多大。

具体做法：

- 假设 $f^*$ 是图上的黑色曲线。
- 在 $f^*$ 上面点一些绿色的点。
- 再把这些绿色的点用直线连起来，就得到一个 piecewise linear function，也就是图上的绿色折线。

投影片右上角写着：

- All the functions in $N(K)$ are piecewise linear.
- Approximate $f^*$ by a piecewise linear function $f$.
- How to make the errors $\le \varepsilon$.

点完并连起来之后，折线和 target function 中间通常会有差距。尤其当 target 不是 piecewise linear、而是一条连续曲线时，折线不可能和它完全一模一样。图上用绿色虚线标出两处 **error**。

接下来要先算这些 error 到底有多大，再安排绿色点的位置，让 error 小于等于 $\varepsilon$。

---

## 9. 误差上界：error $\le l \times L$，因此取 $l \le \varepsilon/L$

![相邻采样点间距为 l 时，误差不超过 l 乘以 L](slides/13_error_bound.webp)

设相邻两个绿色采样点之间的水平距离为 **小写 $l$**。老师说明，这一段的 error 一定满足

$$
\text{error} \le l \times L,
$$

其中：

- **小写 $l$** 是这两个采样点之间的距离；
- **大写 $L$** 是目标函数作为 $L$-Lipschitz function 的那个 $L$。

目标 $f^*$ 有限制：它是比较 smooth 的 $L$-Lipschitz 函数。有了这个限制，才能知道 error 一定小于等于 $l \times L$。

证明思路如下。

1. 只看宽度为 $l$ 的这一个区间。
2. 找出这个区间里 $f^*$ 的**最高点**和**最低点**。这两个点的横坐标都落在这个区间内，所以它们之间的水平距离**小于等于 $l$**。
3. 因为 $f^*$ 是 $L$-Lipschitz，输入变化不超过 $l$ 时，输出变化不超过 $l \times L$。因此，这个区间里最高点和最低点的函数值差距不超过 $l \times L$。
4. 把区间的头和尾用线段连起来，得到绿色折线的这一段。要算的是这段线段和原来曲线之间的最大差距。
5. 折线这一段的函数值，落在两个端点函数值之间；两个端点本身也在该区间的最高值和最低值之间。所以折线和曲线的差距，不会超过这个区间里最高点和最低点的差距。
6. 因此

$$
\text{error} \le l \times L.
$$

这是一个 **upper bound**。实际情况下，差距可能小于 $l \times L$，但最大不会超过 $l \times L$。

老师问有没有人不能接受，并说如果能接受这件事，后面就结束了：只要让

$$
l \times L \le \varepsilon
$$

即可。

这里：

- **大写 $L$ 不能操控。** 它由给定的目标函数决定，代表这个 target function 的复杂程度。
- **小写 $l$ 可以操控。** 采样点放多密，由我们决定。

只要让 $l$ 越来越小，误差上界 $l\times L$ 就越来越小。希望 $l$ 小到能保证 error 一定小于等于 $\varepsilon$。由 $l\times L\le \varepsilon$ 得到

$$
l \le \frac{\varepsilon}{L}.
$$

所以，用 piecewise linear function 去 fit 一个 $L$-Lipschitz function 时，只要相邻采样点的距离小于等于 $\varepsilon/L$，就能让最大误差小于等于 $\varepsilon$。$\varepsilon$ 是允许的误差，$L$ 是目标函数的 Lipschitz 常数。

老师强调，这件事**完全不用复杂的数学**：取线段时，把相邻点的距离都设成 $\varepsilon/L$，就可以满足条件。

投影片上同时写出了 Lipschitz 定义

$$
\bigl\|f(x_1)-f(x_2)\bigr\| \le L \bigl\|x_1-x_2\bigr\|,
$$

以及

$$
l\times L\le \varepsilon,\qquad l\le \frac{\varepsilon}{L}.
$$

图中第二段采样区间的宽度标为 $l$，该段上的误差旁标注 $\le l\times L$。

---

## 10. 在 $[0,1]$ 上需要多少段

![每段宽度为 epsilon/L 时，共有 L/epsilon 段](slides/14_segments.webp)

如果每一个区间的宽度都是 $\varepsilon/L$，那么在长度为 $1$ 的区间 $[0,1]$ 内，piecewise linear function 会有多少个 segment，也就是多少个 piece？

$$
\frac{1}{\varepsilon/L}=\frac{L}{\varepsilon}.
$$

所以需要 **$L/\varepsilon$ 个 segment**。

图上横轴被分成三段，每段宽度都标成 $\varepsilon/L$，绿色折线依次连接目标曲线上的采样点。旁边写着 **$L/\varepsilon$ segments**。

现在的问题变成：有没有办法用**一个 hidden layer、activation 都是 ReLU** 的网络，制造出这样的 piecewise linear function？答案是可以。老师说这个构造很直接，但**不见得是最好的方法，只是一个方法**。

投影片上的问题是：How to make a 1 hidden layer relu network have the output like green curve?

---

## 11. 把折线拆成 bias 加上若干个“山坡”

![折线等于常数 bias 与若干山坡函数之和，每个山坡由两个 ReLU 神经元得到](slides/15_ramp_decomposition.webp)

现在折线有 $L/\varepsilon$ 个片段。可以拿另外一堆函数加起来，得到上面这条绿色折线。

构造步骤：

1. 看绿色折线**第一个点有多高**，按这个高度画一条**水平线**。这条水平线就是后面的 **bias**。
2. 看第一段线段。把它放到对应位置：这一段开始之前都放 $0$；进入这一段后，沿着这段线段变化；这一段结束之后，保持这段造成的高度不变，有多高就放多少。
3. 老师说自己也不太确定这种函数该叫什么，它也不是梯形，就把它叫做**山坡**形状的函数。
4. 对后面每一段线段做同样的事：把该段的变化拿出来，前面补 $0$，后面保持该段结束时的高度，再制造一个山坡函数。
5. **把这些蓝色函数全部加起来，就可以产生绿色折线。** 投影片写着：The summation of the blue functions is the green one.

图上可以看到：

- 左上是目标折线，标有 $L/\varepsilon$ segments。
- 下面有一条水平的蓝色 bias。
- 第一个山坡从 $0$ 开始上升，到第一段结束处变成水平，并一直保持到右边。
- 第二个山坡对应下降的一段：它先保持 $0$，然后向下，再变成更低的水平线。所以山坡不一定向上，线段向下时，对应的山坡也向下。
- 还有一个较晚才开始变化的山坡，对应后面的一段。

接下来要说明：**每一个蓝色的山坡，都可以用两个 ReLU neuron 组成。** 投影片写着：Each blue function can be obtained by two relu neurons. 图上也用箭头标出 two relu neurons。

那条水平线更简单，不用额外的 ReLU。它就是输出端的 **bias**。

因此可以找到一个由 ReLU 组成的网络：

- 用输出 bias 产生这条水平线；
- hidden layer 里**每两个 neuron 产生一个山坡函数**；
- 所有 neuron 的输出最后全部加起来，就得到这个 piecewise linear function，从而可以 fit 目标的 $L$-Lipschitz function。

---

## 12. 两个 ReLU 如何做出一个山坡：数值例子

![两个 ReLU 相加得到一个山坡，并给出具体权重和 bias](slides/16_two_relu_ramp.webp)

怎么用两个 ReLU 制造一个山坡？老师举了一个例子。

要制造的山坡是：

- 开始上坡的转折点在 **$1/3$**；
- 走到坡顶的位置在 **$2/3$**；
- 坡顶高度在投影片上标成 **$2$**。

做法是用两个 ramp function，也就是两个 ReLU：

1. 第一个 ReLU 的转折点在 **$1/3$**。它在 $1/3$ 之前为 $0$，之后以固定斜率上升。
2. 第二个 ReLU 的转折点在 **$2/3$**。
3. 把第二个 ReLU **上下翻转**，也就是乘上负号。
4. 把第一个和翻转后的第二个加起来，就得到左边的山坡：到 $2/3$ 之后，两个斜率互相抵消，输出变成水平。

所以一个 neuron 负责产生函数 1，另一个负责产生函数 2，再把结果加起来。说相减也可以，相减只是乘了一个负号。

具体参数是：

$$
y=\operatorname{ReLU}(9x-3)-\operatorname{ReLU}(9x-6).
$$

对应网络为：

| 神经元 | 输入权重 | bias | 输出权重 | 转折点 |
|---|---|---|---|---|
| 1 | $9$ | $-3$ | $1$ | $9x-3=0$，即 $x=1/3$ |
| 2 | $9$ | $-6$ | $-1$ | $9x-6=0$，即 $x=2/3$ |

输出 bias 为 **$0$**。

核对转折点：

- 把 $x=1/3$ 代入第一个神经元：$ \frac13\times 9=3$，再加 bias $-3$，得到 $0$。所以第一个 ReLU 在 $1/3$ 处开始离开 $0$。
- 把 $x=2/3$ 代入第二个神经元：$ \frac23\times 9=6$，再加 bias $-6$，得到 $0$。所以第二个 ReLU 在 $2/3$ 处开始离开 $0$。

老师在这里发现投影片高度标错了。按上面的参数，走到 $2/3$ 时，第一个 ReLU 的输出是

$$
9\times\frac23-3=6-3=3,
$$

之后两者相减保持为 $3$。但投影片把坡顶高度标成了 $2$。老师说：本来可能想写的是 $3$，不知道为什么变成了 $2$；**把这里的 $2$ 改成 $3$ 就可以了**。所以和这组权重一致的坡顶高度是 **$3$**，不是图上印的 $2$。

翻转第二个 ReLU，就是把它的输出权重设成 $-1$。两者相加后：

- $x\le 1/3$ 时，输出为 $0$；
- $1/3<x<2/3$ 时，输出为 $9x-3$，斜率为 $9$；
- $x\ge 2/3$ 时，输出为 $(9x-3)-(9x-6)=3$，保持水平。

---

## 13. 把各个山坡装回同一个浅层网络

![每个山坡由两个 ReLU 产生，再与 bias 相加得到整条折线](slides/17_assemble_parts.webp)

现在有很多个山坡形状的函数。做法是：

- 用两个 ReLU 产生 $y_1$；
- 再用另外两个 ReLU 产生 $y_2$；
- 再用另外两个 ReLU 产生 $y_3$；
- 把 $y_1,y_2,y_3,\ldots$ 全部加起来；
- $y_0$ 是那条水平线，用一个 **bias** 处理。

最后得到输出 $y$，也就是要的 piecewise linear function：

$$
y=y_0+y_1+y_2+y_3+\cdots.
$$

图上左边是绿色折线 $y$，右边是它的分解：$y_0$ 为 bias，以及 $y_1$、$y_2$、$y_3$ 这些山坡。

有人可能会问：图上先把两个 ReLU 加起来得到 $y_1$，再把另外两个加起来得到 $y_2$，然后再把 $y_1$ 和 $y_2$ 加起来得到 $y$，**这算不算多加了一层？**

老师的回答是：**当然不算多加了一层。** 虽然图上画成先分组相加，但意思和**直接把这些 ReLU 的输出全部加起来变成 $y$** 是同一件事。因此网络仍然只有

- **一个 hidden layer**，
- 加上 **一个 output layer**。

图上后面这些相加合起来，就是 output layer。

投影片也注明：

> (I do not say this is the most efficient way to use the neurons.)

也就是说，这个构造只说明**做得到**，并没有说这是最有效率地使用神经元的方式。

---

## 14. 结论：需要 $2L/\varepsilon$ 个 ReLU neuron

![L/epsilon 段，每段两个 ReLU，共需 2L/epsilon 个 ReLU neuron](slides/18_neuron_count.webp)

把前面的计数合起来：

- 给定一个 $L$-Lipschitz function，要 approximate 它，并使最大误差小于等于 $\varepsilon$；
- 需要 **$L/\varepsilon$ 个 segment**；
- **每一个 segment 需要两个 neuron**；
- 所以总共需要

$$
\frac{2L}{\varepsilon}
$$

个 ReLU neuron。

投影片写出：

- **$L/\varepsilon$ segments**
- **$2L/\varepsilon$ relu neurons**

再次强调：这里只是说**可以做到**，没有说这是最有效率的方式。永远可以再想有没有更省 neuron 的构造。

这个结果看起来合理：

- **$L$ 越大**，代表函数变化越快，是更复杂的函数，本来就需要更多 neuron 才能 fit。
- **$\varepsilon$ 越小**，代表要求的精确度越高，需要的 neuron 越多。要求越精确，当然需要越多 neuron。

讲到这里，结论是：**任何一个 $L$-Lipschitz function，都可以用一个 hidden layer 的 ReLU network 去 approximate。** 这也回答了本讲的问题：浅层网络虽然在很小的时候可能 cover 不到目标函数，但只要把 neuron 数量加到足够多，就可以把误差压到任意给定的 $\varepsilon$ 以内。

---

## 核心直觉与工程经验

- **网络结构定义的是函数空间，不是某一个函数。** 结构决定神经元如何连接；weight 和 bias 决定这个空间里具体是哪一个函数。讨论“能不能 fit”，首先是在问目标函数在不在这个空间里，或者离这个空间够不够近。
- **“deep 比较好”不能简单理解成参数比较多。** 公平的比较要在参数量相同，或 neuron 数相同的条件下进行。文献中的现象是：同样规模下，更深的网络拟合误差更低；要达到同样精确度，更深的网络需要的参数更少。
- **浅层 ReLU 网络的表达形式是分段线性函数。** 每个 ReLU 贡献一个转折，输出层只做加权求和，所以整体仍由线段组成。
- **万能逼近在本讲里被做成了可计算的构造。** 不是只说“神经元够多就可以”，而是给出：对 $L$-Lipschitz 目标，在 $[0,1]$ 上把采样间距取到 $\varepsilon/L$，得到 $L/\varepsilon$ 段，每段用 $2$ 个 ReLU，总共 $2L/\varepsilon$ 个 ReLU，就能让最大误差不超过 $\varepsilon$。
- **$L$ 控制目标有多陡，$\varepsilon$ 控制要求有多准。** 所需 neuron 数和 $L$ 成正比，和 $\varepsilon$ 成反比。
- **最大误差是比 $L_2$ 更强的要求。** 在 $[0,1]$ 上，若处处误差都不超过 $\varepsilon$，则 $L_2$ 误差也不超过 $\varepsilon$。因此证明最大误差即可。
- **Lipschitz 条件的作用是防止曲线在一小段里剧烈起伏。** 采样间距为 $l$ 时，区间内最高点和最低点的差不超过 $lL$，折线与曲线的误差也就不超过 $lL$。
- **一个山坡等于两个 ReLU 的差。** 第一个 ReLU 负责开始上升或下降，第二个反向的 ReLU 负责在坡顶把斜率抵消，使后面保持水平。水平的起始高度由 bias 负责。
- **图上把两个 ReLU 先加成 $y_1$、$y_2$，不代表多了一层。** 这些中间和只是分组写法，最终仍是同一个 hidden layer 的输出在 output layer 里相加。
- **$2L/\varepsilon$ 是一个可行上界式的构造，不是最优 neuron 数。** 老师明确说，这不是最有效率地使用神经元的方式。
- **本讲故意不管两件事。** 一是 gradient descent 能不能找到这个函数；二是 training set 上定出的目标，到 test set 上是否仍然成立。存在一组参数能表示某个函数，不等于训练一定找得到，也不等于泛化一定好。
- **比较深度时，先分清横轴是 unit 还是 parameter。** 两者正相关，但不是同一个量。本课后续主要用 neuron / unit 的数目描述规模。

---

## 公式与数字核对 / 口播勘误

1. **课程标题。** 投影片标题是 **Theory I: Why Deep Structure?**。开场口播的意思是：为什么要用 deep structure，相较于 shallow structure，deep 到底好在哪里。转写里出现的“深度学习是不是过于了呀”是语音识别错误，不能当作老师原话。

2. **目标函数。** 投影片写的是

$$
f(x)=2\bigl(2\cos^2(x)-1\bigr)^2-1.
$$

口播与此一致，大意是“两倍的 cosine 平方 $x$ 减一，再平方，再减一”。

3. **复习图上的权重。** 左边网络：上方神经元接收 $x_1$ 的权重 $1$、$x_2$ 的权重 $-2$；下方神经元接收 $x_1$ 的权重 $-1$、$x_2$ 的权重 $1$。右边网络：上方神经元接收 $x_1$ 的权重 $3$、$x_2$ 的权重 $-1$；下方神经元接收 $x_1$ 的权重 $-1$、$x_2$ 的权重 $1$。

4. **投影片笔误 generation。** 原文是 “We do not discuss optimization and generation today.” 老师明确说写错了，想写的是 **generalization**。

5. **shallow 的定义。** 本讲中 shallow network 指**只有一个 hidden layer** 的网络，activation 为 ReLU，输出为 linear。

6. **Lipschitz 定义。**

$$
\bigl\|f(x_1)-f(x_2)\bigr\| \le L \bigl\|x_1-x_2\bigr\|.
$$

$L=1$ 为 1-Lipschitz。绿色较平缓的直线是 1-Lipschitz；蓝色剧烈起伏的曲线不一定是。

7. **逼近的定义。**

$$
\exists f\in N(K),\qquad \max_{0\le x\le 1}\bigl|f(x)-f^*(x)\bigr|\le \varepsilon.
$$

$K$ 是浅层网络的 neuron 数，$N(K)$ 是它定义的函数空间。

8. **最大误差推出 $L_2$ 误差。** 投影片为

$$
\max_{0\le x\le 1}\bigl|f(x)-f^*(x)\bigr|\le \varepsilon
\Longrightarrow
\sqrt{\int_0^1\bigl|f(x)-f^*(x)\bigr|^2\,dx}\le \varepsilon.
$$

口播把 $L_2$ 说成 L to norm、欧氏距离，并把积分后的量口语地说成面积。严格对应的是投影片上的 $L_2$ 公式：先对误差平方积分，再开根号。因为积分区间长度是 $1$，最大误差不超过 $\varepsilon$ 时，这个 $L_2$ 量也不超过 $\varepsilon$。

9. **两个 $L$ 不要混。** 小写 $l$ 是相邻采样点的水平距离；大写 $L$ 是 Lipschitz 常数。误差上界是

$$
\text{error}\le l\times L.
$$

再要求 $l\times L\le \varepsilon$，得到

$$
l\le \frac{\varepsilon}{L}.
$$

10. **段数。** 区间 $[0,1]$ 长度为 $1$，每段宽度 $\varepsilon/L$，段数为

$$
\frac{L}{\varepsilon}.
$$

若 $L/\varepsilon$ 不是整数，实际段数应向上取整；课堂上按 $L/\varepsilon$ 来数。

11. **山坡例子的高度。** 投影片把坡顶标成 $2$，转折点是 $1/3$ 和 $2/3$，参数是输入权重 $9$、bias $-3$ 与 $-6$、输出权重 $1$ 与 $-1$、输出 bias $0$。按这些参数，

$$
\operatorname{ReLU}\!\left(9\cdot\frac23-3\right)=3,
$$

且 $x\ge 2/3$ 后

$$
\operatorname{ReLU}(9x-3)-\operatorname{ReLU}(9x-6)=3.
$$

老师当场核对后说，图上的 $2$ 应改成 **$3$**。笔记以更正后的高度 $3$ 为准。

12. **neuron 数。** 每段 $2$ 个 ReLU，共

$$
2\times\frac{L}{\varepsilon}=\frac{2L}{\varepsilon}
$$

个 ReLU neuron。输出 bias 用来产生水平线 $y_0$，不计入这 $2L/\varepsilon$ 个 ReLU。

13. **层数。** 构造中出现的 $y_1$、$y_2$ 只是把成对的 ReLU 先加起来的记号，**没有增加 hidden layer**。网络仍是一个 hidden layer 加一个 output layer。

14. **图片来源链接。** 比较图下方可见 https://www.aaai.org/ocs/index.php/AAAI/AAAI17/paper/viewPaper/ ，最后的编号被 “Created with EverCam” 水印遮住，这里不补写看不清的数字。
