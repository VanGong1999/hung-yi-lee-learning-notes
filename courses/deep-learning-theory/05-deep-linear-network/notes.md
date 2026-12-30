# 李宏毅《Deep Learning Theory》第 05 讲：2-2 Deep Linear Network

- 视频：https://www.youtube.com/watch?v=0O6nYRC7GeY
- 时长：31:29
- 主题：**深度线性网络（Deep Linear Network）的 loss 曲面**：为什么它不是 convex，为什么**所有 local minima 都是 global minima**，以及为什么**更深的线性网络会出现“坏的鞍点”**，让训练卡在原点附近。

> 本讲承接上一讲“梯度为零时会发生什么”。上一讲讨论的是一般情形下 critical point 的分类；这一讲先拿一个可以精确分析的特例——**线性网络**——来看 loss 曲面到底长什么样，为后面讨论真正的非线性深度网络做铺垫。

---

## 目录

1. 从一个最简单的深度线性网络说起
2. 课堂提问：这个 loss 是 convex 的吗？
3. 对照：只有一个参数的线性模型是 convex 的
4. 把 loss 曲面画出来：非凸，但没有差劲的局部极小值
5. 用梯度和 Hessian 分析两个 neuron 的情形
6. 两个 neuron 的鞍点很容易逃出去
7. 三个 neuron（两个 hidden layer）：出现 Hessian 为零的“坏鞍点”
8. 十个 hidden layer：原点附近是一片平坦的“黑洞”
9. Keras 演示：初始化位置决定能不能训练起来
10. 一般的深度线性网络：定理、条件与坏鞍点
11. 文献脉络：从 Kawaguchi 2016 到非线性网络
12. 核心直觉与工程经验
13. 公式与数字核对 / 口播勘误

---

## 1. 从一个最简单的深度线性网络说起（00:00–01:20）

上一讲讲的是 **general 的情形**。在真正讨论 deep learning 之前，老师先分析 **deep linear network**，看它长什么样、它的 loss function 长什么样。

设定一个**非常非常简单**的深度线性网络：

- 网络只有 **两个 neuron**；
- **输入只有一维**，记作 $x$；
- **每一个 neuron 都没有非线性激活函数**，每个 neuron 的 activation function 都是 **linear** 的；
- 每个 neuron 只有一个 weight，分别是 $w_1$ 和 $w_2$；
- 把 $x$ 代进去，网络只输出一个值 $y$。

因此

$$
y = x\, w_1\, w_2 .
$$

训练数据：老师假设 **training data 只有一笔**。当输入 $x = 1$ 时，希望网络的输出 $y$ 和目标 $\hat{y} = 1$ **越接近越好**。

![两个 neuron 的深度线性网络，输入 x 等于 1，目标输出为 1](slides/slide_01.webp)

因为只有两个 weight，可以把 loss 画在一个**二维平面**上：一维是 $w_1$ 的变化，另一维是 $w_2$ 的变化，图上用等高线表示 loss $L$。

---

## 2. 课堂提问：这个 loss 是 convex 的吗？（01:52–02:30）

老师请大家猜：**现在这个 loss function 是不是 convex 的？**

- 觉得是 convex 的同学举手：有一些同学觉得是。
- 觉得不是 convex 的同学举手：也有一些同学。

也就是说，**有人觉得是 convex，有人觉得不是**。老师于是给出一个提示。

---

## 3. 对照：只有一个参数的线性模型是 convex 的（02:32–04:18）

考虑一个更简单的网络：

- 只有 **一个 neuron**，只有一个参数 $w$；
- 输入 $x$，输出 $y = wx$。

这个网络是一个 linear function，**和 linear regression 一模一样**（机器学习课第一堂课讲的 linear regression）。同样令输入为 1，希望输出和 1 越接近越好。

如果横轴是 $w$，纵轴是 loss：

- 当 $w = 1$ 时，loss 为 **0**；
- 当 $w$ 偏离 1 越来越多，loss 逐渐上升；
- 这是一条**二次曲线**，**它是 convex 的**。

写成公式就是

$$
L(w) = (1 - w)^2 ,
$$

这是关于 $w$ 的凸二次函数。

老师接着问：两个参数的 loss（$w_1, w_2$ 的函数）和只有一个 $w$ 的函数有什么不同？**其实没什么不同，只是把这个 $w$ 拆成 $w_1$ 乘上 $w_2$ 而已。**

再问一次：这样讲完以后，你觉得它是 convex 的 function 吗？

- 觉得是 convex 的同学举手：**没有人举手**。
- 觉得不是 convex 的同学举手：还是有一些同学觉得它不是 convex。

---

## 4. 把 loss 曲面画出来：非凸，但没有差劲的局部极小值（04:22–06:56）

老师把图实际画出来。这张图不是老师自己画的，而是截自 **Ian J. Goodfellow** 的论文（画面右下角标注 https://arxiv.org/abs/1412.6544）。

结论：**它不是 convex 的。**

- 颜色代表 loss 的值，**越偏蓝，loss 越小**。
- 同样是 linear 的 function：**只有一个 weight 时，loss 是 convex 的；有两个 weight 时，loss 对 weight 来说就不是 convex 了。**
- **很多人听到 linear function，就觉得它的 loss 是 convex 的。不是这样。** 只有单层、单个线性参数那种情形才是 convex 的。这个网络本身是 linear function，**但它的 loss 已经不是 convex 的了**。

![两个参数深度线性网络的 loss 曲面，绿色曲线为 global minima，红色点为原点鞍点，粉色线段说明非凸](slides/slide_02.webp)

图上的关键信息：

| 图中元素 | 含义 |
|---|---|
| 颜色 | loss 大小，越蓝 loss 越小，越红 loss 越大（色条约 0 到 4.5） |
| 两个深蓝色区域 | loss 最低的地方，最低值可以是 **0** |
| 绿色曲线 | **global minima 的 manifold**，把所有 global minima 连起来 |
| 红色点 | **saddle point**，位于 $(0,0)$ |
| 黑色小箭头 | **gradient** 的方向 |
| 蓝色轨迹 | 从某个起始点出发，gradient descent 的路径 |
| 粉色线段 | 连接曲面上两点的弦，用来说明函数**不是 convex** |

具体解释：

- $w_1 = 1,\ w_2 = 1$ 时 loss 就是 0。当然还有其他组合，只要 $w_1 w_2 = 1$，loss 都是 0，这些点**连成一条曲线**（双曲线 $w_1 w_2 = 1$ 的两支，分别在第一、第三象限）。
- 顺着黑色箭头表示的 gradient 方向走，会走到一个 local minima；**不过这个 local minima 也是 global minima**，因为它是整个 function 里最小的地方。
- 在 $(0,0)$ 有一个 saddle point：**gradient 是 0，但它既不是 local minima，也不是 local maxima**。从某个方向走 loss 会增加，从另一个方向走 loss 会变小。
- 蓝色线表示从某个起始点出发，gradient descent 一路走进 global minima。
- 粉色线说明它不是 convex：把两边连起来时，**曲面上的值比这条连线的值还要大**（凸函数要求弦在函数图像上方；这里弦落到了曲面下方，所以非凸）。

---

## 5. 用梯度和 Hessian 分析两个 neuron 的情形（06:56–11:44）

如果参数很多、没办法硬画出来，就要靠计算分析。

loss 为

$$
L = (\hat{y} - w_1 w_2 x)^2 .
$$

代入 $\hat{y} = 1$、$x = 1$，得到

$$
L = (1 - w_1 w_2)^2 .
$$

分别对 $w_1$、$w_2$ 求偏导：

$$
\frac{\partial L}{\partial w_1} = 2(1 - w_1 w_2)(-w_2),
\qquad
\frac{\partial L}{\partial w_2} = 2(1 - w_1 w_2)(-w_1).
$$

![两个 neuron 情形的 loss 与对 w1、w2 的一阶偏导](slides/slide_03.webp)

老师提到右上角本来有一个小图，但在这个屏幕上没有显示出来。

### 5.1 critical point 的两种可能

**critical point** 就是 gradient 为 0 的点。有两个可能：

1. **$w_1 w_2 = 1$**：此时 $(1 - w_1 w_2) = 0$，两个偏导都为 0。这个 critical point 是 local minima 吗？**不需要再判断，因为 $w_1 w_2 = 1$ 时 loss 为 0，它就是 global minima。**
2. **$w_1 = 0,\ w_2 = 0$**：在原点，后面的因子 $(-w_2)$、$(-w_1)$ 为 0，所以也是 critical point。

### 5.2 二阶偏导与 Hessian

二阶偏导（课件写法）：

$$
\frac{\partial^2 L}{\partial w_1^2} = 2(-w_2)(-w_2) = 2 w_2^2,
\qquad
\frac{\partial^2 L}{\partial w_1 \partial w_2} = -2 + 4 w_1 w_2,
$$

$$
\frac{\partial^2 L}{\partial w_2 \partial w_1} = -2 + 4 w_1 w_2,
\qquad
\frac{\partial^2 L}{\partial w_2^2} = 2(-w_1)(-w_1) = 2 w_1^2 .
$$

![两个 neuron 情形的一阶偏导与四个二阶偏导](slides/slide_04.webp)

把 $w_1 = w_2 = 0$ 代入，原点处的 Hessian 为

$$
H =
\begin{bmatrix}
0 & -2 \\
-2 & 0
\end{bmatrix}.
$$

老师中途自问“我这边有没有算错啊”，检查后认为应该没有。

### 5.3 用特征向量和特征值判断

要判断这个 Hessian 对应 saddle point、local minima 还是 local maximum，就看它的 eigenvector 和 eigenvalue。老师说可以自己回去翻线性代数课本，他心算后认为特征向量是

$$
(1, 1), \qquad (1, -1).
$$

验证：

$$
H\begin{bmatrix}1\\1\end{bmatrix}
=
\begin{bmatrix}-2\\-2\end{bmatrix}
= -2\begin{bmatrix}1\\1\end{bmatrix}
\quad\Rightarrow\quad \lambda_1 = -2,
$$

$$
H\begin{bmatrix}1\\-1\end{bmatrix}
=
\begin{bmatrix}2\\-2\end{bmatrix}
= 2\begin{bmatrix}1\\-1\end{bmatrix}
\quad\Rightarrow\quad \lambda_2 = 2.
$$

**既有正的 eigenvalue，又有负的 eigenvalue，所以原点是一个 saddle point。**

- 从原点往 $(1,1)$ 方向走，loss 会**减少**（对应 $\lambda_1 = -2$）；
- 往 $(1,-1)$ 方向走，loss 会**增加**（对应 $\lambda_2 = 2$）。

这和 loss 曲面图上看到的一模一样。

---

## 6. 两个 neuron 的鞍点很容易逃出去（11:44–12:54）

做 gradient descent 时，最后可能停在 saddle point，也可能停在 local minima。

- 停在 local minima 没有问题，因为这里的 **local minima 就是 global minima**。
- 停在 saddle point 就有问题：saddle point 不是我们要的，它不是 global minima，**它的 loss 很大，不是最小的**（原点处 $L = (1-0)^2 = 1$）。

但是在这个问题里，**不太需要害怕 saddle point**，因为它**非常容易被逃出去**：

1. **很难走到 saddle point。** 从任意一点出发，要正好初始在某条特定的对角线上，顺着 gradient 走，才能走到 saddle point。只要稍微偏一点，就会错过 saddle point，走到 global minima 去。所以这个 case 里其实不太容易卡在 saddle point。
2. **就算不幸卡在 saddle point 也没关系。** 可以计算 Hessian，Hessian 会告诉你**往哪个方向走可以让 loss 下降**（负特征值对应的方向），于是就能逃出 saddle point，往 loss 比较小的地方走。

![右上角小图显示鞍点，并标注卡在鞍点的概率几乎为零、容易逃出](slides/slide_05.webp)

课件右上角的小图写着：**“The probability of stuck as saddle point is almost zero.”** 以及 **“Easy to escape”**。

---

## 7. 三个 neuron（两个 hidden layer）：出现 Hessian 为零的“坏鞍点”（12:54–18:50）

更复杂的情形：三个 neuron，也就是 **两个 hidden layer**。

$$
L = (1 - w_1 w_2 w_3)^2 .
$$

有三个参数，不太好画图，所以用 gradient 和 Hessian 来分析。

分别对 $w_1, w_2, w_3$ 做偏微分：

$$
\frac{\partial L}{\partial w_1} = 2(1 - w_1 w_2 w_3)(-w_2 w_3),
$$

$$
\frac{\partial L}{\partial w_2} = 2(1 - w_1 w_2 w_3)(-w_1 w_3),
$$

$$
\frac{\partial L}{\partial w_3} = 2(1 - w_1 w_2 w_3)(-w_1 w_2).
$$

光知道 critical point 还不够，至少要算出 Hessian，才能知道这个 critical point 的性质。Hessian 理论上是 $3 \times 3$、共 9 个值，有点麻烦，课件只举了两个例子：

$$
\frac{\partial^2 L}{\partial w_1^2} = 2(-w_2 w_3)^2,
$$

$$
\frac{\partial^2 L}{\partial w_2 \partial w_1} = -2 w_3 + 4 w_1 w_2 (w_3)^2 .
$$

其余的值可以轻易类推。

![两个 hidden layer 情形的 loss、三个一阶偏导和两个二阶偏导示例](slides/slide_06.webp)

### 7.1 哪些地方是 critical point

1. **$w_1 w_2 w_3 = 1$**：三个偏微分的第一项 $(1 - w_1 w_2 w_3)$ 都是 0，所以 gradient 为 0。
2. **$w_1 = w_2 = w_3 = 0$**：在原点，后面的因子都是 0，也是 critical point。
3. **只要三个 weight 里面有两个是 0**，不一定要三个都是 0。例如 $w_1 = w_2 = 0$（$w_3$ 可以是任意值 $k$），就能让三个偏导都为 0，成为 critical point。同理 $w_1 = w_3 = 0$ 或 $w_2 = w_3 = 0$ 也一样。

### 7.2 情形一：$w_1 w_2 w_3 = 1$，global minima

还没算 Hessian，怎么知道它是 global minima？一般情况下确实要先算 Hessian，看 eigenvalue 是不是都是正的，才能判断是不是 local minima。但这个 case 比较特殊：**loss 的最小值就是 0**，而 $w_1 w_2 w_3 = 1$ 正好让 loss 为 0，所以它已经是 global minima，没有别的可能，不用再分析。

### 7.3 情形二：原点 $w_1 = w_2 = w_3 = 0$，Hessian 是零矩阵

在原点，Hessian 是一个 **zero matrix**：

$$
H =
\begin{bmatrix}
0 & 0 & 0 \\
0 & 0 & 0 \\
0 & 0 & 0
\end{bmatrix}.
$$

![原点处 Hessian 为零矩阵，并标出 w1 等于 w2 等于 0、w3 等于 k 的情形](slides/slide_07.webp)

**Hessian 是 zero matrix 是一件很可怕的事情**：它的 eigenvalue 都是 0。如果只考虑 Hessian 这一项、不考虑更高次的项，Hessian 告诉我们：在原点，**不管往哪个方向走，loss 的二阶变化都是 0**。

所以如果走到这里，就逃不出去了。就算算了 Hessian，也**不知道哪个方向可以让 loss 变小**，除非真的挪动一下数值去试试看。光算 gradient、光算 Hessian，都逃不出这个地方，因为 Hessian 说不管往哪个方向走，值都**不增不减**。这是一个**可怕的 critical point**。

凭直觉可以知道它是一个 **saddle point**：从原点往旁边走，有些方向让 loss 增加，有些方向让 loss 减小。**但从 Hessian 看不出来**，Hessian 只告诉我们这里像一个**黑洞**，陷进去以后就出不来了。

为什么直觉上它是鞍点：若三个 weight 同号且都很小，乘积为正，loss 会小于 1；若乘积为负，loss 会大于 1。二阶信息全部消失，要靠更高阶的项才能看出升降。

### 7.4 情形三：$w_1 = w_2 = 0,\ w_3 = k$

课件给出的 Hessian 为

$$
H =
\begin{bmatrix}
0 & -2 & 0 \\
-2 & 0 & 0 \\
0 & 0 & 0
\end{bmatrix}.
$$

实际计算它的 eigenvalue，会发现：**一个 positive eigenvalue，一个 negative eigenvalue，一个 zero eigenvalue。**

虽然有 zero eigenvalue，但另外两个 eigenvalue 正好一正一负，所以往某个方向走 loss 会增加，往某个方向走会减少。往 zero eigenvalue 的方向走，不知道是增加还是减少，不过没关系，**反正有增有减，所以它一定是 saddle point。**

![两个 hidden layer 的结论页：所有 minima 都是 global，有些 critical point 是坏的](slides/slide_08.webp)

### 7.5 这个例子告诉我们什么

- **所有的 minima 都是 global minima。** 其他的 critical point 都不是 local minima。**只要你是一个 local minima，那你就是一个 global minima。**
- 另外，**有一些 critical point 是很差的 critical point**，陷进去以后就跑不出来了。
- 所谓“差的 critical point”，就是**在那个 critical point 算 eigenvalue，没有任何 eigenvalue 是负的**。这样你就不知道哪个方向可以让 loss 减少，也就走不出去了。

---

## 8. 十个 hidden layer：原点附近是一片平坦的“黑洞”（18:50–20:13）

如果是十个 hidden layer，也可以自己分析，不会太难，老师就不再分析，而是用图来展示。

参数个数：

- 两个 hidden layer 有 **三个参数**；
- 十个 hidden layer：老师口播说“十个 hidden layer 就有十个参数”，随后又说“所以十个 hidden layer 有十一个参数”。按前面的计数方式（每个 neuron 一个参数，hidden layer 数加输出层），**十个 hidden layer 对应十一个参数**。

做法：在这个高维参数空间里取两个点 $\theta^1$ 和 $\theta^2$，它们正好在**原点的两边**，把它们连起来，再计算这个区间之内 loss 的变化。

![十个 hidden layer 时，穿过原点的两条一维切片上的 loss 曲线](slides/slide_09.webp)

- 取某两个点，loss 的变化可能像左图：从高处下降后进入一段很长的平台，再下降。
- 再取某两个点，loss 的变化可能像右图：两端 loss 为 0，中间是一段接近 1 的平台，平台上标着红色的点。
- 原点附近两边高处的 loss 是一样的，都是 **1**。
- 原点附近有一个 critical point，它是 **saddle point**，但**如果光看 Hessian，你不知道它是不是 saddle point**，因为算出来的 **Hessian 都是 0**。
- 原点附近**非常的平**。如果走到原点附近，就再也逃不出来，**就像被吸入黑洞里面**。

老师说，这就是开学学期初 demo 的那个状况。

---

## 9. Keras 演示：初始化位置决定能不能训练起来（20:13–25:45）

### 9.1 两个 neuron，权重全部初始化为 0

现在看一个非常简单的、只有两个 neuron 的 linear network。training data 和前面一样：**input 是 1，output 的 target 也是 1**。

代码要点（Keras，文件 Simple.py）：

- x_train = np.array([[1]])，y_train = np.array([[1]])；
- 第一个 Dense：input_dim=1，output_dim=1，**use_bias=False**，所以这个 neuron 只有一个参数，就是 weight，没有 bias；
- 激活函数 Activation('linear')；
- 用 for 循环再加第二个 neuron，同样 output_dim=1、没有 bias、linear 激活；
- 循环写成 for i in range(1)，加上第一层，一共 **两个 neuron**。

这种 network 本来可以轻易 train 起来，但老师**故意**把所有 weight 都 initialize 成 **0**：用 RandomNormal 做初始化，并把 **standard deviation 设成 0**（stddev=0.00），这样初始化的参数就会自动被设为 0。

![两个 neuron 的 Keras 代码，RandomNormal 的 stddev 设为 0.00，循环 range(1)](slides/slide_10.webp)

两个 neuron 的 linear network 在原点有一个 saddle point。如果 initialize 在原点，**train 的 loss 就完全降不下去**。**就算用 Adam 加 momentum 也没有用**，因为一开始 gradient 就是 0，初始在 saddle point 上，就没有办法再 train 下去。

![训练日志，loss 一直保持 1.0000，没有下降](slides/slide_11.webp)

画面中 loss 始终是 **1.0000**，与原点处 $L=(1-0)^2=1$ 一致。

### 9.2 两个 neuron，标准差非常小：可以训练

但是，初始正好在 saddle point 这件事**并没有那么容易发生**。只要在 initialization 时给 standard deviation 一个**非常非常小**的值，初始化的点就在原点附近、但**离原点有一点点距离**，network 就不会被卡在那个 saddle point。

老师把 stddev 改成一个非常小的值，并说“这样够小了吧”。

![两个 neuron，RandomNormal 的 stddev 改成非常小的值](slides/slide_12.webp)

实际训练后，**loss 可以轻易地降为 0**。

![训练日志，loss 已经降到 0.0000e+00](slides/slide_13.webp)

结论：**参数初始化正好在原点时没办法 train；只要离原点稍微偏离一点，就可以 train 了。**

### 9.3 三个 neuron，同样的小标准差：训练不起来

把 network 稍微加深，变成 **三个 neuron**（代码中 for i in range(2)，加上第一层共三个）。

![三个 neuron 的代码，for i in range(2)，stddev 为非常小的值](slides/slide_14.webp)

同样的 initialization，**三个 neuron 就 train 不起来了**。

原因：有三个 neuron 时，原点的 saddle point 变成一个“高阶”的鞍点，它的 **Hessian 是 zero matrix**。也就是说，原点附近的 error surface **非常平坦**，像一望无际的大地，平坦得跟镜面一样，**完全没有任何 curvature**。所以如果 initialize 在原点附近、在这个非常平的 saddle point 附近，就**很难逃出那一个区域**。

![训练到 10000 个 epoch 结束，loss 仍为 1.0000](slides/slide_15.webp)

### 9.4 十个 neuron，很小的标准差：同样降不下去

再把 network 加深，**总共十个 neuron**（代码 for i in range(10)，再加第一层，共 11 个线性层；老师这里说“十个 neuron”）。

![十个附加层的代码，for i in range(10)，stddev 很小](slides/slide_16.webp)

就算用正常的 initialization，其实也逃不出去。因为 network 非常深时，原点附近会产生一个**非常非常平的区域**；如果 initialize 在这个区域附近，就没有办法逃脱。

训练一万个 epoch，**loss 完全没有办法降下去**，仍然停在 1.0000。

### 9.5 十个 neuron，把标准差调大：loss 降到 0

怎么办？既然知道原点附近有一个非常平的区域，就要**避免 initialization 在原点附近**，**尽量离原点足够远**，不要 initialize 在那个非常平的地方。离得远一点，其实就可以顺利 train 起来。

老师把 standard deviation **故意设得大一点**，改成 **stddev=0.01**。

![把 stddev 改为 0.01，for i in range(10)](slides/slide_17.webp)

结果：**虽然 network 非常深，loss 也轻易地下降到 0 了。**

![训练日志，loss 为 0.0000e+00](slides/slide_18.webp)

---

## 10. 一般的深度线性网络：定理、条件与坏鞍点（25:45–28:58）

接下来老师说明现在可以证明出来的一般结论，细节放在后面的 reference 里。

### 10.1 一般设定

前面举的是 linear network 的一个非常 special 的 case。一般情形：

- 输入是一个 **vector** $x$；
- $x$ 乘以矩阵 $W^1$，再乘以矩阵 $W^2$，……，再乘以矩阵 $W^K$，得到 $y$；
- 希望 $y$ 和 $\hat{y}$ 越接近越好。

$$
y = W^K W^{K-1} \cdots W^2 W^1 x,
\qquad
L = \sum_{n=1}^{N} \left(x^n - \hat{y}^n\right)^2 .
$$

![一般深度线性网络的结构、输出公式、平方损失和 hidden layer 宽度条件](slides/slide_19.webp)

注意：课件 loss 公式里写的是 $(x^n - \hat{y}^n)^2$，按上下文这里的 $x^n$ 应理解为第 $n$ 笔数据经过网络后的输出；更规范的写法是

$$
L = \sum_{n=1}^{N} \left\| y^n - \hat{y}^n \right\|^2 .
$$

### 10.2 定理：所有 local minima 都是 global minima

可以证明：**只要满足一些非常宽松的条件**，这个 linear network **不管叠几层，所有 local minima 都是 global minima**。这和前面两个 hidden layer 的例子分析出来的结论一样：找到一个 critical point，如果它是 local minima，那它就一定是 global minima。

### 10.3 条件：hidden layer 足够宽

不同 paper 证明时需要的条件不太一样。老师找到的一个**最宽松的条件**是：

> **所有 hidden layer 的 size 要大于等于 input dimension 和 output dimension。**

例如 input dimension 是 5 维，output dimension 是 5 维，那么**中间每一个 hidden layer 的输出都要至少 5 维**。课件写作：

$$
\text{Hidden layer size} \ge \text{input dim},\ \text{output dim}.
$$

为什么需要这个限制？证明里会用到：**loss 最小是 0**，所以需要这个 linear network 的 **global minima 的 loss 是 0**。证明的思路是：

1. 找到一个 critical point，发现它是 local minima；
2. 如果说它是 local minima，它的 loss 一定是 0；
3. 因为 loss 为 0 已经是最小值，所以它一定是 global minima。

因此需要加上这个宽度条件，**确保 global minima 的 loss 是 0**，也就是网络有能力精确表示最优的线性映射。

### 10.4 坏的鞍点与深度的关系

另一个发现：**当 network 的深度足够大时，就会产生前面讲的不好的 saddle point。**

所谓不好的 saddle point：

- 它是一个 saddle point；
- 但它**没有任何 negative 的 eigenvalue**；
- 所以**不知道往哪个方向走可以让 loss 下降**。

![绿色标注：超过两个 hidden layer 可能产生没有负特征值的鞍点](slides/slide_20.webp)

课件绿色框写的是：**“More than two hidden layers can produce saddle point without negative eigenvalues.”**

老师的讲解：

- 这件事在 network 只有 **一个 hidden layer** 时不会发生，**两层以上就会发生**。
- 课上没有直接证明，只是举例子：只有两个 neuron，也就是 **一个 hidden layer** 时，没有差的 saddle point；多加一个 neuron，有 **两个 hidden layer**、三个 neuron 时，就有差的 saddle point。
- 这不只是这几个 neuron 的特例，**更 general 的 case 也是这样**。详情可以自己去看 paper。

---

## 11. 文献脉络：从 Kawaguchi 2016 到非线性网络（28:58–31:29）

![参考文献列表](slides/slide_21.webp)

课件列出的参考文献：

1. **Kenji Kawaguchi, Deep Learning without Poor Local Minima, NIPS, 2016**
2. Haihao Lu, Kenji Kawaguchi, Depth Creates No Bad Local Minima, arXiv, 2017
3. Thomas Laurent, James von Brecht, Deep linear neural networks with arbitrary loss: All local minima are global, arXiv, 2017
4. Maher Nouiehed, Meisam Razaviyayn, Learning Deep Models: Critical Points and Local Openness, arXiv, 2018

老师的说明：

- 最早的完整证明应该来自 **NIPS 2016** 的 *Deep Learning without Poor Local Minima*。
- 2016 离现在并没有太久，但 deep learning 领域的时间流动比较快，所以 2016 已经觉得是很久以前。
- 第一次有这样的证明时，大家都很惊讶：**deep linear network 虽然是 non-convex 的，但是它没有（差劲的）local minima**，很神奇。
- deep linear network 没有（坏的）local minima 这件事，好像在 **80 年代或 90 年代**就有人提出这样的假说，但没有证明。这篇 paper 提到过去有人提出假说但没证，然后帮它证了一下。
- 后来有很多其他 paper。例如一篇 **2018** 的 paper 投到 ICLR 被 reject，reject 的意见大意是：只证 linear network，实在太 linear 了，没什么意思。
- **过去可以上 NIPS 2016 的 oral，差不多的东西现在已经会被 reject。** 大家觉得 linear 的东西已经分析得差不多了，接下来是更 general 的 case。
- linear network 简单来说没有什么用，真正处理问题时需要的是 **nonlinear 的 network**。问题是：nonlinear 的 network 的 loss 曲面到底长什么样子？
- *Deep Learning without Poor Local Minima* 也试着证明 nonlinear 的 deep network，但方式非常怪异。只看它的 introduction，会以为所有 deep network，不管 linear 还是 nonlinear，通通没有 local minima。仔细看会发现，**它真正证的是 linear network**。对于 nonlinear network，它用两个非常奇怪的假设，声称根据这两个 assumption，“linear network = nonlinear network”，而**那两个 assumption 完全不合理**。老师不打算讲这两个 assumption。
- 很多人试图证明一般的 deep network 没有 poor local minima、只有 global minima，但发现非常困难。那么何不反过来……（视频在这里结束，下一讲继续。）

---

## 12. 核心直觉与工程经验

1. **网络是线性的，不代表 loss 对参数是凸的。** 单参数线性模型 $L=(1-w)^2$ 是凸二次函数；把 $w$ 拆成 $w_1 w_2$ 之后，loss 对参数就变成非凸。深度带来的是参数之间的乘积耦合。
2. **非凸不等于有差劲的局部极小值。** 深度线性网络的 loss 非凸，但在宽度足够等宽松条件下，**所有 local minima 都是 global minima**。优化的困难不一定来自“坏的局部极小值”。
3. **真正麻烦的是鞍点，尤其是没有负特征值的鞍点。** 两个 neuron（一个 hidden layer）时，原点鞍点的 Hessian 有一正一负特征值，负方向给出下降方向，容易逃出；三个及以上 neuron（两个及以上 hidden layer）时，原点附近 Hessian 为零，二阶信息看不出下降方向，曲面非常平坦，像黑洞。
4. **判断 critical point 的工具链**：先用 gradient 找 critical point；若该点 loss 已经是 0，直接判定为 global minima；否则用 Hessian 的特征值判断：全正为 local minima，全负为 local maximum，有正有负为 saddle point；**全部为 0 时二阶判别失效**，需要更高阶信息或直接扰动观察。
5. **初始化不要全设为 0。** 全零初始化正好落在对称的鞍点上，gradient 为 0，Adam、momentum 也救不了。随机初始化只要稍微偏离原点，浅层线性网络就能训练。
6. **初始化的尺度要随深度调整。** 浅层网络用极小的随机初始化也能离开鞍点；很深的线性网络在原点附近有很大一片平坦区域，初始化标准差太小会一直卡在 loss = 1，把标准差调大（演示中为 0.01）后 loss 可以降到 0。这与实际中“初始化方差要匹配层宽和深度”的经验一致。
7. **训练卡住时先看 loss 是否停在初始值。** 演示里卡住的 loss 一直是 1.0000，等于“输出恒为 0”时的平方误差，提示参数可能仍在原点附近的平坦区。
8. **线性网络的结论不能直接搬到非线性网络。** Kawaguchi 2016 真正严格证明的是线性网络；它对非线性网络使用的假设并不合理。非线性深度网络是否没有 poor local minima，是后续课程要讨论的问题。

---

## 13. 公式与数字核对 / 口播勘误

1. **Hessian 的称呼**：字幕多次把 Hessian 识别成“hashing”，应为 **Hessian（海森矩阵）**。
2. **两个 neuron 的梯度和 Hessian**：课件公式
   $$
   \frac{\partial L}{\partial w_1}=2(1-w_1w_2)(-w_2),\quad
   \frac{\partial L}{\partial w_2}=2(1-w_1w_2)(-w_1)
   $$
   以及原点 Hessian $\begin{bmatrix}0&-2\\-2&0\end{bmatrix}$、特征值 $-2$（方向 $(1,1)$）和 $2$（方向 $(1,-1)$），均核对无误。
3. **$w_1=w_2=0,\ w_3=k$ 的 Hessian**：课件写成
   $$
   H=\begin{bmatrix}0&-2&0\\-2&0&0\\0&0&0\end{bmatrix}.
   $$
   由课件自己给出的 $\frac{\partial^2 L}{\partial w_2\partial w_1}=-2w_3+4w_1w_2(w_3)^2$，在该点应为 $-2k$，即
   $$
   H=\begin{bmatrix}0&-2k&0\\-2k&0&0\\0&0&0\end{bmatrix}.
   $$
   课件相当于取了 $k=1$（或省略了 $k$）。只要 $k\neq 0$，特征值是 $2k$、$-2k$、$0$，仍然一正一负，**鞍点的结论不变**；若 $k=0$ 则退化为原点，Hessian 为零矩阵。
4. **参数个数**：18:53–19:12 口播先说“十个 hidden layer 就有十个参数”，接着说“两个 hidden layer 有三个参数，所以十个 hidden layer 有十一个参数”。按标量链式网络的计数，**十个 hidden layer 有十一个参数**，前一句是口误。
5. **“所以他一定是 local minima”**：27:46 口播“因为 local minima 的 loss 是 0，所以他一定是 local minima”，结合上下文应为“所以他一定是 **global minima**”。
6. **坏鞍点出现的深度**：课件写 “More than two hidden layers can produce saddle point without negative eigenvalues.”；口播 28:02 说“深度大过两个 hidden layer”，但 28:26–28:44 又明确说“hidden layer 一层的时候不会发生，两层以上就会发生”，并指出两个 hidden layer（三个 neuron）的例子已经有坏鞍点。**以例子和后一句为准：一个 hidden layer 没有这种坏鞍点，两个及以上 hidden layer 会出现。** 课件的 “More than two hidden layers” 与此不一致。
7. **“十个 neuron”**：24:08 口播“我们现在总共有十个 neuron”，代码是先加一层，再 for i in range(10) 加十层，共 11 个线性层。若按代码，实际是 11 个 neuron；不影响“很深的线性网络”这一结论。
8. **一般情形的 loss 记号**：课件写 $L=\sum_{n=1}^{N}(x^n-\hat{y}^n)^2$。左边输出记为 $y$，这里的 $x^n$ 应理解为第 $n$ 笔的网络输出，规范写法为 $\sum_{n=1}^{N}\|y^n-\hat{y}^n\|^2$。
9. **演示数字**：全零初始化以及小标准差下的三 neuron、深网络训练，loss 停在 **1.0000**；两个 neuron 的极小标准差初始化、以及深网络 stddev=0.01 的初始化，loss 降到 **0.0000e+00**；训练轮数为 **10000** epoch。
10. **会议名称**：口播“submit 到 ICL”应为 **ICLR**。
11. **论文链接**：loss 曲面图右下角为 https://arxiv.org/abs/1412.6544（Goodfellow 等人关于定性刻画神经网络 loss 曲面的工作）。
