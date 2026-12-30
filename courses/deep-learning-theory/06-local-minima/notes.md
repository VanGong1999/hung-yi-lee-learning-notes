# 李宏毅《Deep Learning Theory》第 06 讲：Deep Learning Theory 2-3: Does Deep Network have Local Minima?

- 视频：https://www.youtube.com/watch?v=NmelPQkUark
- 时长：17:40
- 讲者：李宏毅（Hung-yi Lee）
- 本讲主题：投影片标题是 **Non-linear Deep Network — Dose it have local minima?**。上一讲讨论的是 deep linear network；这一讲转向**一般的、非线性的 deep network**，回答它**到底有没有 local minima（局部极小值）**。结论是：**有**。老师用文献中的实验、一个可以直接验证的反例，以及 ReLU 的“盲点”来说明这一点；同时指出，**会不会真的卡在 local minima，取决于初始化和数据与网络之间的关系**。

![课程标题页 Non-linear Deep Network: Dose it have local minima](slides/01_title.webp)

---

## 1. 开场：证明“不存在”很难，证明“存在”相对容易

投影片下方写着：**證明事情不存在很難，證明事情存在相對容易**。

老师开场说，这一讲要讨论**一般的、nonlinear 的 deep network 到底有没有 local minima**。

- **要证明没有 local minima 很难。**
- **要证明有 local minima 太容易了**：只要**找出一个 local minima 来**，就证明了它有 local minima。
- 这就好像：**证明一个东西不存在很难，但证明事情存在相对比较容易。**

所以本讲的路线是：收集文献上的结果，**直接找出 local minima 的例子**，从而说明非线性网络确实存在 local minima。

---

## 2. 简单任务也可能很难：XOR 与 Jellyfish

![简单任务也可能很难：XOR 与 Jellyfish 的成功率表和 Jellyfish 的收敛与卡住示意](slides/02_simple_task_xor_jellyfish.webp)

### 2.1 XOR 问题

老师先回顾 XOR：在讲 machine learning、从 non-deep 的 network 跨到 deep network 时，常用 XOR 举例。

- XOR 有若干 data point，**其中两个 point 是一类，另外两个 point 是一类**，两类交叉分布。
- **linear network 没有办法分开**这两类，所以**一定要 nonlinear 的 network**。

如果实际去 learn 这种 XOR problem，会发现：

- 用一个**只有一个 hidden layer** 的 network，neuron 数目从 **2、3、4、5、6 到 7**；
- **就算增加到 7 个 neuron**，使用 **Adam** 这个 optimization 方法，**也没有办法保证一定得到 100% 的正确率**，也就是**没有办法保证一定找到 global optimal**；
- 如果是 **sigmoid**，在 **network 比较大的时候倒是可以**。

### 2.2 Jellyfish 问题

接下来这篇 paper 想了一个更复杂的问题，叫做 **jellyfish（水母）问题**：

- 一共有 **4 个点**，分布在 4 个位置；
- **两个黑点是一类，两个白点是一类**。

老师的说法是：

- sigmoid **还可以解 XOR** 的 problem；
- 但如果是 **jellyfish**，**不管是 ReLU 还是 sigmoid，都没有办法解**；
- 用一般认为已经是 **state-of-the-art** 的 optimization 方法 **Adam**，**都找不到 global optimal**。

这是第一个**比较直接的证据**：就算是**很简单的 network，有时候也 learn 不起来**。

### 2.3 投影片上的表格

表格第一列 $h$ 是 hidden neuron 的数目，从 2 到 7。左半边是 **Adam**，右半边是 **GD**（gradient descent）。每一格是对应任务和 activation 下的百分比。

| $h$ | 优化方法 | XOR ReLU | XOR Sigmoid | Jellyfish ReLU | Jellyfish Sigmoid | 优化方法 | XOR ReLU | XOR Sigmoid | Jellyfish ReLU | Jellyfish Sigmoid |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | Adam | 28% | 79% | 7% | 0% | GD | 23% | 90% | 16% | 62% |
| 3 | Adam | 52% | 98% | 34% | 0% | GD | 47% | 100% | 33% | 100% |
| 4 | Adam | 68% | 100% | 50% | 2% | GD | 70% | 100% | 66% | 100% |
| 5 | Adam | 81% | 100% | 51% | 27% | GD | 80% | 100% | 68% | 100% |
| 6 | Adam | 91% | 100% | 61% | 17% | GD | 89% | 100% | 69% | 100% |
| 7 | Adam | 97% | 100% | 69% | 58% | GD | 89% | 100% | 86% | 100% |

从表中可以读出与口播一致的趋势：

- **Adam + XOR ReLU**：从 28% 逐步升到 97%，**到 7 个 neuron 仍没有到 100%**。
- **Adam + XOR Sigmoid**：$h=2$ 时 79%，$h=3$ 时 98%，**$h\ge 4$ 时都是 100%**，对应老师说的“sigmoid 在 network 比较大的时候倒是可以”。
- **Adam + Jellyfish**：ReLU 最高只有 69%，sigmoid 最高只有 58%，而且 sigmoid 在 $h=2,3$ 时是 0%，**都远没有到 100%**。
- 表格右半边的 GD 一栏老师没有逐项讲。值得注意的是，**GD + Jellyfish Sigmoid 从 $h=3$ 起就是 100%**，与 Adam 的结果差别很大；老师口播强调的是 **Adam** 找不到 global optimal。

### 2.4 下方的 Jellyfish 示意图

投影片下方有两组图，每组依次是 Hidden 1 activation、Hidden 2 activation、Output activation、Classification：

- **(a) Optimally converged net for Jellyfish.**：分类图中，决策边界把两类点分开，黑点和白点落在不同区域。
- **(b) Stuck net for Jellyfish.**：各层 activation 呈现平行的斜条纹，分类边界是一条斜线，**没有把两类点分开**，表示网络卡在了一个不好的解上。

---

## 3. 直接构造：一个只有一个 neuron 的 ReLU 网络也有 local minima

![只有一个 neuron 的 ReLU 网络、5 笔数据，以及 loss 为 18 和 14 的两组参数](slides/03_relu_local_minima.webp)

老师接着说：要证明 **ReLU 的 network 有 local minima，其实非常简单，找一个来就行了**。文献上有人找了一个例子，老师说**其实要找十个八个也是有的**。

### 3.1 数据与网络

数据有 **5 笔**：

$$
(-1,3),\ (1,-3),\ (3,0),\ (4,1),\ (5,2).
$$

- 每一对中，**前一个数字是输入 $x$**，**第二个数字是 target**。
- 投影片下方把第一笔写成了 $(-1.3)$。老师当场说明：**这里本来要画一个逗点，不知道为什么画成了小数点，画错了**。正确的是 $(-1,3)$，图中该点也确实标在 $x=-1$、$y=3$ 的位置。

网络是老师所说的**全世界最简单的 ReLU network**，**只有一个 neuron**：

1. 输入 $x$ 乘上一个 weight，加上一个 bias；
2. 通过 **ReLU** activation function；
3. 再乘上一个 weight，加上一个 bias，得到最终的 $y$。

投影片右上角画出了这个结构：$x$ 进入加法节点（加上常数 1 所代表的 bias），经过 ReLU，再进入加法节点（加上 bias），输出 $y$。写成公式就是

$$
y = w_2\,\operatorname{ReLU}(w_1 x + b_1) + b_2.
$$

老师用两组参数 $(w_1,b_1)$、$(w_2,b_2)$ 来描述一组网络参数。

### 3.2 第一组参数：loss 为 18 的 local minima

第一组参数是

$$
(w_1,b_1)=(1,-3),\qquad (w_2,b_2)=(1,0),
$$

也就是投影片右侧上方用红色标出的网络。它的函数为

$$
y=\operatorname{ReLU}(x-3).
$$

- 图上**红色曲线**对应这组参数：在 $x\le 3$ 时输出为 0，之后以斜率 1 上升。
- 它**正好可以 fit 后面三个点** $(3,0)$、$(4,1)$、$(5,2)$，**但 fit 不了前面两个点** $(-1,3)$、$(1,-3)$。
- 它的 **loss 算出来是 18**。

老师说，可以**轻易地证明它是一个 local minima**：

- 对这组参数 $(1,-3)$、$(1,0)$，**都加上一个小小的 $\Delta$**；
- **不管加的 $\Delta$ 是什么**，只要足够小，**loss 一定都会增加**；
- 所以它是一个 local minima。

不过，local minima 不一定是 global minima。只要能找到**另外一组参数，它的 loss 比 18 还要低**，就知道这一组参数是**不是 global 的 local minima**。

### 3.3 第二组参数：loss 为 14，更低

随便找就找到一组：

$$
(w_1,b_1)=(-7,-4),\qquad (w_2,b_2)=(1,0),
$$

也就是投影片右侧下方用蓝色标出的网络：

$$
y=\operatorname{ReLU}(-7x-4).
$$

- 图上**蓝色曲线**对应这组参数：在左侧 $x$ 较小时输出较大，随后下降到 0，并在右边保持为 0。
- 它**正好 fit 了 $(-1,3)$ 和 $(3,0)$**。
- 它的 **loss 是 14，比 18 还要低**。

于是：

- loss 为 18 的那组参数是一个 minima；
- 但又发现**有其他参数的 loss 更低**，所以它**不是 global minima**；
- 这就结束了证明：**ReLU 的 network 是有 local minima 的**，而且是**有不是 global minima 的 local minima**。

投影片底部写着：**This relu network has local minima.**

### 3.4 loss 的核对

按平方误差之和

$$
\mathcal{L}=\sum_{i=1}^{5}\bigl(y(x_i)-\hat y_i\bigr)^2
$$

逐点计算，可以复现图上的两个数字。

红色网络 $y=\operatorname{ReLU}(x-3)$：

| 数据点 | 网络输出 | 误差平方 |
|---|---|---|
| $(-1,3)$ | $0$ | $(0-3)^2=9$ |
| $(1,-3)$ | $0$ | $(0-(-3))^2=9$ |
| $(3,0)$ | $0$ | $0$ |
| $(4,1)$ | $1$ | $0$ |
| $(5,2)$ | $2$ | $0$ |

$$
\mathcal{L}=9+9=18.
$$

蓝色网络 $y=\operatorname{ReLU}(-7x-4)$：

| 数据点 | 网络输出 | 误差平方 |
|---|---|---|
| $(-1,3)$ | $\operatorname{ReLU}(3)=3$ | $0$ |
| $(1,-3)$ | $\operatorname{ReLU}(-11)=0$ | $(0-(-3))^2=9$ |
| $(3,0)$ | $0$ | $0$ |
| $(4,1)$ | $0$ | $(0-1)^2=1$ |
| $(5,2)$ | $0$ | $(0-2)^2=4$ |

$$
\mathcal{L}=9+1+4=14.
$$

---

## 4. 更一般的来源：ReLU 的“盲点”

![ReLU 的盲点：所有 neuron 输出都是 0，最终输出为 0，gradient 为零](slides/04_blind_spot.webp)

刚才举的是一个**非常 specific 的 case**，也许会觉得太过特定。老师说，**一般而言，ReLU 的 network 都可以找到 local minima**，原因是 ReLU 网络有一种状况，叫做它的**盲点（blind spot）**，而且**可以为 ReLU network 制造盲点**。

### 4.1 什么是盲点

ReLU 的每一个 neuron 有**两种 operation 的 region**：

- 一种 region 是 **input = output**（输入为正时，原样输出）；
- 一种是 **output = 0**（输入为负时，输出为 0）。

假设有一个 case：**所有的 neuron 通通 output = 0**。这种情况就叫做 **ReLU 的 network 陷入盲点**：

- 输入一个 $x$ 进来；
- **所有的 neuron 的 output 通通都是 0**；
- 所有 neuron 都作用在 output 为 0 的 region 上，**整个 network 最终的 output 当然也是 0**。

投影片上画了一个两层隐藏层的网络，每个 neuron 旁边都标了红色的 **0**，最终输出 $y$ 旁边也标了 **0**，右下角写着 **Gradient is zero**，底部写着 **It is pretty easy to make this happens ......**

### 4.2 为什么盲点处 gradient 是 0

在盲点区域里：

- **不管怎么把参数调整一点点**，只要**不改变这些 neuron 的 operation region**（也就是它们仍然全部输出 0）；
- **网络的 output 永远不会变**，一直是 0；
- loss 也就不会变。

所以**所有参数的 gradient 通通都是 0**，这样就找到了一个 **critical point（临界点）**。

### 4.3 为什么这个 critical point 是 local minima

老师用一个一维示意图来解释（这一段是口头描述，投影片上没有画出这张图）：

- 横轴是参数，写作 $\theta$；
- 盲点的意思是：**在某一个区间内，network 的 output 值都是 0**，因此 loss 在这个区间内是平的；
- 在这个 output 为 0 的区间里面选一个点，老师说它**其实都是 local minima**。

关于它会不会是 global minima：

- 老师先说**它一定不是 global minima**，条件是**最后的 target 不是 0**；
- 随即改成更准确的说法：**只要有别的情况，可以找到的 loss 小于 output 是 0 时的 loss**，它就不是 global minima 了。

所以，对 ReLU network 来说，**只要它进入盲点状态，也就是所有 neuron 通通 output 是 0 的状态，它很有可能就是 local minima**。

### 4.4 怎么制造盲点

老师说其实很简单：**把每一个 neuron 的 bias 设成负的很大**，它的 output 就很容易是 0，也就**很容易陷入盲点状态**。在实验里可以轻易做出这件事。

---

## 5. 初始化决定会不会掉进盲点：MNIST 实验

![不同初始化下 MNIST 与 shuffled MNIST 的训练正确率](slides/05_initialization_mnist.webp)

投影片右上角的蓝色方框写着 **Consider your initialization**，实验设置写着 **MNIST, Adam, 1M updates**。

### 5.1 实验设置

这是文献上的实验：

- train 了很多 **ReLU** 的 network；
- 数据是 **MNIST**；
- 优化方法是 **Adam**；
- 参数 **update 一百万次**，一直 update 到觉得已经不可能再有任何变化；
- 做了**不同的 initialization**。

图的布局：

- **上面一排**是用**一般的 MNIST training set** 训练的；
- **下面一排**是用**奇怪的 MNIST** 训练的。所谓奇怪的 MNIST，就是 **MNIST Shuffled**：把**每一张图片的 label 随机置换成别的 label**，例如一张 1 故意说成 5，一张 2 故意说成 7。
- 每一列对应一种初始化方式。
- 图上**每一个点代表一个 network**。
- **横轴是 hidden unit 的数目**，从 0 到 2000。
- **纵轴是 Train accuracy**，从 0 到 1.2。
- 颜色与形状：红色三角形是 **2 layer model**，蓝色倒三角形是 **5 layer model**。老师口播说不同颜色代表**两个 hidden layer 或者 5 个 hidden layer**。

### 5.2 正常初始化

正常的初始化方式有两种：

- $w,b\sim\mathcal{N}(0,0.01)$：mean 是 0，variance 是 0.01；
- $w,b\sim\mathcal{N}(0,1)$：mean 是 0，variance 是 1。

结果：

- **不管是多少 hidden layer，不管是多少 hidden unit**，只要用这种正常的 initialization，**accuracy 都可以 train 到 1**。
- 有一个例外：在下面一排的 shuffled MNIST 上，初始化为 $w,b\sim\mathcal{N}(0,1)$ 时，**neuron 比较少的情况下，有时候会 train 不起来**，点散布在大约 0.2 到 1 之间；hidden unit 变多以后又回到 1 附近。

### 5.3 故意让网络进入盲点的初始化

另外几种初始化试图让 network 进入盲点区域，也就是一开始就给非常奇怪的 initial 值：

- $w\sim\mathcal{N}(-10,0.01),\ b\sim\mathcal{N}(0,0.01)$：初始化 $w$ 时，故意从 **mean 是 $-10$** 的分布中 sample；
- $w\sim\mathcal{N}(0,0.01),\ b\sim\mathcal{N}(-10,0.01)$：故意让 **bias 的 mean 是 $-10$**；
- $w,b\sim\mathcal{N}(-1,1)$：**weight 和 bias 的 mean 都是 $-1$**。

结果：

- 这些初始化**故意让 network 在初始化的时候就掉入盲点区域**，也就是掉入那个 local minima 的区域；
- **它再也爬不出来了**；
- accuracy **一直停在趋近于 0 的地方**。
- 上面一排和下面一排、2 layer 和 5 layer 都是如此。

### 5.4 这个实验说明什么

- **ReLU 的 network 是有 local minima 的**；
- **会不会撞到那个 local minima，和怎么做 initialization 有关系**。

---

## 6. 数据也有影响：用 label generator 生成数据

![待训练网络与 label generator：当 n 不小于 k 且对应权重相等时可以得到 global minima](slides/06_considering_data.webp)

老师说，还有其他实验说明：**不只是 initialization 会影响会不会碰到 local minima，data 本身长什么样子，也可能影响 network 在训练时会不会容易遇到 local minima**。

### 6.1 待训练的网络

投影片上半部分是 **Network to be trained**：

- 只有**一个 hidden layer**；
- 有 **$n$ 个 neuron**；
- input 是一个 vector $x=(x_1,x_2,\dots)$；
- 每个 neuron 的参数分别是 $w^1,w^2,\dots,w^n$；
- 每个 neuron 的 activation function 的 input 是 $x$ 与对应权重的 **inner product**：$(w^1)^T x$、$(w^2)^T x$、$\dots$、$(w^n)^T x$；
- 通过 ReLU 以后，**各自乘上 1**，再相加得到最终的 $y$。

$$
y=\sum_{i=1}^{n}\operatorname{ReLU}\bigl((w^i)^T x\bigr).
$$

其中 $w^i$ 是要被 train 出来的。

### 6.2 生成数据的 label generator

前面的讨论都没有假设 data 应该长什么样子。现在假设 **data 是从一个 generator 生出来的**：

- 这个 generator 本身也是一个 network，但**参数是给定的**；
- 它是一个**有 $k$ 个 neuron 的、一个 hidden layer 的 network**；
- 每个 neuron 的 weight 是 $v^1,v^2,\dots,v^k$；
- 输出权重同样都是 1，最后**通通加起来**得到 label $\hat y$。

$$
\hat y=\sum_{j=1}^{k}\operatorname{ReLU}\bigl((v^j)^T x\bigr).
$$

**课堂自问自答：** 老师讲到这里说“我写错一个地方，大家有发现吗？”，然后自己指出：投影片上 generator 的最后一个 weight 标成了 $v^n$，**其实应该是 $k$**。**$k$ 跟 $n$ 是不一样的，这正是这个实验的重点**。投影片后面的动画中，最后一个 neuron 的输入已经写成 $(v^k)^T x$，但权重框里仍标着 $v^n$。

### 6.3 数据怎么产生

- 从 **normal distribution** $\mathcal{N}(0,1)$ 中 sample 出 $x$；
- 把 $x$ 丢进 label generator，产生 label $\hat y$。

待训练的 network 要做的事情，就是**想尽办法去 fit $x$ 与 $\hat y$ 之间的关系**。

### 6.4 什么时候存在 global minima

可以想见：如果上面这个待训练 network 的 neuron 数目**大于等于**下面 generator 的 neuron 数目，即

$$
n\ge k,
$$

那么只要让

$$
w^i=v^i,\qquad i=1,2,\dots,k,
$$

也就是待训练网络的第 1 个 neuron 等于 generator 的第 1 个 neuron，第 2 个等于第 2 个，一直到第 $k$ 个等于第 $k$ 个；多出来的 neuron 不起作用即可。这样

- 就可以**找到 global minima**；
- **loss 会是 0**。

投影片左侧写着：**If $n\ge k$ and $w^i=v^i$ → We obtain global minima**，下面还有一句 **The number of k and n matters**。

### 6.5 关键：$n=k$ 与 $n>k$ 的结果很不一样

老师强调：虽然只要 $n\ge k$，就知道 global minima 长什么样子，但是 **$n=k$ 跟 $n>k$ 得到的结果其实很不一样**。

---

## 7. 实验结果：宽度刚好够时容易卡在 spurious local minima，多两个 neuron 后找不到

![n 等于 k 与 n 不等于 k 时收敛到 spurious local minima 的比例](slides/07_spurious_local_minima_tables.webp)

这是文献上的实际实验结果。做法是：**真的去 train 那个 network，train 到停下来，然后检查它是不是一个 local minima，再统计有多少百分比停在 local minima**。

### 7.1 Table 1：$n=k$

**Table 1: Spurious local minima found for $n=k$**。这里待训练 network 的 neuron 数目与 label generator 的 neuron 数目一样。

| $k$ | $n$ | % of runs converging to local minima | Average minimal eigenvalue | Average objective value |
|---|---|---|---|---|
| 6 | 6 | 0.3% | 0.0047 | 0.025 |
| 7 | 7 | 5.5% | 0.014 | 0.023 |
| 8 | 8 | 12.6% | 0.021 | 0.021 |
| 9 | 9 | 21.8% | 0.027 | 0.02 |
| 10 | 10 | 34.6% | 0.03 | 0.022 |
| 11 | 11 | 45.5% | 0.034 | 0.022 |
| 12 | 12 | 58.5% | 0.035 | 0.021 |
| 13 | 13 | 73% | 0.037 | 0.022 |
| 14 | 14 | 73.6% | 0.038 | 0.023 |
| 15 | 15 | 80.3% | 0.038 | 0.024 |
| 16 | 16 | 85.1% | 0.038 | 0.027 |
| 17 | 17 | 89.7% | 0.039 | 0.027 |
| 18 | 18 | 90% | 0.039 | 0.029 |
| 19 | 19 | 93.4% | 0.038 | 0.031 |
| 20 | 20 | 94% | 0.038 | 0.033 |

老师的解读：

- 文献试了不同的 $k$，并令 $n=k$；
- **除了 $n=6$ 的情况下 local minima 很少（0.3%）**，随着 $k$ 增大，停在 local minima 的比例一路上升，到 $n=20$ 时达到 **94%**；
- 也就是说，**有很大的机率会停在 local minima**。

他们还对停下来时找到的 critical point **计算 Hessian**，把 **eigenvalue 都找出来**：

- 表中的 **Average minimal eigenvalue** 都是**正的**；
- eigenvalue 为正，代表**从这个 critical point 往四周走，loss 都是增加的**；
- 所以它是一个 **local minima**。

### 7.2 Table 2：$n=k+1$

**Table 2: Spurious local minima found for $n\ne k$**。表中每一行都是 $n=k+1$，即待训练 network 比 label generator **多一个 neuron**。

| $k$ | $n$ | % of runs converging to local minima | Average minimal eigenvalue | Average objective value |
|---|---|---|---|---|
| 8 | 9 | 0.1% | 0.0059 | 0.021 |
| 10 | 11 | 0.1% | 0.0057 | 0.018 |
| 11 | 12 | 0.1% | 0.0056 | 0.017 |
| 12 | 13 | 0.3% | 0.0054 | 0.016 |
| 13 | 14 | 1.5% | 0.0015 | 0.038 |
| 14 | 15 | 5.5% | 0.002 | 0.033 |
| 15 | 16 | 10.1% | 0.004 | 0.032 |
| 16 | 17 | 18% | 0.0055 | 0.031 |
| 17 | 18 | 20.9% | 0.007 | 0.031 |
| 18 | 19 | 36.9% | 0.0064 | 0.028 |
| 19 | 20 | 49.1% | 0.0077 | 0.027 |

老师说，如果 network 的 neuron 比 label generator **硬是多一个 neuron**，就会发现**很少遇到 local minima**。从表中看，比例确实比同一 $k$ 下 $n=k$ 时低很多，但 $k$ 较大时仍然不低，例如 $k=19$、$n=20$ 时是 49.1%。

老师特别说明：**这是一个实验过程，并不是理论上的证明**，而是实验上发现：

- 当 **network 的参数量比较多**，有点 **overparameterized**，也就是**参数比它需要的还要多**时；
- **遇到 local minima 的机会就变得很少**。

### 7.3 $n\ge k+2$：实验中完全找不到 local minima

投影片右下角用红字写着：**No local for $n\ge k+2$**。

老师说，如果 $n\ge k+2$：

- 例如 label generator 有 **8 个 neuron**，network 给 **10 个 neuron**；
- 这时会发现**完全找不到 local minima**。
- 当然，**这并不代表 local minima 真的不存在**；只是在实验过程中一直试、一直 train，**都不会卡在 local minima，都可以找到 global minima**。

这个实验要告诉我们的是：**data 对结果也很重要**。当 data 相对于 network 比较简单（generator 的 neuron 数 $k$ 小于网络的 $n$）时，多给一些参数就能避开 local minima。

---

## 8. 总结：未来的理论应该长什么样

![参考文献，以及未来理论应有的形式：在某些条件下可以找到 global optimal](slides/08_references_theory.webp)

老师回顾：前面的讲法好像都在说 **ReLU 的 network 或 nonlinear 的 deep network 就是有 local minima**。但这些实验结果**并不是要告诉大家 deep learning 不 work、deep learning 没办法 train**，而是想**借由找出什么样的状况有 local minima，反过来推什么样的状况没有 local minima**：

- 假设所有可能的状况是这么多；
- 把**有 local minima 的状况都剔掉**；
- 剩下的就知道**什么情况下会没有 local minima**。

**这样的理论还没有出现。**

老师设想，未来如果出现关于 ReLU network 或 deep network 有没有 local minima 的理论，它的 statement 会是这样：

- **不太可能证明 ReLU 的 network 就没有 local minima**，因为**它就是有 local minima**，前面已经有很多例子；
- 所以如果真的有理论出来，它的说明应该是：**在某种 condition 下**——虽然现在还不知道这个 condition 是什么。

这种 condition 应该考虑：

1. **initialization**：如果故意 initialize 在 ReLU network 的盲点，就可以击败它；所以当然不能故意 initialize 在盲点的地方。
2. **data 的 distribution**：如果 data 相对于 network 比较简单，给 network 过多的参数，在实验上就找不到 local minima。这意味着 **data 与 network 之间的关系也应该被考虑**。

在这些情况下，可能会有一个算法告诉我们：**一定能够找到 global optimal**。

投影片下方写着：

> **The theory should looks like ...**
>
> **Under some conditions (initialization, data, ......), We can find global optimal.**

### 参考文献

投影片列出四篇文献：

1. Grzegorz Swirszcz, Wojciech Marian Czarnecki, Razvan Pascanu, “Local minima in training of neural networks”, arXiv, 2016
2. Itay Safran, Ohad Shamir, “Spurious Local Minima are Common in Two-Layer ReLU Neural Networks”, arXiv, 2017
3. Yi Zhou, Yingbin Liang, “Critical Points of Neural Networks: Analytical Forms and Landscape Properties”, arXiv, 2017
4. Shai Shalev-Shwartz, Ohad Shamir, Shaked Shammah, “Failures of Gradient-Based Deep Learning”, arXiv, 2017

---

## 核心直觉与工程经验

- **证明“有 local minima”只需要一个反例。** 非线性 deep network 是否有 local minima，不需要穷举；找到一组是 local 但不是 global 的参数，就足以说明存在。反过来，要证明“没有”则困难得多。
- **最简单的 ReLU 网络也会有 local minima。** 只有一个 neuron 的 ReLU 网络，在 5 笔数据上就存在 loss 为 18 的 local minima，而另一组参数的 loss 为 14。local minima 不是深层、大型网络才有的现象。
- **ReLU 的盲点是制造 local minima 的通用办法。** 当所有 neuron 都落在输出为 0 的区域时，网络输出恒为 0，参数小幅变化不改变输出，gradient 为 0。只要别处能得到更小的 loss，这种平台就不是 global minimum。
- **初始化很关键。** 把 bias 设成很大的负数，或者让 weight、bias 的均值明显为负，会把网络一开始就推进盲点。MNIST 实验中，正常初始化几乎都能训练到 accuracy 1，而均值明显为负的初始化会让 accuracy 一直停在接近 0。
- **训练失败不一定是模型表达能力不够，也可能是初始化把优化带进了坏区域。** 遇到 loss 不下降、输出接近常数时，值得检查初始化是否让大量 ReLU 处于关闭状态。
- **数据的难度相对于网络规模会影响是否遇到 local minima。** 在 label generator 实验中，$n=k$ 时随着规模增大，停在 spurious local minima 的比例最高到 94%；$n=k+1$ 时明显下降；$n\ge k+2$ 时实验中完全找不到 local minima。
- **过参数化在实验上有帮助，但这不是理论保证。** 老师明确说这些是实验结果，不代表 local minima 真的不存在。
- **不要把“存在 local minima”理解成“deep learning 不能训练”。** 本讲的目的，是找出哪些情况下有 local minima，从而反过来界定哪些情况下没有。
- **未来理论的合理形式是带条件的。** 条件至少应包含初始化，以及数据分布与网络之间的关系；在这些条件下，才可能保证找到 global optimal。
- **判断一个 critical point 是不是 local minima，可以看 Hessian 的 eigenvalue。** 如果最小 eigenvalue 为正，说明往四周走 loss 都增加，它就是 local minima。

---

## 公式与数字核对 / 口播勘误

1. **标题拼写。** 投影片副标题写作 **Dose it have local minima?**，其中 Dose 应为 **Does**。视频标题是 “Does Deep Network have Local Minima?”。

2. **XOR 与 Jellyfish 表格。** 表格数字已逐格对照投影片，见第 2.3 节。老师口播只讨论 Adam：XOR ReLU 即使到 7 个 neuron 也不能保证 100%；XOR Sigmoid 在网络较大时可以；Jellyfish 不论 ReLU 还是 sigmoid，用 Adam 都找不到 global optimal。表格中 GD + Jellyfish Sigmoid 在 $h\ge 3$ 时为 100%，老师没有讲这一栏，笔记照录表格原值，不把它当作口播结论。

3. **数据点的逗号。** 投影片下方写成 $(-1.3)\ (1,-3)\ (3,0)\ (4,1)\ (5,2)$。老师明确说第一笔本来要画逗点，却画成了小数点。正确数据是

$$
(-1,3),\ (1,-3),\ (3,0),\ (4,1),\ (5,2).
$$

图中第一个点位于 $x=-1$、$y=3$，与此一致。

4. **两组参数与 loss。** 红色网络参数为 $(1,-3)$、$(1,0)$，loss 为 18；蓝色网络参数为 $(-7,-4)$、$(1,0)$，loss 为 14。按平方误差之和逐点计算，分别得到 18 和 14，与投影片一致。

5. **投影片标题不完整。** 这一页的标题只写了 **ReLU has local**，后面没有 “minima”；页面底部写的是 **This relu network has local minima.**

6. **盲点处为何是 local minima。** 口播说区间内的点“跟旁边的 region 比起来，都是大于等于旁边的 region”。按字面，这更像是在说该点不低于旁边，而 local minima 要求该点不高于旁边。老师的意思应是：在输出恒为 0 的平台上，平台内的点不会高于邻近区域。笔记保留老师的论证方向，并在此注明这句口播的措辞不够严谨。

7. **盲点是否为 global minima。** 老师先说“只要最后的 target 不是 0”，随后改口为“只要有别的情况，loss 小于 output 是 0 时的 loss”。以后一种说法为准。

8. **初始化分布的记号。** 投影片写作 $\mathcal{N}(0,0.01)$、$\mathcal{N}(0,1)$、$\mathcal{N}(-10,0.01)$、$\mathcal{N}(-1,1)$。老师把第二个参数说成 **variance**，笔记按老师的说法理解。

9. **layer 的说法。** 图例写 **2 layer model** 与 **5 layer model**；老师口播说不同颜色代表两个 hidden layer 或者 5 个 hidden layer。两者对应同一组曲线，笔记同时记录。

10. **generator 的下标。** 投影片上 label generator 的最后一个权重框标为 $v^n$，老师当场指出写错了，应该是 $v^k$，因为 generator 有 $k$ 个 neuron，且 $k$ 与 $n$ 不同。后面动画中该 neuron 的输入写成 $(v^k)^T x$，但权重框仍是 $v^n$。

11. **Table 2 的标题。** 标题写 **Spurious local minima found for $n\ne k$**，但表中各行都满足 $n=k+1$。$n\ge k+2$ 的情况由红字 **No local for $n\ge k+2$** 说明。

12. **$n=k+2$ 的例子。** 老师说 label generator 有 8 个 neuron、network 有 9 个 neuron（$n=k+1$，Table 2 第一行，0.1%），以及 generator 有 8 个 neuron、network 有 10 个 neuron（$n=k+2$）时完全找不到 local minima。口播中有一句“$k$ 是 8，你的 label generator 8 个 neuron 的时候，你的 network 有 9 个 neuron”，是在举例 $n=k+1$。

13. **Hessian。** 口播中的“hasion”即 **Hessian**。表中 Average minimal eigenvalue 为正，用来说明停下来的 critical point 多数是 local minima。

14. **画面比例。** 源视频是 **960×720（4:3）**，没有讲者摄像头画面。笔记中的截图保留完整原始画面，左右居中补对称黑边，输出为 1920×1080，没有裁切。
