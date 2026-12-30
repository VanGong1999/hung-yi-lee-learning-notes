# 李宏毅《Deep Learning Theory》第 02 讲：Deep Learning Theory 1-2: Potential of Deep

- 视频：https://www.youtube.com/watch?v=FN8jclCrqY0
- 时长：56:10
- 讲者：李宏毅（Hung-yi Lee）
- 本讲主题：**深度网络的潜力（Potential of Deep）**。上一讲已经说明，只有一个隐藏层的浅层网络也能拟合任意函数，但所需神经元数大约是 $O(L/\varepsilon)$。本讲要回答：**同样能表示函数时，为什么还要用 deep？** 核心结论是：在参数量相近时，**深度网络能产生指数级更多的线性片段**；用它去拟合 $f(x)=x^2$，所需神经元从浅层的 $O(1/\sqrt{\varepsilon})$ 降到 $O\!\left(\log_2 \frac{1}{\sqrt{\varepsilon}}\right)$。但老师最后强调，这还**不足以证明 deep 一定更好**，因为浅层这边用的只是一种构造，不一定是浅层的最佳状态。

![课程标题页 Potential of deep](slides/01_title.webp)

---

## 1. 为什么要用 deep：不是新鲜说法，但现在有了理论

老师开场说：接下来要讲**为什么要用 deep**。这个理由一点都不新鲜，很早以前就有人知道。他记得前一天跟助教说，明天要来证明 deep 是不是比较好，助教反问：这不是三年前就讲过一模一样的东西了吗？

老师强调：**跟三年前讲的不一样。** 三年前只有直觉；三年后 deep learning 发展很快，**不只有直觉，还有了更多理论依据**。

- 很早以前就有“deep 比较好”的猜想。例如 **Yann LeCun 等人在 2009 年**讨论为什么要用 deep network 时，里面就有各种各样的猜想。
- 过去**没有太多理论证明**，现在已经有了很多理论证明。相关论文附在投影片后面，有兴趣可以自己看。
- 今天讲的内容**不是基于某一篇论文原样展开**。上课希望大家听得懂，所以做了一些简化。

![为什么需要 deep：浅层也能表示，但 deep 更有效](slides/02_why_deep_shallow_universal.webp)

投影片标题是 **Why we need deep?** 上面画了一个只有一个隐藏层的网络。两条结论分别是：

- 蓝色框：**Yes, shallow network can represent any function.**
- 红色框：**However, using deep structure is more effective.**

老师接着回顾上一讲的结论：

- 浅层网络可以表示任何函数。只要神经元够多，浅层网络可以把任何函数拟合到任何精度。
- 但这个说法**没有告诉你，“神经元够多”到底要多到什么地步**。
- 上一讲得到的数目是 $L/\varepsilon$。老师补充：如果用比较笨的方法，**要用两个神经元才造出一条直线**；仔细想，**一个神经元就可以造出一条直线**。所以更好的写法是加上大 O：

$$
O\!\left(\frac{L}{\varepsilon}\right).
$$

大 O 的意思是：**前面有一个常数，我们不太确定这个常数是多少。** 接下来要看的，就是 **deep 能不能做得比这个更好**。

---

## 2. 过去十年的说法：比喻，而不是证明

在进入理论之前，老师先回顾过去人们怎么讲“为什么需要 deep”。过去通常不是理论证明，而是**举例子、打比方**。

### 2.1 比喻一：写程序与查表

![类比：两行程序查表，以及带 kernel 的 SVM](slides/03_analogy_programming_svm.webp)

老师说，任何算法都可以用**两行程序**实现，就像“把大象塞进冰箱只要三个步骤”一样。

以排序为例：

1. 把所有排序前的序列都穷举出来。
2. 把每一个对应的输出事先算好。
3. 所有可能的输入当作 **key**，对应的输出当作 **value**，存进一张巨大的表。若输入序列是 $A$，排序后的结果是 $A'$。

程序只有两行：

- 输入一个序列 $K$；
- 第一行查表，调用类似 match key 的函数，看这个 key 落在第几行，返回 row id；
- 第二行取出这一行对应的 value 并输出。

这样确实实现了排序，但**没有人会这样实现排序**，因为要存一张硕大无朋的表。

老师指出，这有点像 **SVM 加上 kernel**。输入一笔数据 $x$，训练数据共有 $n$ 笔，从 $x^1$ 到 $x^n$。把 $x$ 和每一笔训练数据计算相似度 $K(x^n,x)$，再乘上系数 $\alpha_n$，得到输出：

$$
y=\sum_{n}\alpha_n\,K(x^n,x).
$$

- 计算相似度，相当于查表时看输入和哪个 key 匹配。
- 乘上 $\alpha_n$ 再输出，相当于拿到 row id 之后把结果取出来。
- 不同之处是：SVM with kernel **不是只抽出一个 key**，而是计算和不同 key 的匹配程度，再对 value 做 **weighted sum**。

本质上，SVM 加 kernel 在描述一个函数时，很像这种两行算法。但我们不会用两行代码实现算法，而会用很多步骤，因为那样更有效率，**不必存一张巨大的表**。这只是一个比喻。

### 2.2 比喻二：逻辑电路

![类比：两层逻辑门与多层逻辑门](slides/04_analogy_logic_circuits.webp)

另一个比喻来自逻辑电路。电机系必修逻辑电路设计。逻辑电路由 **gate** 构成，就像神经网络由 **neuron** 构成。

投影片左右对照：

| 逻辑电路 | 神经网络 |
|---|---|
| Logic circuits consists of **gates** | Neural network consists of **neurons** |
| **A two-layers of logic gates** can represent **any Boolean function** | **A hidden layer network** can represent **any continuous function** |
| Using multiple layers of logic gates to build some functions are much simpler | Using multiple layers of neurons to represent some functions are much simpler |

老师解释：

- 只要**两层逻辑门**，就可以组成任何 boolean function。
- 只要**一个 hidden layer** 的网络，也可以表示任何 continuous function。一个 hidden layer 的网络其实也是两层：hidden layer 加上 output layer。
- 但不会用两层逻辑门来设计电路，因为设计出来的电路**太庞大**。
- 如果用 **hierarchical、multi-layer** 的结构，电路会**比较精简**：做同样的事情，只需要比较少的 gate。

过去对网络也是这样打比方：电路是这样，网络应该也一样吧。如果有很多层神经元，描述一个函数应该比较容易，所以用 deep 架构只需要比较少的 neuron，就能描述同样的函数。

可能被反驳的是：**A 很像 B，并不代表它们的性质一样。** 老师承认这只是比方，但认为它们确实很像，背后的道理可能相同。

### 2.3 老师略过的例子：parity check

![parity check：两层电路需要指数多个门，多层只需要线性多个门](slides/05_parity_check.webp)

下一页老师说：**我打算把它略过，你可以自己看一下。** 这一页仍然出现在视频里，内容如下。

投影片右上是一个 XNOR 门及其真值表：

| $A$ | $B$ | $O$ |
|---|---|---|
| 0 | 0 | 1 |
| 0 | 1 | 0 |
| 1 | 0 | 0 |
| 1 | 1 | 1 |

例子是 **parity check（奇偶校验）**：

- 输入 $1010$，电路输出 $1$（even，偶数个 1）。
- 输入 $0001$，电路输出 $0$（odd，奇数个 1）。
- 对长度为 $d$ 的输入序列，**两层电路需要 $O(2^d)$ 个 gate**。
- 下方是多层 XNOR 级联：输入 $A=1$、$B=0$、$C=1$、$D=0$，中间结果依次为 $0$、$0$，最后输出 $1$。结论是：**有多层时，只需要 $O(d)$ 个 gate。**

老师口头概括：如果要实现 parity check，用 shallow 的结构、输入长度是 $d$ 时需要 $O(2^d)$ 个 gate；用 deep 架构则只需要 $O(d)$ 个 gate。细节他不管，反正画成这个样子。他强调：**这只是打个比方，而不是一个证明。**

---

## 3. 深度的潜力：同样参数量，deep 能产生更多线性片段

![浅而宽与深而窄：参数量相近时，深网络的线性片段更多](slides/06_shallow_wide_deep_narrow.webp)

接下来进入正题：deep 为什么有潜力，有机会比 shallow 更好。

老师说，所谓早年大约是 **2014、2015 年**，这件事 **Ian Goodfellow 的教科书**里也有写，所以是比较早的认识：

- 一个网络是 **shallow and wide**，另一个是 **deep and narrow**。
- 在**参数量差不多**的情况下，浅而宽的网络能产生的 piecewise linear function 的 **piece 比较少**；深而窄的网络能产生的 **piece 比较多**。

投影片上，左边浅层函数折线较少，右边深层函数折线明显更多。

### 3.1 线性片段数目的上界：activation pattern

![线性片段上界：每个 activation pattern 定义一个线性函数](slides/07_upper_bound_activation_patterns.webp)

先随便拿一个 **ReLU network**，问它有多少个 linear piece。先看 **upper bound**，也就是最多会有多少。

ReLU 的每个神经元有两个工作区域：

- 输出为 $0$；
- 输入等于输出，也就是处于线性区。

以前机器学习课讲 ReLU 网络时会说：输出为 $0$ 的那些神经元好像被拿掉、不存在；剩下的部分好像是一个 linear function。于是有人会问：ReLU 只是 linear，那不是很弱吗？

老师纠正：**ReLU 不完全是 linear function，而是 piecewise linear function。**

- 当所有神经元都作用在同样的 region 时，整个网络是一个 linear function。
- 当输入超过某个范围，某个神经元的 operation mode 换了——本来输出是 $0$，现在变成输入等于输出；或者本来输入等于输出，现在变成输出是 $0$——网络就进入**另一个 linear region**。

因此，分析一个 ReLU 网络有几个 piece，上界取决于神经元数目：

- 每个神经元可以处在两个 mode 之一。
- 所有神经元 mode 的一种组合，叫做一种 **activation pattern**。投影片举例：linear, linear, 0, 0；以及 0, linear, 0, linear。
- 若有 $N$ 个神经元，可能的 activation pattern 有 $2^N$ 种。$8$ 个神经元就有 $2^8$ 种。
- **每一种 activation pattern 只定义一个 linear function。**

所以看起来，$N$ 个神经元有 $2^N$ 个 activation pattern，这个结构定义的函数似乎应该有 $2^N$ 个 linear piece。投影片写的是：

> Each “activation pattern” defines a linear function.  
> $N$ neurons $\Rightarrow$ $2^N$ “activation patterns” $\Rightarrow$ $2^N$ “linear pieces”

老师强调：这是 **upper bound**，是最佳状况，**不一定能达到**。原因是：**有些 pattern 永远不可能出现。**

### 3.2 上界达不到：浅层网络只有 $O(n)$ 个片段

![并非所有 activation pattern 都能出现：两个神经元的浅层网络只有三个片段](slides/08_not_all_patterns_shallow.webp)

例子是一个非常简单的 ReLU 网络：**只有一层，只有两个神经元**。

- 每个神经元有两个 mode，按上界应该有 $4$ 种 activation pattern。
- 但实际想一想，这个结构**只定义得出 $3$ 个 piece**，定义不出 $4$ 个 piece。
- 有一些 operation 状态是不合理的，没有办法出现。
- 把参数挪来挪去，可能也只造得出三个 piece，因为只能产生三种 activation pattern。

投影片右侧画出这个函数：输入从 $-1$ 到 $1$，输出是三段折线，并注明：**In shallow network, each neuron only provides one linear piece.**

推广来说：只有一个 hidden layer、hidden layer 有 $n$ 个神经元时，按上界似乎有 $2^n$ 个 pattern、可以产生 $2^n$ 个 piece；但仔细想，**浅层网络能弄出来的 piece 数目其实只是 $O(n)$，大约是 $n+1$**。没有办法弄出 $2^n$ 个不同的 piece。

小结上界：

- 给定一个 ReLU 网络，它最多能制造的 linear piece 是 $2^N$ 个。
- 这只是上界，**很有可能怎么调都达不到**。

---

## 4. 线性片段数目的下界：用绝对值神经元反复折叠

下界的做法很简单：**亲手构造一个网络，看它能制造出多少个 piece**。能构造出来的数目，就是这个结构所能产生的 piece 数目的 **lower bound**。

### 4.1 绝对值 activation：两个 ReLU 组成一个绝对值

![绝对值 activation：两个 ReLU 组合实现取绝对值](slides/09_abs_activation.webp)

在构造之前，先制造一个特别的 activation function：**取绝对值的 activation function**。

输入 $x$，先乘上 $w$、加上 bias $b$，再取绝对值：

$$
a=\lvert wx+b\rvert.
$$

怎么用 ReLU 实现？**把两个 ReLU 组合起来**，就可以变成一个取绝对值的 activation：

- 上面的 ReLU：乘以 $w$，再加上 bias $b$，计算 $\operatorname{ReLU}(wx+b)$；
- 下面的 ReLU：乘上 $-w$，再减去 bias $b$，计算 $\operatorname{ReLU}(-wx-b)$。

于是

$$
\lvert wx+b\rvert=\operatorname{ReLU}(wx+b)+\operatorname{ReLU}(-wx-b).
$$

- 若 $wx+b>0$，上面的输出就是 $wx+b$，下面的输出是 $0$。
- 若 $wx+b<0$，上面的输出是 $0$，下面的输出是 $-(wx+b)$。

所以，用 ReLU 可以制造出取绝对值的 activation function。后面每一个“绝对值神经元”，都相当于 **两个 ReLU**。

### 4.2 第一层：把输入折成一个 V

![第一层绝对值神经元把 0 到 1 的输入折成 V 形](slides/10_fold_a1_v.webp)

现在放一个这样的神经元，输入是 $x$，输出是 $a_1$。考虑 $x\in[0,1]$。

$x$ 与 $a_1$ 的关系是一个 **V**：

- 在 $0$ 到 $1/2$ 之间，$a_1$ 从 $1$ 逐渐下降到 $0$；
- 在 $1/2$ 到 $1$ 之间，$a_1$ 从 $0$ 逐渐上升到 $1$。

写成公式就是

$$
a_1(x)=\lvert 1-2x\rvert,\qquad x\in[0,1].
$$

老师口头说后半段“从 $1/2$ 逐渐上升到 $1$”，起点应是 $0$，投影片上 V 的谷底在 $0$。第一层 hidden layer 做的就是这件事。$a_1$ 有 **$2^1=2$ 条线段**。

### 4.3 第二层：把 V 再折成 W

![第二层把 V 再折叠成 W，得到四条线段](slides/11_fold_a2_w.webp)

再加上第二个 hidden layer：把 $a_1$ 吃进去，吐出 $a_2$。假设第二层和第一层做的事情一样，也就是 **$a_1$ 与 $a_2$ 的关系和 $x$ 与 $a_1$ 的关系相同**：

- 当 $a_1$ 从 $0$ 变到 $1/2$ 时，$a_2$ 从 $1$ 下降到 $0$；
- 当 $a_1$ 从 $1/2$ 变到 $1$ 时，$a_2$ 从 $0$ 上升到 $1$。

也就是

$$
a_2=\lvert 1-2a_1\rvert.
$$

要看整个函数，也就是 $x$ 与 $a_2$ 的关系。$a_2$ 在 $a_1=1/2$ 的地方有转折，所以画一条 $a_1=1/2$ 的水平线，再把 $x$ 从 $0$ 到 $1$ 分成四个区段：

$$
\left[0,\tfrac14\right],\quad
\left[\tfrac14,\tfrac12\right],\quad
\left[\tfrac12,\tfrac34\right],\quad
\left[\tfrac34,1\right].
$$

逐段分析：

1. **$x$ 从 $0$ 到 $1/4$。** 这时 $a_1$ 从 $1$ 变到 $1/2$，于是 $a_2$ 从 $1$ 变到 $0$。
2. **$x$ 从 $1/4$ 到 $1/2$。** 这时 $a_1$ 从 $1/2$ 变到 $0$，于是 $a_2$ 从 $0$ 变到 $1$。
3. 后两段对称地再走一遍：先降、再升。

老师说这一段非常难想象，画图也不知道怎么画才好；听不懂的话，回去自己仔细想。结果是：$a_2$ 画出一个 **W**。两个绝对值神经元串起来，得到 **$2^2=4$ 条线段**。

### 4.4 第三层：两个 W 接在一起，线段数再翻倍

![第三层得到两个 W 连在一起，共八条线段；每加一个节点，区域数变成两倍](slides/12_fold_a3_eight_lines.webp)

再加上第三个神经元，它和前面两个做的事情一模一样，只是输入是 $a_2$，输出是 $a_3$。$a_2$ 与 $a_3$ 的关系仍然是同一个 V。

加上这条关系之后，要把 $x$ 从 $0$ 到 $1$ 分成 **8 个区间**来考虑。例如：

- $x$ 从 $0$ 变到 $1/8$ 时，$a_2$ 从 $1$ 跑到 $1/2$，所以 $a_3$ 从 $1$ 变到 $0$。
- 把每一个小段上 $x$ 与 $a_2$、$a_2$ 与 $a_3$ 的关系都画出来。

结果是：本来一个 W，现在变成**两个 W 连在一起**，成为很多锯齿。投影片上方写着：

> Each node added $\Rightarrow$ The regions are twice.

线段数的规律是：

| 输出 | 形状 | 线段数 |
|---|---|---|
| $a_1$ | 一个 V | $2^1=2$ |
| $a_2$ | 一个 W | $2^2=4$ |
| $a_3$ | 两个 W 拼在一起 | $2^3=8$ |

因此，使用 deep structure 时：

- 每多加一个 layer，这个 layer 只有两个 ReLU，也就是一个绝对值神经元；
- **每多加两个 neuron，能产生的 linear region / 线段数目就变成两倍。**

### 4.5 浅层线性增长，深层指数增长

![浅层每两个神经元多一条线，深层每层把线段数翻倍](slides/13_shallow_vs_deep_pieces.webp)

对比两种结构：

- **浅层：** 每次两个神经元组合起来，才产生一条线。投影片上两对 ReLU 分别标成 $+1$ line，再合成输出。所以要产生 **100 个线段，就要 200 个 neuron**。
- **深层：** 每次多加一个 layer，这个 layer 只有两个 neuron。这个取绝对值的 neuron 由两个 ReLU 组成。**每多加一层，线段数目就变成两倍。** 投影片依次标出 $2^1$ lines、$2^2$ lines、$2^3$ lines。

例子：要产生 100 个线段。

$$
2^7=128\ge 100.
$$

所以深层结构只要 **7 层**。老师说“只要 7 个 neuron”，这里的“一个 neuron”指一个绝对值单元；若按 ReLU 来数，是 $7\times 2=14$ 个 ReLU。无论哪种数法，都远小于浅层的约 200 个。

结论：**要产生比较多片段的函数时，用 deep 比较有效率。**

为什么 deep 能产生比较多的线段？老师给了两个直觉：

- 它做的事情比较像**折纸**。
- 它把同样的 pattern **反复出现**：本来只有一个 V；第二层把两个 V 接起来变成 W；第三层把两个 W 接起来；下一层再把两个 W 所形成的图案加倍，变成四个 W。
- 这有点像**雪花结晶**：不断把原来的 pattern 复制。它可以产生很多 piece，但那些 piece **是有规则的**，不是随机的。

### 4.6 下界公式：$K^H$

![下界：宽度 K、深度 H 时，至少可以有 K 的 H 次方个片段](slides/14_lower_bound_references.webp)

老师说，讲了这么多以后，可以很容易地推广：

- 刚才宽度是 $2$，深度是 $H$，可以制造 $2^H$ 个片段。
- 若宽度不是 $2$ 而是 $K$，深度是 $H$，就可以制造

$$
K^H
$$

个片段。

投影片写的是：

> If $K$ is width, $H$ is depth  
> We can have at least $K^H$ pieces

这就是这个网络结构可以产生的 piece 数目的 **lower bound**。关键在于：**深度 $H$ 放在指数上**。增加深度时，piece 的数目可以非常快地增加。

投影片上有一句蓝色的话：

> Depth has much larger influence than depth.

按上下文，后一个 depth 应是 **width**，意思是深度的影响远大于宽度。见文末勘误。

若想看更细的证明，投影片列了这些文献：

1. Razvan Pascanu, Guido Montufar, Yoshua Bengio, “On the number of response regions of deep feed forward networks with piece-wise linear activations”, ICLR, 2014
2. Guido F. Montufar, Razvan Pascanu, Kyunghyun Cho, Yoshua Bengio, “On the Number of Linear Regions of Deep Neural Networks”, NIPS, 2014
3. Raman Arora, Amitabh Basu, Poorya Mianjy, Anirbit Mukherjee, “Understanding Deep Neural Networks with Rectified Linear Units”, ICLR 2018
4. Thiago Serra, Christian Tjandraatmadja, Srikumar Ramalingam, “Bounding and Counting Linear Regions of Deep Neural Networks”, arXiv, 2017
5. Maithra Raghu, Ben Poole, Jon Kleinberg, Surya Ganguli, Jascha Sohl-Dickstein, “On the Expressive Power of Deep Neural Networks”, ICML, 2017

老师说明：

- 前面两篇是 Bengio 等人的论文，是最早做这类分析的。
- 上课假设 **input 只有一个 dimension**。那些论文不是这样，它们假设更复杂的情况，输入可以是更高维，这时式子没有今天这么单纯。
- ICLR 2014 得到一个 lower bound；下一篇 NIPS 2014 改进了这个 lower bound；后来还有很多人继续改进。
- 他特别要讲**最后一篇**。最后一篇除了理论证明，还做了一些实验。

---

## 5. 实验：训练出来的网络，片段数是否也随深度指数增加

![MNIST 上片段数随深度、宽度的变化，以及圆轨迹逐层变复杂](slides/15_experiment_pieces_mnist.webp)

为什么还要实验？因为前面只是理论上的构造：用一个很奇怪的方法兜出一个 ReLU 网络，再分析它有很多 piece。可能会怀疑：**这会不会是非常 specific 的 case？** 正常训练一个网络时，会不会根本产生不了那么多 piece？所以最后一篇论文做了实验来验证。

### 5.1 片段数随深度指数上升，随宽度几乎不变

实验做在 **MNIST** 上。

**左图：Number of transitions with increasing depth**

- 横轴是 network depth：2、4、6、8、10、12 等。
- 不同颜色代表不同宽度：50、100、500、700 个 neuron 等。
- 图例里的 **scl** 不用太在意，它是训练时不同的 initialization 参数。
- 做法：拿出训练好的网络，看输入从某一点走到另一点时，输出总共经过了多少个 piece。网络就是一个 piecewise linear function，所以可以数这条路径穿过多少个线性片段。
- 纵轴是 transitions / pieces 的数目，而且是 **exponential（对数坐标）**。因此图上的直线上升，其实是**指数上升**。
- 固定网络宽度、增加深度时，即使在实际训练出来的网络上，产生的 piece 数量也是**指数增加**。这和理论上的 $K^H$ 一致。

**右图：Number of transitions with increasing width**

- 层数固定，横轴改变 layer 的宽度：200、400、600、800 个 neuron 等。
- 纵轴同样是对数坐标。
- 不同颜色代表不同深度：两层、四层、六层等。
- 固定深度、只改变宽度时，曲线基本上看起来像水平的直线。也就是说，**加宽对 piece 数目的影响很小**。

### 5.2 输入空间的圆，经过各层后变成有对称性的复杂轨迹

同一页下方还有一组轨迹图。老师说论文里没有讲得很清楚这个网络是哪来的。做法是：

1. 拿出一个有很多层的网络。
2. 假设输入是二维的，在 input space 上画一个**圈圈**。
3. 通过第一个 hidden layer 后，若这一层是 100 维，这些点就变成 100 维空间中的一条轨迹。它不一定还是圆。
4. 把这个 100 维轨迹 **project 到二维**来看。

图从左到右依次是输入的圆，以及第 1、2、3、4 层之后的轨迹，最右边还有雪花状图案。观察是：

- 输入时只是一个圈；
- 通过很多层以后，轨迹越来越复杂，最后变得非常复杂；
- 但仔细看，复杂结构里**有 pattern，不是完全随机**，而是有某种**对称性**，好像雪花。

这呼应前面的折叠直觉：网络能产生很多 piece，但这些 piece 有固定 pattern，是把 V 变成 W、再把两个 W 接起来，而不是随机地产生。

### 5.3 靠近输入的层更敏感、更重要

![CIFAR-10 上不同层加噪声后的准确率，以及只训练某一层时的训练准确率](slides/16_experiment_noise_layers.webp)

论文还有一个实验，想验证：**low layer 的参数，也就是比较靠近 input 的那些层，相较于靠近 output 的层，更重要。**

直觉来自折纸：前面的 layer 在折纸，**第一次对折最重要**。第一次对折歪了，后面再折就全歪。

**左图：CIFAR 10 accuracy against noise in diff layers**

- 在 CIFAR-10 上拿出一个正确率非常高的网络。
- 在参数上加 noise，分别加在第 1 层到第 7 层。
- 横轴是 noise magnitude，从 $0$ 到 $2.0$；纵轴是 accuracy。
- 噪声加在最后的第 7 层时，对结果几乎没有影响。老师说本来正确率是 $100\%$，加一些 noise 几乎没什么影响。图上 lay07、lay06 一直维持在接近 $1.0$。
- 同样的 noise 加在第 1 层，结果就坏掉了。lay01 很快从接近 $1.0$ 掉到大约 $0.2$ 以下，之后在 $0.15$ 附近波动。
- 层越靠近输入，曲线掉得越快。这说明**第一层非常 sensitive**，稍微加一点 noise 就会坏掉。

**右下小图：Train Accuracy Against Epoch**

- 老师说如果没记错，这个实验做在 **MNIST** 上。
- 纵轴是正确率，横轴是 epoch。
- 拿出一个网络，**只训练某一个 layer，其他 layer 固定住，而且是 random 的**。
- 颜色和左图一致，紫色是第一层。
- 只训练第一层、后面全部 random 时，大约可以得到 **$90\%$** 的正确率。老师补充：这其实不高，因为 MNIST 随便做都有 $98\%$，所以 $90\%$ 算很差。但神奇的是，只学了第一层、后面都是 random，仍然有 $90\%$，说明第一层非常重要。
- 反过来，前面都是 random、只学最后一层，结果就很烂。图上最下面那条曲线大约停在 $0.59$。
- 结论：**deep network 里，前面的 layer 比较 sensitive，也比较重要。**

讲到这里，老师说休息 10 分钟，等一下再回来。

---

## 6. 用 deep structure 拟合函数：先看 $f(x)=x^2$

![分段标题：Using deep structure to fit functions](slides/17_section_fit_functions.webp)

休息后，老师把问题往前推一步。

- 前面讲了：浅层网络可以拟合函数；比较 deep 和 shallow 时，deep 可以制造出比较多的片段。
- 但是，**能制造更多片段，和能不能更好地拟合某一个函数，并没有直接的相关。**
- 现在真正关心的是：**如果用 deep structure 来拟合某一个函数，会是什么样子？**

目标函数选一个比较简单的：

$$
f(x)=x^2,\qquad x\in[0,1].
$$

无论用 shallow 还是 deep，制造出来的都是 **piecewise linear** 函数。所以在讨论网络之前，先讨论：**怎样用一个 piecewise linear function 去拟合 $x^2$。**

### 6.1 等距分段线性逼近 $f_m(x)$

![用等距线性片段拟合 x 的平方，f1 有两段，f2 有四段](slides/18_fit_x2_equal_pieces.webp)

定义 $f_m(x)$：它总共有 **$2^m$ 个片段**，而且这些片段在横轴上**等宽**。

- $f_1(x)$：取 $0.5$ 的地方，和起点、终点分别连起来，得到两个片段。$f_1$ 有 $2^1=2$ 个片段。
- $f_2(x)$：把横轴按 $0$、$1/4$、$1/2$、$3/4$、$1$ 切开，相邻点连起来，得到四个片段。$f_2$ 有 $2^2=4$ 个片段。
- $f_3(x)$ 有 $8$ 个片段，$f_4(x)$ 有 $16$ 个片段，以此类推。

老师说台下可能很难看清楚，但画出来就是这样。$f_2(x)$ 已经和 $x^2$ 相当接近，所以有点看不清楚 $f_2$ 在哪里。

### 6.2 误差不超过 $\varepsilon$ 时，$m$ 至少要多大

问题是：先给定 $\varepsilon$，$m$ 要到多少，才能让 $f(x)$ 与 $f_m(x)$ 的最大差小于等于 $\varepsilon$：

$$
\max_{0\le x\le 1}\lvert f(x)-f_m(x)\rvert\le\varepsilon.
$$

$m$ 越大，片段越多，$f_m$ 与 $x^2$ 越接近。老师说计算过程省略，回去自己算；如果算出来有错再告诉他。结果是：

$$
m\ge -\frac12\log_2\varepsilon-1.
$$

怎么理解这个负号：

- $\varepsilon$ 是小于 $1$ 的很小的值，所以 $\log_2\varepsilon$ 是负的。
- 负的东西乘上 $-1/2$，得到正的，再减掉 $1$。
- 例如 $\varepsilon=2^{-7}$，则 $\log_2\varepsilon=-7$，$(-7)\times(-1/2)=3.5$，于是 $m\ge 3.5-1=2.5$。
- $\varepsilon$ 越小，需要的 $m$ 越大。

片段数是 $2^m$。把上面的下界放到指数上：

$$
2^m\ge 2^{-\frac12\log_2\varepsilon-1}=\frac12\cdot\frac{1}{\sqrt{\varepsilon}}=\frac{1}{2\sqrt{\varepsilon}}.
$$

投影片写的是：

$$
2^m\ge \frac12\frac{1}{\sqrt{\varepsilon}}\ \text{pieces}.
$$

如果没跟上，只要记住：**用 $2^m$ 个一样宽的片段去拟合 $x^2$，片段数至少要达到 $\dfrac{1}{2\sqrt{\varepsilon}}$。**

这个结果比第一堂课对一般函数得到的 $L/\varepsilon$ **还要小**。一边是除以 $\varepsilon$，一边是除以 $\sqrt{\varepsilon}$，所以按 big O，这一项比较小。这也合理：第一堂课讨论的是任意函数的一般情况，这里只讨论 $x^2$，利用了 $x^2$ 的特性，所以需要比较少的片段。

### 6.3 浅层网络拟合 $x^2$ 需要 $O(1/\sqrt{\varepsilon})$ 个神经元

![浅层拟合 x 平方：神经元数为 O 的 1 除以根号 epsilon](slides/19_shallow_neurons_sqrt.webp)

浅层网络里，老师先前的笨办法是**两个 ReLU 才产生一个 piece**；有时候一个 ReLU 就可以产生一个 piece。无论如何，神经元数目和片段数目只差一个常数，所以浅层网络要拟合 $f(x)=x^2$，至少需要

$$
O\!\left(\frac{1}{\sqrt{\varepsilon}}\right)
$$

个 neuron。

---

## 7. 深层构造：用斜线减去一串三角形

深层厉害的地方是：**要制造这么多 piece，并不需要这么多 neuron。**

### 7.1 $f_1$：斜率为 1 的直线减去一个三角形

![用斜线减去高度为四分之一的三角形得到 f1，再减去两个小三角形得到 f2](slides/20_construct_by_subtracting_triangles.webp)

要产生 $f_1(x)$，只需要把一条**斜率是 $1$ 的斜线**，减去一个三角形。

老师在黑板上说明差在哪里：

- 在 $x=0.5$ 处，$x^2$ 的高度是 $(0.5)^2=0.25$。
- $f_1$ 在这一点也经过 $(0.5,0.25)$，因为它连接 $(0,0)$、$(0.5,0.25)$、$(1,1)$。
- 斜率是 $1$ 的直线在 $x=0.5$ 处高度是 $0.5$。
- 所以两者的差距是 $0.5-0.25=0.25$。

这个差在头尾都是 $0$，中间最大是 $0.25$。从斜线里减掉这一块，就得到 $f_1(x)$。老师说这块虽然看起来不像标准三角形，但它就是三角形。

可以写成

$$
f_1(x)=x-\frac14\bigl(1-\lvert 1-2x\rvert\bigr),\qquad x\in[0,1].
$$

核对：$x=0.5$ 时，$0.5-0.25=0.25$；$x=0.25$ 时，$0.25-\frac14\cdot\frac12=0.125$，而 $f_1$ 在 $[0,0.5]$ 上是 $y=0.5x$，也等于 $0.125$。

### 7.2 $f_2$：再减去两个高度相同的小三角形

要制造 $f_2(x)$，再产生一个有**两个锯齿**的形状：

- 先从斜线减去第一个三角形，得到蓝色的 $f_1$；
- 再减去第二组两个锯齿三角形，就得到 $f_2(x)$。

课堂问答：有同学问这两个三角形。老师回答：**它们的高度是一样的**，可以自己 check。这个图很难画，不相信就回去核对。

### 7.3 $f_m$：依次减去 $1,2,4,\ldots$ 个三角形

要产生 $f_m(x)$，就从这条斜线开始：

- 减掉 $1$ 个三角形；
- 再减掉 $2$ 个三角形；
- 再减掉 $4$ 个三角形；
- 再减掉 $8$ 个三角形；
- 一直减下去。

高度也要一起考虑。投影片上的标注是：

| 这一步减去的锯齿 | 高度 |
|---|---|
| 第一个三角形 | $1/4$ |
| 两个三角形 | $1/16$ |
| 最后一组 | $1/4^m$ |

第 $j$ 步减去 $2^{j-1}$ 个三角形，高度是 $1/4^j$。因此最后一步是 $2^{m-1}$ 个三角形，高度 $1/4^m$。老师口头说“直到减到 $2^m$ 个三角形”，以及“第 $m$ 层可以制造有 $2^m$ 个三角形的锯齿”，和“$2^m$ 条线段”的计数容易混在一起。见文末核对。

### 7.4 三角形从哪里来：把 V 和 W 翻过来

这些三角形正好是前面折叠出来的锯齿翻过来：

- 第一层用绝对值 neuron，也就是两个 ReLU，制造出一个 **V**。把 V 乘上一个负号，并做平移，就变成一个三角形。
- 第二层制造出一个 **W**。把 W 翻过来，就变成 **M**，也就是两个三角形。
- 一直到第 $m$ 层，得到更密的锯齿。

所以要制造 $f_m(x)$，只需要一个有 **$m$ 层**的 ReLU network。

斜线本身甚至不需要 activation function：input 等于 output，就是原来的 $x$。然后

$$
f_m(x)=x-(\text{按比例缩放后的 }a_1)-(\text{按比例缩放后的 }a_2)-\cdots-(\text{按比例缩放后的 }a_m).
$$

老师特别注明：**中间要乘上适当的 scalar**，因为每一层锯齿的高度要调成 $1/4,1/16,\ldots,1/4^m$。这里的“乘上负号”是把朝下的 V、W 翻成朝上的三角形；真正减掉的是翻过来并缩放过的锯齿。

![深层用 O(m) 个神经元和 O(m) 层制造 fm，代入后变成对数](slides/21_deep_log_neurons.webp)

投影片把这条链画成：

- 输入 $x$ 依次经过绝对值单元，得到 $a_1$、$a_2$、$\ldots$、$a_m$；
- $a_1$ 有 $2^1$ lines，对应高度 $1/4$ 的一个三角形；
- $a_2$ 有 $2^2$ lines，对应高度 $1/16$ 的两个三角形；
- $a_m$ 有 $2^m$ lines，对应高度 $1/4^m$ 的锯齿；
- 每一项前面都有一个减号，从斜线 $f_m(x)$ 的构造图上方那条斜线开始相减。

因此：

- 制造 $f_m(x)$ 只需要 $m$ 个 layer；
- 神经元数目是 $O(m)$；
- 层数也是 $O(m)$。

把达到误差 $\varepsilon$ 所需的

$$
m\ge -\frac12\log_2\varepsilon-1
$$

代进去。$-1/2$ 可以放进对数：

$$
-\frac12\log_2\varepsilon=\log_2\frac{1}{\sqrt{\varepsilon}}.
$$

所以只需要

$$
O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)
$$

个 neuron，以及同样量级的 layer，就可以逼近 $y=x^2$。

如果前面没跟上，只要记住：**deep network 可以轻易产生这种锯齿，所以可以轻易拟合 $y=x^2$，而且比用 shallow network 所需的 neuron 少很多。**

---

## 8. 为什么只讨论 $y=x^2$ 并不局限

老师预想到一个问题：只考虑 $y=x^2$，会不会非常 limited？他认为不会，因为 $y=x^2$ 有很多妙用。

### 8.1 Square Net

![Square Net：用对数数量的神经元计算平方](slides/22_square_net.webp)

只要

$$
O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)
$$

个 neuron，就可以制造一个 **Square Net**。它不像现在很多名字很炫的网络去做复杂的事，它做的事情就是**乘平方**：输入 $x$，输出 $x^2$，误差小于等于 $\varepsilon$。

### 8.2 Multiply Net：三个 Square Net 拼出乘法

![Multiply Net：用三个 Square Net 计算两个数的乘积](slides/23_multiply_net.webp)

有了 Square Net，就可以制造 **Multiply Net**：给它 $x_1$、$x_2$，输出 $x_1x_2$。

依据的恒等式是

$$
x_1x_2=\frac12\left[(x_1+x_2)^2-x_1^2-x_2^2\right].
$$

展开右边即可验证：

$$
(x_1+x_2)^2-x_1^2-x_2^2=2x_1x_2.
$$

拼法：

1. 把 $x_1+x_2$ 送进一个 Square Net，得到 $(x_1+x_2)^2$；
2. 把 $x_1$ 单独送进一个 Square Net，得到 $x_1^2$；
3. 把 $x_2$ 单独送进一个 Square Net，得到 $x_2^2$；
4. 三项按上式组合，并乘上 $1/2$，得到 $x_1x_2$。投影片上三条支路的系数分别是 $\times 0.5$、$\times -0.5$、$\times -0.5$。

所以只要会做 Square Net，用**三个** Square Net 就能拼出 Multiply Net，也就是用大约三倍的 neuron。大 O 的复杂度不变，因为只是前面乘上一个常数。

### 8.3 Power Net 与多项式

![多项式：用各个 Power Net 加权求和](slides/24_polynomial.webp)

会做 Multiply Net 以后，就可以做多项式。至少可以先做 $y=x^n$：

- 用一个 Square Net，把 $x$ 变成 $x^2$；
- 用 Multiply Net，把 $x^2$ 和 $x$ 乘起来，变成 $x^3$；
- 再把 $x^3$ 和 $x$ 乘起来，变成 $x^4$；
- 如此继续。

这不是唯一的方法。例如也可以只用 Square Net 算出 $x^4$，因为 $x^4=(x^2)^2$。总之，有了 Square Net 和 Multiply Net，就可以算 $y=x^n$。

把能把输入 $x$ 变成 $x^n$ 的模块叫做 **Power($n$) Net**。每一个这样的 block，所需神经元的复杂度仍是

$$
O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right).
$$

有了 Power($n$) Net，就可以产生多项式：

$$
y=a_nx^n+a_{n-1}x^{n-1}+\cdots+a_0.
$$

做法是：用 Power($n$) Net 产生 $x^n$，前面乘上 $a_n$；用 Power($n-1$) Net 产生 $x^{n-1}$，前面乘上 $a_{n-1}$；全部加起来。

多项式够不够一般？老师说：**多项式就够一般了。** 可以用多项式去拟合其他 continuous function。投影片底部写着：Use polynomial function to fit other functions。

于是路线是：

1. deep structure 可以用 $O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)$ 个 neuron 做出 $x^2$；
2. 由此做出乘法、幂和多项式；
3. 再用多项式拟合其他函数。

老师在收束时又说了一次：$x^2$ 只要 $O\!\left(\log_2\frac{1}{\varepsilon}\right)$ 个 neuron。因为

$$
\log_2\frac{1}{\varepsilon}=2\log_2\frac{1}{\sqrt{\varepsilon}},
$$

两者只差常数 $2$，在大 O 意义下相同。

### 8.4 这只是表示能力，还不是优化问题

老师主动回应一个可能的质疑：实际上网络的参数不是这样手设出来的，而是 **learn** 出来的。

- 现在还没有讨论那个问题。
- 现在只讨论：假设要拟合某一个函数，**有没有办法做到**，也就是这个结构能不能表示出来。
- 实际上找不找得到那组参数，是 **optimization** 问题，之后才讨论，不是今天的问题。

---

## 9. 这样还不足以证明 deep 比较好

![深与浅的神经元需求对比，以及猎人漫画中的状态范围](slides/25_deep_vs_shallow_not_sufficient.webp)

目前得到的结果是，拟合 $y=x^2$ 时：

- shallow 的神经元数目是 $O(1/\sqrt{\varepsilon})$；
- deep 的神经元数目是 $O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)$。

投影片把这两条曲线画在一起，横轴是 $\varepsilon$。$\varepsilon$ 越小，两条曲线都上升，但浅层那条升得快得多。

两者的差距里有一个 log。老师说，它们中间有 **exponential 的差距**：

- 要达到同样的 error，deep 需要的 neuron，大约是 shallow 需要的 neuron **再取 log**；
- 或者说，deep 用某个数量的 neuron 达到某个 accuracy 时，shallow 要 **exponential 多**的 neuron 才能达到那个 accuracy。

但是，**这样的讨论是不足够的。**

老师借用《猎人》第二十卷里比司吉的说法。投影片上的漫画文字大意是：战斗力会受环境、体能、状况影响；就算最佳状态能发挥的力量一样，在什么状况下能发挥多少也不一定。每个人的能力其实是一个 **range**。

如果拿 C 和 A 比较：

- A 正好被找到一个状况特别差的 case；
- C 正好被找到一个状况特别好的 case；
- 于是看起来 C 可以赢过 A。

但这只是因为 A 选到了特别差的状况。**也许 A 在最佳状态时，可以打爆 C。**

对应到这里：

- 刚才说 shallow 需要这么多 neuron，只是说**我们想出的一种方法**需要这么多 neuron。
- 这不代表那是最佳解。有这么多 neuron 时可以拟合 $y=x^2$，并不代表一定要那么多才能拟合，也许比较少的 neuron 就可以。
- 现在看到的，可能是 shallow network 很糟的状态。它其实像漫画里的 A：也许竭尽全力时可以打爆 deep，只是我们不知道。

所以下一段要问的问题是：**如果让 shallow network 竭尽全力，它能不能打爆 deep？**

---

## 核心直觉与工程经验

1. **万能逼近不等于有效率。** 浅层网络能表示任意函数，但要问的是需要多少神经元。上一讲的一般上界是 $O(L/\varepsilon)$；本讲关心 deep 能不能用更少的参数做到同样的事。

2. **比喻只能提供直觉。** 两行查表程序、SVM 加 kernel、两层逻辑门、parity check 的 $O(2^d)$ 对 $O(d)$，都说明“能做”和“做得精简”不是一回事。老师明确说 parity check 只是比方，不是神经网络的证明。

3. **ReLU 网络是分段线性的。** 每个神经元有“输出为 0”和“输入等于输出”两种模式。所有神经元模式的组合叫 activation pattern。一种 pattern 对应一个线性函数，所以 $N$ 个神经元最多 $2^N$ 个 pattern，这是线性片段数的上界。

4. **上界经常达不到。** 一层两个 ReLU 按组合有 4 种 pattern，实际只有 3 个 piece。单隐藏层、$n$ 个神经元时，片段数是 $O(n)$，大约 $n+1$，不是 $2^n$。

5. **深度的优势来自反复折叠。** 一个绝对值单元等于两个 ReLU，把区间对折。一层得到 V，两层得到 W，三层得到两个 W。每加一层，线段数翻倍。宽度为 2、深度为 $H$ 时有 $2^H$ 段；宽度为 $K$ 时至少有 $K^H$ 段。**深度在指数上，宽度在底数上。**

6. **折叠产生的片段有规则。** 它像折纸，也像雪花：不断复制原来的 pattern，而不是随机切分。MNIST 实验里，固定宽度加深时，路径穿过的片段数在对数坐标上近似直线上升，也就是指数增加；固定深度加宽时，曲线几乎不变。

7. **靠近输入的层更关键。** 折纸的第一次对折最重要。CIFAR-10 上，噪声加在第 7 层几乎不影响准确率，加在第 1 层会让准确率崩掉。只训练第一层、其余层保持随机，MNIST 上仍可到约 $90\%$；只训练最后一层则明显更差。工程上，这提醒我们：前面层的初始化、数值稳定和扰动，往往比后面层更敏感。

8. **片段多，不等于已经证明拟合更好。** 要比较拟合能力，必须把“需要多少片段才能把误差压到 $\varepsilon$”和“制造这些片段要多少神经元”接起来。

9. **对 $x^2$ 的等距折线逼近。** 最大误差出现在每段中点，大小是 $(\text{段宽})^2/4$。$2^m$ 段时，误差为 $2^{-2m-2}$。要让它不超过 $\varepsilon$，需要

$$
m\ge -\frac12\log_2\varepsilon-1,\qquad 2^m\ge\frac{1}{2\sqrt{\varepsilon}}.
$$

浅层神经元数因此是 $O(1/\sqrt{\varepsilon})$。

10. **深层用减法复用锯齿。** $f_1$ 等于斜线 $y=x$ 减去高度 $1/4$ 的三角形；$f_2$ 再减去两个高度 $1/16$ 的三角形。第 $j$ 步减去 $2^{j-1}$ 个高度 $1/4^j$ 的三角形。这些锯齿正是各层绝对值单元的输出翻过来再缩放。于是 $m$ 层、$O(m)$ 个神经元就能造出 $f_m$，代入后变成 $O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)$。

11. **平方可以生成乘法、幂和多项式。**

$$
x_1x_2=\frac12\left[(x_1+x_2)^2-x_1^2-x_2^2\right].
$$

三个 Square Net 组成一个 Multiply Net。反复相乘得到 $x^n$，再加权求和得到多项式。多项式可以逼近连续函数，所以从 $x^2$ 出发并不只是一个玩具例子。常数倍不改变大 O。

12. **表示能力与优化要分开。** 本讲构造的是“存在一组参数，使网络表示出这个函数”。参数能不能被训练找到，是 optimization，留到后面。

13. **不要把一种构造当成最佳下界。** 浅层需要 $O(1/\sqrt{\varepsilon})$ 个神经元，说的是某一种等距分段构造。浅层若有更好的非等距或更聪明的构造，结论可能改变。下一讲要问：让浅层网络竭尽全力，它能不能追上 deep。

---

## 公式与数字核对 / 口播勘误

1. **上一讲的神经元数。** 老师说上一讲得到的数目是 $L/\varepsilon$，又说笨办法用两个神经元才造一条直线，所以写成 $O(L/\varepsilon)$。第 01 讲笔记按每段两个 ReLU 写成 $2L/\varepsilon$。两者只差常数，大 O 相同。

2. **第一层 V 的右半段。** 口播在 $1/2$ 到 $1$ 之间说“$a_1$ 从 $1/2$ 逐渐上升到 $1$”。按投影片和前后文，谷底是 $0$，应是**从 $0$ 上升到 $1$**。

3. **分析第一段时的区间。** 口播说“考虑第一个片段，$x$ 从 $0$ 变到 $1/2$”，但正在分析的是 $0$ 到 $1/4$。随后又说“$x$ 从 $0$ 到 $1/4$ 这段距离，$a_2$ 从 $1$ 变到 $0$”。以 $0$ 到 $1/4$ 为准。

4. **$f_2$ 的第一段。** 字幕在“从 $0$ 到 $1/2$”后注明“此处口误，应为 $1/4$”。四段是 $0$ 到 $1/4$、$1/4$ 到 $1/2$、$1/2$ 到 $3/4$、$3/4$ 到 $1$。

5. **“7 个 neuron”。** 产生 100 个线段时，$2^7=128\ge 100$，需要 7 层绝对值单元。老师说“只要 7 个 neuron”。每个绝对值单元由 2 个 ReLU 组成，所以若按 ReLU 计数是 14 个。浅层对照是约 200 个 neuron。

6. **投影片蓝字笔误。** “Depth has much larger influence than depth.” 第二个 depth 按上下文应为 **width**：深度的影响远大于宽度。

7. **三角形个数。** $a_j$ 有 $2^j$ 条线段。翻成锯齿后，第 $j$ 组有 $2^{j-1}$ 个三角形：第一组 1 个，第二组 2 个，第 $m$ 组 $2^{m-1}$ 个。口播“直到减到 $2^m$ 个三角形”“第 $m$ 层可以制造有 $2^m$ 个三角形”，把线段数和三角形数说成了同一个 $2^m$。投影片最后一组标的是 $2^m$ lines，高度 $1/4^m$。

8. **$f_1$ 与斜线的最大差距。** 老师先算出 $0.5-0.25=0.25$，后面又说“中间差距最大是 $0.5$”。最大差距是 **$0.25=1/4$**，与投影片上第一个三角形的高度 $1/4$ 一致。

9. **误差公式可以自行核对。** 在宽度为 $h$ 的一段上，连接 $x^2$ 两端的弦与 $x^2$ 的差是 $(x-a)(b-x)$，最大值在中点，等于 $h^2/4$。$h=2^{-m}$ 时，

$$
\max\lvert x^2-f_m(x)\rvert=\frac{2^{-2m}}{4}=2^{-2m-2}.
$$

令 $2^{-2m-2}\le\varepsilon$，得到

$$
m\ge -\frac12\log_2\varepsilon-1,
$$

与投影片一致。再取 $2^m$，得到

$$
2^m\ge\frac{1}{2\sqrt{\varepsilon}}.
$$

10. **对数的两种写法。** 投影片和主要推导写 $O\!\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)$。结尾口播说 $x^2$ 只要 $O\!\left(\log_2\frac{1}{\varepsilon}\right)$ 个 neuron。因为 $\log_2(1/\varepsilon)=2\log_2(1/\sqrt{\varepsilon})$，大 O 下相同。

11. **噪声实验的“正确率 100%”。** 老师说本来正确率是 $100\%$。图的纵轴从 $0.1$ 到 $1.0$，深层曲线贴近 $1.0$，按“接近满分”理解即可。

12. **只训练一层的实验数据集。** 老师说“如果没记错，应该是做在 MNIST 上面”。左图标题明确是 CIFAR 10；右下小图没有写出数据集名称。

13. **漫画出处。** 口播“列人第 20 集”，投影片写的是**《猎人》第二十卷**。

14. **parity check 页。** 老师说这一页略过、可以自己看。笔记仍根据画面整理了真值表、$O(2^d)$ 与 $O(d)$，因为它是视频中实际出现的投影片。

15. **源画面比例。** 视频源是 $960\times 720$，比例 $4:3$。截图先用 lanczos 等比放大到 $1440\times 1080$，再左右各补 $240$ 像素黑边，得到完整 $1920\times 1080$，没有裁切。部分投影片本身左右就有黑边，这是原画面的一部分。
