# 李宏毅《Deep Learning Theory》第 03 讲：Deep Learning Theory 1-3: Is Deep better than Shallow?

- 视频：https://www.youtube.com/watch?v=qpuLxXrHQB4
- 时长：26:17
- 讲者：李宏毅（Hung-yi Lee）
- 本讲主题：**深层网络是不是比浅层网络更好？** 上一讲已经说明，浅层 ReLU 网络可以拟合任意函数，但可能需要很多神经元。这一讲反过来问：**浅层网络就算使尽全力，最少要用多少神经元，才能把 $y=x^2$ 拟合到误差 $\varepsilon$ 以内？** 结论是：即使给浅层网络各种“不公平的优势”，它仍然至少需要 **$O(1/\sqrt{\varepsilon})$** 个神经元；而深层网络用 **$O(\log_2 1/\sqrt{\varepsilon})$** 个神经元就能做到。因此，**deep 比 shallow 好，而且好到指数级**。

![课程标题页 Is Deep better than Shallow](slides/01_title.webp)

老师开场说：接下来要看的，就是 **shallow network 竭尽全力的状态**，也就是浅层网络在最理想情况下到底能做到多好。

---

## 1. 问题设定：用最少的线性片段拟合 $y=x^2$

前面已经反复讲过：**一个 ReLU network 就是一个 piecewise linear function（分段线性函数）**。

- 如果是 **shallow network**，**每一个线性片段至少需要一个 neuron 才能制造出来**。
- 所以，**片段数目越少，需要的神经元就越少**。
- 现在要拟合的目标函数是 **$y=x^2$**。问题变成：**最少要多少个片段，才能把 $y=x^2$ 拟合好？**

### 1.1 以前的做法：线段首尾都接在目标曲线上

以前制造分段线性函数时，做法是：

1. 把目标函数（红色曲线）拿出来；
2. 在上面取几个点；
3. 把这些点连起来。

这样得到的折线，就是用来拟合目标函数的 piecewise linear function。它的特点是：**每一段黑色线段的头和尾，都被强迫接在目标曲线上**。

### 1.2 能不能做得更好：线段不必首尾相接

![可达成的连续折线与允许不连续的梦幻状态](slides/02_achievable_vs_dream.webp)

老师问：**能不能做得更好呢？** 假设是可以的。

更好的做法是：**不要让这些线段的头和尾都跟红色曲线相接**。把这条直线往下挪一点，让它不必头接在一起、也不必尾接在一起。投影片底部写着：

> The lines do not have to connect the end points.

从投影片上看：

- **左边**标着 **可達成**：黑色折线的端点落在红色曲线上，线段之间是连续接起来的。蓝色竖线标出某一处的误差。
- **右边**标着 **夢幻狀態**：黑色线段被往下挪，端点不再落在红色曲线上。旁边写着 **Smaller error**，并且用绿圈标出 **Not continuous**。

直觉上，左边那种“首尾都接在目标线上”的误差比较大；右边这种允许线段离开端点的做法，**误差比较小**。

### 1.3 梦幻状态：ReLU 其实做不出不连续的输出

有人可能会问：左边这个状态确实可以用 ReLU 网络产生；但右边这边出现了**不连续**的地方，**ReLU 能够产生不连续的 output 吗？**

老师说，仔细想想，**应该是没有办法的**。ReLU 网络表示的分段线性函数是连续的，每一段都必须和相邻的一段接在一起。

没关系。右边这个状态就是它的**梦幻状态**，老师开玩笑说，就像“在梦中可以使出彗星的一击”。虽然实际上只能让每一段都接在一起，因为函数必须连续，但这里先假设梦幻状态**不需要连续**，看看在不需要连续的情况下，到底需要多少个片段，才能拟合 $x^2$。

**梦幻状态下可以有比较小的 error。** 这是故意给浅层网络的优惠：先放宽它做不到的限制，再看它最多能好到什么程度。如果连这种放宽后的下界都已经比深层网络差，那真实的浅层网络只会更差或一样差，不可能更好。

### 1.4 误差标准：从最大差距改成 $L_2$ 平均误差

投影片右上角写了两个误差条件：

$$
\max_{0\le x\le 1}\lvert f(x)-f^*(x)\rvert\le \varepsilon
$$

$$
\sqrt{\int_0^1 \lvert f(x)-f^*(x)\rvert^2\,dx}\le \varepsilon
\qquad\text{Use Euclidean}
$$

老师提醒之前讲过的关系：

- **满足上面这个条件，就自动满足下面这件事情。**
- **满足下面这件事情，不见得满足上面这件事情。**

原因是：上面要求的是两者的**最大差距** $\le \varepsilon$。下面的积分可以看成一种**平均**。如果最大差距已经 $\le \varepsilon$，平均也会 $\le \varepsilon$；但**平均 $\le \varepsilon$，并不代表最大差距 $\le \varepsilon$**。

这一讲**不管最大差距，只看平均能不能 $\le \varepsilon$**，也就是只考虑这个积分，只考虑 **Euclidean norm（欧几里得范数，也就是 $L_2$ 范数）**。

如果有人觉得这和前面的设定不一样、不太能比，老师说没关系：**这是再给 shallow network 一些 benefit**。就好像裁判通通都是自己人，给它各种优势、各种不可能达成的梦幻状态，看它在这么多优势之下到底可以做到多好。

所以，这一讲对浅层网络同时给了两个优惠：

1. **允许分段不连续**，线段不必首尾接在目标曲线上；
2. **误差只要求 $L_2$ 平均误差 $\le \varepsilon$**，不要求最大误差 $\le \varepsilon$。

---

## 2. 一段直线的最小误差：$e^2=l^5/180$

![一段长度为 l 的区间上，用直线拟合 x 平方的最小平方误差](slides/03_one_piece_min_error.webp)

现在问：假设红色曲线是 $y=x^2$，在上面取一个片段。

- 片段长度是 **$l$**；
- 起始位置是 **$x_0$**；
- 终止位置是 **$x_0+l$**。

要用某一条直线去拟合红色的 $y=x^2$，到底可以拟合多好？这条直线就是刚才说的梦幻状态：**不需要头对头，不需要尾对尾，它可以是任何一条直线**。问题是：在给定 $l$ 的情况下，可以拟合到多好？

这就是解下面这个问题。平方误差定义为

$$
e^2=\int_{x_0}^{x_0+l}\bigl(x^2-(ax+b)\bigr)^2\,dx
$$

其中 $a$ 和 $b$ 还不知道。积分的是 $x^2$ 与直线 $ax+b$ 的差距的平方。然后**找出一组 $a$ 和 $b$，让 $e^2$ 最小**。

老师说接下来就是“怒算一波”，并请大家回去检查有没有算错。算出来的结果是：

$$
\min_{a,b} e^2=\frac{l^5}{180}
$$

如果这个结果不对，再告诉他。他没有把计算过程写出来，“不然你等一下听了就生气了”。

这个结果很神奇：**给定一个长度为 $l$ 的线段，如果考虑的是 $y=x^2$，那么在任何区间里面，最小误差都只跟 $l$ 有关，与区间从哪里开始无关。最小的 $e^2$ 就是 $l^5/180$。**

### 2.1 补充推导：为什么最小平方误差是 $l^5/180$

下面把老师略过的计算补上，方便核对。

把区间平移到以中点为原点。令

$$
c=x_0+\frac{l}{2},\qquad u=x-c
$$

则积分区间变成 $u\in[-l/2,l/2]$，并且

$$
x^2=(u+c)^2=u^2+2cu+c^2
$$

$2cu+c^2$ 本身就是 $u$ 的一次函数，可以被直线 $ax+b$ 吸收。因此，用任意直线逼近 $x^2$ 的最小平方误差，等于用任意直线逼近 $u^2$ 的最小平方误差。

$u^2$ 是偶函数。在对称区间上，最佳直线逼近不会含有奇函数部分，所以最佳逼近是一个常数 $b$。于是问题化为

$$
\min_b\int_{-l/2}^{l/2}(u^2-b)^2\,du
$$

对 $b$ 求导并令其为零：

$$
\int_{-l/2}^{l/2}(u^2-b)\,du=0
$$

$$
\int_{-l/2}^{l/2}u^2\,du=2\cdot\frac{1}{3}\left(\frac{l}{2}\right)^3=\frac{l^3}{12}
$$

所以

$$
b=\frac{l^2}{12}
$$

最小平方误差为

$$
\begin{aligned}
e^2
&=\int_{-l/2}^{l/2}\left(u^2-\frac{l^2}{12}\right)^2\,du\\
&=\int u^4\,du-2\cdot\frac{l^2}{12}\int u^2\,du+\frac{l^4}{144}\cdot l
\end{aligned}
$$

分别计算：

$$
\int_{-l/2}^{l/2}u^4\,du=2\cdot\frac{1}{5}\left(\frac{l}{2}\right)^5=\frac{l^5}{80}
$$

$$
2\cdot\frac{l^2}{12}\cdot\frac{l^3}{12}=\frac{l^5}{72},\qquad \frac{l^4}{144}\cdot l=\frac{l^5}{144}
$$

因此

$$
e^2=\frac{l^5}{80}-\frac{l^5}{72}+\frac{l^5}{144}
$$

通分到 $720$：

$$
\frac{1}{80}=\frac{9}{720},\qquad \frac{1}{72}=\frac{10}{720},\qquad \frac{1}{144}=\frac{5}{720}
$$

$$
e^2=\frac{9-10+5}{720}l^5=\frac{4}{720}l^5=\frac{l^5}{180}
$$

这与投影片上的红色结果一致。它也解释了为什么误差与 $x_0$ 无关：$x^2$ 的二阶导数是常数 $2$，弯曲程度处处相同，所以同样长度的区间，最佳直线拟合的平方误差都一样。

---

## 3. 直觉：把函数看成向量，做投影

![把函数看成向量后，用投影求最佳线性组合](slides/04_projection_intuition.webp)

如果这一段没有听懂，老师说没关系，“没听懂就算了”。他给的方向来自线性代数。

线性代数里学过：有两个向量 $\vec{w}$ 和 $\vec{u}$，希望找它们的线性组合 $a\vec{w}+b\vec{u}$，让这个新向量和 $\vec{v}$ 的距离越近越好：

$$
\min_{a,b}\lVert \vec{v}-(a\vec{w}+b\vec{u})\rVert^2
$$

做法是找出 $\vec{w}$ 和 $\vec{u}$ 展开的空间。如果它们是正交基，可以直接展开；如果不是，就另外想办法。总之，把 $\vec{v}$ **投影**到这个空间上，就能知道最佳的 $a\vec{w}+b\vec{u}$ 是哪一个。

线性代数课本的最后一章会说：**每一个 function 都是一个 vector**，线性代数里的运算也可以用来处理函数。于是把对应关系换成：

| 线性代数里的向量 | 这里对应的函数 |
|---|---|
| $\vec{v}$ | $f_v=x^2$ |
| $\vec{w}$ | $f_w=x$ |
| $\vec{u}$ | $f_u=1$ |

现在要找一组 $a$ 和 $b$，把 $f_w$ 和 $f_u$ 做线性组合，让它和 $f_v$ 越接近越好：

$$
\min_{a,b}\lVert f_v-(a f_w+b f_u)\rVert^2
$$

两个函数之间的距离，就定义为从 $x_0$ 积到 $x_0+l$ 的差的平方：

$$
e^2=\int_{x_0}^{x_0+l}\bigl(x^2-(ax+b)\bigr)^2\,dx
$$

然后找出 $a f_w+b f_u$ 展开的空间，把 $f_v$ 投影到这个空间上，就可以找出 $a$ 和 $b$。再“怒算一波”就结束了。

投影片左边画的是向量投影：$\vec{v}$ 投到由 $\vec{w}$、$\vec{u}$ 张成的方向上，得到蓝色的 $a\vec{w}+b\vec{u}$，虚线表示残差与该平面垂直。右边是同样的图，只是把向量换成函数 $f_v$、$a f_w+b f_u$。

总之，无论如何，算出来的结果仍然是：**error 是 $l^5/180$**。这里的 error 指的是最小的 $e^2$。

---

## 4. 有 $n$ 个片段时，最好的分配是等长

![把 0 到 1 切成 n 段，等长分配使总误差最小](slides/05_n_pieces_equal_segment.webp)

接下来假设可以放 **$n$ 个线段**。问题是：**如何分配这 $n$ 个线段，使误差越小越好？如果可以，最小能小到什么地步？**

在 $0$ 到 $1$ 之间切 $n$ 个线段。这些线段**不用一样长**，只要想办法分配 $l_1$ 到 $l_n$ 的长度，让最后的误差最小。

唯一的约束是它们的总长度等于 $1$：

$$
\sum_{i=1}^{n} l_i=1
$$

因为考虑的区间就是 $0$ 到 $1$，把它分成 $n$ 份，每份长度是 $l_1,l_2,\ldots,l_n$。

由上一节，若某一段长度是 $l_i$，这一段的最小平方误差是

$$
(e_i)^2=\frac{l_i^5}{180}
$$

所以

$$
(e_1)^2=\frac{l_1^5}{180},\qquad
(e_2)^2=\frac{l_2^5}{180},\qquad
(e_3)^2=\frac{l_3^5}{180}
$$

以此类推。总的平方误差是各段平方误差之和：

$$
E^2=\sum_{i=1}^{n}(e_i)^2=\sum_{i=1}^{n}\frac{l_i^5}{180}
$$

问题变成：在 $\sum_{i=1}^{n} l_i=1$ 的限制下，怎么分配 $l_1$ 到 $l_n$，使这个总和最小。目标函数是 $y=x^2$，并且现在只能用 $n$ 个片段。

老师问大家有没有问题，然后说：**就算没有证明，直觉也知道答案是平均分配。** 为什么？他先说“没有为什么，平均分配就……”，又说等一下告诉大家为什么，但猜大家大概也不想知道。直觉上，平均分配会让 $E^2$ 最小。

如果平均分配：

$$
l_i=\frac{1}{n}
$$

代入后

$$
E^2=\sum_{i=1}^{n}\frac{(1/n)^5}{180}
$$

这一项重复 $n$ 次，所以乘上 $n$：

$$
E^2=n\cdot\frac{1}{180}\cdot\frac{1}{n^5}=\frac{1}{180}\cdot\frac{1}{n^4}
$$

投影片上写的是：

> The best way is “equal segment”

$$
E^2=\sum_{i=1}^{n}\frac{(1/n)^5}{180}=\frac{1}{180}\frac{1}{n^4}
$$

---

## 5. 用 Hölder 不等式证明等长最优

![Hölder 不等式以及代入长度后的下界](slides/06_holder_inequality.webp)

有人可能会问为什么要平均分配。老师说这里有一个 **warning of math**，用 **Hölder 不等式** 说明为什么平均分配最好。前面每一项都有一个 $180$，这个常数不重要，不会影响最优分配，所以只要看怎样让

$$
\sum_{i=1}^{n} l_i^5
$$

最小。

### 5.1 Hölder 不等式本身

给定 $\{a_1,a_2,\ldots,a_n\}$ 和 $\{b_1,b_2,\ldots,b_n\}$，以及满足

$$
\frac{1}{p}+\frac{1}{q}=1
$$

的 $p$ 和 $q$，有

$$
\sum_{i=1}^{n}\lvert a_i b_i\rvert
\le
\left(\sum_{i=1}^{n}\lvert a_i\rvert^p\right)^{1/p}
\left(\sum_{i=1}^{n}\lvert b_i\rvert^q\right)^{1/q}
$$

口播里有一处把 $p$ 说成了 $t$，投影片上写的是 $p$，以投影片为准。

### 5.2 代入 $a_i=l_i$、$b_i=1$

把 $a_1,\ldots,a_n$ 换成 $l_1,\ldots,l_n$，把 $b_1,\ldots,b_n$ 全部换成 $1$。

- $a_i b_i=l_i\cdot 1=l_i$；
- $l_i$ 是线段长度，一定是正的，所以绝对值可以去掉。

得到

$$
\sum_{i=1}^{n} l_i
\le
\left(\sum_{i=1}^{n} l_i^p\right)^{1/p}
\left(\sum_{i=1}^{n} 1^q\right)^{1/q}
$$

根据约束，$\sum_{i=1}^{n} l_i=1$。右边第二个因子里，$\sum_{i=1}^{n} 1^q=n$，所以这一项是 $n^{1/q}$。于是

$$
1\le \left(\sum_{i=1}^{n} l_i^p\right)^{1/p} n^{1/q}
$$

把 $n^{1/q}$ 移到左边，变成

$$
n^{-1/q}\le \left(\sum_{i=1}^{n} l_i^p\right)^{1/p}
$$

两边同时取 $p$ 次方：

$$
n^{-p/q}\le \sum_{i=1}^{n} l_i^p
$$

### 5.3 把指数 $-p/q$ 化成 $1-p$

由

$$
\frac{1}{p}+\frac{1}{q}=1
$$

左右同乘 $p$：

$$
1+\frac{p}{q}=p
$$

所以

$$
-\frac{p}{q}=1-p
$$

投影片右下角写着 $p=5$。代入后

$$
\sum_{i=1}^{n} l_i^5\ge n^{1-5}=n^{-4}
$$

也就是说，$\sum l_i^5$ 的最小值是 $n^{-4}$，这和直觉“每一段一样长会最小”一致。等号在 $l_i=1/n$ 时取到。

老师说这部分不重要，如果刚刚没听懂，真的就算了。

---

## 6. 要让误差不超过 $\varepsilon$，浅层至少需要多少神经元

![由最小误差反解所需片段数，得到至少 O 一除以根号 epsilon 个神经元](slides/07_neurons_needed.webp)

现在得到的结果是：$E^2$ 的最小值是

$$
E^2=\frac{1}{180}\cdot\frac{1}{n^4}
$$

所以 $E$ 的最小值是

$$
E=\sqrt{\frac{1}{180}}\cdot\frac{1}{n^2}=\sqrt{\frac{1}{180\,n^4}}
$$

这是误差的 **lower bound（下界）**。希望这个下界小于等于给定的误差 $\varepsilon$：

$$
E=\sqrt{\frac{1}{180}}\frac{1}{n^2}\le \varepsilon
$$

把 $n^2$ 移上去、把 $\varepsilon$ 移下去：

$$
n^2\ge \sqrt{\frac{1}{180}}\frac{1}{\varepsilon}
$$

再开一次根号：

$$
n\ge \sqrt[4]{\frac{1}{180}}\sqrt{\frac{1}{\varepsilon}}
$$

所以需要这么多个线性片段，才能让 error $\le \varepsilon$。

在 shallow 的情况下，**每一个 piece 都需要一个 neuron 来制造**。因此，要拟合 $y=x^2$，仍然需要

$$
O\left(\frac{1}{\sqrt{\varepsilon}}\right)
$$

个 neurons。

注意这里的逻辑：因为这是在“允许不连续、只看 $L_2$ 误差”的梦幻状态下得到的下界，所以真实的连续浅层 ReLU 网络所需的神经元只会更多，不会更少。**下界已经是 $O(1/\sqrt{\varepsilon})$，就说明浅层再怎么努力也省不掉这个量级。**

---

## 7. 回到 Deep v.s. Shallow：浅层的那条曲线已经是最佳状态

### 7.1 证明之前留下的疑问

![比较深层与浅层所需神经元，并标出浅层是否已经是最佳状态的疑问](slides/08_deep_vs_shallow_question.webp)

投影片标题是 **Deep v.s. Shallow**，左边红字写着：

> Deep is exponentially better than shallow.

图上有两条曲线：

- 上方偏红的曲线标着 **Shallow**，对应 **$O(1/\sqrt{\varepsilon})$ neurons**；
- 下方蓝色曲线标着 **Deep**，对应 **$O(\log_2 1/\sqrt{\varepsilon})$ neurons**。

横轴从 $0$ 到 $1$，可以理解为允许的误差 $\varepsilon$；纵轴是所需神经元数量的示意。误差越小，两条曲线都往上走，但浅层那条上升得快得多。

这一阶段的标注还带着问号：

- 黄色框：**Shallow 很糟的狀態？**
- 橙色框：**Shallow 的最佳狀態???**

另外还有一条更靠左、下降更快的红色曲线。意思是：之前画出来的 shallow 曲线，究竟只是一种比较糟的做法，还是浅层已经尽力后的最佳状态？如果它不是最佳状态，浅层也许还能更好，就不能据此断定 deep 更好。

左边贴了一格漫画，注明 **（獵人第二十卷）**。对白大意是：战斗力会受环境、体能状况影响；比的是在最佳体能状况、使出全力时的战斗力。老师用这格漫画类比：要比较 deep 和 shallow，应该比较浅层**使尽全力**时的状态，而不是随便一种构造。

### 7.2 证明之后：那条曲线已经是浅层的最佳状态

![证明之后确认先前的浅层曲线已经是最佳状态](slides/09_deep_vs_shallow_best.webp)

老师说，刚才的疑虑现在消失了。本来不知道 shallow 的最佳状态是什么。现在即使给它一些不公平的条件、给它一个梦幻状态，**它也只能做到这样**。所以，刚才看到的那个不知道是好还是坏的状态，**已经是 shallow 的最佳状态**。

这一阶段去掉了那条额外的红色曲线，标注也改成确定的 **Shallow 最佳狀態**，不再带问号。

另一方面，deep 这条曲线并不一定是深层网络的最佳状态。它只说明：**有一个方法**，用这么多神经元就能拟合 $y=x^2$，接下来还可以拟合 polynomial。深层能不能用更少的神经元？**不知道。** 但至少随便找一个方法就已经是

$$
O\left(\log_2\frac{1}{\sqrt{\varepsilon}}\right)
$$

而浅层方法竭尽全力也只能做到 $O(1/\sqrt{\varepsilon})$。

因此这里告诉我们：**deep 比 shallow 好**，而且是指数级地好。深层给出的是一个可达的上界构造，浅层给出的是即使放宽条件后的下界；上界已经远小于下界，所以比较成立。

---

## 8. 更多理论：存在某些函数，深层能表示而浅层很难逼近

后面有一些现有理论。老师说，今天讲的是这些理论的**异常简化版**。论文里的内容都还蛮复杂的，这里用流水账的方式带过这些理论长什么样；更详尽的说明要自己去看那些文章。

他找到的、与 deep network 拟合函数的能力有关的最早文献，是从 **2016 年**开始的。

### 8.1 Eldan 与 Shamir：三层网络能表示、两层网络很难逼近

![Eldan 与 Shamir：三层网络宽度为 K 时，两层网络宽度需随 K 的幂指数增长](slides/10_eldan_shamir.webp)

这一篇发表在 **COLT 2016**，是老师找到的最早的一篇，属于比较早的结果。

投影片写着：

> A function expressible by a 3-layer feedforward network cannot be approximated by 2-layer network.
>
> - Unless the width of 2-layer network is VERY large
> - Applied on activation functions beyond relu

也就是说：**存在某一个函数，可以由三层的 feedforward network 组成，却没有办法被两层的 network 逼近。**

要注意：**这只是说存在这样的函数，并不是说所有函数都是这样。** 随便找一个很简单的函数，例如 linear function，或者一条水平线，deep 和 shallow 在拟合这种函数上没有任何优势。

除非那个两层网络**非常巨大**，否则两层网络没有办法表示这个三层网络构造出来的函数。

这个证明是比较 general 的。前面讨论的都是 ReLU 的情况；这篇**不限于 ReLU**，也可以用在其他 activation function 上。

数量关系是：假设那个三层网络每一层的宽度是 $K$，那么两层网络要逼近这个三层网络构造出来的函数，宽度需要

$$
A e^{B K^{4/19}}
$$

其中 $A$ 和 $B$ 是两个常数。也就是把 $K$ 取 $4/19$ 次方，再放到指数上。

老师指出：**三层网络的宽度 $K$，在两层网络这边被放在了指数项里。** 虽然取了 $4/19$ 次方会让这个值变小，但它仍然在指数上。所以两层网络需要的宽度，会随 $K$ 指数增长。

这篇只证明了三层和两层，因此可能比较有限。

文献：Ronen Eldan, Ohad Shamir, “The Power of Depth for Feedforward Neural Networks”, COLT, 2016.

### 8.2 Telgarsky：更深的网络与较浅的网络

![Telgarsky：深层网络与浅层网络在层数、节点数和不同参数数目上的对比](slides/11_telgarsky.webp)

接下来有一个更 general 的结果，同样在 **COLT 2016**。

投影片写着：

> A function expressible by a deep feedforward network cannot be approximated by a shallow network.
>
> - Unless the width of the shallow network is VERY large
> - Applied on activation functions beyond relu

**存在一个函数，可以被 deep network 表达，但没有办法被 shallow network 表达**，除非那个 shallow network 非常大。证明同样不限于 ReLU。

具体对比是：

**Deep Network：**

$$
\Theta(k^3)\ \text{layers},\qquad
\Theta(1)\ \text{nodes per layer},\qquad
\Theta(1)\ \text{distinct parameters}
$$

**Shallow Network：**

$$
\Theta(k)\ \text{layers}
\quad\longrightarrow\quad
\Omega(2^k)\ \text{nodes}
$$

老师解释为什么这里突然讨论参数：这里指的是**不同的参数**。不同的 layer 可以 **share 参数**，因此不必用那么多参数，就能构造出一个非常复杂的 deep network。深层网络的层数是 $\Theta(k^3)$，每层节点数是 $\Theta(1)$，不同参数的数目也是 $\Theta(1)$。

如果 shallow network 的层数是 $\Theta(k)$，那么它至少要有 $2^k$ 量级的 node，才能逼近这个 deep network。

文献：Matus Telgarsky, “Benefits of depth in neural networks”, COLT, 2016.

这些论文讨论的都只是**存在**这样一个函数。

---

## 9. 这个函数会不会很奇怪：球状函数与实验

![球内为 1、球外为 0 的函数，以及两层与三层网络的训练误差曲线](slides/12_sphere_experiment.webp)

接下来有人会问：虽然存在这样的函数，那个函数会不会非常奇怪，在真实情况里完全派不上用场？

后来有人证明：前面理论里存在的那个函数，**不见得是很奇怪的函数**。至少可以举一个例子，它是一个**球状的函数**：

- 在球**里面**，函数值都是 **$1$**；
- 在球**外面**，函数值都是 **$0$**。

它就是前述理论里所说的函数之一。这种球状函数一看就很有用，因为做分类时可以用上：**某一个类别都落在球里面，某一个类别都落在球外面。**

这篇论文还做了实验。要拟合这个函数时，比较两层网络和三层网络：

- 两层网络不管怎么加大宽度，**$100$、$200$、$400$ 到 $800$**，都没有办法拟合那个球；
- 一旦变成三层，宽度只有 **$100$**，error 马上就有很大的下降。

老师说，这个实验只是用来验证这个理论。

图中纵轴是 **RMSE (training set)**，横轴是 **Batch number (x1000)**，范围大约到 $200$。图例是：

| 曲线 | 结构 |
|---|---|
| 蓝色 | 3-layer, width 100 |
| 橙色 | 2-layer, width 100 |
| 黄色 | 2-layer, width 200 |
| 紫色 | 2-layer, width 400 |
| 绿色 | 2-layer, width 800 |

蓝色的三层、宽度 $100$ 很快降到明显更低的位置，大约在 $0.16$ 附近；几条两层曲线即使宽度加到 $800$，仍然停在较高的位置，大约在 $0.22$ 到 $0.24$ 附近。

文献：Itay Safran, Ohad Shamir, “Depth-Width Tradeoffs in Approximating Natural Functions with Neural Networks”, ICML, 2017.

---

## 10. 更一般的结论：固定深度需要 $\mathrm{poly}(1/\varepsilon)$，很深时只需要 $\mathrm{poly}(\log(1/\varepsilon))$

![更多理论：固定深度需要 poly(1/epsilon)，很深的网络只需 poly(log(1/epsilon))](slides/13_more_theories_poly.webp)

刚才讲的都是比较 specific 的情况。其实还有很多证明，老师没有把它们的理论全部写上来，请大家自己去看这几篇论文：

- Dmitry Yarotsky, “Error bounds for approximations with deep ReLU networks”, arXiv, 2016
- Dmitry Yarotsky, “Optimal approximation of continuous functions by very deep ReLU networks”, arXiv, 2018
- Shiyu Liang, R. Srikant, “Why Deep Neural Networks for Function Approximation?”, ICLR, 2017
- Itay Safran, Ohad Shamir, “Depth-Width Tradeoffs in Approximating Natural Functions with Neural Networks”, ICML, 2017

要证明**所有函数**都是 deep 比较好、shallow 比较差，是不可能也不合理的。随便拿一个函数，例如 linear function，deep 就不见得占优势。

所以，**deep 比较好的前提，通常是对那个函数做一些限制**。不能证明任何函数都是 deep 好、shallow 差，实际上也不是这样。只能说：假设这个函数**有某种程度的复杂度**，例如它的 curvature 是多少。每一篇论文证明的条件不太一样。在函数具有某种复杂程度的前提下，通常可以得到类似下面的结论。

如果函数 $f$ 有 “certain degree of complexity”：

- 用一个**深度固定**的 ReLU network，在 $L_2$ norm 下把 $f$ 逼近到精度 $\varepsilon$，需要至少

$$
\mathrm{poly}(1/\varepsilon)
$$

个神经元或参数规模。也就是把 $1/\varepsilon$ 放进某一个 polynomial。

- 但是，如果网络可以**很深**，深度可以和 $\varepsilon$ 有关，那么存在一个深度和宽度都至多为

$$
\mathrm{poly}\bigl(\log(1/\varepsilon)\bigr)
$$

的 ReLU network，可以达到这个逼近。

本来需要把 $1/\varepsilon$ 代到 polynomial 里面，现在是把 $\log(1/\varepsilon)$ 代到 polynomial 里面。**两者差了一个 exponential**，和前面比较简单的推导得到的结果是一致的。

---

## 11. 另一种说法：函数具有组合结构时，深层更好

![左边是一层直接组合所有输入，右边是分层组合的树状结构](slides/14_compositional_functions.webp)

这一页想讲的是另一种说法。细节请再去看对应论文：**什么情况下 deep 会比较好？如果那个函数有一个 compositional structure（组合结构），deep 就会比 shallow 好。**

投影片标题是 **The Nature of Functions**。

- **左边**：一个节点直接连到 $x_1,x_2,\ldots,x_8$，表示函数一下子同时依赖所有输入，没有分层组合。
- **右边**：输入先两两组合，再逐层向上组合，形成一棵树。这就是 compositional structure：复杂函数由较简单的函数一层层复合而成。深层网络的层级结构正好对应这种复合。

文献：Hrushikesh Mhaskar, Qianli Liao, Tomaso Poggio, “When and Why Are Deep Networks Better Than Shallow Ones?”, AAAI, 2017.

老师说今天要讲的差不多就是这样，之后请助教讲作业。在请助教之前，他先给今天的课程下一个结论。

---

## 12. 本讲结论

如果刚才讲了那么多东西，觉得很烦，都没有听下去，今天得到的结论就是：

**想要拟合某一个函数，deep 会比 shallow 好，而且好到 exponential 的程度。**

更准确地说，这个结论针对的是具有一定复杂度的函数。今天证明的是 **$y=x^2$** 属于这样的函数。

可以直觉地想到：

- 比 $y=x^2$ **更简单**的函数，例如一次函数，**不符合**刚才的说法；
- 比 $y=x^2$ **更复杂**的函数，就会符合刚才的说法。

而我们要考虑、要拟合的函数，**一定都比 $y=x^2$ 复杂**。所以 **deep learning 是很有用的**。

---

## 核心直觉与工程经验

- **ReLU 网络是分段线性函数。浅层网络每多一个线性片段，至少要多一个神经元。** 因此，比较深和浅的效率，可以转化成比较：达到同样误差时，最少需要多少个线性片段。
- **要证明浅层不够好，不能拿一个随便的浅层构造来比。** 必须看浅层使尽全力时的最佳状态。这一讲的策略是给浅层两个优惠：允许不连续，以及只要求 $L_2$ 平均误差。优惠之后得到的是浅层误差的下界。
- **最大误差 $\le \varepsilon$ 可以推出 $L_2$ 误差 $\le \varepsilon$，反过来不行。** 改用更宽松的 $L_2$ 标准，是在帮浅层网络降低门槛。
- **对 $y=x^2$，长度为 $l$ 的一段上，最佳直线的最小平方误差是 $l^5/180$，只和长度有关，和区间位置无关。** 原因是 $x^2$ 的弯曲程度处处相同。
- **$n$ 段的最佳分配是等长。** 因为误差随 $l^5$ 增长，是凸的、增长很快；把长度集中到少数长段上，会让 $l^5$ 的总和变大。等长时 $E^2=1/(180 n^4)$，所以 $E$ 按 $1/n^2$ 下降。
- **浅层拟合 $y=x^2$ 至少需要 $O(1/\sqrt{\varepsilon})$ 个神经元；深层只需要 $O(\log_2 1/\sqrt{\varepsilon})$ 个。** 对数和多项式之间差了指数级。
- **深层曲线是一个可行构造，不一定是最优；浅层曲线在本讲的分析下已经是最佳量级。** 可行的深层已经指数级地少于最佳的浅层，所以结论成立。
- **“存在某个函数深层更好”不等于“所有函数深层更好”。** 线性函数、常数函数上，深层没有优势。理论结论通常要求目标函数有一定复杂度，或者有组合结构。
- **深度的价值不只是参数更多。** Telgarsky 的构造里，深层网络可以通过层间共享参数，只用 $\Theta(1)$ 个不同参数，就形成浅层网络必须用指数多个节点才能逼近的函数。
- **工程上，目标如果有层次化、局部特征再组合成整体特征的结构，加深网络往往比单纯加宽更省。** 球状分类边界就是一个不奇怪、而且对分类有用的例子：两层网络把宽度从 $100$ 加到 $800$ 仍然拟合不好，三层、宽度 $100$ 的训练误差却明显下降。

---

## 公式与数字核对 / 口播勘误

1. **一段的最小平方误差。** 投影片写 “The minimum value of $e^2$ is $l^5/180$”。补充推导得到同样结果。它是平方误差 $e^2$，不是 $e$。
2. **$n$ 段等长。** $l_i=1/n$ 时，
   $$
   E^2=\sum_{i=1}^{n}\frac{(1/n)^5}{180}=\frac{n}{180 n^5}=\frac{1}{180 n^4}
   $$
   与投影片一致。
3. **Hölder 的指数。** 口播在引入条件时说“两个数值 $t$ 跟 $q$”，投影片写的是 $p$ 和 $q$，且 $1/p+1/q=1$。这里按投影片使用 $p$。
4. **指数化简。** 由 $1+p/q=p$ 得到 $-p/q=1-p$。$p=5$ 时 $1-p=-4$，所以 $\sum l_i^5\ge n^{-4}$。
5. **所需片段数。**
   $$
   E=\sqrt{\frac{1}{180}}\frac{1}{n^2}\le\varepsilon
   \implies
   n\ge \sqrt[4]{\frac{1}{180}}\sqrt{\frac{1}{\varepsilon}}
   $$
   因此神经元数目是 $O(1/\sqrt{\varepsilon})$。投影片上的四次根号写作 $\sqrt[4]{1/180}$。
6. **深层的数量。** 对比图上深层标注为 $O(\log_2 1/\sqrt{\varepsilon})$ neurons，浅层为 $O(1/\sqrt{\varepsilon})$ neurons。
7. **Eldan–Shamir 的指数。** 投影片写两层网络宽度应为 $A e^{B K^{4/19}}$。口播说“取 $4/19$ 次方，然后放在指数”，与投影片一致。
8. **Telgarsky 的记号。** 深层是 $\Theta(k^3)$ layers、$\Theta(1)$ nodes per layer、$\Theta(1)$ distinct parameters；浅层若有 $\Theta(k)$ layers，则需要 $\Omega(2^k)$ nodes。口播说“至少要 $2^k$ 的 node”，对应投影片上的 $\Omega(2^k)$。
9. **球状函数实验的宽度。** 口播说两层网络宽度从 $100$、$200$、$400$ 到 $800$ 都拟合不好；三层网络宽度只有 $100$，误差明显下降。图例与此一致，没有单独的“三层、其他宽度”曲线。
10. **层数用语。** 论文和投影片中的 3-layer、2-layer 按原文字面记录。不同文献对“一层”是否计入输入层或输出层的约定可能不同，比较时应以各论文自己的定义为准。
11. **字幕用词。** 官方字幕中的 “lower bond” 应为 lower bound；“warning of math” 是老师对 Hölder 不等式推导段落的称呼，随后画面出现 “End of Warning”，该过渡页没有作为截图收入。
