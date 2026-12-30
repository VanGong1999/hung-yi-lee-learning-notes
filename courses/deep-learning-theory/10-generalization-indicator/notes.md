# Deep Learning Theory 3-2：Indicator of Generalization

- **课程**：李宏毅《Deep Learning Theory（深度学习理论）》第 10 讲
- **视频**：[Deep Learning Theory 3-2: Indicator of Generalization](https://www.youtube.com/watch?v=pivB5jEBOQw)（42:56）
- **主题**：当很多组参数都能把 **training error 降到 0** 时，怎样用 **indicator（泛化指标）** 判断哪一个解更不容易 overfitting。本讲重点讲两个指标：**Sensitivity（敏感度）** 和 **Sharpness（尖锐度）**，并说明 **Weight Norm**、**Critical Samples**、**Batch Size** 与它们的关系。

> 阅读说明：本文按课堂顺序整理老师讲的全部内容。公式用 LaTeX 写出，**重点用黑色加粗**。投影片截图都放在对应讲解的下面。源视频是 640×480 的 4:3 画面，截图保留完整原画面，左右补对称黑边，输出为 1920×1080。

---

## 目录

1. 开场：泛化指标要解决什么问题
2. 为什么不只用 validation set
3. 硬记随机标签之后，参数看起来不一样
4. Critical Samples：函数形状有多奇怪
5. Weight Norm、Path Norm 与 Spectral Norm
6. Jacobian Matrix
7. Sensitivity 的定义与直觉
8. Sensitivity 与训练数据流形
9. 用 Sensitivity 预测泛化
10. Sharp Minima 与 Flat Minima
11. Sharpness 的两种定义
12. Batch Size 与泛化
13. Batch Size 与 Sharpness 的实验
14. 沿小 batch 与大 batch 解之间的插值
15. 总结与参考文献
16. 核心直觉与工程经验
17. 公式与数字核对 / 口播勘误

---

## 1. 开场：泛化指标要解决什么问题

![课程标题页 Indicator of Generalization](slides/01_title.webp)

老师开场说，接下来要讲的是一些**跟 generalization 有关的 indicator**。

![Introduction：函数集合里有许多 training error 为零的解](slides/02_introduction.webp)

- 神经网络的 **capacity 非常巨大**。在一个网络所定义的 **function set** 里面，**有很多 function 都可以让 training error 等于 0**。
- 要做到 generalization，就是从这些 **training error 都是 0** 的 function 里，挑出一个放到 testing set 上时：
  - **正确率最高**；
  - **generalization gap 最小**；
  - **最不会 overfitting**。
- 问题就是：**怎么挑出那个 function？**

投影片用回归作类比：只有 **4 个点**。

- **蓝色曲线**可以穿过这 4 个点，error 是 0。
- **红色曲线**也可以穿过这 4 个点，error 也是 0。
- 但我们会选**蓝色的线**，不选**红色的线**。红色的线**有可能是 overfitting**；蓝色的线**比较可能给出能 generalize 的结果**。

深度学习也一样：许多 function 的 training error 都是 0，**到底挑哪一个，才能得到最好的 generalization？**

投影片上的三个要点是：

1. 如果许多 global optimum 都能让 training error 为零，**哪一个能得到 generalized 的结果？**
2. **用 indicator 找出 generalize 得好的解。**
3. 本讲要讲的两个指标是 **Sharpness** 和 **Sensitivity**。

---

## 2. 为什么不只用 validation set

有人会问：要比较两个 training error 都是 0 的网络，谁比较不会 overfitting，最简单的办法不就是弄一个 **validation set** 吗？

做法确实可以是：

1. 准备一个 **development set / validation set**，里面是 **training 时没有看过的数据**。
2. 在这个集合上测两个网络的错误率。
3. 由此知道**谁 overfitting、谁的 performance 比较好**。

老师指出，寻找 indicator 还有另一个更重要的理由：

> **知道一个网络具备什么特性时比较不容易 overfitting，就可以在 training 时把这个 indicator 放进目标函数。**

例子是 regularization：

- 做 regularization 时，会在目标函数里再加一个 **regularization term**。
- 如果一组参数的 **one-norm（$\ell_1$ norm）** 或 **two-norm（$\ell_2$ norm）** 比较小，它**可能比较能够 generalize**。
- 所以可以直接把这个 norm 加进 objective function，让训练找到比较能 generalize 的解。

同样地，如果找到能代表网络 generalization 能力的 indicator，就可以把它放进训练过程，**训练出比较能 generalize 的网络**。

本讲接下来分享两个知名 indicator：

- **Sharpness（尖锐度）**
- **Sensitivity（敏感度）**

---

## 3. 硬记随机标签之后，参数看起来不一样

![Brute-force Memorization：真实标签与随机标签训练出的第一层 filter](slides/03_real_vs_random_filters.webp)

在讲这两个指标之前，老师回顾上一讲一个很惊人的结果：

- 给网络 **random label**，它可以硬把训练数据全部记住。
- 给 **real label**，它当然也可以得到正确答案。
- **不管标签是真实的还是随机的，都可以训练到 100% 正确率，也就是 0% error rate。**

但是把网络参数拿出来分析，会发现**两组参数看起来非常不一样**。

投影片展示的是 **CIFAR-10 第一个 hidden layer** 的参数，也就是第一层 filter：

- 老师请同学凭常识和直觉猜：哪一边是 random label，哪一边是 real label。
- 课堂上有人举手认为左边更像 random label 训练出来的。
- 老师说这不是“计中计”，**左边就是用 random label 训练出来的**。
- **左边的 filter 看起来比较复杂、比较奇怪。**
- **右边的 filter 看起来比较 make sense**，里面有很多感觉有用的 pattern，例如**斜线、直线**。
- 所以：**左边是 random label，右边是 real label。** 这和大家的直觉一致。

结论：**一个网络处在非常 overfitting 的状态，还是没有 overfitting 的状态，它看起来可能不一样。** 我们要找出：**到底什么样的特征，代表一个网络有没有 overfitting。**

投影片底部给出文献：https://arxiv.org/pdf/1706.05394.pdf

---

## 4. Critical Samples：函数形状有多奇怪

![Critical samples：不同随机标签比例下的正确率与 critical sample 比例](slides/04_critical_samples.webp)

这是另一个实验结果，仍然和 random label 有关。

### 4.1 先看右边：Ratio of Critical Samples

右边五条不同颜色的线，代表**不同程度的 random label**：

- 图例从 **0、0.2、0.4、0.6 到 0.8**。
- **0** 表示标签全部是对的。
- 然后是 **20% random、40% random、60% random，一直到 80% random**。

虽然这些网络训练到最后，在 training set 上的错误率都可以到 0，看起来一样好，但它们学到的 **function 并不一样**。右边这张图就是在表示这种不一样。

纵轴叫 **ratio of critical samples**。

**Critical sample 的定义：**

1. 训练好一个网络。
2. 拿出 testing set 里的一笔 data，丢进网络。
3. 看这笔 testing data **附近的某一个范围内**，有没有其他 data 的 **label 不一样**。
4. 如果有，这笔 data 就叫 **critical sample**。

更具体地说：

- 不管做的是不是 image classification，每一笔 testing data 都是高维空间中的一个点。
- 用网络给 testing data 打 label，例如有的是 1，有的是 2，有的是 3。
- 一个**正常、没有 overfit** 的网络，通常会让**比较接近的点有相同或相近的 label**，因为相近的图片本来就长得比较像。
- 一个**硬 fit 在 random label 上、已经 overfit** 的网络，label 可能很怪：旁边可能是 7、3、4、6 等等。

操作定义：

- 把 testing set 的每一笔 data 拿出来。
- **以这笔 data 为圆心，画一个半径为 $r$ 的球。**
- 看这个半径为 $r$ 的范围里，有没有其他 testing data 的 label **和圆心那一点的 label 不一样**。
- 如果有，它就是一个 **critical point / critical sample**。

**Critical point 越多，代表这个 function 的形状越奇怪**：input 只要有一点点变化，output 就可能变成不同的 label。

右边图的结果：

- **越 overfit**（random label 比例越高），**critical point 的 ratio 越大**。
- **标签全部正确**时，**critical point 的 ratio 最小**。

### 4.2 再看左边：Training 与 Testing Accuracy

左边是这五个 case 在 training 和 testing 上的正确率。图上没有把线型图例标得很清楚，老师说明：

- **实线是 training data 上的正确率。** 不管哪一个 case，最后都跑到 **100%**。
- **虚线是 testing data 上的正确率。**
  - 标签全部正确时，testing 正确率最高，对应接近 0 的那条线。
  - **80% 标签是错的**时，testing 正确率最低。

还有一个有趣现象：看**最深的红色**那条线，它在 testing 上的正确率**先增加、后减少**，中间有一个 **peak**。

这意味着：

- 网络在训练初期**其实学到了有用的东西**。
- 这条线对应 **80% random、20% real**。
- 网络先从那 **20% 真实标签**里学到有用的东西，所以 testing 正确率初期上升。
- 后来随着看到的数据越来越多，它开始**硬记剩下 80% 不合理的标签**，结果才变差。
- 也就是：**先记住有用的东西，再去记没有用的东西，最后结果才烂掉。**

---

## 5. Weight Norm、Path Norm 与 Spectral Norm

![真实标签与随机标签下的多种参数 norm](slides/05_weight_norms.webp)

另一个发现用来说明：网络训练在 **real data** 上，和训练在 **random data** 上，看起来不一样。

- **红色**：random label。
- **蓝色**：true label。老师口播时说成“绿色”，投影片图例实际是蓝色方块表示 true labels、红色圆点表示 random labels。
- **横轴**：training set 的大小，大约从不到 10K 到 50K。
- **纵轴**：参数的 **weight norm**。

四张图分别是：

| 图 | 纵轴 | 纵轴刻度范围（约） |
| --- | --- | --- |
| 左上 | $\ell_2$ norm | $10^{20}$ 到 $10^{30}$ |
| 右上 | $\ell_1$-path norm | $10^{25}$ 到 $10^{35}$ |
| 左下 | $\ell_2$-path norm | $10^{0}$ 到 $10^{4}$ |
| 右下 | spectral norm | $10^{5}$ 到 $10^{15}$ |

老师说：**path norm 是什么这里不展开**，反正有各种计算参数 norm 的方法。$\ell_2$ norm 是做 regularization 时非常熟悉的，**看 $\ell_2$ norm 就好**。

四张图的共同现象：

- **红色（random label）整体高于蓝色（true label）。**
- 随着 training set 变大，random label 对应的 norm 上升更明显。

这告诉我们：

- 网络处在 **overfitting** 状态时，**$\ell_2$ norm 比较大**。
- 网络**没有 overfitting** 时，**$\ell_2$ norm 比较小**。
- 这间接说明：**加上 $\ell_2$ regularization 可能是 make sense 的。**

---

## 6. Jacobian Matrix

接下来讲当时人们认为对侦测 overfitting 有用的 indicator。最近提出的一个叫 **sensitivity**。老师说这是一篇很新的论文，来自 Google，投稿到 **ICLR 2018** 并被接收。参考文献页对应的是 Novak 等人的 *Sensitivity and Generalization in Neural Networks: an Empirical Study*。

讲 sensitivity 之前，先讲 **Jacobian Matrix**。之前讲过别的 matrix，这里的是 Jacobian。

### 6.1 定义

假设

$$
y = f(x)
$$

投影片上的例子里：

- $x$ 是**三维**向量：

$$
x = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}
$$

- $y$ 是**二维**向量：

$$
y = \begin{bmatrix} y_1 \\ y_2 \end{bmatrix}
$$

老师口播时先说“$y$ 是一维”，随即改口为**二维**。以投影片为准，$y$ 是二维。

Jacobian Matrix 的意思是：**拿 $x$ 对 $y$ 做偏微分。**

向量对向量做偏微分，意思是：把 **每一个 $x$ 的元素** 和 **每一个 $y$ 的元素** 两两做偏微分。

- $x_1$ 分别对 $y_1$、$y_2$ 偏微分；
- $x_2$ 分别对 $y_1$、$y_2$ 偏微分；
- $x_3$ 分别对 $y_1$、$y_2$ 偏微分。

一共得到 **6 个值**，放进一个 matrix，这就是 Jacobian Matrix。老师口播里有一句把记号说成 “partial $x$ partial $y$”，投影片写的是

$$
\frac{\partial y}{\partial x}
=
\begin{bmatrix}
\partial y_1 / \partial x_1 & \partial y_1 / \partial x_2 & \partial y_1 / \partial x_3 \\
\partial y_2 / \partial x_1 & \partial y_2 / \partial x_2 & \partial y_2 / \partial x_3
\end{bmatrix}
$$

排列方式有讲究：

- 老师先说“$x$ 放在 row”，马上纠正：**$x$ 放在 column，$y$ 放在 row**。
- **第一行的分子都是 $y_1$**，**第二行的分子都是 $y_2$**。
- **第一列的分母都是 $x_1$**，**第二列的分母都是 $x_2$**，**第三列的分母都是 $x_3$**。
- 所以这个矩阵的大小是：**行数等于 $y$ 的维数，列数等于 $x$ 的维数。**

![Jacobian Matrix 的定义与例子](slides/06_jacobian_matrix.webp)

### 6.2 例子

假设 function $f$ 的 input 是 $x_1, x_2, x_3$，output 是

$$
y_1 = x_1 + x_2 x_3, \qquad y_2 = 2x_3
$$

也就是

$$
f\left(
\begin{bmatrix}
x_1 \\ x_2 \\ x_3
\end{bmatrix}
\right)
=
\begin{bmatrix}
x_1 + x_2 x_3 \\
2x_3
\end{bmatrix}
$$

逐项计算：

- $\partial y_1 / \partial x_1 = 1$
- $\partial y_1 / \partial x_2 = x_3$
- $\partial y_1 / \partial x_3 = x_2$
- $\partial y_2 / \partial x_1 = 0$
- $\partial y_2 / \partial x_2 = 0$
- $\partial y_2 / \partial x_3 = 2$

老师在第二行口播时，有一句把“$x_3$ 对 $2x_3$”说成了“$x_1$ 对 $2x_3$”。按定义，对 $x_3$ 偏微分得到 2。因此

$$
\frac{\partial y}{\partial x}
=
\begin{bmatrix}
1 & x_3 & x_2 \\
0 & 0 & 2
\end{bmatrix}
$$

---

## 7. Sensitivity 的定义与直觉

![Sensitivity：用 Jacobian 的 Frobenius norm 衡量一笔数据的敏感度](slides/07_sensitivity_definition.webp)

有了 Jacobian Matrix，就可以定义一个网络对某一笔 data 的 **sensitivity**。

要注意：

- **只拿网络本身，没有办法算 sensitivity。**
- **必须是网络加上一笔 input data，才能算 sensitivity。**
- 所以 sensitivity 的实用性比较有限：要有 data 才能算。如果只拿到网络、没有 data，就算不了。

设网络用 function $f$ 表示。$f$ 对某一笔 data $x$ 的 sensitivity，就是它的 **Jacobian Matrix 的 Frobenius norm**。

**Frobenius norm**：把 matrix 里每一个 element **平方后加总，再开根号**。

$$
\text{Sensitivity of } x
=
\sqrt{
\sum_i \sum_j
\left(
\frac{\partial y_j}{\partial x_i}
\right)^2
}
$$

也就是：

1. $f(x)$ 是网络，input 一个向量 $x$，output 一个向量 $y$。
2. 算出 $\partial y / \partial x$。
3. 把 Jacobian 里每个元素平方求和，再开根号。
4. 得到这个网络对这笔 input $x$ 的 sensitivity。

### 7.1 直觉

这个定义很直觉。Sensitivity 问的是：

> **这笔 input data 如果有一个小量变化，output 到底会有多少变化？**

- Jacobian 衡量的是：$x$ 这个向量对 $y$ 这个向量有多大影响。
- 某一个元素越大，代表 **$x$ 的某一维对 $y$ 的某一维影响越大**。
- 把这些值全部平方求和，就代表：**$x$ 整体有一些变化时，$y$ 会有多大变化。**

### 7.2 和 generalization 的关系

老师强调：**虽然没有理论证明**，但从直觉上，sensitivity 和 generalization 显然有关系。

- 如果某个网络对某笔 data **非常 sensitive**，可能意味着这个网络**不够 robust**。
- input 一旦受到 **noise** 干扰，output 就可能不对。
- 不够 robust，**generalization 能力就不够好**。

**Regularization 也可以看成在 minimize sensitivity：**

- 做 regularization 时，常常希望网络的 **weight 越接近 0 越好**。
- weight 越接近 0，**output 会越平滑**。
- 机器学习课第一堂讲过：加入 regularization 之后，训练 regression 学到的 function **会比较平滑**。
- **比较平滑，就意味着 sensitivity 比较小**：input 有变化时，output 的变化比较小。

### 7.3 没有 label 时的用法

因为算 sensitivity 必须有 data，可以这样用：

- 现在有一笔 **testing data $x$** 进来，**但是没有 label**。
- 仍然可以先算它的 sensitivity。
- 它会告诉你：这笔 testing data **到时候有没有可能做对**。
- **Sensitivity 越高，得到错误答案的可能性越大。**
- 这相当于机器告诉你：针对这笔 testing data，它的 **confidence 有多大**。

投影片上的标注是：

- “By the sensitivity of a test data $x$, we can predict the performance.”
- “**Without label**”

---

## 8. Sensitivity 与训练数据流形

![Sensitivity 在训练数据流形上和流形外的轨迹](slides/08_sensitivity_trajectory.webp)

这张图要说明：**sensitivity 和 training data 的 manifold 非常有关系。**

- 在 **training data 出现过的位置附近**，sensitivity **比较小**。
- 在 **training data 没有出现的地方**，sensitivity **比较大**。

### 8.1 椭圆轨迹

做法：

1. 在高维空间中随便画一个椭圆。
2. 在椭圆上**等距离 sample 一些点**。
3. 每个点都算它的 sensitivity。

三条曲线：

- **黑色**：随机画的椭圆。沿着椭圆走一圈，sensitivity **差别不大**，大约维持在很高的位置。
- **深红色**：拿 **三笔 training data**，它们代表**不同的数字**。如果做的是 MNIST，就是不同的 digit。三张图片是高维空间中的三个点，由这三个点可以确定一个圆，再在这个圆上走一圈。
  - 走到这三张图片附近时，**sensitivity 特别低**。
  - 在图片和图片中间取点，那些点看起来不像正常会出现的图片，这时 **sensitivity 特别高**。
- **红色**：同样取三张图片，但这三张代表**同一个数字**。
  - 在图片和图片之间，**sensitivity 比较低**。

图上的三个位置标成：

- $\pi/3$（point 1）：数字 5
- $\pi$（point 2）：数字 7
- $5\pi/3$（point 3）：数字 4

纵轴是 **Mean Jacobian norm**，用对数刻度，大约从 $10^{-2}$ 到 $10^{4}$ 量级。图例写的是 along：

- a random ellipse
- an ellipse through 3 training points of a different class
- an ellipse through 3 training points of the same class

### 8.2 分段线性区域的可视化

![训练前后 ReLU 网络的 piecewise linear 区域](slides/09_piecewise_linear_regions.webp)

如果 visualize，结论也一样。老师说图上藏着三个数字，要很仔细才看得出来：**两个 6 和一个 5**。

- 高维空间中，**三个点可以确定一个平面**。
- 用这三张图片对应的三个点确定一个平面。
- 训练的是 **ReLU network**。ReLU 网络是 **piecewise linear** 的，input 到 output 是分段线性的。
- 在这个平面上把 piecewise linear function 画出来，**每一个 piece 用不同颜色**，看起来像一块一块的万花筒。

左边是 **Before Training**，右边是 **After Training**。

训练之后：

- 有些区块变得比较淡，有些变得比较小。
- 三张图片落在训练后图中的若干位置附近。
- **在出现图片的地方附近，ReLU 的区间比较大**，也就是 piecewise linear 的那一块比较大。
- **在没有数字的地方，piece 比较小。**

含义：

- 在训练数据附近，如果 input 移动一点，**output 的变化可能比较小**，因为还在同一个较大的线性区域里。
- 在 piece 很小的地方，input 稍微移动，**可能一次就越过好几个不同的 pieces**，output 变化比较大，**sensitivity 比较大**。

这个实验想说明：

> **训练好的网络，在 training data 的 manifold 附近，也就是 training data 出现过的地方附近，sensitivity 比较低；在 data 没有出现的地方，sensitivity 比较高。**

---

## 9. 用 Sensitivity 预测泛化

![Generalization Gap 与 Jacobian norm 的对照](slides/10_generalization_gap_vs_jacobian.webp)

有了 sensitivity，可以用来**预测网络能不能 generalize**。这是文献上的结果。

### 9.1 真实标签与随机标签

上面两张图：每一个点代表同一个网络被训练了两次，一次用 **true label**，一次用 **random label**。

左图看的是 **generalization gap**，也就是 **training error 和 testing error 之间的差**。

- 横轴：w/ true labels
- 纵轴：w/ random labels
- 用 true label 时，**有可能 overfit**，train 和 test 的差很大；**也有可能不 overfit**，差很小。
- 用 random label 时，**一定 overfit**。不管是哪一组设定，纵轴上的 gap 都很大，点几乎贴在接近 1 的水平带上。

如果没有 label，就不能算 generalization gap，但**可以算 Jacobian norm**。

右图把横轴、纵轴换成 Jacobian norm：

- 横轴：w/ true labels
- 纵轴：w/ random labels
- 点大致沿对角线分布，同时 random label 一侧的 Jacobian norm 往往不小于 true label 一侧。老师说这张图可能比较不明显，所以接着看下面的例子。

### 9.2 有没有做 Data Augmentation

下面两张图比较**有没有做 data augmentation**。

- 我们知道 data augmentation **可以对抗 overfitting，减少 generalization gap**。
- 左下图的纵轴是 **w/o data augmentation**，横轴是 **w/ data augmentation**，看的是 generalization gap。
- 不同的点代表网络设定不同，例如 **layer 数目、learning rate** 等。
- **没有 data augmentation** 时，不管什么网络，generalization gap 都比较大。
- **有 data augmentation** 时，generalization gap **有机会比较小，但不一定**，仍可能很大。

右下图把两个轴换成 **Jacobian norm**，这里的 Jacobian norm 是：

> **对 testing data 的每一笔 data 计算 Jacobian norm，再取平均。**

观察结果：

- **有做 data augmentation 时，Jacobian norm 比较小。**
- **没有做 data augmentation 时，Jacobian norm 比较大**，也就是网络比较 sensitive。
- 点不会完全重合，但趋势一致。

### 9.3 老师跳过的对照图

![老师说明跳过的对照：HardSigmoid 与 ReLU、L-BFGS 与 SGD](slides/11_skipped_comparison.webp)

下一页仍然是 generalization gap（左，蓝色）和 Jacobian norm（右，红色）的成对比较：

- 上排：**HardSigmoid** 对 **ReLU**。
- 下排：**L-BFGS** 对 **SGD + Momentum**。

老师说：“这个我们跳过。”并说明这些图只是要告诉你：**generalization gap 和 Jacobian norm 呈现的结果是蛮一致的。**

### 9.4 四个数据集上的直接关系

![Sensitivity 与 Generalization 在四个数据集上的关系](slides/12_sensitivity_vs_generalization.webp)

这张图直接展示 sensitivity 和 generalization 的关系，做在四个数据集上：

- **CIFAR-10**
- **CIFAR-100**
- **MNIST**
- **FASHION_MNIST**

图上每一个点代表一个训练好的网络：

1. 计算它在 testing set 上的 **generalization gap**。投影片纵轴写的是 Generalization gap。
2. 计算它在 testing set 上的 **sensitivity**，横轴是 **Jacobian norm**。

可以看到：**sensitivity 和 generalization gap 成正比。**

这意味着：

- 可以用 sensitivity **预测一个网络的 generalization 能力好不好**。
- 以后如果**没有 testing data 的 label**，但有一笔 testing data 进来，可以先用 sensitivity 预测**有没有可能答对**。
- 如果预测这笔 data 很不可能答对，可以**把它丢掉，交给人来 label**，因为它可能是机器没有办法答对的。
- 老师认为这在实作上是**蛮有用的 application**。

图上的大致范围：

- CIFAR-10、CIFAR-100：Jacobian norm 从约 1 到 $10^{4}$，generalization gap 随它上升。CIFAR-10 的 gap 大约从 0.5 升到 0.9；CIFAR-100 大约从 0.7 升到 0.95 以上。
- MNIST：Jacobian norm 大约在 0.1 到 5，generalization gap 大约在 0.02 到 0.035。
- FASHION_MNIST：Jacobian norm 大约在 1 到 10 以上，generalization gap 大约在 0.09 到 0.12。

---

## 10. Sharp Minima 与 Flat Minima

![Sharp Minima 与 Flat Minima](slides/13_sharp_vs_flat_minima.webp)

下一个指标是 **sharpness**。

- Sharpness 很早以前就有人观察到。老师说这来自“非常远古的传说”：**1997 年**就有 paper 讨论 sharpness 和 generalization 的关系。
- 当时人们已经知道：训练最后找到的 solution，假设它是一个 **local minima**，这个 local minima 是在**很 sharp 的山谷**里，还是在**很 flat 的山谷**里，会影响到这组参数的 **generalization 能力**。

图上画的是 **Training Loss**：

- 左边的 local minima 在比较**平坦**的峡谷里，标为 **Flat Minima**。
- 右边的 local minima 在比较**尖锐**的峡谷里，标为 **Sharp Minima**。
- 训练时，有时会找到左边这个，有时会找到右边这个。

老师请同学凭直觉猜：在 deep learning community 的通念里，**哪一个比较容易 overfitting？**

- 觉得 **flat minima 比较容易 overfitting** 的，课堂上没有人举手。
- 觉得 **sharp minimum 比较容易 overfitting** 的，**几乎全班**举手。
- 老师说：大家的直觉和“古圣先贤”想的差不多。

右下角写着：**Explain self regularization?**

### 10.1 训练损失和测试损失的 mismatch

![训练损失与测试损失错开后，sharp minima 更容易变差](slides/14_train_test_mismatch.webp)

古圣先贤的想法是：

- training error 和 testing error 不一样，是因为 **training data distribution 和 testing data distribution 仍然有一些差异**。
- 所以 training loss 的 error surface 是实线那样。
- testing 时的曲面形状可能差不多，但**有一个误差、错开一点**，图上用虚线表示 **Testing Loss**。

如果有这个误差：

- **Flat minima**：从训练得到的谷底往上拉到 testing loss，**testing 上的 loss 比较小**，标为 **good generalization**。
- **Sharp minima**：本来在谷底，**只要偏一点，就可能跳到山峰上**。testing loss 变得很高，标为 **bad generalization**。

因此：

- 在 **sharp minima**，只要 training 和 testing 有一点 **mismatch**，结果就差了，**generalization 能力就差了**。
- 在 **flat minima**，偏一点时 **loss 不会变太多**，training 和 testing 的 loss 不会差太多，**generalization 能力比较好**。

### 10.2 用流域解释 self-regularization

从这个角度，也许有机会解释：**为什么 network 自带 regularization**，为什么网络通常训练出来就会有不错的 generalization。

这只是一个想像：

- 比较好的 local minima，**山谷比较宽，流域比较大**。
- 比较差的 local minima，**山谷比较窄，流域比较小**。
- 如果 **random sample 一个初始值**，比较容易落在宽山谷的流域里，再用 **gradient descent** 跑到好的 local minima。
- 随机落到窄山谷流域里的概率比较低，所以跑到差的 local minima 的概率也比较低。

这可以解释为什么网络自带 regularization、为什么训练出来不容易 overfitting。

但老师强调：**这只是一个解释。** 几年后回头看，今天的说法也许会像“太阳绕着地球转”一样荒谬。深度学习变化很快，今天觉得是这样，明天也许就不是这样。

---

## 11. Sharpness 的两种定义

![Definition of Sharpness：两种定义](slides/15_definition_of_sharpness.webp)

老师说，作业里的 **bonus** 会要求计算 sharpness。

**Sharpness 并没有一个固定的定义。** 老师的原话是：你觉得怎么算合理，就可以怎么算。文献上有不同的定义。

### 11.1 Definition 1：看谷底上方的切面有多大

- 谷底是 $\theta^*$。
- 从谷底**往上拉 $\varepsilon$**，画一条水平线。
- 看这条水平线切过山谷的**切面有多大**。
- **切面越大，代表越平坦；切面越小，代表越尖锐。**

如果参数是一维的，这个切面是**线段的长度**。老师接着说：

- 如果是二维、有两个参数，就是一个平面的**面积**。
- 如果是三维参数，就变成**体积**。
- 如果是高维，就是高维空间中的体积。

注意：按老师自己的解释，**这个切面的大小其实是在衡量 flatness**。切面越大越平坦。投影片把这个量标成 sharpness，阅读时要分清“山谷有多宽”和“有多尖”。

### 11.2 Definition 2：球内最大 loss 减去谷底 loss

第二个定义和第一个没有太大差别，而且更直观。

- 以 $\theta^*$ 为圆心，画一个半径为 $\varepsilon$ 的球。
- 看这个球的范围内，**最大的 loss 是多少**。
- 假设最大 loss 出现在 $\theta'$，记为 $L(\theta')$。
- 用最大 loss 减去谷底 loss：

$$
\text{Sharpness} = L(\theta') - L(\theta^*)
$$

- 这个差距就是山谷的 sharpness。
- 图上球的范围是从 $\theta^* - \varepsilon$ 到 $\theta^* + \varepsilon$。

老师说，作业里可以用自己喜欢的方式计算；助教之后会讲文献上最常见的 definition 长什么样。

---

## 12. Batch Size 与泛化

![Batch Size：ImageNet 验证误差，以及小 batch 与大 batch 的训练曲线](slides/16_batch_size.webp)

Sharpness 最常见的关联是 **batch size**。

老师说，很早大家就知道：**batch size 对 training 很重要。Batch size 越大，网络的 performance 就越差。**

右上角的图来自 https://arxiv.org/pdf/1706.02677.pdf

- 横轴是 **mini-batch size**：64、128、256、512、1k、2k、4k、8k、16k、32k、64k。
- 纵轴是 **ImageNet top-1 validation error**。
- 从 64 到大约 8k，validation error 大致停在 **23% 到 24%** 附近。
- 之后开始上升：16k 附近约 25%，32k 附近约 28%，**64k 附近升到约 33%**。

问题是：validation error 变大，到底是因为 **overfitting**，还是因为 **training 根本没有 train 好**？

机器学习课里讲过很多次：要判断 performance 好不好，**先检查 training set 上的 performance**，才知道是不是 overfitting。只看右上这张图，无法判断大 batch size 是容易 overfitting，还是训练本身没训好。

下面两张图来自另一篇文献：

- 老师一开始说左边应该是 MNIST，后来看到表格后更正：**左边的 $F_2$ 其实是 TIMIT**，不是 MNIST。右边 $C_1$ 是 CIFAR-10。
- **SB** 是 small batch size，**SB = 256**。
- **LB** 是 large batch size，**LB = 0.1 × data set**。
- CIFAR-10 有 **五万笔** data，十分之一就是 **五千笔**。

线型：

- **虚线是 training accuracy。**
- **实线是 testing accuracy。**
- 蓝色是 SB，红色是 LB。

看右边 CIFAR-10：

- 不管大 batch 还是小 batch，训练够久之后，**training accuracy 最后一样**，也就是 $E_{\text{train}}$ 一样。
- 但 **testing accuracy 上，small batch size 明显比 large batch size 高一截**。
- 训练上一样，测试上小 batch 更好，代表：**用 small batch size 训练时，generalization 能力比较好。**

于是有人推测：大 batch 或小 batch，可能和最后找到的 optimum **是不是 sharp** 有关。

---

## 13. Batch Size 与 Sharpness 的实验

![Batch Size 与 Sharpness 的模型、准确率和尖锐度表格](slides/17_batch_size_vs_sharpness_table.webp)

实验覆盖多种模型，从 **MNIST、TIMIT** 做到 **CIFAR-10、CIFAR-100**。

老师补充：**TIMIT 是语音辨识的数据集**，不是影像辨识。

六个模型：

| Name | Network Type | Data set |
| --- | --- | --- |
| $F_1$ | Fully Connected | MNIST (LeCun et al., 1998a) |
| $F_2$ | Fully Connected | TIMIT (Garofolo et al., 1993) |
| $C_1$ | (Shallow) Convolutional | CIFAR-10 (Krizhevsky & Hinton, 2009) |
| $C_2$ | (Deep) Convolutional | CIFAR-10 |
| $C_3$ | (Shallow) Convolutional | CIFAR-100 (Krizhevsky & Hinton, 2009) |
| $C_4$ | (Deep) Convolutional | CIFAR-100 |

### 13.1 准确率

| Name | Training SB | Training LB | Testing SB | Testing LB |
| --- | --- | --- | --- | --- |
| $F_1$ | $99.66\% \pm 0.05\%$ | $99.92\% \pm 0.01\%$ | $98.03\% \pm 0.07\%$ | $97.81\% \pm 0.07\%$ |
| $F_2$ | $99.99\% \pm 0.03\%$ | $98.35\% \pm 2.08\%$ | $64.02\% \pm 0.2\%$ | $59.45\% \pm 1.05\%$ |
| $C_1$ | $99.89\% \pm 0.02\%$ | $99.66\% \pm 0.2\%$ | $80.04\% \pm 0.12\%$ | $77.26\% \pm 0.42\%$ |
| $C_2$ | $99.99\% \pm 0.04\%$ | $99.99\% \pm 0.01\%$ | $89.24\% \pm 0.12\%$ | $87.26\% \pm 0.07\%$ |
| $C_3$ | $99.56\% \pm 0.44\%$ | $99.88\% \pm 0.30\%$ | $49.58\% \pm 0.39\%$ | $46.45\% \pm 0.43\%$ |
| $C_4$ | $99.10\% \pm 1.23\%$ | $99.57\% \pm 1.84\%$ | $63.08\% \pm 0.5\%$ | $57.81\% \pm 0.17\%$ |

老师的总结：

- 六个模型在 **training set** 上，large batch 和 small batch 的正确率**其实都差不多**，都接近 100%。
- 在 **testing set** 上，**小 batch 的 testing 正确率都比大 batch 高一截**。
- 所以小 batch 训练出来的网络，generalization 能力比较好。

一个可能的说法：

- 用 **large batch size** 时，比较容易找到**很 sharp 的 local minima**。
- 用 **small batch size** 时，比较容易找到**很宽、很 flat 的 local minima**。

### 13.2 Sharpness 数值

表格下方是 sharpness。左边注明：

- **SB = 256**
- **LB = 0.1 × data set**

| Name | $\varepsilon = 10^{-3}$ SB | $\varepsilon = 10^{-3}$ LB | $\varepsilon = 5\cdot 10^{-4}$ SB | $\varepsilon = 5\cdot 10^{-4}$ LB |
| --- | --- | --- | --- | --- |
| $F_1$ | $1.23 \pm 0.83$ | $205.14 \pm 69.52$ | $0.61 \pm 0.27$ | $42.90 \pm 17.14$ |
| $F_2$ | $1.39 \pm 0.02$ | $310.64 \pm 38.46$ | $0.90 \pm 0.05$ | $93.15 \pm 6.81$ |
| $C_1$ | $28.58 \pm 3.13$ | $707.23 \pm 43.04$ | $7.08 \pm 0.88$ | $227.31 \pm 23.23$ |
| $C_2$ | $8.68 \pm 1.32$ | $925.32 \pm 38.29$ | $2.07 \pm 0.86$ | $175.31 \pm 18.28$ |
| $C_3$ | $29.85 \pm 5.98$ | $258.75 \pm 8.96$ | $8.56 \pm 0.99$ | $105.11 \pm 13.22$ |
| $C_4$ | $12.83 \pm 3.84$ | $421.84 \pm 36.97$ | $4.07 \pm 0.87$ | $109.35 \pm 16.57$ |

实验上确实观察到：

- 计算 sharpness 时要画一个球，这里用了两个半径：$\varepsilon = 10^{-3}$ 和 $\varepsilon = 5\cdot 10^{-4}$。
- **不管半径多大，结论一样。**
- **Large batch size** 走到的 local minima，**sharpness 比较大**。
- **Small batch size** 走到的 local minima，**比较平坦**。
- 老师说两者**差一个数量级**。从表上看，大 batch 的 sharpness 往往比小 batch 大一个到两个数量级，例如 $C_1$ 在 $\varepsilon=10^{-3}$ 时是 $28.58$ 对 $707.23$。

---

## 14. 沿小 batch 与大 batch 解之间的插值

![小 batch 与大 batch 两个解之间的 loss 与 accuracy 插值](slides/18_interpolation_small_large_batch.webp)

另一个结果使用和前面 loss surface visualization 一样的方法。

- **Small batch size 对应 $\alpha = 0$。**
- **Large batch size 对应 $\alpha = 1$。**
- 在这两个 model 的参数之间连线，画出中间的 loss 变化。
- 再往左边多画一点，往右边多画一点，横轴大约从 $-1$ 到 $2$。

曲线：

- **蓝色实线**：training set 的 error / cross entropy。
- **蓝色虚线**：testing set 上的 loss。
- **红色**：accuracy，实线和虚线分别对应 train 和 test。

从图上可以明显看出：

- 小 batch 和大 batch **都走到了像 local minima 的地方**。
- **Small batch size 的 local minima 比较宽。**
- **Large batch size 的 local minima 比较尖锐。**

### 14.1 为什么图上看不到 train 和 test 的错位

有同学可能会想：training 和 testing 的 local minima 好像在一样的位置。前面不是说 training 和 testing 可能会有 mismatch、shift 一点点，才能看出差异吗？

老师的解释：

- 这个 shift **不见得能在这张图上看出来**。
- 这里画的只是**一维**方向。
- 参数其实在**高维空间**中，shift **不一定发生在你观察到的这个方向上**，可能是往别的方向偏，所以看不出来。

观察：

- 看 training 时，小 batch 点和大 batch 点的 loss **一样低**。
- 看 testing 时，**大 batch 那个点的 loss 比较高，小 batch 那个点的 loss 比较低**。
- 所以有可能在没有画出来的方向上有 shift：大 batch 这个点已经不是 testing loss 的 local minima，而是离它有一段距离，因此 loss 比较高；小 batch 这个点离 testing 的 local minima 比较近，因此 loss 比较低。

### 14.2 Batch size 连续变化时

![Batch size 增大时 testing accuracy 下降、sharpness 上升](slides/19_batch_size_sharpness_curve.webp)

另一个实验和刚才的结果差不多。

- 横轴是 **batch size**，从接近 0 到 5000。
- **蓝色**是 **testing accuracy**。老师先说 training accuracy，随即改口为 testing accuracy。
- Batch size 越来越大，**testing accuracy 越来越低**：大约从 **79.3%** 降到 **76%** 附近，中间有波动。
- **红色**是 **sharpness**。
  - 实线是 $\varepsilon = 10^{-3}$，大约从接近 0 升到数百，峰值超过 700。
  - 虚线是 $\varepsilon = 5\cdot 10^{-4}$，上升较缓，大约到 200 附近。
- 随着 batch size 变大、testing accuracy 变低，**sharpness 越来越大**。

这个实验想说明：**sharpness 和 batch size 有关系。**

---

## 15. 总结与参考文献

![Summary](slides/20_summary.webp)

今天这堂课的结论：

1. **Good generalization 和 sensitivity 有关。** 更准确地说，实验上是 sensitivity 越低，generalization gap 越小。
2. **Good generalization 和 flatness 有关，但这里打了一个问号。** 老师说等一下再解释为什么打问号。
3. 如果有好的 indicator，知道什么样的网络比较容易 generalize，就可以在 training 时把这些东西放进 training process，希望训练出来的网络更能 generalize。

![Reference](slides/21_references.webp)

参考文献及老师的说明：

1. **Devansh Arpit, Stanisław Jastrzębski, Nicolas Ballas, David Krueger, Emmanuel Bengio, Maxinder S. Kanwal, Tegan Maharaj, Asja Fischer, Aaron Courville, Yoshua Bengio, Simon Lacoste-Julien**, “A Closer Look at Memorization in Deep Networks”, ICML, 2017.
   - 这篇分析 **overfit 和没有 overfit 的网络有什么差别**。
   - ICLR 2017 有一篇让大家很震惊的 paper，说明 network 可以硬记 training data。同年的 workshop 里马上有另一篇，题目表面上看像是要反对那篇 ICLR 论文，**但其实不是**。
   - 它的实验同样表明：**network 确实可以硬记 training data**。
   - 但是 training data 是 **true label** 还是 **random label** 时，得到的 network function **特性不太一样**。
   - 后来那篇 workshop paper 扩写成了这篇 **ICML** 论文。

2. **Nitish Shirish Keskar, Dheevatsa Mudigere, Jorge Nocedal, Mikhail Smelyanskiy, Ping Tak Peter Tang**, “On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima”, ICLR, 2017.
   - 讲 **batch size、generalization，以及是不是 sharp** 之间的关系。

3. **Pratik Chaudhari, Anna Choromanska, Stefano Soatto, Yann LeCun, Carlo Baldassi, Christian Borgs, Jennifer Chayes, Levent Sagun, Riccardo Zecchina**, “Entropy-SGD: Biasing Gradient Descent Into Wide Valleys”, ICLR, 2017.
   - 既然 sharpness 比较容易 overfit，flat 比较容易带来好的 generalization，这篇提出 **Entropy-SGD**。
   - 老师不细讲。它的精神是：**把寻找 flat local minima 这件事放进 training process**，希望网络训练时尽量找 flat 的 local minima。

4. **Behnam Neyshabur, Srinadh Bhojanapalli, David McAllester, Nathan Srebro**, “Exploring Generalization in Deep Learning”, NIPS, 2017.
   - 这篇**比较各种不同的 indicator**，其中有一些今天没有讲到。

5. **Laurent Dinh, Razvan Pascanu, Samy Bengio, Yoshua Bengio**, “Sharp Minima Can Generalize For Deep Nets”, PMLR, 2017.
   - 老师说**重点是倒数第二篇**。
   - 题目是 sharp minima can generalize for deep network。
   - 我们本来是说 **flat minima 可以 generalize**，但这篇告诉我们：**sharp minima 也可以 generalize**。
   - 老师建议仔细读。它会说明，关于 sharpness 的那一整套讲法，**可能和事实不符**。
   - 老师开玩笑说，听了那么久会不会觉得浪费时间，自己也犹豫要不要讲这篇，怕大家生气。
   - 有兴趣可以回去看。它告诉你：**sharpness 和 generalization 的关系，也许和我们想像的不太一样。**
   - 所以 deep learning 就是这么神奇。
   - 这也解释了总结页上 flatness 后面的**问号**。

6. **Roman Novak, Yasaman Bahri, Daniel A. Abolafia, Jeffrey Pennington, Jascha Sohl-Dickstein**, “Sensitivity and Generalization in Neural Networks: an Empirical Study”, ICLR, 2018.
   - 最后一篇讲 **sensitivity**。

### 15.1 关于 Dinh et al. 2017 的补充说明

课堂上老师**没有展开** Dinh et al. 2017 的证明，只指出它的结论：sharp minima 也可以 generalize，因此 sharpness 和 generalization 的关系可能不像通念那样可靠。

为了把这个问号讲清楚，这里补充该论文的核心思路，**不是课堂上的推导**：

- 对使用 **ReLU** 这类正齐次激活的网络，可以把某一层的权重乘上常数 $\alpha$，再把下一层的权重除以 $\alpha$。网络实现的函数不变。
- 这种 **reparameterization** 不改变函数，因此**不改变泛化能力**。
- 但它可以改变参数空间里损失曲面的几何形状，使同一个函数对应的极小值看起来更尖或更平。
- 因此，**在参数空间里直接测量的 sharpness，不一定是函数本身的性质**，不能单独当作可靠的泛化指标。

### 15.2 本讲没有展开的内容

本讲正文没有讲 **margin**、**PAC-Bayes** 和 **information bottleneck** 的定义或推导。和“比较不同 indicator”最接近的，是老师点到的 Neyshabur et al., NIPS 2017：它比较各种 indicator，其中有一些本讲没有讲到。Weight norm、path norm、spectral norm 只作为“真实标签和随机标签训练出的参数不一样”的实验出现。

---

## 16. 核心直觉与工程经验

- **Training error 为 0 不等于泛化好。** 网络容量很大时，许多解都能拟合训练集，真正要挑的是 testing 上 generalization gap 小的那个。
- **Validation set 可以比较两个已训练模型，但 indicator 的价值在于能放进训练目标。** 就像 $\ell_2$ regularization 把“参数 norm 小”变成优化目标一样，如果知道什么特性对应更好的泛化，就可以在训练时鼓励它。
- **能记住随机标签，不代表学到的函数一样。** 随机标签训练出的第一层 filter 更杂乱；真实标签训练出的 filter 更像斜线、直线这类有用 pattern。
- **Critical sample 比例越高，决策边界附近的标签变化越乱，函数形状越奇怪。** 随机标签比例越高，这个比例越大。
- **80% 随机标签时，测试正确率先升后降。** 网络会先学那 20% 真实标签里的规律，再去硬记不合理的标签。
- **Overfitting 时，多种参数 norm 往往更大。** 这给 $\ell_2$ regularization 提供了实验上的间接支持。Path norm 的具体定义本讲没有展开。
- **Sensitivity 是输入扰动引起输出变化的大小。** 它等于输出对输入的 Jacobian 的 Frobenius norm。
- **Sensitivity 必须结合具体输入才能计算。** 只有网络、没有数据时算不了。它的好处是：即使 testing data **没有 label**，也可以用 sensitivity 估计这笔数据是否容易做错。
- **Sensitivity 高，通常意味着不够 robust。** 输入稍受噪声干扰，输出就可能错。Regularization 让函数更平滑，也可以看成在降低 sensitivity。
- **训练数据流形附近更不敏感。** 在训练样本附近，Jacobian norm 更低，ReLU 的线性区域更大；在样本之间、不像真实数据的地方，线性区域更碎，sensitivity 更高。
- **能改善泛化的做法，往往也降低 Jacobian norm。** 随机标签对应更大的 generalization gap；data augmentation 有机会减小 gap，同时 Jacobian norm 更小。四个数据集上都看到 sensitivity 与 generalization gap 正相关。
- **工程用法：** 没有标签的测试样本如果 sensitivity 很高，可以降低对模型预测的信心，必要时交给人工标注。
- **通念是 flat minima 泛化更好，sharp minima 更容易 overfitting。** 直觉是：训练分布和测试分布有一点错位时，平坦谷底的 loss 变化小，尖锐谷底稍微一偏就可能从谷底跳到高处。
- **宽山谷的流域更大**，随机初始化更容易掉进宽山谷。这是解释网络 self-regularization 的一种想像，老师明确说它只是解释，以后可能被推翻。
- **Sharpness 没有唯一定义。** 一种看法是谷底上方 $\varepsilon$ 处切面的大小，切面越大越平坦；另一种是半径 $\varepsilon$ 的球内最大 loss 减去谷底 loss，差值越大越尖锐。
- **大 batch 不一定只是训练不好。** 要先看 training accuracy。实验里大小 batch 的 training accuracy 都接近 100%，但小 batch 的 testing accuracy 更高，所以差异来自 generalization。
- **小 batch 更容易找到较平的极小值，大 batch 更容易找到较尖的极小值。** 在 $\varepsilon=10^{-3}$ 和 $5\cdot10^{-4}$ 下结论一致。Batch size 从很小增大到 5000 时，testing accuracy 下降，sharpness 上升。
- **一维插值图上看不到 train/test 错位，不代表没有错位。** 参数在高维空间，错位可能发生在没有画出来的方向。
- **Flatness 不是定论。** 总结页特意给 flatness 打了问号。Dinh et al. 2017 指出 sharp minima 也可以 generalize。使用 sharpness 判断泛化时，要意识到它可能依赖参数化方式。
- **知道指标之后，可以反过来设计算法。** Entropy-SGD 的精神就是让训练偏向宽的山谷。

---

## 17. 公式与数字核对 / 口播勘误

1. **Jacobian 的输出维数。** 口播先说 $y$ 是一维，随后改成二维。投影片中 $y$ 是二维，$x$ 是三维，Jacobian 是 $2\times 3$。
2. **Jacobian 的排列。** 口播先说 $x$ 放在 row，随即纠正为 **$x$ 放在 column，$y$ 放在 row**。投影片一致：行对应 $y_1,y_2$，列对应 $x_1,x_2,x_3$。
3. **记号方向。** 口播有一句说成 “partial $x$ partial $y$”。投影片写的是 $\partial y/\partial x$。
4. **例子第二行。** 口播计算 $y_2=2x_3$ 时，有一句把对 $x_3$ 的偏微分说成“$x_1$ 对 $2x_3$”。正确结果是 $\partial y_2/\partial x_3=2$，矩阵为
   $$
   \begin{bmatrix} 1 & x_3 & x_2 \\ 0 & 0 & 2 \end{bmatrix}.
   $$
5. **Weight norm 图的颜色。** 口播说 true label 是绿色。投影片图例是蓝色方块为 true labels，红色圆点为 random labels。
6. **左边准确率曲线的数据集。** 口播先说左边应该是 MNIST，随后更正：**$F_2$ 是 TIMIT**，不是 MNIST。TIMIT 是语音辨识数据集。
7. **ImageNet 横轴。** 口播说“64、128、256、502 到 64k”。投影片刻度是 **512**，不是 502。
8. **Batch size 曲线的纵轴。** 口播先说 training accuracy，随即改口为 **testing accuracy**。投影片纵轴写的是 Testing Accuracy。
9. **“数量集”。** 口播“差一个数量集”应为“差一个数量级”。
10. **Definition 1 的名称。** 老师说切面越大越平坦、越小越尖锐，同时又说这个定义下的 sharpness 是线段长度。线段长度更直接对应的是平坦程度。Definition 2 的公式
    $$
    \text{Sharpness}=L(\theta')-L(\theta^*)
    $$
    才是“越大越尖”。
11. **实线与虚线。** 在 critical samples 的左图，老师说明实线是 training accuracy，虚线是 testing accuracy。在 batch size 的下方两图，老师说明虚线是 training accuracy，实线是 testing accuracy。两处线型约定不同，应以各自讲解为准。
12. **SB 与 LB。** 表格注明 **SB = 256**，**LB = 0.1 × data set**。CIFAR-10 五万笔数据时，LB 为五千。
13. **Dinh et al. 2017。** 课堂上只给出结论和阅读建议，没有讲重参数化推导。上文 15.1 的重参数化说明是补充，不是课堂原话。
14. **Margin、PAC-Bayes、Information Bottleneck。** 本讲没有展开这些内容。不要把它们当成这堂课讲过的定义。
