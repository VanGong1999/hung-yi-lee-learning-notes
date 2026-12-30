# Deep Learning Theory 2-5：Geometry of Loss Surfaces (Empirical)

- **课程**：李宏毅《Deep Learning Theory（深度学习理论）》第 08 讲
- **视频**：[Deep Learning Theory 2-5: Geometry of Loss Surfaces (Empirical)](https://www.youtube.com/watch?v=XysGHdNOTbg)（38:46）
- **主题**：用实验方法观察深度网络的 **error surface（损失曲面）** 和 **training process（训练过程）** 到底长什么样，以及不同优化算法、Batch Normalization、Skip Connection 会怎样改变它们。

> 阅读说明：本文按课堂顺序整理老师讲的全部内容。公式用 LaTeX 写出，**重点用黑色加粗**。投影片截图都放在对应讲解的下面。

---

## 目录

1. 开场：从理论转向实验观察
2. Goodfellow 的一维线性插值（Profile）
3. 卷积网络、解析度问题与更多一维实验
4. 二维观察：Projection 与 Residual
5. 随机方向为什么画不出有用的图
6. LSTM 上的结果
7. 用 PCA 观察训练过程
8. 不同优化算法落在不同的流域
9. 参数不同，是不是同一个网络：8% disagreement
10. 什么时候分道扬镳：训练中途切换算法
11. 离初始参数的距离，以及 Adam 的较大 basin
12. Batch Normalization 对曲面的影响
13. Skip Connection 与 Filter Normalization
14. 参考文献
15. 优化部分的总结
16. 核心直觉与工程经验
17. 公式与数字核对 / 口播勘误

---

## 1. 开场：从理论转向实验观察

![课程标题页 What does the Error Surface look like](slides/01_title.webp)

老师先说明：**上一讲讲的是比较偏理论的部分，这一讲要讲的是实验上真正观察到的现象。**

- 这部分也是**作业 1-2 的其中一题**：试着用一些你想得到的方法，去 **visualize** 训练时的 **loss surface** 长什么样子，以及 **training process** 长什么样子。

![Error Surface 示意图，参数为 w1 和 w2，曲面上有多条下降路径](slides/02_error_surface_schematic.webp)

- 投影片上的这张图**不是某个网络真正的 error surface，只是一个示意图**。
- 老师希望大家想办法，看能不能把 **network 的参数**和它的 **loss** 之间的关系画出来。
- 难点在于：**network 的参数有成千上万个**，参数空间不是二维的，并不只有两个参数。那么要怎样 visualize 参数和 loss 之间的关系呢？

---

## 2. Goodfellow 的一维线性插值（Profile）

### 2.1 基本想法：只看某一个方向

老师介绍的第一个方法来自 **Ian Goodfellow**。这是老师看到的比较早的一篇和 network error surface visualization 有关的文章，大约在 **2014 或 2015 年**发表。

- 我们没有办法 visualize network **所有参数**和 loss 之间的关系。
- 但是可以 visualize **参数沿某一个方向变化**时，loss 怎样变化：把参数往某一个方向改变，观察它对 loss 的影响。
- 问题是：**选哪一个方向？** 在网络参数组成的空间里，可以选择的方向有**无穷多个**。

### 2.2 方向的选择：从初始参数到最终 solution

Goodfellow 选择的方向是：**从 training 的初始参数，到训练停止时找到的那组参数**。

- 一开始有一组 initialize 的参数，记作 $\theta^0$。
- 训练停止后，得到 $\theta^*$。
- 在 $\theta^0$ 和 $\theta^*$ 之间**连一条线**。

![Profile：MNIST 上 maxout、ReLU、sigmoid 的一维线性插值，下方标出 θ0、θ* 与 θ0+2(θ*−θ0)](slides/03_profile_1d_mnist.webp)

老师特别提醒：

- 实际训练时，network **并不是从 $\theta^0$ 直接跑到 $\theta^*$**，中间可能有一大堆**曲曲折折**的路径。
- 这件事发生在**非常高维**的空间里，投影片下方只是把它画在二维平面上。$\theta^0$ 和 $\theta^*$ 都是高维空间中的一个 point。

有了高维空间中的两个点，就把它们连起来，然后 **visualize 这条连线上面 loss 的变化**，得到右上角的图。

### 2.3 插值公式与横轴含义

沿这条线的参数可以写成线性插值：

$$
\theta(\alpha) = \theta^0 + \alpha(\theta^* - \theta^0) = (1-\alpha)\theta^0 + \alpha\theta^*
$$

投影片上的对应关系是：

| 横轴 $\alpha$ | 参数 | 含义 |
|---|---|---|
| $0$ | $\theta^0$ | 初始化参数的 loss |
| $1.0$ | $\theta^*$ | 最后训练出来的 solution 的 loss |
| $2.0$ | $\theta^0 + 2(\theta^* - \theta^0)$ | 越过 $\theta^*$ 后，沿同一方向继续往右走 |

- 把连线上每一个点的 loss 都算出来，就得到曲线。
- 从 $\theta^*$ 再沿这个方向继续往右，走到 $\theta^0 + 2(\theta^* - \theta^0)$，就得到图的右半部分。
- 图上有**三条曲线**，分别是三种不同的 network：**maxout network、ReLU、sigmoid**。图例写作 $J(\theta)$ train (maxout)、$J(\theta)$ train (ReLU)、$J(\theta)$ train (sigmoid)。纵轴是对数刻度，标题为 *Comparison of activation functions on MNIST*。

### 2.4 这张图告诉我们什么

![Profile：左侧标注 local minima is rare，红圈落在 α 约为 1 附近](slides/04_local_minima_is_rare.webp)

- 从 training 的起始一直到 training 的结束，**error surface 看起来颇为平坦，只有非常少的例外**。
- 以**蓝色线（maxout network）**为例：训练停在 $\alpha = 1$ 附近，但实际上**更低的地方在它右边一点**。所以用 gradient descent 训练时，**并没有真的找到一个 local minima**，因为旁边那个点的 loss 更低，更像 local minima。
- 老师补充一个限制：**光看这张图，并不能确定那里是不是 local minima**。因为它只是**某一个方向上** loss 的变化。在这个方向上看起来像 local minima，但也许在垂直于这个方向的地方，loss 还可以再下降，它其实是一个 **saddle point**。我们不知道，因为只看了一个方向。

**核心观察：**

- **local minima 好像没有我们想象的那么容易出现。**
- 从 $\theta^0$ 到 $\theta^*$，我们本来预期中间有很多坑坑洞洞，network 走到某些坑洞后就陷进去；**事实并不是这样**。
- 从 $\theta^0$ 到 $\theta^*$ 中间**非常平坦**。如果用 gradient descent 从起始处往下滑，甚至可以从起始的地方直接滑到终点。
- 训练时也许根本不需要像想象的那样绕远路，顺着 gradient 的方向才从 $\theta^0$ 走到 $\theta^*$。

---

## 3. 卷积网络、解析度问题与更多一维实验

### 3.1 CNN 在 CIFAR-10 上的 Profile

![Profile：Linear interpolation of convolutional maxout on CIFAR](slides/05_cnn_cifar_profile.webp)

刚才看的是一般的 fully connected network，老师说如果没记错，实验做在 **MNIST** 上。另外一个实验看的是 **CNN**，做在 **CIFAR-10** 上。

- 左边是 training 起始的地方，中间是 training 停止时得到的 network 参数。

**“solution”这个说法为什么要小心：**

- 最后训练停止时得到的参数，**不见得是 local minima，甚至不见得是 critical point**。
- 如果读 Goodfellow 的 paper，会发现他写得很小心：他没有说这个地方叫 local minima 或 critical point，**只说那是 algorithm 的 solution**。
- 要确定它是不是 local minima，**要检查 Hessian 才知道**；不检查，就不能说它是 local minima。
- 要确认它是不是 critical point，至少要确定**微分是 0**，也就是 gradient 是 0；不确定的话，也不能说它是 critical point。

**观察结果：**

- 从 initial 到最后 algorithm 的 solution，中间的变化也**颇为平坦**。
- 再往更右边，**loss 急剧上升**。
- 所以最后找到的 solution **看起来有点像一个 local minima**，虽然不能百分之百保证，但看起来有点像。

### 3.2 会不会是解析度不够

![Profile：CIFAR 卷积 maxout 的线性插值，右侧为左图红框区域的放大](slides/06_cnn_cifar_zoom.webp)

有人会问：**会不会是因为解析度不够？** 如果解析度高一点，也许就会看到很多 local minima。

- Goodfellow 提供了一张解析度比较高的图，把左图红框的位置放大来观察。右图横轴只覆盖 $\alpha$ 从 $0.00$ 到 $0.30$，纵轴大约从 $2.22$ 到 $2.34$。
- 结果确实有**一点点高低起伏**：某一个点好像比旁边还要低。
- 如果用 gradient descent，因为这个地方稍微高一点，而 gradient descent 是**顺着坡度走**的，所以**除非有 momentum，否则没有办法逆势走过这个地方**。
- 因此，训练时 network **应该还是有绕路**：它并不是完全顺着这条直线走，而是绕开了这个小山坡，才能走到 solution。

老师还提到：

- **助教上周讲过**，如果把解析度放得非常非常大，其实是有看到一些高低起伏的。这留给大家在作业里观察，看看 Goodfellow 是不是也在“骗我们”。
- 也有可能是 network **太 shallow**，所以没有观察到那些高低起伏；也许 network **非常深**的时候，就能观察到一些崎岖的变化。

### 3.3 两个随机起点，以及两个 solution 之间

![左图为两个随机起点之间的线性插值，右图为两个 solution 之间的线性插值](slides/07_random_starts_and_two_solutions.webp)

因为前面发现很难找到 local minima，Goodfellow 又做了更多实验。

**左图：two random starting points**

- 标题为 *Linear interpolation of maxout on MNIST from random starting point*。
- 随便找两个点，把它们连在一起，曲线看起来**非常平坦**，很难找到高低起伏。
- 纵轴最高到约 $14000$，两端高、中间接近 0，train 与 validation 两条线几乎重合。

**右图：two “solutions”**

- 标题为 *Linear interpolation of maxout on MNIST between two solutions*。
- 横轴的 $0.0$ 和 $1.0$ **分别是两个 solution**：从两个不同的 initialization 训练下去，得到两个不同的最终参数。
- 在这两个 solution 中间连线，可以看到**一个高起来的地方**。
- 所以看起来，这个 solution 有点像一个 local minima，另一个 solution 也有点像一个 local minima，**中间有一个高起来的小山丘把它们分开在两边**。

---

## 4. 二维观察：Projection 与 Residual

刚才观察的只有一个维度。如果观察两个维度呢？

![二维 error surface：横轴为 Projection，纵轴为 Residual，蓝色曲线为训练轨迹](slides/08_2d_projection_residual.webp)

### 4.1 两个坐标轴

- **第一个维度**：从 $\theta^0$ 到 $\theta^*$ 的方向，这一维叫 **projection**。
- **第二个维度**：当前参数与这条 $\theta^0$ 到 $\theta^*$ 的连线之间的**距离**，这一维叫 **residual**。

实际训练时，参数从 $\theta^0$ 走到 $\theta^*$。图上蓝色曲线就是训练轨迹：

- 它在 projection 这一维的坐标，是沿 $\theta^0$ 到 $\theta^*$ 连线方向的位置。
- 它在 residual 这一维的坐标，是当前参数偏离这条连线的距离。

### 4.2 residual 方向不是固定方向

老师特别强调：

- 轨迹上不同的点，偏离连线的**方向不一样**，但 residual **都是正的值**。
- 所以 residual 这个方向**并不是高维空间中某一个固定的方向，它其实不断在旋转**。

直觉解释：

- 在高维空间里，参数从起点走到终点，**不是走直线过去的，而是歪歪曲曲地走**：有时往上偏一点再下来，有时往右偏一点再回来，有时往左偏一点。
- residual 算的是当前参数偏离连线的距离。如果在某个地方往上偏，偏离的方向就是往上；如果往右偏，就是往右；如果往左偏，就是往左。
- 所以 residual **不是一个固定的方向**。

有人可能会问：**为什么不设一个固定的方向？** 老师说等一下会讲，而且 paper 里不是这么做的，它的 residual 方向是不断改变的。

### 4.3 二维图上的训练轨迹

- 把一维上的观察拓展到二维：一开始在较高的地方，然后慢慢滑下来，**很快滑到一个比较像谷地的地方**，最后走到终点。
- 如果只看 $\theta^0$ 到 $\theta^*$ 这一个方向，看不出绕路；观察另一个方向后会发现，参数**并不是从起点直接走直线下来**，中间**绕了一些远路**，偏离了两点之间的连线，才慢慢从起点走到终点。
- 这个 surface 和这条轨迹看起来**非常平滑**。但老师提醒：**也有可能是这种 visualization 方法造成的，不见得真实情况就是如此。**

### 4.4 课堂问答：residual 为什么总是正的

课堂上有同学提问，老师回答：

- 假设一开始往上走，这个方向算正的，**反方向就是负的**。
- 但图上蓝色曲线的 residual 值**总是正的**。
- 原因是 residual 的值其实就是**当前参数与中间连线之间的距离**，距离不会是负的。
- 如果沿某个偏离方向的反方向走，那个方向才对应负的 residual。paper 就是这样画的，这是它的 visualization 方式。

---

## 5. 随机方向为什么画不出有用的图

![两种随机方向的二维可视化，曲面都很平坦，右侧轨迹几乎竖直](slides/09_random_directions_flat.webp)

有人会觉得 residual 这种画法不太自然，有没有比较自然一点的方法？

**做法一：固定一个与连线正交的方向**

- 现在有一个方向是 $\theta^0$ 与 $\theta^*$ 之间的连线。与这条连线正交的方向有**无穷多个**，随便选一个。
- 结果是：**那个方向对 loss 几乎没有影响**。原来沿连线方向能看到 loss 的变化，但随便选一个与连线正交的方向后，loss 几乎不变，**观察不到任何有用的东西**。

**做法二：在参数空间里随便选两个坐标**

- 不选连线和与它正交的方向，而是在参数 space 上**随便选两个坐标**。参数空间是非常高维的。
- 把 loss 画出来后，这两个坐标的变化对 loss **几乎没有影响**，同样观察不到任何有趣的东西。

**为什么合理：**

- 假设参数是 **1 万维**，参数空间就是 1 万维的 space。
- 选一个坐标就是改变某一个参数，选另一个坐标就是改变另一个参数。
- **通常只改变一个参数，对结果几乎没有影响。** 要改变一大堆参数，而且改变的方向正好是对的，才会对结果有影响。
- 所以随便在参数 space 上选两个坐标来画，看不到什么有趣的结果。

老师在这里问：**大家有针对这个有问题想要问吗？** 没有提问，课程继续。

---

## 6. LSTM 上的结果

![Profile - LSTM：左图为一维线性插值，右图为 projection 与 residual 的二维曲面](slides/10_lstm_profile.webp)

有人会问：刚才只看了 fully connected network 和 CNN，**也许更复杂的 network 会观察到更复杂的 error surface**。

- Goodfellow 也 visualize 了 **LSTM**，看起来和刚才的 CNN 或 fully connected network **差不多**。
- 这个 LSTM 做的是 **language model**，具体数据集老师说不太重要。
- 左图是一维线性插值：初始的地方和 solution 之间的连线看起来也**颇为平滑**。横轴从 $0.0$ 到 $1.0$，train 和 validation 两条线在后段略有分开。
- 右图用二维方法看 residual 和 projection，这个 surface **也颇为平滑**，没有看到特别的现象。

**这一组实验想说明的是：deep learning 的 optimization 也许比我们想象的还要简单。**

---

## 7. 用 PCA 观察训练过程

![Training Processing：6-layer CNN on CIFAR-10，不同颜色和数字表示不同初始化下训练过程中的参数](slides/11_pca_training_process.webp)

老师接着介绍**另外一种 visualization 方式**。作业里大家可以选自己想要的 visualization 方式，例如用 t-SNE 也可以。

### 7.1 做法

1. **把 network 训练很多次**，每次都用不同的值做 initialization。
2. 在训练过程中，**每次 update 参数时，都把 network 的参数记录下来**，收集到一大把 network。
3. 每一个 network 的参数就是一个 vector。
4. 把这一大把参数用 **PCA 或其他降维方法降到二维**。这样每一个 network 的参数都可以在二维平面上 visualize。

### 7.2 观察到的现象

- 这是在 **CIFAR-10** 上训练 **6 层 CNN** 得到的结果。
- 图上**每一个数字代表一个 network**，也就是一组 network 参数。它本来可能是**一百万维、甚至上百万维**的 vector，降维到二维后才能画在平面上。
- **每一种颜色代表一个 training process。**

**发现：每一次 training process 最后得到的 solution 其实非常不一样。**

这和传统的想象不太一样：

- 传统想象是，用不同方法做 optimization，最后可能收敛在差不多的地方，只是速度有差别。
- 老师说，他记得曾经在某一年上课时讲过：用 Adam、SGD 等不同 algorithm 训练 network，可能只是速度有差，最后走到的 local minima、critical point 或找到的 solution 可能差不多。
- 老师当场修正：**这样讲并没有非常精确。** 之所以会这样想象，是因为不管 SGD 还是 Adam，训练出来的 network 最后的 performance 往往差不多，所以觉得好像是同一个 network。**但事实上未必如此。**

**这个实验说明：**

- 不同的 training process 得到的参数其实非常不一样。
- 参数实际上是高维空间中的点，投影到二维后，**仍然保留了高维空间中的某些特性**：在二维上距离越远，代表它们在高维空间中差别越大。
- 所以，**不同的 initialization、不同的训练，最后虽然正确率、model performance 可能差不多，但那些 model 可能是非常不一样的 model。**

---

## 8. 不同优化算法落在不同的流域

![Training Processing：同一初始化下，SGD、Adam、RK2、Adam&RK2 的 solution 分布在不同区域，(a) NIN 与 (b) VGG，CIFAR10](slides/12_different_strategies_basins.webp)

另一个例子说明这些 model 其实是不一样的。相关 reference 老师说都列在最后一页。

- 实验用了 **4 个不同的 optimization algorithm**：**SGD**、大家熟悉的 **Adam**，以及比较少人知道的 **RK2** 和 **Adam&RK2**。这些 algorithm 的细节对这门课不重要，当作另外的 algorithm 即可。
- 问题是：用 4 个不同的 algorithm 找到 4 个 solution，它们到底是非常像、只是收敛之类的差别，还是非常不一样？
- **答案是：这四个 algorithm 给出的 solution 其实非常不同。**

**画法：**

- 把四个 algorithm 得到的 solution 拿出来。
- 做**两个 solution 之间的 interpolation**，画出 loss 的变化。
- 两两之间的 interpolation 放在周围，四个 solution 相关的区域放在中间。
- 图中四个角分别标着 ADAM、ADAM&RK2、SGD、RK2。

**解释：**

- 根据这种 visualization，不同的 algorithm **好像各自有一个不同的流域**。
- 好像中间是一个山丘，雨下下来时，用不同的 algorithm，就进入了**不同河川的流域**，也就是不同的**集水区**。
- 所以不同的 algorithm 最后给出的 solution 其实不太一样。
- 在**不同的 network 架构**上都得到了非常类似的结果：图中是 (a) NIN, CIFAR10 和 (b) VGG, CIFAR10。

### 8.1 更多 algorithm 的两两比较

![VGG CIFAR10 上六种优化算法的成对插值矩阵](slides/13_pairwise_interpolation_matrix.webp)

作者做了比较多的实验：把各种 training algorithm 都拿出来，每次拿几个来做 visualization。

- 矩阵的行列是 **SGD、RMSprop、Adadelta、Adam、RK2、Adam&RK2**，标题为 (c) VGG, CIFAR10。
- 对角线是彩色方块；非对角线上有 solution 之间的曲面，以及 distance 曲线。
- 老师说这个图有点小，细节可以自己回去看 paper。

**结论：拿某几个 algorithm 出来做 visualization，会发现这些 algorithm 给出的 solution 都非常不同。**

---

## 9. 参数不同，是不是同一个网络：8% disagreement

![放大的 distance 图：横轴 α 从 Adam 到 SGD，蓝线为到 Adam 的距离，红线为到 SGD 的距离](slides/14_distance_along_interpolation.webp)

这时会有同学问：**所谓的不同，是看起来参数非常不同；但有没有可能参数看起来非常不同，却是同一个 network？**

- 老师回顾课程开头讲过的现象：把 hidden layer 里两个 neuron 的参数**调换**，其实还是同一个 network，只是参数非常不一样。
- 把这些参数排成 vector，显然是两个不同的 vector，但从参数上不容易看出它们其实是同一个 network。
- 所以问题是：这里看起来不同的 solution，会不会其实是同样的 network，只是 neuron 的顺序被调换了？

![成对比较图上标注 8% disagreement](slides/15_disagreement.webp)

作者做了另一个实验来检测这件事：

- 把**同样的 data** 喂给不同 algorithm 训练出来的 network，看它们有**百分之多少的预测不一样**。
- 比较 Adam 和 SGD 时，就比较 Adam 训练出的 network 的结果和 SGD 训练出的结果之间的差异。
- 图中横轴 $\alpha$ 从 Adam 一端走到 SGD 一端，蓝线是 $\mathrm{dist}(\text{Adam},\ \alpha\,\text{SGD} + (1-\alpha)\,\text{Adam})$，红线是 $\mathrm{dist}(\text{SGD},\ \alpha\,\text{SGD} + (1-\alpha)\,\text{Adam})$。老师说这张图不必详加解释。

**结果：大约有 8% 左右的 disagreement。**

- 8% 听起来好像很小。
- 但这个实验做在 **CIFAR-10** 上，CIFAR-10 随便做一做，错误率都在 **10% 左右**，所以 **8% 的不一样其实是非常大的不同**。
- 这说明不同的 algorithm 找到了不同的参数，而这些参数**不是等价的**。我们找到的不是看起来不一样、其实一样的 network，而是**本质上做的事情不太一样**的 network，所以它们之间的 disagreement 相当大。

---

## 10. 什么时候分道扬镳：训练中途切换算法

![Training Processing：左侧鞍面标注何时分道扬镳，右侧分水岭与流域，Different training strategies 指向 Different basins](slides/16_when_paths_diverge.webp)

接下来的问题是：不同的 algorithm 会带来不同的训练结果，**为什么会不同？**

**一种想象：**

- 不同的 algorithm 走到某个 **saddle point** 时，会选择不同的岔路，从此走上不同的路。
- 在这个点，假设某一个 algorithm 选择往一边走，另一个 algorithm 选择往另一个方向走（往屏幕内部走过去），最后就可能找到非常不一样的 solution。

**什么时候开始分道扬镳？**

过去人们的想象是，分道扬镳来自**训练的起始**：

- 一开始 initialize 在某一个**分水岭**上。
- 不同的 algorithm 会把你带到不同河川的流域。
- 所以分别发生在起始的时候、在分水岭上。也就是说，**训练一开始使用不同的 algorithm，决定了最后会走到哪一个流域**。
- 一旦流域已经决定，不同的 algorithm 也许就没有什么影响了。SGD 还是 Adam，差别也许就不大。

**这是过去的想象，但可以做实验来验证。**

### 10.1 中途从 SGD 切换到 Adam

![Training strategies make difference at all stages of training：左图为 solution 之间的 loss 插值，右图为 accuracy 随 epoch 的变化](slides/17_switching_sgd_adam.webp)

实验做法：**先拿某一个 algorithm 训练，训练一阵子以后，再换成新的 algorithm。**

投影片标题是 **Training strategies make difference at all stages of training**。图注为：

> (b) NIN: Switching from SGD (S, $\eta = .1$) to Adam (A, $\eta = .0001$).

老师按右图的图例说明：

| 曲线 | 训练安排 |
|---|---|
| S200 | 200 个 epoch 全部用 SGD |
| S150-A50 | 前 150 个 epoch 用 SGD，最后 50 个 epoch 用 Adam |
| S100-A100 | 前 100 个 epoch 用 SGD，后 100 个 epoch 用 Adam |
| S50-A150 | 前 50 个 epoch 用 SGD，后 150 个 epoch 用 Adam |

右图纵轴是 **Accuracy**，横轴是 Epoch。

**结果：**

- **不管在什么时候转换成 Adam，最后得到的正确率其实差不多。**
- 这和过去的直觉不太一样。过去觉得一开始决定用哪个 algorithm 才有差别，训练一阵子以后再选哪个 algorithm 也许就没差了。
- 这篇 paper 不只做了这一个实验，做了很多实验，结果显示都是这个样子。

**老师的解读：**

- 神奇的地方是：**就算在训练的末尾选择了不同的 algorithm，最后得到的结果仍然有可能非常不同。**
- 每个 algorithm 好像有自己非常特别的特性，虽然现在还不清楚那是什么。
- 例如把 SGD 换成 Adam，它就很执着地会往上跳一下，**不管在训练的哪一个 stage 都会发生**。

### 10.2 左图：切换前后的 solution 是否在不同流域

左图横轴是 alpha，纵轴是 Loss，比较的是不同切换方案得到的 solution 之间的插值。图例包括：

- S200 <-> S50-A150
- S200 <-> S100-A100
- S200 <-> S150-A50
- S50-A150 <-> S100-A100
- S50-A150 <-> S150-A50
- S100-A100 <-> S150-A50

老师说明：

- 这张图要说的是：**不同的 algorithm 最后走到的区域其实仍然非常不同。**
- 例如比较“200 个 epoch 都用 SGD”和“前 150 个 epoch 用 SGD、后 50 个 epoch 换成 Adam”这两个 solution。
- 从 loss 曲线看，它们非常不一样。实际上，**这两个 solution 中间有一个非常高的山丘**。
- 这代表两个 solution **在两个不同的集水区**，中间有山丘把它们隔开。不同的 algorithm 会带我们走到不同的集水区。
- 即使是在**非常接近结束的时候**才换 algorithm，最后的结果还是变了。

---

## 11. 离初始参数的距离，以及 Adam 的较大 basin

![Figure 7：训练中切换优化方法时，当前权重与初始权重的距离](slides/18_distance_from_initial.webp)

这个实验讲的是非常类似的事情。

- 例如本来用 Adam，训练到一半突然换成 SGD。
- 这里的**纵轴不是 accuracy，而是当前参数与出发点（initial 参数）之间的距离**。
- 训练过程中，这个距离越来越大。
- **一旦换成 SGD，不知道怎么回事，它非常执着地要往回走**；而且不管在什么地方换成 SGD，它都想往回走。
- 这个 algorithm 就有这样的特性。虽然不知道它是什么，但观察到了这样的现象。

投影片图注写明：

> Figure 7: Distance from initial to current weights during training in which we switch from one optimization method to another at epochs 50 and 100 and 150, or never. Different plots correspond to different networks and pairs of algorithms, following Fig. 3. Different optimization algorithms have a characteristic distance. After switching, this distance quickly approaches the new characteristic distance.

四张子图分别是：

| 子图 | 设置 |
|---|---|
| (a) | NIN：从 Adam（A，$\eta = .001$）切换到 SGD（S，$\eta = .01$） |
| (b) | NIN：从 SGD（S，$\eta = .1$）切换到 Adam（A，$\eta = .0001$） |
| (c) | VGG：从 Adam（A，$\eta = .001$）切换到 Adadelta（ADE） |
| (d) | VGG：从 Adadelta（ADE）切换到 Adam（A，$\eta = .001$） |

这些实验要告诉你：**不同的 algorithm、不同的 optimization，本身有不同的特性。** 老师说目前还不确定那个特性到底是什么。

### 11.1 Adam 找到的 solution 在比较平坦的谷地

![上方为距离曲线，下方为初始点到 solution 的 loss 插值，右侧标注 Larger basin for Adam](slides/19_larger_basin_for_adam.webp)

另一个 algorithm 特性：

- 下方两张图有四种颜色，**每一种颜色代表使用某一个 algorithm 得到的结果**。
- 蓝色是用 **Adam** 得到的结果；浅蓝色也是 Adam 的结果，只是加了 RK2，可以当作 Adam 的变形。图例为 Init-SGD、Init-RK2、Init-Adam、Init-Adam&RK2。
- 横轴 $0$ 是初始位置，$1.0$ 是 solution。把这两点连线，再继续往右走，就可以知道找到的 solution **周遭看起来像什么样子**。

**观察：**

- 用 **Adam** 时，找到的 solution 感觉是在一个**比较平坦的谷地**里。
- 不用 Adam、改用 **SGD** 时，找到的 solution 感觉是在一个**比较尖锐的峡谷**里。
- 这代表它们找到的 solution 的特性不太一样。
- 老师说这件事等一下还会再提到，它**对 generalization 可能有很大的影响**。
- 图上画了很多条线，代表同样的实验用不同 initialization 做了很多次，得到的结果都一样：**SGD 就是有这个特性。**

---

## 12. Batch Normalization 对曲面的影响

![Batch Normalization：上排 With Batch Normalization，下排 Without Batch Normalization](slides/20_batch_normalization.webp)

这个实验想讲 **Batch Normalization** 对结果的影响。老师说 Batch Normalization 之后会讲；如果现在不知道它是什么，没有关系，先知道它是一个很厉害的方法即可。这里用这个结果来呈现它厉害在哪里。

老师先说错了上下排，随后改正：

- **上面一排是有用 Batch Normalization 的结果。** 前面看到的也都是有用 Batch Normalization 的结果。
- 有 Batch Normalization 时，**不同的 solution 之间有一个很尖锐的分水岭**。
- **下面一排是没有用 Batch Normalization 的结果。** 这时不同的 solution 之间有一个**非常平坦的高原**。

**高原意味着什么：**

- 如果 initialize 在这个高原上，**可能会逃不出去**。因为高原很平，在这里找不到往下走的路。
- 如果是在分水岭的地方，总是找得到一条路下去。
- 没有 Batch Normalization 时可能出现高原；有 Batch Normalization 时就不会。

**换一个角度看：**

- 高原这种很平的地方，意味着 **gradient 很小**。
- gradient 很小，其实就是 **gradient vanish**。
- 如果熟悉 Batch Normalization，会知道它可以对抗 gradient vanish。训练时有时走到某个地方 gradient 很小，就无法再 update 参数。
- 中间的高原就意味着那里 gradient 很小，如果落在那里，就无法 update 参数，逃不出去。
- **Batch Normalization 可以解决这个问题。**

---

## 13. Skip Connection 与 Filter Normalization

![Skip Connection：ResNet-56 没有 skip connections 时曲面崎岖，有 skip connections 时曲面平滑](slides/21_skip_connection.webp)

接下来 visualize 的是有没有做 **skip connection** 的 network。

- skip connection 就是像 **residual network** 那样的连接。老师说如果不知道它是什么也没关系，它是一种比较强的 network 架构，以后会讲到。

投影片图注：

> Figure 1: The loss surfaces of ResNet-56 with/without skip connections. The vertical axis is logarithmic to show dynamic range. The proposed **filter normalization** scheme is used to enable comparisons of sharpness/flatness between the two figures.

**Filter Normalization：**

- 这篇 paper 在 visualize 时会做一个特别的 normalization，对不同的参数做不一样的 normalization。
- 老师说，**没做这个 normalization 是看不到这个结果的，要做它的 normalization 才看得到。**

**结果非常惊人：**

- 一般的 network，如果**没有 skip connection**，到了 **56 层**，试图在二维空间中 visualize 它的参数。这里是选两个 dimension，看参数在这两个 dimension 上变化时 loss 的变化。
- 结果高低起伏**非常剧烈**。这和前面 Goodfellow 的实验看起来不一样，因为前面的实验结果好像都非常平坦。

**为什么不一样？老师给出两个可能，并说没有人做实验去比较，有兴趣可以自己做：**

1. 这篇 paper 做了特别的 normalization，是这个特别的 normalization 导致这种高低起伏。
2. 前面 visualization 的 network **不够深**，要到很深的层数才看得出这种结果。

老师认为**第二个理由比较有可能**，因为后面这篇 paper 比较了不同的深度：

- 当 network 很浅，例如 **10 层**时，也看不到这种非常惊人的、像山水画一样的感觉。
- **到了 50 多层，才有这种山水画的感觉。**

**加上 residual 架构之后：**

- 没有用 residual 架构时曲面很崎岖；**一用 residual 架构，曲面马上就变得很平**，中间是一个坑洞。
- 掉到中间这个坑洞就没事了，外面都很平。

### 13.1 课堂问答：这张图是怎么画的

有同学问这张图是怎么画的。老师回答：

- 如果问的是用什么软件画的，老师说不知道。
- 就实际画法而言，据老师所知，可能是把找到的 optimal solution 当作**原点**。
- 然后找**两个 dimension、两个方向**。
- 老师提醒：**方向要好好选**，不然画不出不同的高低起伏。
- 如果没记错，这篇 paper 的两个方向是**随机选的**；随便随机选两个方向，就会看到这样的结果。老师说如果弄错了，之后可以纠正他。
- 也有可能是它特别的 normalization 方法造成的影响。

---

## 14. 参考文献

![Reference：四篇关于 error surface visualization 的论文](slides/22_reference.webp)

投影片列出四篇论文：

1. Ian J. Goodfellow, Oriol Vinyals, Andrew M. Saxe, “Qualitatively characterizing neural network optimization problems”, **ICLR 2015**
2. Daniel Jiwoong Im, Michael Tao, Kristin Branson, “An Empirical Analysis of Deep Network Loss Surfaces”, **arXiv 2016**
3. Qianli Liao, Tomaso Poggio, “Theory II: Landscape of the Empirical Risk in Deep Learning”, **arXiv 2017**
4. Hao Li, Zheng Xu, Gavin Taylor, Christoph Studer, Tom Goldstein, “Visualizing the Loss Landscape of Neural Nets”, **arXiv 2017**

老师的对应说明：

- **第一篇**是做 visualization 的 Goodfellow 这篇，发表于 ICLR 2015。
- **第二篇**是比较不同 algorithm 的那篇。
- **第三篇**是用 PCA 把参数 project 到二维的那篇。
- **第四篇**是刚才讲的看 skip connection 的那篇。

---

## 15. 优化部分的总结

![Concluding Remarks：Hessian、deep linear network、local minima 与 conjecture](slides/23_concluding_remarks.webp)

最后是 optimization 方面的总结。投影片内容如下：

- **We learn Hessian.**
- **Deep linear network is not convex, but all the local minima are global minima.**
  - There are saddle points that are hard to escape.
- **Deep network has local minima.**
  - We need more theory in the future.
- **Conjecture:**
  - When training a larger network, it is rare to meet local minima.
  - All local minima are almost as good as global.

老师的讲解：

- 首先，我们学到了什么是 **Hessian**。
- **deep linear network 虽然不是 convex，但它所有的 local minima 都是 global minima。**
- 我们有点期待 nonlinear 的 network 也是这个样子，**但看起来好像不是**。一般的 nonlinear deep network **终究是有 local minima 的**。
- 但是有一些推论告诉我们：也许在一个**很大的 network** 里面，虽然有 local minima，但 **local minima 非常罕见**；而且**所有的 local minima，它的 loss 都比较低**。loss 比较高的 critical point，通通都是 **saddle point**。
- 假设这个猜想是真的，那么只要能够找到任何一个 local minima，只要能够**避开那些 saddle point**，找到的任何一个 local minima，它的 loss 在使用上可能都是足够低的。
- **这是一个推测。**

---

## 16. 核心直觉与工程经验

- **高维损失曲面画不出来，只能看切片。** 参数有成千上万个，实验上的做法是选方向、选平面，或者把训练过程中的参数降到二维。看到的平坦或崎岖，都依赖于所选的方向和 normalization。
- **Goodfellow 的一维 Profile 选的是从 $\theta^0$ 到 $\theta^*$ 的方向。** 沿 $\theta(\alpha)=\theta^0+\alpha(\theta^*-\theta^0)$ 从 $\alpha=0$ 画到 $\alpha=2$。从初始化到 solution 之间通常很平坦，越过 solution 后 loss 急剧上升。
- **一维切片不能证明 local minima。** 某个方向上像谷底，垂直方向上仍可能下降，因此可能是 saddle point。训练停止点应称为 **algorithm 的 solution**，要确认 local minima 需要检查 Hessian，要确认 critical point 需要确认 gradient 为 0。
- **放大解析度后，CIFAR 的 CNN Profile 上能看到小起伏。** 没有 momentum 的 gradient descent 不能逆着坡走，所以真实训练路径会绕开这些小山坡，而不是沿着 $\theta^0$ 到 $\theta^*$ 的直线走。
- **两个随机点之间通常很平；两个 solution 之间可能隔着一个小山丘。** 这说明不同 solution 可以落在被障碍分开的区域里。
- **二维图用 projection 和 residual。** residual 是到 $\theta^0$–$\theta^*$ 连线的距离，方向随轨迹旋转，并且取正值。轨迹会偏离直线，说明训练确实绕了路。
- **随机方向或单个坐标轴往往看不出结构。** 在上万维的参数空间里，只改一个参数通常几乎不影响 loss；要同时改变很多参数，并且方向选对，loss 才会明显变化。
- **fully connected、CNN、LSTM 上的 Profile 都比较平滑。** 这支持“deep optimization 也许比想象中简单”的观察，但仍可能受 visualization 方法和网络深度影响。
- **performance 差不多，不代表参数差不多。** PCA 显示不同 initialization 的训练终点在参数空间中可以离得很远。
- **不同优化算法会进入不同的流域。** SGD、Adam、RK2、Adam&RK2 等找到的 solution 之间常有山丘隔开。Adam 与 SGD 在 CIFAR-10 上约有 **8% disagreement**，相对于约 10% 的错误率，这是很大的差异，不能用 neuron 置换这种参数对称性来解释。
- **算法的影响不只发生在训练开始。** 即使在训练后期才从 SGD 换成 Adam，最终 solution 也可能落到不同的流域。每个算法还有自己的特性，例如换成 SGD 后，参数到初始点的距离会往回走。
- **Adam 的 solution 周围更平坦，SGD 的 solution 周围更尖锐。** 老师指出，solution 所在 basin 的平坦或尖锐，可能对 generalization 有很大影响。
- **Batch Normalization 会改变 solution 之间的地形。** 有 BN 时，不同 solution 之间是尖锐的分水岭；没有 BN 时，可能出现平坦的高原。高原上 gradient 很小，接近 gradient vanish，初始化落在那里可能逃不出去。
- **很深且没有 skip connection 的网络，损失曲面可以非常崎岖。** ResNet-56 没有 skip connection 时像山水画，加上 skip connection 后明显变平。浅层网络看不到这种崎岖。Filter Normalization 是看到这种对比的前提。
- **优化部分的落点是一个 conjecture。** 一般的 nonlinear deep network 有 local minima；但在较大的网络里，local minima 可能很罕见，而且 loss 都比较低，loss 较高的 critical point 多是 saddle point。若能避开 saddle point 并找到任意一个 local minima，它的 loss 在使用上可能已经足够低。

---

## 17. 公式与数字核对 / 口播勘误

1. **线性插值。** 投影片横轴标为 $\alpha$，端点为 $0.0$、$1.0$、$2.0$，并标出 $\theta^0$、$\theta^*$、$\theta^0+2(\theta^*-\theta^0)$。对应公式为

$$
\theta(\alpha)=\theta^0+\alpha(\theta^*-\theta^0).
$$

$\alpha=0$ 是 $\theta^0$，$\alpha=1$ 是 $\theta^*$，$\alpha=2$ 是 $\theta^0+2(\theta^*-\theta^0)$。

2. **Goodfellow 论文年份。** 老师口播说大约是 14 年还是 15 年。参考文献页写的是 **ICLR 2015**，论文为 *Qualitatively characterizing neural network optimization problems*。

3. **saddle point 的口播。** 官方字幕在一处写成 “settle point”。结合上下文，老师说的是 **saddle point**：沿所看的方向像最低点，但其他方向仍可能下降。

4. **MNIST 与 CIFAR-10。** 老师说 fully connected 的实验如果没记错是做在 MNIST 上。投影片标题分别是 *Comparison of activation functions on MNIST* 和 *Linear interpolation of convolutional maxout on CIFAR*。两个随机起点、两个 solution 的图标题都写明 **maxout on MNIST**。

5. **放大图的范围。** 放大图横轴约为 $0.00$ 到 $0.30$，纵轴约为 $2.22$ 到 $2.34$，对应左图起点附近红框区域。老师说的“一点点高低起伏”指的是这一段。

6. **residual 的正负。** 口播确认图上的 residual 是距离，所以总是正的。它不是高维空间中的固定方向。

7. **PCA 图上的数字。** 老师说明每个数字代表一个 network 的参数，每种颜色代表一个 training process，并说参数本来可能是一百万维或上百万维。老师没有解释这些数字本身的数值含义，笔记不额外指定它们是 epoch 还是正确率。

8. **切换实验的 epoch。** 老师说总共训练 200 个 epoch，并分别说明 S200、前 150 个 SGD 加最后 50 个 Adam、前 100 个 SGD 加后 100 个 Adam、前 50 个 SGD 加后 150 个 Adam。图注给出 SGD 的 $\eta=.1$，Adam 的 $\eta=.0001$，网络是 NIN。

9. **距离图的学习率。** Figure 7 图注为：(a) NIN，Adam $\eta=.001$ 切换到 SGD $\eta=.01$；(b) NIN，SGD $\eta=.1$ 切换到 Adam $\eta=.0001$；(c) VGG，Adam $\eta=.001$ 切换到 Adadelta；(d) VGG，Adadelta 切换到 Adam $\eta=.001$。切换发生在 epoch 50、100、150，或者从不切换。

10. **8% 与 10%。** 口播说 Adam 与 SGD 大约有 **8%** disagreement，并说 CIFAR-10 随便做一做错误率都在 **10%** 左右。这两个数字按口播记录。

11. **Batch Normalization 的上下排。** 老师先把上下排说反，随后改正：**上面是 With Batch Normalization，下面是 Without Batch Normalization。** 以改正后的说法和投影片标注为准。

12. **ResNet 的层数。** 投影片图注写的是 **ResNet-56**。老师口播先说 56 层，后面比较深度时说十层看不到山水画、五十层才有。笔记按投影片记为 ResNet-56，并保留老师关于浅层与深层的对比。

13. **随机方向的说法。** 老师说如果没记错，skip connection 那张图的两个方向是随机选的，并表示如果弄错可以之后纠正。这是老师带保留的说法。

14. **本讲没有单独展开的名词。** 课堂用的是一维线性插值、projection/residual 二维图、PCA 降维、不同 algorithm 之间的插值和 disagreement、Batch Normalization、skip connection 与 filter normalization。老师没有使用 “mode connectivity” 或 “minimum ratio” 这些名称，也没有在本讲画 Hessian 特征值分布；Hessian 只在说明如何确认 local minima，以及总结页 “We learn Hessian” 中出现。两个 solution 之间隔着山丘，是本讲对 solution 之间直线路径的实证观察。

15. **画面比例。** 源视频是 **640×480（4:3）**，这是该视频可下载到的最高分辨率，没有讲者摄像头画面。笔记中的截图保留完整原始画面，左右居中补对称黑边，输出为 1920×1080，没有裁切。标题页底部能看到播放器控件，这是录屏画面本身的一部分。
