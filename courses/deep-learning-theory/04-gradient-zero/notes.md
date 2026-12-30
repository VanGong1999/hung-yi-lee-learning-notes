# Deep Learning Theory 2-1：When Gradient is Zero（当梯度为零时）完整学习笔记

> **课程信息**：李宏毅（Hung-yi Lee）《Deep Learning Theory》第 04 讲（Optimization 系列第 1 讲）  
> **原视频**：[Deep Learning Theory 2-1: When Gradient is Zero](https://www.youtube.com/watch?v=XSdkBG6Vvr0)（时长 1:17:29）  
> **核心主题**：深度学习非凸优化的本质、临界点（Critical Point）分类、二阶泰勒展开与 Hessian 矩阵、牛顿法的推导与局限、特征值与正定性判据、退化 Hessian（Degenerate Hessian）反例，以及「训练停滞 $\neq$ 梯度为零」的实证观察。

![Optimization 课程封面页](slides/slide_01_title.webp)

---

## 一、课程衔接与 Optimization 问题的形式化定义

### 1.1 前情提要：从「函数空间表达力」到「如何找到最优函数」

上一讲讨论的是**为什么 Deep Structure（深层网络结构）是一个好的结构**：如果目标是描述同一个目标函数 $f^*$，深层网络更加高效，可以用**更少的神经元（neurons）**表示同样的函数，从而定义一个更紧凑、更有表达力的 **Function Space（函数空间）**。

本讲的核心问题紧接其后：**当我们通过设计一个 Deep Network 定义出了一个函数空间（图中深蓝色区域），怎样在这个函数空间里「大海捞针」，把我们真正想要的最佳函数 $f^*$ 给捞出来？** 这个在函数空间中搜寻最优函数 $f^*$ 的过程，就是 **Optimization（优化）**。

![前情提要：在浅层与深层网络定义的函数空间中寻找目标函数](slides/slide_02_last_time_function_space.webp)

### 1.2 Optimization 的数学形式化

1. **网络与参数**：记神经网络所定义的函数为 $f_\theta(x)$，其中 $\theta$ 代表网络中所有的参数（所有神经元的权重 weights 与偏置 biases 拼成的向量）。**代入不同的参数 $\theta$，就对应函数空间里不同的函数**。
2. **训练数据**：收集一组带标签的训练资料 $\{(x^1, \hat{y}^1), (x^2, \hat{y}^2), \dots, (x^R, \hat{y}^R)\}$，其中 $x^r$ 是网络输入，$\hat{y}^r$ 是期望的正确输出（ground truth）。
3. **损失函数（Loss Function）**：定义总损失 $L(\theta)$ 用来衡量一组参数 $\theta$ 的好坏：
   $$L(\theta) = \sum_{r=1}^{R} l\bigl(f_\theta(x^r),\; \hat{y}^r\bigr)$$
   （课堂 PPT 简写为 $L(\theta) = \sum_{r=1}^R l(f_\theta(x^r) - \hat{y}^r)$）。其中单样本损失 $l(\cdot)$ 衡量网络输出 $f_\theta(x^r)$ 与目标 $\hat{y}^r$ 的距离或差异，具体形式依任务而定：
   - **回归问题（Regression）**：常用均方误差（Mean Square Error, MSE）；
   - **分类问题（Classification）**：常用交叉熵（Cross-Entropy）。
4. **优化目标**：寻找使总损失最小的参数向量 $\theta^*$：
   $$\theta^* = \arg\min_{\theta} L(\theta)$$

### 1.3 非凸性、NP-hard 与「为什么梯度下降居然能行？」

- **凸优化（Convex Optimization）的美好性质**：如果 $L(\theta)$ 是凸函数（convex），优化时能保证一定找到**全局最小值（Global Minima）**，并且有确定的**收敛速率（Convergence Rate）**保证。
- **深度学习的现实**：**在深度学习中，$L(\theta)$ 不是凸函数（not convex）**。一般而言，**Non-convex optimization 是 NP-hard 问题**（即理论上极其困难的问题）。
- **核心悬念**：尽管深度学习的损失函数显然非凸，实践中却并没有想象中那么难解——**通常只要使用简单的 Gradient Descent（梯度下降），就能找到相当不错的解**。本系列课程最核心的问题就是：**为什么我们能用 Gradient Descent，在一个显然非凸的优化问题上得到好结果？**
- **经典类比（八门遁甲 vs 写轮眼）**：理解优化至关重要——哪怕 Deep Structure 定义的函数空间再强大，如果找不出里面的好函数，它就毫无实用价值。李宏毅用《火影忍者》做比喻：就像「**八门遁甲**」开死门虽然能瞬间获得堪比火影的力量，但代价太大、用起来极难（而且后期没尾兽没写轮眼都不好意思跟人打招呼），算不上好用的招式；我们想知道，**深度学习的优化到底是像八门遁甲一样难以驾驭，还是像写轮眼一样人人都能用得顺手？**

### 1.4 重要界定：Optimization $\neq$ Learning

在深入之前必须明确区分 **Optimization** 与 **Learning**：
- **Learning（学习）**不仅要在看过的训练数据（training data）上找到好参数 $\theta^*$，还要求把 $\theta^*$ 应用到没看过的测试数据（testing data）上依然表现良好，这涉及**泛化（Generalization）**与**过拟合（Overfitting）**。
- **本讲只专注 Optimization 本身**：给定损失函数 $L(\theta)$，只问「**能不能找到使 $L(\theta)$ 最小的 $\theta^*$**」，暂不讨论找到 $\theta^*$ 后是否会 Overfitting。

![Optimization 的形式化定义与核心问题](slides/slide_03_optimization_formulation.webp)

---

## 二、为什么深度学习的 Loss 非凸，但「非凸 $\neq$ 困难」？

### 2.1 凸函数的直观检验

不引入繁琐的严格数学定义，**凸函数（Convex Function）的直观形状就像一个碗**：在函数图像上任取两点连成一条直线（弦），**如果连线（红色直线）上的值处处大于等于函数本身（蓝色曲线）的值，它就是凸函数**。

### 2.2 神经元置换对称性：指数级 Global Minima 打破凸性

为什么神经网络的损失函数 $L(\theta)$ 显然不是凸的？只需用**神经元置换对称性（Permutation Symmetry）**即可直觉证明：

1. 假设我们有一张含隐藏层的神经网络（例如输入层 3 维、隐藏层 3 个神经元、输出层 3 维），并且已经找到一组达到 **Global Minima** 的参数 $\theta^{(1)}$（左图）。
2. **调换同一隐藏层中神经元的排列顺序**：把最右侧的黑色神经元移到中间，把中间的深灰色神经元移到左侧，把最左侧的浅灰色神经元移到右侧，**同时把连向和连出每个神经元的权重连带搬过去**（右图），记为新参数向量 $\theta^{(2)}$。
3. **课堂互动确认**：两个网络算出的 Loss 是一样的吗？全班一致认为**完全一样**！
4. **为什么 $\theta^{(1)}$ 与 $\theta^{(2)}$ 是不同的参数点？** 把网络所有权重按固定槽位拉平成参数向量 $\theta = [w_1, w_2, w_3, \dots]^T$ 时，神经元对调后对应槽位的数值发生了交换，因此 $\theta^{(1)} \neq \theta^{(2)}$ 是参数空间中两个不同的点，但它们拥有完全相同的最小 Loss。
5. **指数级数量（At least exponentially many）的 Global Minima**：每一层 $m$ 个神经元有 $m!$ 种排列，多层相乘会产生至少指数级数量的不同参数向量，全都是 Global Minima。
6. **线性插值破坏凸性**：在两个不同的 Global Minima $\theta^{(1)}$ 与 $\theta^{(2)}$ 之间做**线性插值（Linear Interpolation）**，由于神经网络本身是非线性的，插值得到的新网络往往功能混乱，其 Loss 会**显著高于**两端 Global Minima 的 Loss（形成图中 W 形的中间隆起）。既然两点连线的中点对应的函数值**高于**弦的高度，就直接违背了凸函数定义，证明 **$L(\theta)$ 必然非凸**。

![深度学习 Loss 非凸的直觉证明：神经元置换对称性与指数级全局极小值](slides/slide_04_loss_not_convex.webp)

### 2.3 Non-convex $\neq$ Difficult

虽然一般意义下的非凸优化是 NP-hard，但**非凸并不等价于困难**。也许深度神经网络构造出来的损失曲面具有某种特殊结构，使得 Gradient Descent 依然非常容易求解：

- **一般棘手的非凸函数（左图）**：存在高低不一的多个局部极小值，Gradient Descent **无法保证**找到全局最优解。
- **容易的非凸函数示例 1（右上图）**：曲线局部凹凸起伏，任取两点连线会低于曲线本身，因此**严格来说不是凸函数**；但整体只有一个最低谷，无论从左侧还是右侧出发做梯度下降，都能一路滑到 Global Minimum。
- **容易的非凸函数示例 2（右下图）**：更贴近神经网络直觉的情形——既然已经知道神经网络有大量 Global Minima，**有没有可能它根本没有坏的 Local Minima，或者所有的极小值都在同一条最低水平线（蓝色虚线）上，全部都是 Global Minima？** 如果误差曲面长这样，无论从哪里随机初始化做梯度下降，最终虽然会收敛到参数空间中不同的点，但**每一个解都是最优解（Optimal Solution）**。

![非凸不代表困难：三种不同的非凸损失曲面形态](slides/slide_05_nonconvex_not_difficult.webp)

### 2.4 Optimization 系列课程大纲（Outline）

整个 Optimization 专题将按以下五个模块展开，本讲聚焦第 1 部分「**Review: Hessian**」：
1. **Review: Hessian**（本讲核心：当梯度为零时的二阶分析工具）
2. **Deep Linear Model**（深层线性网络误差曲面分析）
3. **Deep Non-linear Model**（拓展到深层非线性网络）
4. **Conjecture about Deep Learning**（学界对深度学习误差曲面的主流猜想）
5. **Empirical Observation about Error Surface**（误差曲面的实证观察）

![Optimization 模块整体课程大纲](slides/slide_06_outline.webp)

---

## 三、训练停滞与临界点（Critical Point）

### 3.1 训练卡住时到底发生了什么？

使用 Gradient Descent 训练神经网络时，常会看到左图所示的曲线：横轴是训练轮数（epochs），纵轴是分类错误率（Classification error rate），前期迅速下降，到了约 100–200 epochs 后趋于平坦、不再下降。

人们通常相信，**训练停滞（training stuck）是因为参数走到了某个梯度非常接近零的位置**，梯度下降失去前进动力而停下。数学上把**梯度为零（$\nabla f(\theta) = \mathbf{0}$）的点称为临界点（Critical Point）**。

### 3.2 别随便说「卡在 Local Minima」！

- 很多人习惯脱口而出：「训练停下来就是卡在了 **Local Minima（局部极小值）**」。
- 李宏毅特别提醒：**写论文时千万不要随随便便说训练停住是因为卡在 Local Minima，否则会被深度学习领域审稿人「呛到爆炸」**。
- 原因在于：**梯度为零的 Critical Point 不仅包含 Local Minima（和 Local Maxima），还包含鞍点（Saddle Point）**！
  - **Saddle Point（鞍点）的定义**：**既不是极小值、也不是极大值，但梯度同样为零的点**（在三维空间中像马鞍，沿一个方向向上弯、沿另一个方向向下弯）。
- **核心问题**：当我们真的走到一个梯度为零的 Critical Point 时，**如何分辨它究竟是 Local Minima、Local Maxima，还是 Saddle Point？** 这正是 **Hessian 矩阵**大显身手的地方。（本部分若干数学示例参考自 UPenn Kazdan 教授讲义：`https://www.math.upenn.edu/~kazdan/312F12/Notes/max-min-notes/jan09/max-min.pdf`）

![训练停滞与临界点：Local Minima 与 Saddle Point 的直观对比](slides/slide_07_training_stops_critical_point.webp)

---

## 四、二阶泰勒展开、梯度向量与 Hessian 矩阵

### 4.1 多变量函数的二阶泰勒展开

对于任意足够光滑的函数 $f(\theta)$（不限于深度学习，参数 $\theta \in \mathbb{R}^n$ 为向量），在某个具体参数点 $\theta^0$ 附近都可以做**泰勒展开（Taylor Series Approximation）**：
$$f(\theta) = f(\theta^0) + (\theta - \theta^0)^T g + \frac{1}{2}(\theta - \theta^0)^T H (\theta - \theta^0) + \cdots$$
当 $\theta$ 与 $\theta^0$ **非常接近**时，三阶及更高阶项（$+\cdots$）的数值极小，通常可以忽略不计。

### 4.2 梯度向量 $g$ 与 Hessian 矩阵 $H$ 的精确定义

1. **梯度（Gradient）$g$ 是一个 $n$ 维列向量**：也写作 $\nabla f(\theta^0)$，其第 $i$ 个分量是 $f$ 对第 $i$ 个参数 $\theta_i$ 在 $\theta^0$ 处的一阶偏导数：
   $$g_i = \frac{\partial f(\theta^0)}{\partial \theta_i}$$
   由于 $(\theta - \theta^0)$ 与 $g$ 均为列向量，因此 $(\theta - \theta^0)^T g$ 的结果是一个**标量（scalar）**。
2. **Hessian 矩阵 $H$ 是一个 $n \times n$ 的方阵**（$n$ 为参数总数）：其第 $i$ 行、第 $j$ 列的元素 $H_{ij}$ 为二阶混合偏导数（先对 $\theta_j$ 求偏导，再对 $\theta_i$ 求偏导，在 $\theta^0$ 处取值）：
   $$H_{ij} = \frac{\partial^2}{\partial \theta_i \partial \theta_j} f(\theta^0)$$
3. **Hessian 矩阵的对称性（Symmetric Matrix）**：只要函数的二阶偏导数连续，求偏导的先后顺序不影响结果（即先对 $\theta_j$ 再对 $\theta_i$ 等价于先对 $\theta_i$ 再对 $\theta_j$），因此在本课程遇到的所有问题中都有：
   $$H_{ij} = \frac{\partial^2}{\partial \theta_i \partial \theta_j} f(\theta^0) = \frac{\partial^2}{\partial \theta_j \partial \theta_i} f(\theta^0) = H_{ji} \quad \Longrightarrow \quad H^T = H$$

![二阶泰勒展开、梯度向量与对称 Hessian 矩阵的定义](slides/slide_08_taylor_gradient_hessian.webp)

### 4.3 几何意义：Hessian 决定了函数的曲率（Curvature）

为了建立直观，先考虑一维情形（参数只有一个标量 $x$，尽管深度学习中参数常达百万维）。假设真实函数 $f(x)$ 是蓝色实线：
- **仅保留一阶项（切线近似）**：如果不考虑 $H$ 这一项，只保留 $f(\theta^0) + (\theta - \theta^0)^T g$，得到的是一条过当前点的切线（绿色虚线）。
- **偏差来自 Hessian**：蓝色实线（真实函数）与绿色虚线（一阶线性近似）之间的偏离，完全由二阶项 $\frac{1}{2}(\theta-\theta^0)^T H(\theta-\theta^0)$ 所决定，即 **$H$ 刻画了函数的曲率（Curvature）**。
- Goodfellow《Deep Learning》教材给出了三种典型情形：
  - **Negative curvature（负曲率，左图）**：蓝色真实曲线弯在绿色切线**下方**；
  - **No curvature（零曲率，中图）**：真实曲线与绿色切线**重合**（局部呈直线）；
  - **Positive curvature（正曲率，右图）**：蓝色真实曲线弯在绿色切线**上方**。

![Hessian 决定曲率：负曲率、零曲率与正曲率对比](slides/slide_09_hessian_curvature.webp)

---

## 五、牛顿法（Newton's Method）的推导与局限

### 5.1 为什么梯度下降不能一步到位，而牛顿法可以？

- **梯度下降的本质（一阶近似）**：回忆 Gradient Descent 的推导，它直接忽略 Hessian 项，用一条**直线（绿色切线）**近似原函数 $f(\theta)$。在一条直线上，梯度处处是常数，根本找不到梯度为零的点，所以只能顺着负梯度方向每次迈一小步（受步长 $\eta$ 限制）。
- **牛顿法的思路（二阶近似）**：保留前三项，用一个**二次曲面/抛物线（红色曲线）**在 $\theta^0$ 附近近似 $f(\theta)$。在红色二次曲线上，梯度是随 $\theta$ 变化的，因此我们可以**直接令近似函数的梯度等于零（$\nabla f(\theta) = 0$），一步跳到红色二次曲线的临界点**！

### 5.2 牛顿法更新公式的完整推导

对二阶泰勒展开左右两边同时取梯度 $\nabla$（常数项 $f(\theta^0)$ 求导为 0 消去）：
$$\nabla f(\theta) \approx \nabla \bigl[(\theta - \theta^0)^T g\bigr] + \nabla \left[\frac{1}{2}(\theta - \theta^0)^T H (\theta - \theta^0)\right]$$

按分量对每个 $\theta_i$ 求偏导（验证方法：展开求和并对 $\theta_i$ 逐项求偏导，利用 $H$ 的对称性 $H_{ij} = H_{ji}$）：
- 第一项：$\dfrac{\partial [(\theta - \theta^0)^T g]}{\partial \theta_i} = g_i \implies \nabla [(\theta - \theta^0)^T g] = g$；
- 第二项：$\dfrac{\partial [\frac{1}{2}(\theta - \theta^0)^T H (\theta - \theta^0)]}{\partial \theta_i} = \bigl[H(\theta - \theta^0)\bigr]_i \implies \nabla \left[\frac{1}{2}(\theta - \theta^0)^T H (\theta - \theta^0)\right] = H(\theta - \theta^0)$。

![牛顿法梯度求导的逐分量验证](slides/slide_10_newtons_method_partial_deriv.webp)

将两项合并并令 $\nabla f(\theta) = 0$：
$$\nabla f(\theta) \approx g + H(\theta - \theta^0) = 0$$
移项得：
$$H(\theta - \theta^0) = -g$$

> **课堂互动问答：对称矩阵 $H$ 一定可逆（invertible）吗？**  
> 老师提问全班：已知 $H$ 是对称矩阵，它一定存在逆矩阵 $H^{-1}$ 吗？  
> **答案：不一定！** 反例随手可得——全零矩阵就是对称矩阵，但它不可逆（只要 $H$ 有零特征值，行列式为 0，就不可逆）。因此**牛顿法的前提是 $H$ 可逆**。

当 $H$ 可逆时，左右两边同乘 $H^{-1}$，即得**牛顿法更新公式**：
$$\theta - \theta^0 = -H^{-1} g \quad \Longrightarrow \quad \theta = \theta^0 - H^{-1} g$$

### 5.3 对比牛顿法与梯度下降

| 对比维度 | 梯度下降（Gradient Descent） | 牛顿法（Newton's Method） |
| :--- | :--- | :--- |
| 更新公式 | $\theta = \theta^0 - \eta g$ | $\theta = \theta^0 - H^{-1} g$ |
| 乘在 $g$ 前面的项 | 标量学习率 $\eta$（需人工调参） | 矩阵 $H^{-1}$ |
| 更新方向 | 严格沿负梯度方向（在椭圆等高线上呈折线迂回、舍近求远） | **$H^{-1}$ 会偏转更新方向**，在椭圆等高线上直指中心最低点（绿色箭头） |
| 步长决定 | 需手动设定 learning rate $\eta$ | **$H^{-1}$ 自动决定步长（step size）**，无需调学习率 |

![牛顿法完整推导、与梯度下降对比及椭圆等高线更新路径示意图](slides/slide_11_newtons_method_derivation.webp)

### 5.4 一维牛顿法迭代过程与「为什么不适合深度学习？」

观察一维迭代图（右侧黑色曲线 $f(x)$）：
- 从 $x_0$ 出发，构造与 $f(x)$ 在 $x_0$ 附近相贴的红色二次抛物线（注意离 $x_0$ 远了红线会偏离黑线），一步跳到红线最低点 $x_1$；
- 在 $x_1$ 重新计算 $g$ 和 $H$，得到新的红色二次抛物线，再一步跳到 $x_2$；
- 相比梯度下降每次走一小步，牛顿法每步跨越极大；**如果 $f(x)$ 本身就是二次函数（quadratic function），红线与黑线完全重合，只需更新一步就直接抵达临界点**。

然而，**牛顿法在深度学习中并不实用（Not suitable for Deep Learning）**，原因有两大硬伤：

1. **计算与求逆代价不可承受**：若网络参数有 $n$ 个，$H$ 是一个 $n \times n$ 的矩阵。深度学习模型动辄百万级（甚至更大）参数，意味着要计算并存储一个 $10^6 \times 10^6$ 的矩阵并对它求逆 $H^{-1}$，这在计算与显存上基本无法做到。
2. **牛顿法只保证找「梯度为零的点」，不保证找「极小值」（更致命的理论缺陷）**：
   - 哪怕你发明了神奇的算法飞快算出 $H^{-1}$，牛顿法的目标仅仅是解 $\nabla f(\theta) = 0$，它**从来没有保证找到的一定是 Local Minima**，而可能是 **Local Maxima** 或 **Saddle Point**！
   - 看左下方问号图：如果当前起点落在黑色曲线的**凹区域（负曲率）**，拟合出的红色二次曲线是**开口向下**的，牛顿法一步跳到红线顶点，**反而会让 Loss 上升**，把参数往极大值或鞍点方向推！
   - 在深度学习的高维非凸损失曲面上，存在大量鞍点而非极小值，直接用牛顿法往往会把参数吸引到鞍点附近。

![牛顿法一维迭代示意与不适用于深度学习的两大原因](slides/slide_12_newtons_method_problems.webp)

---

## 六、当梯度为零时：用 Hessian 判定临界点类型

当我们用梯度下降一路走到某个 **Critical Point（$g = \mathbf{0}$）** 时，一阶线性项 $(\theta - \theta^0)^T g$ 消失，泰勒展开退化为：
$$f(\theta) \approx f(\theta^0) + \frac{1}{2}(\theta - \theta^0)^T H (\theta - \theta^0)$$
此时 **$f(\theta)$ 在 $\theta^0$ 附近的局部形状完全由 Hessian 矩阵 $H$ 主导**。$H$ 的性质将告诉我们，当前点究竟是三种临界点中的哪一种：**Local Min（局部极小值）、Local Max（局部极大值）还是 Saddle Point（鞍点）**。

![临界点处的二阶近似与三种临界点三维示意图](slides/slide_13_critical_point_types.webp)

### 6.1 线性代数速览 1：特征值与特征向量（Eigenvalue & Eigenvector）

对于一个**方阵（square matrix）** $A$，如果存在**非零向量** $v$（**excluding zero vector**，因为 $A\mathbf{0} = \lambda\mathbf{0}$ 对任意 $\lambda$ 平凡成立，没有意义）与标量 $\lambda$ 满足：
$$A v = \lambda v$$
则称 $v$ 是矩阵 $A$ 的**特征向量（eigenvector）**，$\lambda$ 是对应于 $v$ 的**特征值（eigenvalue）**。

- **课堂数值例子**（参考自李宏毅线性代数课程 `eigen.pdf`）：
  $$\begin{bmatrix} 5 & 2 & 1 \\ -2 & 1 & -1 \\ 2 & 2 & 4 \end{bmatrix} \begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 4 \\ -4 \\ 4 \end{bmatrix} = 4 \begin{bmatrix} 1 \\ -1 \\ 1 \end{bmatrix}$$
  因此 $[1, -1, 1]^T$ 是该 $3 \times 3$ 矩阵的一个特征向量，对应的特征值为 $\lambda = 4$。

![线性代数复习：特征值与特征向量定义及 3x3 数值例子](slides/slide_14_review_eigenvalues.webp)

### 6.2 线性代数速览 2：对称矩阵的正定与负定（Positive / Negative Definite）

设 $A$ 为 $n \times n$ 的**实对称矩阵**（例如单位矩阵 $\begin{bmatrix}1&0\\0&1\end{bmatrix}$）。对**所有非零向量** $x \neq \mathbf{0}$，考察标量二次型 $x^T A x$（注：课堂 PPT 中此处漏写了第一个 $x$ 的转置 $^T$，李宏毅在讲课 `[41:00]` 当场指出并致歉，严谨写法应为 $x^T A x$）：

| 矩阵性质（中/英文） | 二次型定义（对任意 $x \neq \mathbf{0}$） | 等价特征值条件（iff） |
| :--- | :--- | :--- |
| **正定（Positive definite）** | $x^T A x > 0$ | 所有特征值均为**正数**（$\lambda_i > 0$） |
| **半正定（Positive semi-definite）** | $x^T A x \ge 0$ | 所有特征值均**非负**（$\lambda_i \ge 0$，允许为 0） |
| **负定（Negative definite）** | $x^T A x < 0$ | 所有特征值均为**负数**（$\lambda_i < 0$） |
| **半负定（Negative semi-definite）** | $x^T A x \le 0$ | 所有特征值均**非正**（$\lambda_i \le 0$，允许为 0） |

![线性代数复习：对称矩阵的正定、半正定、负定与半负定](slides/slide_15_review_definite.webp)

### 6.3 Hessian 判据：Critical Point 分类规则

令偏移向量 $x = \theta - \theta^0$，临界点处泰勒展开写作 $f(\theta) \approx f(\theta^0) + \frac{1}{2} x^T H x$：

1. **$H$ 正定（Positive definite）**：对所有 $x \neq \mathbf{0}$ 有 $x^T H x > 0$（等价于**所有特征值 $> 0$**） $\implies$ 在 $\theta^0$ 附近恒有 $f(\theta) > f(\theta^0)$ $\implies$ **Local Minima（局部极小值）**。
2. **$H$ 负定（Negative definite）**：对所有 $x \neq \mathbf{0}$ 有 $x^T H x < 0$（等价于**所有特征值 $< 0$**） $\implies$ 在 $\theta^0$ 附近恒有 $f(\theta) < f(\theta^0)$ $\implies$ **Local Maxima（局部极大值）**。
3. **$H$ 不定（Indefinite）**：存在某些 $x$ 使得 $x^T H x > 0$，且存在另一些 $x$ 使得 $x^T H x < 0$（等价于**特征值既有正又有负**） $\implies$ 在 $\theta^0$ 附近有些方向函数值增大、有些方向函数值减小 $\implies$ **Saddle Point（鞍点）**。

> **课堂关键问答：如果 $H$ 只是半正定（$x^T H x \ge 0$），$\theta^0$ 一定还是 Local Minima 吗？**  
> 很多同学会误以为：「$f(\theta) \ge f(\theta^0)$ 不也符合局部极小值的定义吗（比邻居小于等于就行）？」  
> **正确答案：不一定！无法仅凭 $H$ 判断。**  
> 原因极其深刻：**泰勒展开后面还有三阶、四阶等高阶余项！** 平时二阶项非零时，离 $\theta^0$ 极近处高阶项微不足道；可一旦某个方向上二阶项 $x^T H x = 0$，**决定 $f(\theta)$ 与 $f(\theta^0)$ 大小关系的就会变成被我们忽略的高阶项**——高阶项在这个方向上可能是正的（仍是 Local Minima），也可能是负的（变成 Saddle Point）！同理，**半负定（$x^T H x \le 0$）也无法确定是不是 Local Maxima**。

![临界点处利用 Hessian 正定性分类 Local Minima、Local Maxima 与 Saddle Point](slides/slide_16_hessian_classification.webp)

---

## 七、特征值与特征向量的几何直觉与正交基证明

如果觉得「正定、半正定」太抽象，下面这个推导能把 **Hessian 的特征值/特征向量**与**函数曲面在各个方向的升降**完美打通：

### 7.1 沿单个特征向量方向移动

设 $v$ 是 $H$ 的一个**单位特征向量**（unit eigenvector，满足 $H v = \lambda v$ 且 $\|v\| = 1$）。若我们从临界点 $\theta^0$ 出发，沿方向 $v$ 移动（即令 $\theta - \theta^0 = v$，实际应乘极小步长并带系数 $\frac{1}{2}$，这里为直觉演示略去常数 $\frac{1}{2}$）：
$$v^T H v = v^T (\lambda v) = \lambda (v^T v) = \lambda \|v\|^2 = \lambda$$
**核心直觉**：**从 $\theta^0$ 沿着特征向量 $v$ 的方向走出去，函数值的变化量就由对应的特征值 $\lambda$ 决定**（准确说是增加 $\frac{1}{2}\lambda$）：$\lambda > 0$ 则上升，$\lambda < 0$ 则下降，$\lambda = 0$ 则二阶近似下不升不降。

### 7.2 沿两个特征向量的线性组合方向移动（2D 推导）

设 $v_1, v_2$ 是 $H$ 的两个单位特征向量，对应特征值 $\lambda_1, \lambda_2$。若我们沿它们的线性组合方向 $x = a_1 v_1 + a_2 v_2$（$a_1, a_2$ 为标量）移动，计算 $x^T H x$ 并展开全部四项：
$$\begin{aligned}
x^T H x &= (a_1 v_1 + a_2 v_2)^T H (a_1 v_1 + a_2 v_2) \\
&= a_1^2 v_1^T H v_1 + a_1 a_2 v_1^T H v_2 + a_1 a_2 v_2^T H v_1 + a_2^2 v_2^T H v_2
\end{aligned}$$

**关键性质（实对称矩阵的谱定理）**：因为 **$H$ 是 $n \times n$ 实对称矩阵，它一定存在一组构成标准正交基（Orthonormal Basis）的特征向量 $\{v_1, v_2, \dots, v_n\}$**，满足：
- 单位长度：$\|v_i\| = 1 \implies v_i^T v_i = 1$；
- 两两正交：$v_i^T v_j = 0 \; (i \neq j)$；
- 张成整个 $\mathbb{R}^n$ 空间。

由此，交叉项立即归零：
$$v_1^T H v_2 = v_1^T (\lambda_2 v_2) = \lambda_2 (v_1^T v_2) = 0, \qquad v_2^T H v_1 = \lambda_1 (v_2^T v_1) = 0$$
最终只剩下对角项：
$$x^T H x = a_1^2 \lambda_1 + a_2^2 \lambda_2$$

![沿特征向量与二维线性组合方向移动的二阶变化量推导](slides/slide_17_hessian_2d_eigenbasis.webp)

### 7.3 推广到 $n$ 维任意方向 $u$

由于 $\{v_1, v_2, \dots, v_n\}$ 是 $\mathbb{R}^n$ 的标准正交基，**$\theta^0$ 周围任意一个偏移方向 $u \in \mathbb{R}^n$ 都必定可以唯一写成这 $n$ 个特征向量的线性组合**：
$$u = a_1 v_1 + a_2 v_2 + \cdots + a_n v_n$$
代入二次型立即得到：
$$u^T H u = a_1^2 \lambda_1 + a_2^2 \lambda_2 + \cdots + a_n^2 \lambda_n = \sum_{i=1}^{n} a_i^2 \lambda_i$$

由于 $a_i^2 \ge 0$ 且对非零向量 $u$ 至少有一个 $a_i^2 > 0$，**整个临界点判定定理瞬间变得无比透明**：
- **所有 $\lambda_i > 0$**：无论 $u$ 指向哪个方向，$\sum a_i^2 \lambda_i$ 恒大于 0 $\implies$ 往任何方向走函数值都上升 $\implies$ **Local Minima**；
- **所有 $\lambda_i < 0$**：无论 $u$ 指向哪个方向，$\sum a_i^2 \lambda_i$ 恒小于 0 $\implies$ 往任何方向走函数值都下降 $\implies$ **Local Maxima**；
- **$\lambda_i$ 有正有负**：沿正特征值对应的特征向量走会上升，沿负特征值对应的特征向量走会下降 $\implies$ **Saddle Point**！

![推广至 n 维空间任意方向：利用对称矩阵标准正交特征基解释二次型符号](slides/slide_18_hessian_nd_eigenbasis.webp)

---

## 八、二维函数计算实例与退化 Hessian（Degenerate Hessian）

### 8.1 非退化实例 1：Local Minima —— $f(x, y) = x^2 + 3y^2$

1. **求一阶偏导（梯度）与临界点**：
   $$\frac{\partial f}{\partial x} = 2x = 0, \quad \frac{\partial f}{\partial y} = 6y = 0 \quad \Longrightarrow \quad \text{唯一临界点 } (x, y) = (0, 0)$$
2. **求二阶偏导与 Hessian 矩阵**：
   $$\frac{\partial^2 f}{\partial x^2} = 2, \quad \frac{\partial^2 f}{\partial x \partial y} = 0, \quad \frac{\partial^2 f}{\partial y \partial x} = 0, \quad \frac{\partial^2 f}{\partial y^2} = 6 \quad \Longrightarrow \quad H = \begin{bmatrix} 2 & 0 \\ 0 & 6 \end{bmatrix}$$
3. **验证正定性**：除了直接读出对角矩阵特征值 $\lambda_1 = 2 > 0,\; \lambda_2 = 6 > 0$ 外，也可以直接按定义对任意非零向量 $[a, b]^T \neq [0, 0]^T$ 计算二次型：
   $$\begin{bmatrix} a & b \end{bmatrix} \begin{bmatrix} 2 & 0 \\ 0 & 6 \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix} = 2a^2 + 6b^2 > 0$$
   因此 $H$ 正定，$(0,0)$ 为 **Local Minima**（三维图呈开口向上的椭圆抛物面）。

![实例 1：f(x,y) = x^2 + 3y^2 的 Hessian 矩阵与局部极小值](slides/slide_19_example_local_minima.webp)

### 8.2 非退化实例 2：Saddle Point —— $f(x, y) = -x^2 + 3y^2$

1. **求梯度与临界点**：$\frac{\partial f}{\partial x} = -2x = 0,\; \frac{\partial f}{\partial y} = 6y = 0 \implies (x,y) = (0,0)$。
2. **求 Hessian 矩阵**：
   $$H = \begin{bmatrix} -2 & 0 \\ 0 & 6 \end{bmatrix}$$
3. **判定**：特征值为 $\lambda_1 = -2 < 0$ 与 $\lambda_2 = 6 > 0$，一负一正，因此 $(0,0)$ 是典型的 **Saddle Point**（三维图呈双曲抛物面/马鞍面）。

![实例 2：f(x,y) = -x^2 + 3y^2 的 Hessian 矩阵与鞍点](slides/slide_20_example_saddle.webp)

### 8.3 退化 Hessian（Degenerate Hessian）：当存在零特征值时

- **定义**：**如果 Hessian 矩阵至少有一个特征值为 0，就称为退化 Hessian（Degenerate Hessian）**。
- **几何含义**：沿零特征值对应的特征向量方向移动时，二阶近似显示「不增也不降」，此时**更高阶项会显露其决定性影响，仅靠 Hessian 无法判定临界点类型**。

#### 反例对比 1：$f(x,y) = x^2 + y^4$ 与 $g(x,y) = x^2 - y^4$

先计算 $f(x, y) = x^2 + y^4$：
- 一阶偏导：$\frac{\partial f}{\partial x} = 2x,\; \frac{\partial f}{\partial y} = 4y^3$，临界点为 $(0,0)$；
- 二阶偏导：$\frac{\partial^2 f}{\partial x^2} = 2,\; \frac{\partial^2 f}{\partial x \partial y} = \frac{\partial^2 f}{\partial y \partial x} = 0,\; \frac{\partial^2 f}{\partial y^2} = 12y^2$；
- 代入 $(x,y)=(0,0)$ 得：
  $$H = \begin{bmatrix} 2 & 0 \\ 0 & 0 \end{bmatrix}$$
  其特征值为 $\lambda_1 = 2$（对应特征向量 $[1, 0]^T$——老师现场开冷笑话「10 就是蔡依林」）与 $\lambda_2 = 0$（对应特征向量 $[0, 1]^T$）。直观上看 $x^2 + y^4 \ge 0$，$(0,0)$ 显然是像碗一样的 **Local Minima**。

![退化 Hessian 实例：f(x,y) = x^2 + y^4 的计算](slides/slide_21_degenerate_x2_y4.webp)

现在把 $+y^4$ 改成 $-y^4$，考察 $g(x, y) = x^2 - y^4$：
- 凭直觉判断（全班投票）：固定 $y=0$ 改变 $x$ 时 $g$ 增大；固定 $x=0$ 改变 $y$ 时 $g = -y^4$ 减小，因此 $(0,0)$ 显然是 **Saddle Point**！
- **但计算 $g(x,y)$ 在 $(0,0)$ 处的梯度与 Hessian**：$g = \begin{bmatrix}0\\0\end{bmatrix}$，$H = \begin{bmatrix}2 & 0 \\ 0 & 0\end{bmatrix}$——**与 $f(x,y) = x^2 + y^4$ 一模一样，毫无差别（No Difference）！**（注：课堂该页 PPT 误将左上角的 $2$ 写成了 $-2$，老师在 `[70:30]` 现场发现并更正应为 $+2$）。
- **结论**：只要 Hessian 出现零特征值，**沿该方向到底是上升还是下降取决于高阶项（此处为 $+y^4$ 还是 $-y^4$），Hessian 判据彻底失效**。

![退化 Hessian 对比：x^2+y^4 与 x^2-y^4 在原点处梯度与 Hessian 完全相同](slides/slide_22_degenerate_no_difference.webp)

#### 反例 2：全零 Hessian 的平坦极大值 —— $f(x,y) = -x^4 - y^4$

- 一阶偏导：$\frac{\partial f}{\partial x} = -4x^3,\; \frac{\partial f}{\partial y} = -4y^3$，临界点 $(0,0)$；
- 二阶偏导：$\frac{\partial^2 f}{\partial x^2} = -12x^2,\; \frac{\partial^2 f}{\partial y^2} = -12y^2$，混合偏导为 $0$；
- 在 $(0,0)$ 处 $g = \begin{bmatrix}0\\0\end{bmatrix}$，$H = \begin{bmatrix}0 & 0 \\ 0 & 0\end{bmatrix}$！
- 如果只看梯度和 Hessian，原点附近看起来就像完全平坦的平面（没有任何曲率）；但实际上因为四阶项 $-x^4 - y^4$，它是一个**顶部极度平坦的 Local Maxima**。

![退化 Hessian 实例：f(x,y) = -x^4 - y^4 的全零 Hessian 与平坦局部极大值](slides/slide_23_degenerate_zero_hessian.webp)

#### 反例 3：全零 Hessian 的猴鞍面（Monkey Saddle）—— $f(x,y) = x^3 - 3xy^2$

- 一阶偏导：
  $$\frac{\partial f}{\partial x} = 3x^2 - 3y^2, \qquad \frac{\partial f}{\partial y} = -6xy$$
  在 $(0,0)$ 处梯度为零。
- 二阶偏导：
  $$\frac{\partial^2 f}{\partial x^2} = 6x, \quad \frac{\partial^2 f}{\partial x \partial y} = \frac{\partial^2 f}{\partial y \partial x} = -6y, \quad \frac{\partial^2 f}{\partial y^2} = -6x$$
  在 $(0,0)$ 处同样有 $H = \begin{bmatrix}0 & 0 \\ 0 & 0\end{bmatrix}$，**与上一例 $-x^4 - y^4$ 的 Hessian 完全相同**！
- **但它既不是极小值也不是极大值，而是一种奇特的鞍点——Monkey Saddle（猴鞍面）**（来源：`http://homepages.math.uic.edu/~julius/monkeysaddle.html`）。

![退化 Hessian 实例：Monkey Saddle f(x,y) = x^3 - 3xy^2 的曲面与偏导数计算](slides/slide_24_monkey_saddle_math.webp)

- **为什么叫「猴鞍（Monkey Saddle）」？** 普通的马鞍（Saddle Point）只有 **2 个向下弯曲的方向**，刚好给人的两条腿垂下来；而 $f(x,y) = x^3 - 3xy^2$ 有 **3 个向下弯曲的方向**（以及 3 个向上弯曲的方向）——**其中两个向下方向给猴子的两条腿放，第三个向下方向刚好给猴子的尾巴放**！

![Monkey Saddle 趣味示意图：三个向下方向分别容纳猴子的两条腿与尾巴](slides/slide_25_monkey_saddle_cartoon.webp)

---

## 九、实证反思：Training Stuck $\neq$ Zero Gradient

在课程最后，李宏毅抛出了一个极其重要、打破常规直觉的现实提醒：**前面整节课我们都是在「假设已经走到梯度为零的 Critical Point」的前提下分析 Hessian；但在真实训练神经网络时，Loss 停住不再下降，并不代表梯度真的变成了零！**

### 9.1 Goodfellow《Deep Learning》的实证图

观察来自 Goodfellow 教材（`http://www.deeplearningbook.org/contents/optimization.html`）的真实训练记录：
- **左图（Classification error rate vs epochs）**：大约在第 50–100 epoch 后，错误率曲线就彻底平缓不再下降（约停在 0.14 左右），看起来完全「训练停滞」了；
- **右图（Gradient norm vs epochs）**：同步监测同一训练过程中的**梯度范数（Gradient norm）**——它非但没有趋近于 0，反而**一路上升并在停滞区维持在 10–14 的高位**（图中标着醒目的红色 `!!!`）！
- **结论**：训练 Loss 降不下去，很多时候**根本没有走到 Local Minima，甚至根本没有走到 Saddle Point**（梯度还大得很）。

![Training stuck != Zero Gradient：Goodfellow 教材中错误率平缓但梯度范数反而上升的实证图](slides/slide_26_training_stuck_gradient_norm.webp)

### 9.2 Yoshua Bengio（2015）的「靠近并逃离鞍点」现象

另一组来自 Yoshua Bengio 2015 年演讲（`http://videolectures.net/deeplearning2015_bengio_theoretical_motivations/`）的实验图同时画出了两条曲线：
- **蓝线（Training error, MSE，左纵轴）**：随训练呈**阶梯状下降**——先走一段平路，然后突然掉下一截，再走平路，再掉下一截；
- **红线（Norm of the gradients，右纵轴对数坐标）**：梯度范数**并未趋近于 0，而是剧烈上下震荡**，呈现出清晰的周期性模式：**先逐渐变小 $\to$ 然后突然暴增 $\to$ 再逐渐变小 $\to$ 再突然暴增**。
- **Bengio 的物理解释（Approach a saddle point, and then escape）**：
  - 梯度范数逐渐变小的阶段，对应参数正在**慢慢逼近一个 Saddle Point**（所以蓝线 Loss 暂时走平、梯度越来越小）；
  - 随后参数找到了向下弯曲的方向，**成功逃离该 Saddle Point**，梯度范数随之突然暴增，蓝线 Loss 也跟着陡降一个台阶！
- **课程作业预告**：本课程的作业 HW1-2 会要求同学亲手画出训练过程中的 Loss 与 Gradient Norm 曲线，亲自验证 Goodfellow 与 Bengio 的观察是否属实。

![Bengio 2015 实验图：梯度范数周期性先降后升——靠近鞍点再逃离](slides/slide_27_approach_escape_saddle.webp)

---

## 十、核心直觉与工程经验

1. **正确诊断「训练卡住」**：当发现模型 Loss 走平不再下降时，**切忌盲目归因于 Local Minima**。工程上第一步应当**直接记录并观察 Gradient Norm（梯度范数）的变化曲线**：
   - 若梯度范数依然很大（如 Goodfellow 图所示），说明参数并未到达临界点，往往是在狭窄峡谷（病态曲率）两侧剧烈震荡或受学习率/Batch 噪声影响，此时应检查学习率调度（Learning Rate Decay / Warmup）或改用自适应优化器（Adam / RMSProp）；
   - 若梯度范数先变小再突然反弹、伴随 Loss 阶梯式下降（如 Bengio 图所示），则说明模型正在穿越鞍点区域，不要过早 Early Stopping。
2. **理解一阶优化器与二阶曲率的关系**：纯牛顿法虽然理论上能利用 $H^{-1}$ 同时校正方向并自动定步长，但在深度学习中既算不动 $O(n^2)$ 存储 / $O(n^3)$ 求逆的 Hessian，又容易在负曲率区域被吸向鞍点或极大值。因此工业界主流方案要么采用**对角/低秩近似的自适应一阶方法**（如 Adam、Adagrad、Shampoo 等变体，在避免显式构造大 Hessian 的前提下吸收部分曲率缩放思想），要么在特定场景使用**阻尼牛顿法 / Hessian-free / Gauss-Newton / K-FAC** 来规避负特征值方向上坡的问题。
3. **非凸优化为何可行**：神经元置换对称性导致神经网络天生拥有指数级数量的等价全局最优解，这使得「非凸」本身并不可怕；真正决定深度学习能否顺利训练的，是**误差曲面上坏的 Local Minima 是否稀少、以及优化器能否高效逃离 Saddle Point**（这也是后续第 05–06 讲 Deep Linear / Non-linear Model 理论分析的主线）。
4. **退化 Hessian 的理论警示**：在实际高维过参数化神经网络中，Hessian 矩阵往往存在大量接近于 0 的特征值（退化或近退化），意味着误差曲面在许多方向上极其平坦（flat directions）；此时仅看二阶导数不足以刻画局部几何，高阶项与平坦谷底（flat valleys）的结构同样关键。

---

## 十一、公式与数字核对 / 口播与 PPT 勘误

在整理全片 77 分钟内容与逐页核对 PPT 时，发现以下 **4 处 PPT 笔误与口播细节**，已在本笔记正文中采用严谨数学表述，并集中列出供复习对照：

1. **二次型漏写转置符号 $^T$**（对应截图 `slide_15_review_definite.webp` 与 `slide_16_hessian_classification.webp`）：
   - PPT 中将正定/负定条件与临界点判据写成了 $x A x > 0$ 与 $x H x > 0$。
   - **核对与更正**：$x$ 为列向量，标准矩阵乘法必须写作 **$x^T A x > 0$** 与 **$x^T H x > 0$**。李宏毅老师在视频 `[41:00]` 与 `[43:30]` 处也当场发现了该笔误并口头致歉补充。
2. **退化 Hessian 对比页矩阵元素正负号笔误**（对应截图 `slide_22_degenerate_no_difference.webp`）：
   - 对比 $f(x,y) = x^2 + y^4$ 与 $g(x,y) = x^2 - y^4$ 在 $(0,0)$ 处的 Hessian 时，PPT 将两者的 $H$ 误印成了 $\begin{bmatrix}-2 & 0 \\ 0 & 0\end{bmatrix}$。
   - **核对与更正**：由于 $\frac{\partial^2 (x^2 \pm y^4)}{\partial x^2} = +2$，正确矩阵应为 **$H = \begin{bmatrix}2 & 0 \\ 0 & 0\end{bmatrix}$**（与前一页 `slide_21` 一致）。老师在视频 `[70:30]` 也当场指出应去掉负号。
3. **沿特征向量移动的变化量省略了系数 $\frac{1}{2}$**（对应截图 `slide_17_hessian_2d_eigenbasis.webp`、`slide_18_hessian_nd_eigenbasis.webp` 及 `[53:00]` 口播）：
   - 老师在直观讲解「沿单位特征向量 $v$ 移动增加 $\lambda$」时，主动说明「前面应该加一个 $\frac{1}{2}$，为了直观这里省略了」。
   - **核对与更正**：严谨二阶增量公式为 $f(\theta^0 + \epsilon v) - f(\theta^0) \approx \frac{1}{2} \epsilon^2 v^T H v = \frac{1}{2} \epsilon^2 \lambda$，对正负号判断无影响。
4. **口播偶发术语口误**：
   - 在 `[50:31]` 处口播短暂把「$v$ 是 $H$ 的一个 eigenvector」口误成「eigenvalue」，在 `[72:00]` 处短暂把「zero eigenvalue」口误成「zero vector」；结合上下文与 PPT 原文（`v is an eigen vector`、`at least one zero eigen value`）均已在本笔记中精准还原为正确术语。
