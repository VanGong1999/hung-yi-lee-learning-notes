# [DLHLP 2020] 第 16 讲：Neural Vocoder（神经声码器）

> **课程**：台大李宏毅《Deep Learning for Human Language Processing (DLHLP 2020)》第 16 讲  
> **主讲**：助教 **许博竣**（Po-Chun Hsu）  
> **视频**：[https://www.youtube.com/watch?v=6g2aPc0ol2Y](https://www.youtube.com/watch?v=6g2aPc0ol2Y)（时长 44:46）  
> **核心主题**：为什么语音合成与语音转换需要 Vocoder、相位（Phase）重建的本质难题，以及四大经典神经声码器模型——**WaveNet**、**FFTNet**、**WaveRNN**、**WaveGlow** 的完整架构、数学原理、训练与加速技巧及横向对比。

![第16讲封面：Neural Vocoder 许博竣](slides/01_title.webp)

---

## 目录与课程大纲

本讲按照「问题引入 → 四大代表性神经声码器 → 横向对比与总结」的逻辑展开：

1. **Introduction（背景与问题定义）**：TTS / VC 流水线中的 Vocoder 角色、Spectrogram 与相位缺失难题、传统方法（Griffin-Lim）与神经声码器的对比、为什么要把 Vocoder 独立为一个研究子任务。
2. **Neural Vocoder 四大经典模型**：
   - **WaveNet**（自回归 CNN 鼻祖：Causal & Dilated Convolution、$\mu$-law 量化与 Softmax、Gated Activation、Residual/Skip Connections、Global/Local Conditioning）
   - **FFTNet**（极简自回归 CNN：二分折半架构与指数感受野、四项通用自回归训练/推理技巧、MOS 实验对比）
   - **WaveRNN**（自回归 RNN：Dual Softmax 拆分 16-bit 为 Coarse/Fine 双 8-bit、GRU 变体架构、Sparse & Subscale 手机端实时加速）
   - **WaveGlow**（非自回归 Flow-based 生成模型：Flow vs GAN、变量替换公式与 Jacobian 行列式目标函数、Coupling Layer 可逆设计、Squeeze + Invertible $1\times 1$ Conv + Affine Coupling 完整架构）
3. **Conclusion（全局横向对比与研究方向）**：音质、训练速度、推理速度（采样率 kHz 级量化对比）及领域痛点。

![课程大纲：Introduction、WaveNet、FFTNet、WaveRNN、WaveGlow、Conclusion](slides/02_outline.webp)

---

## 一、Introduction：什么是 Vocoder，为什么必须要有它？

### 1.1 TTS 与 Voice Conversion 流水线中的 Vocoder

在前面的课程中，我们已经学过 **TTS（Text-to-Speech，语音合成）** 与 **VC（Voice Conversion，语音转换）** 模型：

- **TTS 模型**：输入是**文本（Text）**，但模型直接输出的并不是人耳能听到的声音波形（Waveform），而是**声学特征（Acoustic Features）**，最常见的就是 **Spectrogram（频谱图）**。
- **Voice Conversion 模型**：输入是说话人 A 的声学特征（Spectrogram），输出是转换后的说话人 B 的声学特征（Spectrogram），依然不是声音波形。
- **Vocoder（声码器）的角色**：无论上游是 TTS 还是 VC，最终都必须经过一个 **Vocoder**，将二维的声学特征（Spectrogram）还原成一维的、人耳可以听到的**时域声音波形（Waveform）**。

> **什么是 Spectrogram（频谱图）？**  
> 它是一个二维矩阵：**横轴代表不同的时间帧（Time）**，**纵轴代表不同的频率（Frequency）**，矩阵中每个像素的亮度/数值代表**该时间、该频率下的信号强度（振幅大小）**。

![语音合成与语音转换流水线中的 Vocoder 定位](slides/03_introduction_pipeline.webp)

### 1.2 为什么不能直接从 Spectrogram 逆变换回声音？——相位（Phase）缺失难题

既然 Spectrogram 是从声音波形算出来的，为什么不能直接做逆变换把声音变回去？助教从 **STFT（Short-Time Fourier Transform，短时傅里叶变换）** 的定义给出了本质解释：

给定一段一维时域声音信号 $x$，对其做短时傅里叶变换（STFT），会得到一个关于时间 $t$ 和频率 $f$ 的**复数函数** $X(t, f)$：

$$\text{STFT}\{x\} = X(t, f) = A_{t,f}\, e^{i\theta_{t,f}}$$

其中每个时频点 $(t, f)$ 的复数值都可以写成极坐标形式，包含两部分信息：
- **$A_{t,f}$**：**振幅（Amplitude / Magnitude）**，即该时间、该频率的能量强度；
- **$\theta_{t,f}$**：**相位（Phase）**，描述波形在该频率上的时间偏移/相位角。

当我们把 $A_{t,f}$ 画成二维热力图时，就是平时所说的 **Spectrogram**（图中左侧，清晰可见谐波条纹、共振峰与语音结构）。换句话说，**TTS / VC 模型平时预测的 Spectrogram 只包含了振幅 $A_{t,f}$，完全丢掉了相位 $\theta_{t,f}$ 的信息**！

那为什么上游模型不顺便把 Phase 也一起预测出来呢？把真实的 $\theta_{t,f}$ 画出来（图中右侧）就能立刻明白：**Phase 图像看起来几乎和随机噪声一模一样，缺乏平滑的局部结构规律**。因此：
1. 直接让神经网络去生成 Phase 极其困难；
2. 仅凭 Spectrogram（振幅）去反推精确的 Phase 同样极其困难。

![STFT 复数分解：振幅 Spectrogram 有清晰结构，相位 Phase 宛如随机噪声](slides/04_spectrogram_amplitude_phase.webp)

### 1.3 相位到底有多重要？——课堂听觉对照实验

很多人可能会问：既然 Phase 看起来像噪声，那是不是随便填一个 Phase，只要 Spectrogram（振幅）够准，做逆变换（ISTFT）还原出来的声音就很好听？

助教在课堂上播放了三段同一句话（*"This no longer appears to be the case."*）的对比音频：
1. **原始真实音频（Original）**：自然、清晰、饱满；
2. **保留真实振幅 + Phase 全部设为 0**：声音变得极其失真、带有强烈的机械/金属嗡鸣感；
3. **保留真实振幅 + Phase 替换为随机高斯噪声（Gaussian Noise）**：声音严重沙哑、充满嘶嘶杂音，与原声差异极大。

**结论**：**相位信息对人耳听感至关重要，绝不能随便乱填；但相位本身又高度无规律、极难直接预测。**

### 1.4 波形合成的两类方法：传统算法 vs 神经声码器

既然直接预测 Phase 走不通，业界采取的思路是：**不再显式重建 Phase，而是让 Vocoder 直接以声学特征（Spectrogram）为条件，一步生成最终的时域波形（Waveform）**。常见方法分为两大阵营：

1. **传统启发式方法（Traditional / Heuristic Method）——Griffin-Lim 算法**：
   - 不需要神经网络训练，通过反复在时域与频域之间做 STFT / ISTFT 迭代，利用信号一致性约束从纯振幅 Spectrogram 中迭代估计出可用的相位并重建波形。
   - **课堂试听结论**：相比零相位或随机相位，Griffin-Lim 已经能听懂内容，但**音质明显发闷、带有金属感/相位伪影（听起来怪怪的）**。
2. **神经声码器（Neural Vocoders）**：
   - 使用深度**生成式神经网络（Generative Neural Networks）**，输入声学特征（如 Mel-spectrogram），直接端到端输出高保真声音波形。
   - **课堂试听结论**：音质大幅超越 Griffin-Lim，**极其接近真实录音**，几乎听不出机械感。

![波形合成方法对比：传统 Griffin-Lim 算法与神经声码器](slides/05_waveform_synthesis_methods.webp)

### 1.5 为什么把 Vocoder 当作独立的研究主题，而不是与 TTS/VC 端到端联合训练？

助教给出了两个非常核心的工程与研究原因：

1. **跨任务高度复用（模块化价值）**：Vocoder 的本质是建立「声学特征（Spectrogram）$\to$ 声音波形（Waveform）」的通用映射。**只要训练好一个高质量的 Vocoder，无论 Spectrogram 来自哪项上游任务，都可以直接拿来用**——包括 **TTS（语音合成）**、**VC（语音转换）**、**SE（Speech Enhancement，语音增强/降噪）** 等任务。
2. **降低研究复杂度（解耦难题）**：把复杂的波形生成（高采样率、相位建模）剥离给独立的 Vocoder 后，上游研究就可以专注于处理维度更低、结构更规整的 Spectrogram，**任务更简单、迭代更高效**。

![为什么将 Vocoder 独立为专门任务：跨 TTS、VC、SE 复用并解耦上游任务](slides/06_why_vocoder.webp)

---

## 二、WaveNet：自回归神经声码器的奠基之作

### 2.1 自回归（Autoregressive）波形生成的基本思想

**WaveNet**（由 Google DeepMind 提出）是**最早被提出来直接用神经网络生成原始音频波形（Raw Waveform）的模型**。Google 商业级 TTS 系统的底层核心技术就用到了 WaveNet。

从信号本质来看，一段 1 秒钟的音频波形如果不断放大到 **1 毫秒（1 ms）** 尺度，其实就是**一串按时间顺序排列的离散采样点**（例如在 16 kHz 采样率下，1 秒有 **16,000 个采样点**，1 毫秒有 16 个点），每个点是一个代表当前时刻声压振幅的数值。

WaveNet 采用**自回归生成模型（Neural Autoregressive Model）**的范式：
- 输入过去所有时刻的采样点 $\{x_1, x_2, \dots, x_{t-1}\}$；
- 输出当前时刻的新采样点 $x_t$；
- 接着把刚生成的 $x_t$ 拼回输入序列 $\{x_1, \dots, x_t\}$，再去预测下一个点 $x_{t+1}$，**如此一个点接一个点地串行生成整段波形**。

在联合概率上，一段长度为 $T$ 的波形 $\mathbf{x} = (x_1, \dots, x_T)$ 的概率分布被链式法则分解为条件概率的连乘：

$$p(\mathbf{x}) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1})$$

WaveNet 的核心构建模块是 **Causal Convolutions（因果卷积）**（具体是堆叠的空洞因果卷积，下文详述）。

![WaveNet 波形放大与自回归逐点生成动态原理](slides/07_wavenet_autoregressive.webp)

### 2.2 WaveNet 整体网络架构

WaveNet 的整体前向数据流如下：

1. **底部输入**：过去时刻的音频采样序列 $x_1, \dots, x_{t-1}$ 先经过一层 **Causal Conv（因果卷积）**，映射到隐藏通道维度。
2. **堆叠 $K$ 层残差块（$K$ Layers）**：每一层内部结构完全相同，依次包含：
   - **Dilated Conv（空洞因果卷积）**；
   - **门控激活单元（Gated Activation Unit）**：将卷积输出分别送入 $\tanh$ 分支和 $\sigma$（Sigmoid）分支，再做**逐元素相乘（$\odot$，PPT 中标注为 $\times$）**；
   - **$1\times 1$ 卷积**：调整通道维度后，分出两条路：
     - **Residual Connection（残差连接）**：与该层输入直接相加，送往下一层（重复 $K$ 次）；
     - **Skip Connection（跳跃连接）**：直接拉出到网络右侧的主干汇合点。
3. **输出汇聚与分类头**：将全部 $K$ 层的 Skip Connection 输出**全部相加**，依次经过 `ReLU` $\to$ `1x1 Conv` $\to$ `ReLU` $\to$ `1x1 Conv` $\to$ **`Softmax`**，最终输出当前时刻采样点 $x_t$ 的离散概率分布。

![WaveNet 整体模型架构：Causal Conv、K 层残差块、Skip Connections 与 Softmax 输出头](slides/08_wavenet_model_arch.webp)

### 2.3 输出建模：Softmax 分类分布与 $\mu$-law 非线性量化

为什么 WaveNet 最后接的是 **Softmax** 而不是直接回归一个连续标量？

- **离散分类建模**：在 WaveNet 中，输入和输出并不是连续的标量（Scalar），而是**一系列 One-Hot 向量**。模型给定历史序列 $x_1, \dots, x_{t-1}$，通过 Softmax 输出一个离散类别的概率分布，表示 $x_t$ 落在各个量化级别上的可能性。相比直接回归（如 MSE 损失往往隐含单峰高斯假设），**Softmax 分类能灵活拟合多峰、任意形状的复杂音频分布**。
- **16-bit 原始音频的类别爆炸问题**：计算机中存储的原始音频通常采用 **16-bit 有符号整数**，取值范围是 $[-32768, 32767]$，共有 $2^{16} = \mathbf{65,536}$ 种可能取值。如果直接做 65,536 类的 Softmax 分类，输出层参数量与计算量极其庞大，模型也极难学好。
- **压缩到 8-bit（256 类）——为什么不用线性映射，而用 $\mu$-law 压扩算法？**  
  为了将 65,536 类压缩到 **8-bit（256 类，取值 $0 \sim 255$）**，最直觉的方法是直接做线性缩放（Linear Mapping），但语音信号有一个关键物理特性：**人耳对小音量（低振幅）的变化极其敏感，对大音量（高振幅）的细微差异不敏感**，且语音大部分采样点集中在 0 附近。如果做均匀线性量化，小音量处会产生严重的量化失真。
  
  因此 WaveNet 借用了传统通信/信号处理中经典、用于降低量化误差（Quantization Error）的 **$\mu$-law 压扩变换（$\mu$-law companding transformation）**，分三步完成 16-bit $\to$ 8-bit 的压缩：
  1. **线性归一化**：将 $[-32768, 32767]$（16-bit 整数）线性映射到 $[-1, 1]$；
  2. **$\mu$-law 非线性压缩**（输出仍在 $[-1, 1]$ 内）：
     $$f(x_t) = \text{sign}(x_t)\, \frac{\ln(1 + \mu |x_t|)}{\ln(1 + \mu)}, \quad \mu = 255$$
     其中符号函数 $\text{sign}(x_t)$ 在输入为负时返回 $-1$、为正时返回 $+1$、为 $0$ 时返回 $0$；因为目标是 8-bit（256 级），所以取 $\mu = 255$。对数压缩会**拉伸小振幅区域的刻度、压缩大振幅区域的刻度**，从而在相同 256 个量化桶下显著减小人耳可感知的量化误差；
  3. **离散量化**：将 $[-1, 1]$ 均匀映射到 $[0, 255]$ 并取整，得到最终的 **8-bit 整数类别标签**（推理还原时再做 $\mu$-law 逆变换即可恢复波形振幅）。

![WaveNet Softmax 分布与 16-bit 到 8-bit 的 mu-law 非线性量化公式](slides/09_wavenet_softmax_mulaw.webp)

### 2.4 Causal Convolution（因果卷积）

由于 WaveNet 是自回归模型，在预测第 $t$ 个时刻的输出时，**绝对不能偷看未来时刻（$>t$）的音频数据**。

**Causal Convolution（因果卷积）** 通过严格的左对齐填充/遮罩实现这一约束：
- 以图示 kernel size $= 2$ 的 1D 卷积为例，每个卷积核每次只读取**当前时刻与前一个时刻**的 2 个输入，输出 1 个值；
- 逐层向上堆叠时，第 $t$ 时刻输出所依赖的底层输入区域呈现一个**向右对齐的直角三角形**——最右侧边界严格止步于第 $t$ 步，**完全看不到任何未来信息**。

![WaveNet 因果卷积示意图：第 t 步输出严格只依赖过去信息，形成直角三角形感受野](slides/10_wavenet_causal_conv.webp)

### 2.5 Dilated Convolution（空洞卷积）与指数级感受野扩张

如果只堆叠普通的因果卷积（kernel size $= 2$），每多叠 1 层，感受野（Receptive Field）仅仅线性增加 1 个点。对于 16 kHz 的音频，想看到哪怕 0.1 秒（1,600 个点）的历史上下文，就需要叠上千层，这在计算和优化上完全不现实。

为此，WaveNet 引入了 **Dilated Convolution（空洞卷积 / 膨胀卷积）**：
- **2D 直观对比**：普通 $3\times 3$ 卷积每次取紧挨着的 9 个相邻像素；而加入 **Dilation（空洞率/膨胀因子）** 后，卷积核依然只有 9 个权重参数（$3\times 3$），但**采样点之间会隔开固定间距**，从而在不增加任何参数量的前提下覆盖更大的输入跨度。

![普通卷积与空洞卷积的 2D 直观对比：相同 3x3 参数量，通过间隔采样大幅扩大覆盖范围](slides/11_wavenet_dilated_conv.webp)

- **Dilated Causal Convolution（空洞因果卷积）**：将「因果性」与「空洞率按 2 的幂次递增」结合起来。如图所示，4 层卷积的 Dilation 因子依次设为 **$1, 2, 4, 8$**（分别间隔 $0, 1, 3, 7$ 个点）：
  - **普通 4 层因果卷积**：最顶层 1 个输出点只能看到底层 **5 个**输入点（线性增长：$L+1$）；
  - **空洞 4 层因果卷积**（Dilation $= 1, 2, 4, 8$）：同样只叠 4 层，最顶层 1 个输出点可以看到底层整整 **16 个**输入点（**指数级增长：$2^L$**）！

**引入 Dilation 的三大核心优势（Pros of Dilation）**：
1. **极少层数获得超大感受野**：在音频这种高采样率信号（1 秒 16,000 点）中，只看相邻几个点只能学到极局部的波形毛刺，而空洞卷积只需较浅层数就能捕捉长时声学上下文（音素、语调、韵律）；
2. **全程保持输入时间分辨率（Preserves input resolution）**：不像池化（Pooling）或带步长卷积（Strided Conv）那样会压缩序列长度，空洞卷积在每一层都维持与原始波形完全一致的时间分辨率；
3. **感受野随深度指数级增长**：按 $1, 2, 4, 8, \dots, 2^{L-1}$ 循环递增空洞率，使网络能以极高参数效率建模长程时间依赖（Long-range temporal dependencies）。

![空洞卷积的优势：相同 4 层深度下，Dilation 1-2-4-8 使感受野从 5 点指数级扩张到 16 点](slides/12_wavenet_pros_of_dilation.webp)

### 2.6 Gated Activation Unit、Residual 与 Skip Connections

在每个残差块内部，空洞因果卷积的结果会送入 **Gated Activation Unit（门控激活单元）**，这是 WaveNet（借鉴 PixelCNN）用来增强音频波形非线性建模能力的关键设计：

$$\mathbf{z} = \tanh\left(W_{f,k} * \mathbf{x}\right) \odot \sigma\left(W_{g,k} * \mathbf{x}\right)$$

其中：
- $*$ 表示卷积运算，$\odot$ 表示逐元素乘法（Element-wise multiplication）；
- $k$ 表示第 $k$ 层网络；
- $f$ 代表 **filter（滤波器分支，接 $\tanh$）**，$g$ 代表 **gate（门控分支，接 Sigmoid $\sigma$）**；
- 门控分支 $\sigma(\cdot) \in (0, 1)$ 动态控制滤波器分支中哪些特征信息可以通过。

配合 **Residual Connection（加速深层梯度回传与收敛）** 和 **Skip Connections（汇聚浅层局部高频细节与深层长时语义特征）**，使深层 WaveNet 既能稳定训练，又能保留丰富的声学细节。

![WaveNet 残差连接、跳跃连接与门控激活单元公式](slides/13_wavenet_gated_activation.webp)

### 2.7 Conditional WaveNet：如何把 Spectrogram 塞进 WaveNet？

讲到这里，前面介绍的 WaveNet 还只是一个「无条件自回归波形生成器」（只吃过去的波形 $x_1, \dots, x_{t-1}$ 预测 $x_t$）。**要把它真正变成 Vocoder，就必须把外部条件（如 Spectrogram）注入进去！**

WaveNet 在 **Gated Activation Unit** 内部优雅地支持了两种条件注入方式：

1. **Global Conditioning（全局条件）**：
   - 适用于**整段语音中保持不变**的全局属性，例如 **Speaker ID（说话人身份）**、语种（Language）、整句话的情感类别（Emotion）等，通常表示为一个固定向量或 One-Hot 嵌入 $\mathbf{h}$。
   - 注入公式（通过线性投影 $V_{f,k}^T \mathbf{h}$ 与 $V_{g,k}^T \mathbf{h}$ 在所有时间步广播相加）：
     $$\mathbf{z} = \tanh\left(W_{f,k} * \mathbf{x} + V_{f,k}^T \mathbf{h}\right) \odot \sigma\left(W_{g,k} * \mathbf{x} + V_{g,k}^T \mathbf{h}\right)$$

2. **Local Conditioning（局部条件）——Vocoder 的核心用法**：
   - 适用于**随时间动态变化**的条件序列 $\mathbf{y}$，最典型的就是 **Spectrogram / Mel-spectrogram**（不同时间点对应不同的频谱特征；注：由于 Spectrogram 帧率远低于音频采样率，工程上会先将其上采样对齐到波形时间长度）。
   - 注入公式（用卷积核 $V_{f,k}$、$V_{g,k}$ 对 $\mathbf{y}$ 做卷积后分别加进 filter 和 gate 分支）：
     $$\mathbf{z} = \tanh\left(W_{f,k} * \mathbf{x} + V_{f,k} * \mathbf{y}\right) \odot \sigma\left(W_{g,k} * \mathbf{x} + V_{g,k} * \mathbf{y}\right)$$

![Conditional WaveNet：Global Conditioning 与 Local Conditioning 公式](slides/14_wavenet_conditional.webp)

### 2.8 WaveNet 小结与致命痛点

- **核心贡献**：最早直接工作在原始波形层面（Waveform level）；结合因果卷积与空洞卷积，实现感受野随深度指数扩张，有效建模音频长程依赖；灵活支持 Global/Local 条件输入；**在真实场景下生成的音质极佳（至今仍是音质标杆）**。
- **最大瓶颈——推理（生成）速度极慢**：因为是严格的自回归模型，16 kHz 音频 **1 秒钟就有 16,000 个采样点**，意味着每生成 1 秒声音，整个深层 WaveNet 就必须串行前向计算 **16,000 次**！未优化时推理速度仅约 **0.11 kHz**（生成 1 秒声音需要等待约 **2 分钟**）。

> 正因为 WaveNet 的这个速度瓶颈，**后面要讲的 FFTNet、WaveRNN、WaveGlow，核心动机几乎都是为了解决「如何加速波形生成」这一痛点**。

![WaveNet 阶段小结：音质卓越但自回归推理速度极慢](slides/15_wavenet_conclusion.webp)

---

## 三、FFTNet：极简架构的自回归 CNN 与通用训练技巧

### 3.1 核心动机

**FFTNet** 同样是一个**自回归模型**，它的核心思路很直接：
1. **大幅简化网络架构**：抛弃 WaveNet 中深层堆叠的空洞卷积和复杂的 Gated Activation Unit，改用受**快速傅里叶变换（FFT）蝶形二分结构**启发的极简分层折半卷积，让单步前向计算变得更轻、更快；
2. **提出一套通用的自回归训练与合成技巧（Training & Synthesis Techniques）**：这些技巧**不仅对 FFTNet 有效，拿去套在 WaveNet 或其他自回归音频生成模型上，同样能大幅拉高音质**！

![FFTNet 概述：更快的自回归架构与通用训练合成技巧](slides/16_fftnet_overview.webp)

### 3.2 FFTNet 模型架构与指数感受野原理

如架构图所示，FFTNet 依然以过去序列 $x_1, \dots, x_{t-1}$ 为输入，预测当前点 $x_t$，但每一层的运算极其简洁：

1. **二分切段 + 双 $1\times 1$ 卷积相加**：
   - 将当前层长度为 $N$ 的输入序列从正中间**均分成前半段 $x_L$ 与后半段 $x_R$**（各自长度 $N/2$）；
   - 分别通过各自的 $1\times 1$ 卷积核 $W_L$、$W_R$ 后**直接相加**得到 $z$：
     $$z = W_L * x_L + W_R * x_R$$
2. **简单非线性激活**：
   - 将 $z$ 经过 `ReLU` $\to$ `1x1 Conv` $\to$ `ReLU`，得到送往下一层的特征 $x$：
     $$x = \text{ReLU}\!\left(\text{conv1x1}\!\left(\text{ReLU}(z)\right)\right)$$
3. **逐层折半直至输出**：
   - 假设最底层输入长度为 8，每过一层长度严格减半：**$8 \to 4 \to 2 \to 1$**；
   - 当序列长度缩减到 **1** 时，就是最终用于预测下一个采样点 $x_t$ 的输出（再接分类头）。
4. **如何加入 Spectrogram 条件（Auxiliary Conditions $h$）？**
   - 同样把条件序列 $h$（Spectrogram）对半切成 $h_L$ 和 $h_R$，分别过 $1\times 1$ 卷积 $V_L, V_R$ 后直接加进 $z$ 中：
     $$z = (W_L * x_L + W_R * x_R) + (V_L * h_L + V_R * h_R)$$

**为什么如此简单的架构，也能达到与 WaveNet 相同的指数级感受野？**  
追踪图中标出的**红色圆点**就能一眼看懂：
- 第 2 层输出的 1 个红点，来自第 1 层的 **2 个**红点（左半段 1 个 + 右半段 1 个）；
- 第 1 层的这 2 个红点，又分别来自最底层输入的 **4 个**红点；
- 每回溯一层，视野范围自动翻倍（$1 \to 2 \to 4 \to 8 \to \dots \to 2^L$）。因此，**FFTNet 无需复杂的空洞卷积和门控单元，仅靠二叉树式的逐层二分相加，就同样实现了感受野随深度指数级增长**！

![FFTNet 架构与条件注入公式：逐层二分折半相加，红点展示指数级感受野扩张](slides/17_fftnet_model.webp)

### 3.3 四项极具价值的自回归训练与推理技巧（Techniques）

FFTNet 论文贡献了四条在语音自回归生成中非常实用的工程技巧：

1. **Zero Padding（前端补零）**：
   - 在训练阶段，往每段音频信号的**开头填充一段零（Zeros）**，可以让自回归模型的训练过程更加稳定。
2. **Conditional Sampling（条件采样）**：
   - Softmax 输出的是 256 类的概率分布，推理时不能总是死板地选概率最大的那一个（Argmax / 贪心解码，容易导致声音死板或失真）；
   - 为了让生成波形更贴近真实训练数据的分布，论文提出根据具体情况（如浊音/清音条件）**按输出概率分布进行随机重采样（Resample）**（或调整采样温度）。
3. **Injected Noise（输入注入噪声）——解决 Exposure Bias（曝光偏差）**：
   - **问题根源**：训练时采用 **Teacher Forcing**，喂给模型的历史序列 $x_1, \dots, x_{t-1}$ 全是完美无瑕的 Ground Truth（真实数据）；但到了真实推理时，输入全都是模型自己一步步生成出来的预测值。**一旦前面某一步生成得稍微差了一点，误差就会在自回归循环中不断滚雪球放大，最终导致整段声音崩坏（烂掉）**。
   - **解决方法**：训练时故意给**输入 $x$ 加上高斯噪声（Gaussian Noise）**，但**预测目标（Target）仍然保持干净的原始音频**！这样模型被迫学会「即使历史输入不够完美、带有一点噪声，也能把下一步拉回正轨」，从而大幅提升推理阶段的稳定性。
4. **Post-synthesis Denoising（合成后去噪）**：
   - 副作用：训练时注入高斯噪声后，推理生成出来的音频虽然稳定了，但往往会残留一点点轻微底噪；
   - 补救：作者直接借用传统信号处理中的**谱减法（Spectral Subtraction）**，对生成后的**浊音（Voiced Audio）**段落做后处理降噪，把残余底噪干净地消掉。

![FFTNet 提出的四项自回归训练与合成技巧：Zero Padding、Conditional Sampling、Injected Noise、Post-synthesis Denoising](slides/18_fftnet_techniques.webp)

### 3.4 FFTNet 实验结果（MOS 评测）与工程现状

在 TTS、VC、Vocoder 这类声音生成任务中，**目前没有一个客观数值指标能完美衡量声音听起来有多自然**，学界最权威的评测方式是 **MOS Test（Mean Opinion Score，平均主观意见分）**：找一批听众对生成的音频按 **1～5 分**打分（越接近 5 分越好）。

论文给出的 MOS 对比表非常耐人寻味：

| 模型 / 系统 | 含义说明 | MOS 得分（满分 5 分） |
| :--- | :--- | :---: |
| **MLSA** | 传统声码器基线（Mel Log Spectrum Approximation） | 3.16 |
| **WN** | 原版 WaveNet（未加 FFTNet 训练技巧） | 3.77 |
| **FFT** | 原版 FFTNet（未加训练技巧） | 3.16 |
| **WN+** | **WaveNet + FFTNet 提出的训练/合成技巧** | **4.35** |
| **FFT+** | **FFTNet + 训练/合成技巧** | **4.27** |
| **Real** | 真实人类录音 | **4.57** |

从表中可以读出两个极其重要的事实：
1. **训练技巧的威力远超预期**：没加技巧前，纯 FFTNet（3.16）远不如 WaveNet（3.77）；但**加上这几项训练与推理技巧后，WaveNet 从 3.77 暴涨到 4.35，FFTNet 从 3.16 暴涨到 4.27**，双双逼近真实录音（4.57）！
2. **速度宣称与开源复现的落差**：论文作者声称 FFTNet 在 **CPU 上就能达到 Real-time（实时，即生成 1 秒音频耗时 $<1$ 秒）**；但助教特别分享了一线工程经验——**实际上开源社区几乎没人能复现出论文宣称的 CPU 实时速度，不过它依然比 WaveNet 快非常多**。

![FFTNet 小结与 MOS 评测表：加上训练技巧后 WN+ 达 4.35、FFT+ 达 4.27，逼近真实录音 4.57](slides/19_fftnet_conclusion_mos.webp)

---

## 四、WaveRNN：用极简 RNN 与工程加速实现手机端实时合成

### 4.1 核心理念与 Dual Softmax Layer（双 8-bit 拆分）

**WaveRNN** 同样由 Google 提出。如果用一句话概括它的设计哲学，就是：**不再用深层 CNN 去堆感受野处理时间序列，而是回归更自然的循环神经网络（RNN）来传递时序状态**。

在输出表示上，WaveRNN 解决了一个 WaveNet 留下的遗憾：
- WaveNet 为了避免 16-bit（65,536 类）的巨大 Softmax，不得不靠 $\mu$-law 有损压缩成 8-bit（256 类）；
- **WaveRNN 保留了完整的 16-bit 精度（$0 \sim 65535$），但把它无损拆分成两个 8-bit（$0 \sim 255$）**：
  - **Coarse 8 bits（高位字节，More significant）**：记作 $c_t \in [0, 255]$，决定采样点的大致幅度区间；
  - **Fine 8 bits（低位字节，Less significant）**：记作 $f_t \in [0, 255]$，决定采样点的精细微调值。
- 这样模型只需要**两个 256 类的 Softmax 层（Dual Softmax Layer）**，先后做两次 256 分类，就能以极低的计算代价精确还原完整的 **16-bit 高保真音频**！

![WaveRNN 的 Dual Softmax Layer：将 16-bit 采样点无损拆分为 Coarse 与 Fine 两个 8-bit 分类](slides/20_wavernn_dual_softmax.webp)

### 4.2 WaveRNN 模型架构：Coarse 与 Fine 分支

WaveRNN 内部的核心循环单元是一个轻量化的 **GRU 变体（图中标为 $\text{GRU}'$）**，其隐藏状态由上一时刻的 $h_{t-1} = [h_{t-1}^c, h_{t-1}^f]$ 拼接而成：

#### （1）Coarse 分支（预测高位字节 $c_t$）
- **输入**：上一时刻的隐藏状态 $h_{t-1}$，以及上一时刻的完整 16-bit 采样点（拆成 $x_t^c = [c_{t-1}, f_{t-1}]$）；
- **门控循环更新（$\text{GRU}'$）**：
  $$u_t^c = \text{sigmoid}\!\left(R_u^c h_{t-1} + I_u^c x_t^c\right)$$
  $$r_t^c = \text{sigmoid}\!\left(R_r^c h_{t-1} + I_r^c x_t^c\right)$$
  $$e_t^c = \tanh\!\left(r_t^c \circ (R_e^c h_{t-1}) + I_e^c x_t^c\right)$$
  $$h_t^c = u_t^c \circ h_{t-1}^c + (1 - u_t^c) \circ e_t^c$$
  （注：上式按标准 GRU 逻辑书写；原论文/PPT 框图中 $I_u^c$ 处存在印刷小误写为 $I_u^r$，$h_{t-1}^c$ 处简写为 $h_{t-1}$，详见文末勘误。）
- **输出头**：令 $y_c = h_t^c$，经过两层线性变换（中间加 ReLU）和 Softmax，得到 $c_t$ 的 256 维概率分布：
  $$P(c_t) = \text{softmax}\!\left(O_2\, \text{relu}(O_1 y_c)\right)$$

![WaveRNN Coarse 分支架构：基于 GRU 变体由上一时刻状态与采样点预测 Coarse 8-bit](slides/21_wavernn_model_coarse.webp)

#### （2）Fine 分支（预测低位字节 $f_t$）
- 结构与 Coarse 分支完全对称，使用另一组 $\text{GRU}'$ 权重；
- **唯一且关键的区别在于输入**：Fine 分支的输入 $x_t^f = [c_{t-1}, f_{t-1}, \mathbf{c_t}]$ **不仅吃上一时刻的 $c_{t-1}, f_{t-1}$，还把刚刚在同一时刻预测出来的 Coarse 字节 $c_t$ 一并喂进来**！因为只有先确定了高位大致在哪，预测低位精细值才有意义；
- 最终经过两层线性层 + Softmax 输出 $P(f_t) = \text{softmax}(O_4\, \text{relu}(O_3 y_f))$，将 $c_t$ 与 $f_t$ 拼合即得当前时刻的 16-bit 采样点 $x_t$。

> **助教提醒**：WaveRNN 原论文中实际上就只给出了这两张结构示意图，并未事无巨细地写死超参数和全部实现细节，因此 GitHub 上有各式各样的开源实现版本（例如直接用单层标准 GRU 配合声学特征上采样网络），大家工程落地时可以多参考对比。

![WaveRNN Fine 分支架构：额外将当前步刚生成的 Coarse 字节 ct 拼入输入，预测 Fine 8-bit](slides/22_wavernn_model_fine.webp)

### 4.3 WaveRNN 的两大极致加速黑科技（Speed Up）

即便用上了轻量 GRU，标准自回归逐点生成在移动端依然吃力。WaveRNN 论文进一步提出了两项工程加速技术，**直接实现了在手机 CPU 上 Real-time（实时）合成语音，完全不需要 GPU**！

1. **Sparse WaveRNN（稀疏化剪枝）**：
   - **Weight Sparsification Method（权重剪枝）**：在训练过程中把绝对值较小的权重直接置零裁掉（通常可以剪掉 90% 以上的参数），大幅削减乘加运算量；
   - **Structured Sparsity（结构化稀疏）**：不是杂乱无章地零散置零，而是按块（Block）成片置零，以便底层 SIMD / 硬件矩阵库能够真正跳过零块计算、将理论稀疏度转化为实打实的推理加速。
2. **Subscale WaveRNN（子尺度折叠并行采样）**：
   - **传统自回归**：把一维音频按 $1 \to 2 \to 3 \to 4 \to \dots$ 逐点串行生成，并行度为 1；
   - **Subscale 折叠思路**：如图所示，把一维长波形**按固定步长（例如每行 8 个点）折叠成二维矩阵**：第一行是 $1 \sim 8$，第二行是 $9 \sim 16$，第三行是 $17 \sim 24 \dots$；
   - **Batched Sampling（批量并行生成）**：生成时不再按 $1 \to 2 \to 3$ 串行，而是**沿着列方向多路同时推进**——例如同时生成第 1 列（$1 \to 9 \to 17 \dots$）、第 5 列（$5 \to 13 \to 21 \dots$）等 **8 路子序列（Batched Sampling）**，利用合理的错位依赖设计（Subscale dependency scheme），**直接让生成速度再提升 8 倍**！

![WaveRNN 加速方案：Sparse 权重结构化剪枝与 Subscale 折叠 8 倍并行采样，实现手机 CPU 实时运行](slides/23_wavernn_speedup.webp)

---

## 五、WaveGlow：彻底抛弃自回归的 Flow-Based 声码器

前面介绍的 **WaveNet、FFTNet、WaveRNN** 虽然音质不断精进、速度也在逐步优化，但它们**本质上全都是 Autoregressive（自回归）模型**——受限于「必须先算出第 $t-1$ 个点才能算第 $t$ 个点」的串行诅咒，很难充分利用现代 GPU 强大的并行算力。

于是研究者提出了一个根本性的问题：**能不能彻底摆脱自回归，一次性并行生成整段音频波形？** **WaveGlow**（由 Nvidia 提出，结合了 Glow 与 WaveNet 的思想）正是基于 **Flow-based Generative Model（基于流的生成模型）** 的代表作。

### 5.1 Flow-Based Model 与 GAN 的核心区别

助教通过与大家熟悉的 **GAN（生成对抗网络）** 做对比，直观引出 Flow-based Model：

- **GAN**：包含**两个独立网络**——判别器 $D(\mathbf{x})$ 负责区分真实数据 $\mathbf{x}$ 与生成数据 $\mathbf{x}'$，生成器 $G(\mathbf{z})$ 负责从噪声 $\mathbf{z}$ 生成逼真的 $\mathbf{x}'$ 来骗过 $D$；训练目标是极小极大博弈（Minimax classification error loss），没有显式的精确似然函数。
- **Flow-Based Generative Model**：**全程只有一个网络 $f$**，它被精心设计成一个**严格可逆（Invertible / Bijective）的双向映射**，连接真实数据分布 $\mathbf{x}$ 与我们自己选定的简单先验分布 $\mathbf{z}$（例如标准高斯分布 $\mathcal{N}(\mathbf{0}, \mathbf{I})$）：
  - **训练阶段（正向 $\mathbf{x} \to \mathbf{z}$）**：输入真实音频 $\mathbf{x}$，通过 $f(\mathbf{x})$ 把它映射成越像标准高斯噪声 $\mathbf{z}$ 越好（最小化负对数似然，Minimize the negative log-likelihood）；
  - **推理阶段（逆向 $\mathbf{z} \to \mathbf{x}'$）**：直接从标准高斯分布采样一整段随机噪声 $\mathbf{z}$，送入**逆函数 $f^{-1}(\mathbf{z})$**，**一次前向传播就直接并行吐出整段音频波形 $\mathbf{x}'$**！

![Flow-Based Model 与 GAN 对比：Flow 只训练一个严格可逆的映射 f，正向训练、逆向一步并行生成](slides/24_flow_vs_gan.webp)

### 5.2 Flow-Based Model 的数学原理与目标函数

从概率论角度，Flow-based Model 的训练目标非常优雅，直接来自**随机变量的变量替换公式（Change of Variables Formula）**：

设真实数据 $\mathbf{x}$ 与潜变量 $\mathbf{z}$ 之间存在一一对应的可逆映射：

$$\mathbf{x} = f^{-1}(\mathbf{z}) \iff \mathbf{z} = f(\mathbf{x})$$

我们指定潜变量 $\mathbf{z} \in \mathbb{R}^D$ 服从 $D$ 维标准正态分布 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，其概率密度函数（PDF）为：

$$q(\mathbf{z}) = \frac{1}{(2\pi)^{D/2}} \exp\!\left(-\frac{1}{2}\|\mathbf{z}\|^2\right)$$

将 $\mathbf{z} = f(\mathbf{x})$ 代入，由多维概率分布的变量替换定理（必须乘上雅可比矩阵行列式的绝对值来补偿空间体积缩放），可得真实数据 $\mathbf{x}$ 的精确概率密度：

$$q(\mathbf{x}) = \frac{1}{(2\pi)^{D/2}} \exp\!\left(-\frac{1}{2}\|f(\mathbf{x})\|^2\right) \left|\det\!\left[\frac{\partial f}{\partial \mathbf{x}}\right]\right|$$

训练时，既然输入的 $\mathbf{x}$ 全是真实世界采集的语音数据，我们自然希望模型赋予这些真实数据的概率 $q(\mathbf{x})$ 越大越好（即**最大化对数似然 $\log q(\mathbf{x})$**，等价于**最小化负对数似然 $-\log q(\mathbf{x})$**）。对上式两边取对数，就得到精确可微的训练目标函数：

$$\log q(\mathbf{x}) = -\frac{D}{2}\log(2\pi) - \frac{1}{2}\|f(\mathbf{x})\|^2 + \log\left|\det\!\left[\frac{\partial f}{\partial \mathbf{x}}\right]\right|$$

由此直接推导出设计网络 $f$ 必须同时满足的**两大硬性约束（Two Properties）**：
1. **$f$ 必须容易求逆（Easily invertible）**：否则训练完 $f(\mathbf{x})$ 后，推理时算不出 $f^{-1}(\mathbf{z})$；
2. **$f$ 的雅可比行列式 $\det\left[\frac{\partial f}{\partial \mathbf{x}}\right]$ 必须容易计算**：一般 $D \times D$ 矩阵求行列式复杂度高达 $O(D^3)$，对几万维的音频完全不可行，必须靠特殊结构把它降到 $O(D)$（例如让雅可比矩阵变成**三角矩阵**，行列式直接等于对角线元素连乘）。

![Flow-Based Model 数学推导：变量替换公式、雅可比行列式对数似然目标函数及 f 的两大设计要求](slides/25_flow_math_objective.webp)

### 5.3 如何设计可逆映射 $f$？——Coupling Layer（耦合层）

怎样构造一个既有强大非线性表达力、又满足「极易求逆 + 雅可比行列式极易计算」的神经网络层？答案是经典的 **Coupling Layer（耦合层）**：

将输入向量 $\mathbf{x}$ 切分成两半 $\mathbf{x} = [\mathbf{x}_1, \mathbf{x}_2]$，经过一层映射得到输出 $\mathbf{h}^{(1)} = [\mathbf{h}_1^{(1)}, \mathbf{h}_2^{(1)}]$：

- **正向变换（Forward）**：上半部分 $\mathbf{x}_1$ **原封不动直接透传**；下半部分 $\mathbf{x}_2$ 加上一个以 $\mathbf{x}_1$ 为输入的任意复杂神经网络 $m(\mathbf{x}_1)$ 的输出：
  $$\begin{cases} \mathbf{h}_1 = \mathbf{x}_1 \\ \mathbf{h}_2 = \mathbf{x}_2 + m(\mathbf{x}_1) \end{cases}$$
- **逆向求解（Inverse）**：完全不需要对神经网络 $m(\cdot)$ 求逆！只需要把正向算出的 $\mathbf{h}_1$ 原样拿回来，再走一遍同一个 $m(\cdot)$ 减掉即可：
  $$\begin{cases} \mathbf{x}_1 = \mathbf{h}_1 \\ \mathbf{x}_2 = \mathbf{h}_2 - m(\mathbf{h}_1) \end{cases}$$
  （注：如果是 **Affine Coupling（仿射耦合）**，即 $\mathbf{h}_2 = s(\mathbf{x}_1) \odot \mathbf{x}_2 + t(\mathbf{x}_1)$，逆运算也仅仅是 $\mathbf{x}_2 = (\mathbf{h}_2 - t(\mathbf{h}_1)) / s(\mathbf{h}_1)$，同样无需对 $s, t$ 求逆，且雅可比矩阵是下三角阵，行列式直接是 $s(\mathbf{x}_1)$ 各元素之积！）
- **多层堆叠与交替混合**：单层耦合中有一半维度没变，只需把很多层可逆变换串起来 $\mathbf{x} = \mathbf{h}^{(0)} \leftrightarrow \mathbf{h}^{(1)} \leftrightarrow \dots \leftrightarrow \mathbf{h}^{(n)} = \mathbf{z}$，并在相邻层之间**交替互换保留上半部分还是下半部分**（或用可逆 $1\times 1$ 卷积打乱通道混合），就能既保证整体严格可逆、雅可比极易计算，又让所有维度充分交互变换！

![Coupling Layer 可逆设计：一半透传、一半由复杂网络变换，无需对神经网络求逆即可精确反推](slides/26_flow_design_coupling.webp)

### 5.4 WaveGlow 完整架构解析

理解了 Flow-based Model 后，**WaveGlow** 的完整架构就一目了然了：

1. **Squeeze to Vectors（维度折叠，类似 Subscale 思路）**：
   - 假设训练时输入 1 秒 16 kHz 的音频 $\mathbf{x}$，原始形状是 `(16000)`；
   - WaveGlow 先把它 **Squeeze（重排折叠）** 成 **`(8, 2000)`**（即每 8 个相邻采样点打包成 1 个 8 维向量，共 2,000 个时间步）。
   - **为什么不能直接对 16,000 切一半变成左 8,000 和右 8,000？** 助教给出了非常精准的直觉解释：如果直接从时间正中间一刀切，左边 8,000 点是前 0.5 秒、右边 8,000 点是后 0.5 秒，**两者在时间上相隔太远、局部相关性极弱**，拿前 0.5 秒去预测后 0.5 秒的仿射变换极难学好！而折叠成 `(8, 2000)` 后再按通道切成 **`(4, 2000)` 和 `(4, 2000)`**，两个分支在每个时间步上都是**紧挨着的相邻采样点**，相关性极强！
2. **12 层可逆流块（$\times 12$）**：每层依次包含两个可逆子模块：
   - **Invertible $1\times 1$ Convolution（可逆 $1\times 1$ 卷积）**：借鉴 Glow 的设计，用来在 8 个通道之间灵活混合信息（替代固定奇偶切分），其权重是一个 $8\times 8$ 可逆方阵，求逆与算行列式开销极小；
   - **Affine Coupling Layer（仿射耦合层）**：
     - 将 `(8, 2000)` 按通道对半拆成 $\mathbf{x}_a$ `(4, 2000)` 和 $\mathbf{x}_b$ `(4, 2000)`；
     - $\mathbf{x}_a$ 直接透传输出；
     - 同时把 $\mathbf{x}_a$ 和 **Upsampled Mel-spectrogram（上采样后的梅尔频谱图，作为条件输入）** 一起送入核心变换网络 **`WN`**（即一个**非因果的 WaveNet 风格空洞卷积模块**——这也正是 **WaveGlow = WaveNet + Glow** 名字的由来！）；
     - `WN` 输出缩放系数与平移偏置，送入 `affine xform` 对 $\mathbf{x}_b$ 做仿射变换得到 $\mathbf{x}_b'$，再与 $\mathbf{x}_a$ 拼回。
   - **早退输出（Early Output / Multi-scale 虚线箭头 $z$）**：每隔几层会提前分出一部分通道直接作为最终高斯潜变量 $\mathbf{z}$ 的一部分输出，既减轻后续层计算量，也有利于多尺度梯度回传。
3. **训练与推理**：
   - 训练时正向走完整流程，用上一节的极大似然目标函数端到端优化；
   - 推理时给定目标 Mel-spectrogram 和一整段随机采样的高斯噪声 $\mathbf{z}$，将整个网络倒过来走一遍 $f^{-1}(\mathbf{z})$，**一次性并行吐出整段高质量音频波形**！

![WaveGlow 完整架构：Squeeze 折叠为 (8,2000)、12 层 Invertible 1x1 Conv 与内嵌 WN 的 Affine Coupling Layer](slides/27_waveglow_architecture.webp)

### 5.5 WaveGlow 的优势与致命痛点

- **最大优势——推理速度远超实时**：得益于非自回归全并行架构，WaveGlow 在 GPU 上合成语音的速度**高达 520 kHz**，比 16 kHz 实时标准快了 **30 倍以上**！
- **致命痛点——极难训练、算力门槛极高**：因为没有任何显式压缩（必须全程保持双射同维映射，网络极深极宽），WaveGlow 极其吃显存和算力。**Nvidia 原论文动用了 8 张 Nvidia GV100 GPU 才把模型训练出来**（助教幽默补充：查了一下当时一张 GV100 就要约 35 万新台币，普通实验室根本玩不起）。

![WaveGlow 阶段小结：推理远超实时，但原论文需 8 张 Nvidia GV100 GPU 训练，训练极其困难](slides/28_waveglow_conclusion.webp)

---

## 六、全讲总结：四大神经声码器横向对比与未来方向

在课程最后，助教从**音质（Quality）**、**训练速度（Training Speed）**、**推理速度（Inference Speed）** 三个维度，对本讲涉及的全部 Vocoder 做了一份极具参考价值的权威总结：

| 对比维度 | 结论 / 量化排序 | 关键说明 |
| :--- | :--- | :--- |
| **生成音质（Quality）** | **$\text{WaveNet} > \text{其他模型}$** | 最早提出的 WaveNet 依然是音质天花板 |
| **训练速度（Training Speed）** | **$\text{WaveRNN} \ge \text{WaveNet} \ge \text{FFTNet} \gg \text{WaveGlow}$** | 自回归模型靠 Teacher Forcing 可并行训练，速度普遍较快；WaveGlow 极慢极难训 |
| **推理速度（Inference Speed）** | **$\text{WaveGlow (520 kHz)} \gg \text{Real-time (16 kHz)} > \text{WaveRNN} \ge \text{FFTNet} \gg \text{WaveNet (0.11 kHz)}$** | 未经深度优化的自回归模型均达不到 16 kHz 实时；WaveNet 0.11 kHz 意味着生 1 秒音频需约 2 分钟 |
| **传统算法参考** | **高度优化的 Griffin-Lim：$\mathbf{507\text{ kHz}}$** | 速度与 WaveGlow 相当，但音质明显发闷失真 |

**2020 年当下神经声码器领域的真实困境与研究方向**：
1. **现状痛点**：「**要么推理太慢（如 WaveNet），要么太难训练（如 WaveGlow）**」；
2. **高度依赖底层工程优化**：无论是 WaveRNN 的结构化稀疏 + Subscale，还是 Griffin-Lim 的 507 kHz，想要真正实用都离不开极其硬核的底层代码优化；
3. **未来核心研究方向**：如何设计出一个**同时兼顾「推理快（Fast）、音质高（High Quality）、好训练（Easy-to-train）」**的神经声码器（注：这也正预示了 2020 年前后兴起的 GAN-based Vocoder 如 MelGAN、Parallel WaveGAN、HiFi-GAN 的爆发方向）。

![全讲横向总结：Quality、Training Speed、Inference Speed 量化对比与领域未来研究方向](slides/29_overall_conclusion.webp)

---

## 七、核心直觉与工程经验

1. **为什么声学任务要「两阶段解耦（Acoustic Model + Vocoder）」？**  
   Spectrogram 的振幅结构清晰平滑，而相位像白噪声一样难以直接预测。把「文本/源语音 $\to$ Spectrogram」和「Spectrogram $\to$ Waveform」拆成两个独立模块，既让上游模型专注于低维规整的特征预测，又让高质量 Vocoder 可以在 TTS、VC、SE（语音增强）等多个任务间无痛复用。
2. **自回归模型（WaveNet / FFTNet / WaveRNN）的共同规律与加速思路**：
   - **训练快（Teacher Forcing 全并行）、推理慢（逐点串行）**是所有自回归声码器的共性；
   - **感受野设计**：音频采样率极高（16 kHz+），必须用**指数级感受野扩张**（WaveNet 的 Dilation $= 1,2,4,8$ 或 FFTNet 的二叉树二分折半），或用 **RNN 隐藏状态**（WaveRNN）来捕获长程声学依赖；
   - **输出维度压缩**：16-bit 直接做 65,536 类 Softmax 不可行，工程上主要有两条路——WaveNet 的 **$\mu$-law 有损压缩到 8-bit（256 类）**，或 WaveRNN 的 **Dual Softmax 无损拆成 Coarse + Fine 双 8-bit**；
   - **训练技巧的杠杆极大**：FFTNet 证明，**Injected Noise（抗 Exposure Bias）+ Conditional Sampling + Post-synthesis Denoising + Zero Padding** 能让 WaveNet 和 FFTNet 的 MOS 分数同时暴涨 0.6～1.1 分，是自回归波形生成必用的工程利器；
   - **论文宣称的速度要打折看**：FFTNet 宣称 CPU 实时但社区难以复现；WaveRNN 真正做到手机 CPU 实时靠的不仅是网络变小，更依赖 **Structured Sparsity（结构化稀疏剪枝）** 与 **Subscale 折叠 8 路并行采样** 的底层优化。
3. **非自回归 Flow-based 模型（WaveGlow）的直觉与取舍**：
   - 用**严格可逆的双射变换**取代自回归，在推理时一步从高斯噪声并行为整段波形，实现 **520 kHz（32 倍实时）** 的惊人速度；
   - **Squeeze 折叠的物理直觉至关重要**：对一维音频做 Coupling 切分时，绝不能按时间前后一刀切（相距太远无相关性），必须先 Squeeze 折叠成 `(8, 2000)` 再按通道切成两个 `(4, 2000)`，让两个分支在每个时间步上紧邻互补；
   - **工程代价**：双射约束禁止信息降维，导致模型极度吃显存和算力（8×GV100），实际业务中往往是**直接下载大厂开源的预训练权重拿来做推理或微调**，极少从头训练。

---

## 八、公式与数字核对 / PPT 与口播勘误

为了确保学习笔记严谨无误，以下逐一核对本讲核心公式、关键数字，并列出原视频 PPT 排版与助教口播中的几处小瑕疵：

### 8.1 关键公式与核心数字核对表

| 项目 | 准确公式 / 数值 | 所在章节 |
| :--- | :--- | :--- |
| STFT 复数极坐标分解 | $\text{STFT}\{x\} = X(t, f) = A_{t,f}\, e^{i\theta_{t,f}}$ | 第一节 |
| WaveNet 自回归联合概率 | $p(\mathbf{x}) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1})$ | 第二节 |
| 16-bit 整数范围与类别数 | $[-32768, 32767]$，共 $65,536$ 类；压缩后 8-bit 为 $[0, 255]$，共 $256$ 类 | 第二节 |
| $\mu$-law 压扩变换 | $f(x_t) = \text{sign}(x_t)\frac{\ln(1+\mu|x_t|)}{\ln(1+\mu)},\ \mu=255$ | 第二节 |
| Gated Activation Unit | $\mathbf{z} = \tanh(W_{f,k}*\mathbf{x}) \odot \sigma(W_{g,k}*\mathbf{x})$ | 第二节 |
| WaveNet Global / Local Conditioning | Global: $+V_{f,k}^T\mathbf{h},\ +V_{g,k}^T\mathbf{h}$；Local: $+V_{f,k}*\mathbf{y},\ +V_{g,k}*\mathbf{y}$ | 第二节 |
| FFTNet 单层前向与条件注入 | $z = (W_L*x_L + W_R*x_R) + (V_L*h_L + V_R*h_R),\ x = \text{ReLU}(\text{conv1x1}(\text{ReLU}(z)))$ | 第三节 |
| FFTNet MOS 评测数据 | MLSA: **3.16**，WN: **3.77**，FFT: **3.16**，WN+: **4.35**，FFT+: **4.27**，Real: **4.57** | 第三节 |
| WaveRNN Dual Softmax | $16\text{ bits } (0\sim 65535) \to \text{Coarse } c_t\ (0\sim 255) + \text{Fine } f_t\ (0\sim 255)$ | 第四节 |
| Flow-based 对数似然目标函数 | $\log q(\mathbf{x}) = -\frac{D}{2}\log(2\pi) - \frac{1}{2}\|f(\mathbf{x})\|^2 + \log\left|\det\!\left[\frac{\partial f}{\partial \mathbf{x}}\right]\right|$ | 第五节 |
| WaveGlow 关键维度与层数 | 输入 `(16000)` $\xrightarrow{\text{squeeze}}$ `(8, 2000)` $\xrightarrow{\text{split}}$ 两个 `(4, 2000)`；流块堆叠 **$\times 12$**；训练硬件 **8×Nvidia GV100** | 第五节 |
| 推理速度量化对比 | Real-time: **16 kHz**；WaveGlow: **520 kHz**；高度优化 Griffin-Lim: **507 kHz**；WaveNet: **0.11 kHz**（生 1 秒约需 2 分钟） | 第六节 |

### 8.2 PPT 拼写与助教口播勘误

1. **口播优化方向口误（36:14 处）**：助教指着红框中的对数似然 $\log q(\mathbf{x})$ 口播说“把这个东西 minimize 它就好了”。实际上，红框里是**正的对数似然 $\log q(\mathbf{x})$，训练时应当 Maximize（最大化）**；若要 Minimize，则应最小化**负对数似然 $-\log q(\mathbf{x})$**（该页顶部英文写的是正确的 *minimize the negative log-likelihood*）。
2. **PPT 标题拼写错误（Slide 10 / 13:04 处）**：标题写成了 `Casual Convolution`（休闲卷积），正确术语应为 **`Causal Convolution`**（因果卷积）。
3. **PPT 单词拼写小误（Slide 09 / 10:08 处）**：`not scalers` 应为 `not scalars`；`Dimention of the softmax lalyer` 应为 `Dimension of the softmax layer`。
4. **WaveRNN 框图下标笔误（Slide 21 / 28:50 处）**：原论文转引的 Coarse 架构图中，更新门 $u_t^c$ 公式内的输入权重印刷为 $I_u^r$（应为 $I_u^c$），且状态更新 $h_t^c = u_t^c \circ h_{t-1} + (1-u_t^c)\circ e_t^c$ 中第一项维度应对应上一时刻的 Coarse 隐状态 $h_{t-1}^c$。
5. **Flow-based 示意图符号小误（Slide 24 / 32:46 处）**：对比图中右侧 Inverse 框内误标为 $f^{-1}(\mathbf{x})$，紧接着在 Slide 25 与 Slide 26 中均已正确写作 **$f^{-1}(\mathbf{z})$**。
6. **GV100 价格币种说明（42:10 处）**：助教口播“一张 GV100 大概要 35 万左右”，系台湾地区使用的**新台币（约 35 万 TWD）**，折合当时约 1 万美元 / 7～8 万人民币。
