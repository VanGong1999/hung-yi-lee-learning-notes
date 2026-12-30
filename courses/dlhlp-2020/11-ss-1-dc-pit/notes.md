# 李宏毅《DLHLP 2020》第 11 讲：Speech Separation (1/2) — Deep Clustering, PIT

> **课程信息**：台湾大学李宏毅（Hung-Yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》第 11 讲（部分幻灯片来自助教杨靖平、实验音频来自吴元魁同学）
> **原视频**：[DLHLP 2020 Speech Separation (1/2) - Deep Clustering, PIT](https://www.youtube.com/watch?v=tovg5ZxNgIo)（时长 51:55）
> **本讲核心主线**：从**鸡尾酒会效应**出发定义语音分离任务与数据构造 $\to$ 剖析客观评估指标 **SNR** 的缺陷并推导 **SI-SDR（Scale-Invariant SDR）** $\to$ 揭示语者无关语音分离的根本瓶颈 **Permutation Problem（置换问题）** $\to$ 详解利用频谱遮罩（Masking / IBM）规避置换问题的 **Deep Clustering** $\to$ 详解真正实现端到端训练的 **Permutation Invariant Training（PIT）** 及其训练不稳定性与级联改进实验。

![第 11 讲封面：Speech Separation](slides/slide_01_cover.webp)

---

## 一、任务定义：从鸡尾酒会效应到语音分离

### 1.1 鸡尾酒会效应（Cocktail Party Effect）

人类听觉系统具有一项极其神奇的能力：当我们身处嘈杂环境——周围同时有其他人说话、舞龙舞狮、汽车鸣笛、甚至闪电打雷——**人类依然可以主动将注意力集中在某一个目标说话人的声音上，无视外界各种杂讯，把想听的语音信号从混合声场中抽取出来**。这种现象在心理学与声学中被称为**鸡尾酒会效应（Cocktail Party Effect）**。

**Speech Separation（语音分离）**研究的核心目标，就是让机器也能具备类似人类的能力：**从充满干扰的混合声音信号中，把目标语音信息干净地抽取出来**。

![鸡尾酒会效应与 Speech Separation 任务背景](slides/slide_02_cocktail_party.webp)

### 1.2 语音分离的两大子类：Speech Enhancement vs. Speaker Separation

李宏毅老师将广义的 Speech Separation 划分为两个典型子任务：

1. **Speech Enhancement（语音增强 / 去噪，Denoising）**：
   - 本质是 **Speech vs. Non-speech Separation（人声与非人声分离）**。
   - 场景假设：当前只有**一个说话人**在讲话，周围存在大量**非人类语音**的噪声干扰（如车声、雷声、音乐声、敲击声等），目标是把唯一的人声干净地抽取出来。

![Speech Enhancement：人声与非人声分离（去噪）](slides/slide_03_speech_enhancement.webp)

2. **Speaker Separation（语者分离 / 多人语音分离）**：
   - 本质是 **Multi-speaker Talking（多人同时说话的分离）**。
   - 场景假设：同一时刻有多位说话人同时发声（例如一位女生、一位男生和一个小孩同时说话），机器需要将**每一个说话人各自的语音信号完整分离开来**，之后才能自由选择要专注听哪一个人的声音。
   - 课程作业以及本讲后续所有技术推导，都聚焦在更具挑战性的 **Speaker Separation** 任务上。

![Speaker Separation：多说话人同时发声的分离](slides/slide_04_speaker_separation_multi.webp)

---

## 二、问题设定、模型特性与训练数据构造

### 2.1 本讲的四大简化设定

为了把核心原理讲清楚，本讲的 Speaker Separation 设定聚焦在以下四个条件：

1. **输入输出形式**：输入是一段混合语音信号（Mixed audio，由两段独立语音直接叠加而成），输出是两段分离后的语音信号，属于典型的 **Audio-to-Audio** 任务。
2. **聚焦双语者（Two Speakers）**：讲解举例均以 $K = 2$ 个说话人混合为例。但老师特别强调，**同样的思想可以无缝推广到多说话人（$K$ 个语者混合就输出 $K$ 段语音信号）**。
3. **单一麦克风（Single Microphone）**：模型只能听到**单通道**的一段混合录音，无法利用麦克风阵列的空间到达时间差（TDOA）或波束成形信息（多麦克风方案会在后续课程中简单补充）。
4. **语者无关训练（Speaker Independent Training）**：**训练集中的说话人与测试集中的说话人是完全不相交的两群人**。例如训练时模型只听过语者 A、B、C、D 的声音，测试时面对的是从未听过的语者 E、F、G、H。如果训练和测试是同一批说话人，则称为 **Speaker Dependent Training**；显然，**Speaker Independent 难度远高于 Speaker Dependent**，但也才是真实场景中真正有用的设定。

### 2.2 为什么通常不需要 Seq2Seq 模型？

与语音识别（ASR）或语音合成（TTS）不同，在 Speaker Separation 中，**输入混合语音的长度与输出的每一段分离语音的长度完全相等**——因为分离只是把原本叠加在一起的两段等长波形重新拆开。

因此，**一般做 Speaker Separation 用不上 Sequence-to-Sequence（Seq2Seq）模型，用 Seq2Seq 属于「杀鸡用牛刀」**。Seq2Seq 的真正强项在于解决**输入序列与输出序列长度不一致**的对齐问题；当输入输出天然等长且逐帧对应时，直接用非自回归的帧级映射网络（如 BLSTM、Conv-TasNet 等）即可。

> **课堂趣闻（Google Seq2Seq 论文）**：老师提到此前 Google 曾发表一篇用 Seq2Seq 做 Speaker Separation 的论文。作者私下跟老师坦言，他们自己也完全清楚在这上面用 Seq2Seq 是杀鸡用牛刀、并无必要，这么做主要是为了展示 Seq2Seq 架构的通用性与神奇之处；而且作者观察到一个有趣的现象——**Seq2Seq 模型在还没学会怎么把两个人声分开之前，第一件学会的事情就是「输出长度必须等于输入长度」**。

### 2.3 成对训练数据的极简构造方式

从机器学习的角度看，训练监督模型最关键的是能否拿到**成对的输入输出数据（Paired Data）**。在上一讲的 Voice Conversion（语音转换）中，很难收集两个人说完全相同内容的平行语料，因此不得不引入复杂的特征解耦（Feature Disentanglement）或循环一致性方法。

但 **Speaker Separation 构造训练数据非常容易**：
- **完全不需要**刻意去录真实的多人混叠录音，也**不需要**找标注员去人工标注混合录音对应的干净原声。
- 只需要收集大量**单一说话人的干净录音**，从中随机两两抽取并直接**相加混合（Mixed = Blue + Red）**，即可自动生成任意规模的混合语音，且**参与混合的那两段原始干净录音就是天然的 Ground Truth**。

![Speaker Separation 问题设定、等长特性与训练数据构造](slides/slide_05_problem_setup_and_data.webp)

---

## 三、客观评估指标：从 SNR 到 SI-SDR、PESQ 与 STOI

与 Voice Conversion 缺乏唯一标准答案、只能依赖人工主观评测不同，**Speaker Separation 拥有明确的 Ground Truth（混合前的原始干净语音），因此可以进行严谨的客观评估**。

在以下公式中，每段语音信号 $X$ 都视为一个**极高维的时域波形向量**（例如 16 kHz 采样率下，1 秒钟语音就是一个 16,000 维的向量）：
- $\hat{X}$：真实答案（Ground Truth）语音向量；
- $X^*$：分离模型输出的预测语音向量（Model Output）。

### 3.1 信噪比（SNR）及其两大缺陷

最直观的想法是计算模型输出与真实答案之间的**信噪比（Signal-to-Noise Ratio, SNR）**。定义误差向量为：

$$E = \hat{X} - X^*$$

则 SNR 定义为真实信号能量与误差能量之比的对数形式（单位为 dB）：

$$\text{SNR} = 10 \log_{10} \frac{\|\hat{X}\|^2}{\|E\|^2} = 10 \log_{10} \frac{\|\hat{X}\|^2}{\|\hat{X} - X^*\|^2}$$

当误差 $E = 0$ 时，$\text{SNR} = +\infty$；误差越小，SNR 越大。

然而，**直接把 SNR 用在 Speaker Separation 上存在两个致命缺陷**：

1. **缺陷一：完全干净但音量偏小的输出会被严重误判为低分**
   - 如图所示，若模型输出 $X^*$ 与真实语音 $\hat{X}$ **完全平行**（方向完全一致，波形内容一模一样），只是幅值稍小（听起来只是小声了一点，只要把音量调大就和原声 100% 相同）。
   - 此时误差向量 $E = \hat{X} - X^*$ 依然很大，导致算出来的 SNR 很低，与人类听感严重背离。
2. **缺陷二：什么都没做、单纯把输出音量调大，反而能让 SNR 凭空上升**
   - 如图所示，当 $X^*$ 与 $\hat{X}$ 存在夹角且 $X^*$ 较短时，误差 $E$ 较大；如果模型分离质量毫无提升，仅仅将输出向量 $X^*$ 沿原方向拉长（即单纯放大音量），只要拉长到接近正交投影点，误差向量 $E$ 的长度就会直接缩短，SNR 随之上升。
   - **一个仅靠调大音量就能刷高分数的指标，显然不是好的语音分离评估指标**。

![SNR 定义及其对音量缩放敏感的两大缺陷](slides/slide_06_eval_snr.webp)

### 3.2 尺度不变信号失真比（SI-SDR / SI-SNR）

为了彻底消除音量缩放（Scaling）对评估结果的影响，学术界在语音分离文献中普遍采用 **Scale-Invariant Signal-to-Distortion Ratio（SI-SDR）**；老师也特别提醒，不少论文里将**完全相同的公式**称为 **SI-SNR（Scale-Invariant SNR）**，看到这两个名字时知道它们是同一个指标即可。

**SI-SDR 的几何推导（线性代数正交投影）**：
将模型输出向量 $X^*$ 正交投影到真实语音向量 $\hat{X}$ 的方向上，分解为两个相互垂直的分量：

1. **目标信号分量（与 $\hat{X}$ 平行的投影向量）**：

$$X_T = \frac{X^* \cdot \hat{X}}{\|\hat{X}\|^2} \hat{X}$$

2. **正交误差分量（与 $\hat{X}$ 垂直的残差向量）**：

$$X_E = X^* - X_T$$

满足 $X_T + X_E = X^*$ 且 $X_T \perp X_E$。基于此，定义 **SI-SDR** 为：

$$\text{SI-SDR} = 10 \log_{10} \frac{\|X_T\|^2}{\|X_E\|^2}$$

**检验 SI-SDR 如何修复 SNR 的两大缺陷**：

1. **平行但音量不同的情况**：若 $X^*$ 与 $\hat{X}$ 完全平行（无论声音多大或多小），则投影 $X_T = X^*$，正交误差 $X_E = 0$，因此 $\text{SI-SDR} = +\infty$，准确反映「分离结果完美」。

![SI-SDR 的正交投影定义及平行向量得分为无穷大](slides/slide_07_eval_sisdr_def.webp)

2. **尺度不变性（Scale Invariance）证明**：若将模型输出整体乘以任意非零常数 $k$（即音量缩放 $k$ 倍：$X^* \mapsto k X^*$），则投影分量与正交误差分量会同时缩放 $k$ 倍（$X_T \mapsto k X_T$，$X_E \mapsto k X_E$）：

$$\text{SI-SDR}(k X^*, \hat{X}) = 10 \log_{10} \frac{\|k X_T\|^2}{\|k X_E\|^2} = 10 \log_{10} \frac{k^2 \|X_T\|^2}{k^2 \|X_E\|^2} = 10 \log_{10} \frac{\|X_T\|^2}{\|X_E\|^2}$$

**分子分母中的 $k^2$ 完全抵消，因此单纯调大或调小输出音量不会对 SI-SDR 产生任何影响**。从几何上看，SI-SDR 本质上只取决于 $X^*$ 与 $\hat{X}$ 之间的**夹角 $\theta$**（事实上 $\frac{\|X_T\|^2}{\|X_E\|^2} = \cot^2 \theta$）：夹角越小（越平行），SI-SDR 越高；越接近垂直，SI-SDR 越低。

![SI-SDR 尺度不变性证明：输出乘以常数 k 得分完全不变](slides/slide_08_eval_sisdr_scale_invariance.webp)

### 3.3 SI-SDR 提升量（$\text{SI-SDR}_i$）与感知指标（PESQ / STOI）

在实际论文中，研究者更常报告的不是分离后的绝对 SI-SDR，而是 **SI-SDR Improvement（SI-SDR 提升量，简写为 $\text{SI-SDR}_i$ 或 $\text{SDR}_i$）**：
- $\text{SI-SDR}_1$：直接拿**未分离的混合语音（Mixed audio）**与目标真实语音计算的 SI-SDR；
- $\text{SI-SDR}_2$：拿**分离模型输出的语音**与目标真实语音计算的 SI-SDR；
- **提升量公式**：

$$\text{SI-SDR}_i = \text{SI-SDR}_2 - \text{SI-SDR}_1$$

**为什么要看提升量而不是绝对值？** 因为如果某条测试样本中干扰说话人（红色语音）本身的能量就很小，那么未分离时的 $\text{SI-SDR}_1$ 本来就已经很高，此时即使分离后的 $\text{SI-SDR}_2$ 绝对值看起来很大，模型实际带来的进步可能微乎其微。用差值 $\text{SI-SDR}_i$ 才能公平衡量模型的真实分离增益（通常为正值）。

除 SI-SDR 外，语音领域还有两类基于人类听觉生理与大量用户实验设计出的复杂感知指标：
- **PESQ（Perceptual Evaluation of Speech Quality）**：评估语音的**音质（Quality）**，取值范围为 **$-0.5$ 到 $4.5$**（越高越好）；
- **STOI（Short-Time Objective Intelligibility）**：评估语音的**可懂度 / 可理解程度（Intelligibility）**，取值范围为 **$0$ 到 $1$**（越高越好）。

![SI-SDRi 提升量定义及 PESQ、STOI 感知评估指标](slides/slide_09_eval_sisdri_pesq_stoi.webp)

---

## 四、语者无关训练的核心难题：Permutation Problem（置换问题）

讲完数据构造和评估指标后，表面上看起来 Speaker Separation 似乎已经「结束了」：
- 既然输入混合语音、输出两段语音 $(X_1, X_2)$，而且我们有成对数据；
- 如果模型输出的是声学特征序列（Spectrogram 矩阵），就用 $L_1$ 或 $L_2$ 距离作为损失函数；
- 如果模型足够强可以直接输出时域波形，由于 **SI-SDR 本身是可微分的（Differentiable）**，甚至可以直接以最大化 SI-SDR（最小化 $-\text{SI-SDR}$）为目标端到端训练。

**但此时会冒出一个极其棘手的神秘问题——Permutation Problem（置换问题 / 标签排列歧义）**。

### 4.1 为什么会出现标签冲突？

对于一条红蓝混合语音，模型有两个输出端 $X_1$（上）和 $X_2$（下）。我们面临一个根本疑问：**凭什么规定红色语音作为 $X_1$ 的 Ground Truth、蓝色语音作为 $X_2$ 的 Ground Truth？为什么不能反过来让蓝色在上、红色在下？**

- **在 Speaker Dependent（固定语者）设定下，这不是问题**：如果训练集和测试集永远只有红色和蓝色这两个固定说话人，只要事先人为约定「红色永远走 $X_1$、蓝色永远走 $X_2$」并在训练中保持一致即可。
- **但在 Speaker Independent（语者无关）设定下，这会引发致命矛盾**：训练集中包含成百上千位互不相同的说话人（例如第一条样本是蓝+红，第二条样本是绿+黄）。

![Permutation Problem 的引入：语者无关训练包含大量不同说话人](slides/slide_10_permutation_problem_intro.webp)

假设我们随手为每条训练样本指定摆放顺序：
- 样本 1（蓝=男声，红=女声）：把红（女声）放上面 $X_1$，蓝（男声）放下面 $X_2$；模型刚学到「$X_1$ 负责输出女声，$X_2$ 负责输出男声」。
- 样本 2（绿=女声，黄=男声）：如果恰好把黄（男声）放上面 $X_1$，绿（女声）放下面 $X_2$；你又强行告诉模型「$X_1$ 要输出男声，$X_2$ 要输出女声」。
- **后果**：面对同样是「一男一女混合」的输入，监督信号互相打架，神经网络会彻底困惑、梯度互相抵消，根本无法收敛。

### 4.2 为什么人为启发式规则（性别 / 音高 / 能量）都无法根治？

直觉上大家可能会尝试用人为规则固定顺序，但每种规则都有明显漏洞：
1. **按性别分（Gender）**：认为「男声低沉放上面、女声高亢放下面」。但首先，并非所有男声都低沉、女声都高亢；其次，如果混合录音是**两个男生**或**两个女生**同时说话，性别规则直接失效。
2. **按音高分（Pitch）**：认为「音高高的放上面、音高低的放下面」。但如果两位说话人的平均音高非常接近（甚至几乎一样高），排序就会在边界附近剧烈抖动，造成标注不一致。
3. **按能量分（Energy）**：能量相近时同样存在严重歧义（文末实验也证明按 Energy 排序效果最差）。

这就是 **Permutation Problem（置换问题）**：对于 $K$ 个说话人的混合，Ground Truth 存在 $K!$ 种合法排列方式（$K=2$ 时有 2 种），**你不知道对每条训练样本应该采用哪一种摆放顺序才不会在整个数据集上产生内部矛盾**。正是因为这个问题，早期深度学习几乎只能做 Speaker Dependent 的语音分离，直到 **Deep Clustering** 和 **PIT** 提出后，语者无关的深度学习语音分离才真正迎来突破。

![置换歧义示例：按性别、音高或能量固定标签顺序都会遇到边界矛盾](slides/slide_11_permutation_ambiguity.webp)

---

## 五、方法一：Masking、Ideal Binary Mask 与 Deep Clustering

第一个成功用深度学习解决 Speaker Independent 语音分离的代表性工作，是 2016 年由三菱电机美国研究实验室（**MERL**）提出的 **Deep Clustering**（Hershey et al., ICASSP 2016）。它巧妙利用了语音分离任务的一个核心结构特性——**Masking（遮罩）**。

### 5.1 为什么用 Masking 而不是直接生成语音？

虽然一般意义上语音分离是「输入矩阵 $X \to$ 输出两个矩阵 $X_1, X_2$」，但直接让网络从零生成两个全新矩阵其实也是「杀鸡用牛刀」。

**核心洞察**：与 Voice Conversion（输入输出差异巨大）不同，在 Speaker Separation 中，**输出的两段语音 $X_1, X_2$ 与输入混合语音 $X$ 高度相似，本质上满足 $X = X_1 + X_2$**——也就是说，只需要从混合语音 $X$ 中「减去一部分成分」就能得到 $X_1$，「减去另一部分成分」就能得到 $X_2$。

因此，语音分离文献中最经典的架构设计是让网络**不直接生成声谱矩阵，而是生成与输入 $X$ 尺寸完全相同的两个遮罩矩阵（Mask）$M_1, M_2$**，然后与输入 $X$ 做**逐元素相乘（Element-wise Product，点乘 $\odot$）**得到分离结果：

$$X_1 = X \odot M_1, \qquad X_2 = X \odot M_2$$

其中，Mask 矩阵里的数值既可以是**连续实数（Continuous Mask / Ratio Mask，如 $[0, 1]$）**，也可以是**二值（Binary Mask，非 $0$ 即 $1$）**。从外部看，整个系统依然是「输入 $X \to$ 输出 $X_1, X_2$」，但内部通过 Masking 强约束了输出必须是输入的子集或加权版本，极大降低了学习难度。

![Masking 机制：网络生成 M1 与 M2，与输入 X 逐元素相乘得到 X1 与 X2](slides/slide_12_masking.webp)

### 5.2 Ideal Binary Mask（IBM，理想二值遮罩）的惊人效果

很多人第一反应会怀疑：**如果 Mask 只能取 $0$ 或 $1$，把混合声谱图的每个格子非此即彼地硬切成「完全保留」或「彻底归零」，不会把声音切碎、听起来很糟糕吗？**

老师用 **Ideal Binary Mask（IBM）** 的真实实验给出了令人震撼的答案：
- 将每段语音表示为**声谱图矩阵（Spectrogram）**（纵轴为频率 $D$，横轴为时间 $T$，每个格子是一个时频单元，即 Time-Frequency bin / grid）。
- 在已知两段原始干净声谱图（蓝色与红色）的前提下，逐格子比较同一位置 $(d, t)$ 上**谁的幅值更大（Which one is larger?）**：
  - 谁大，对应的 IBM 位置就填 **$1$**（表示这个时频格子归该说话人所有）；
  - 谁小，对应的 IBM 位置就填 **$0$**（彻底舍弃）。

从信号处理的严谨角度看，IBM 听起来似乎一点都不「Ideal」：两个声谱相加时，落败的那一方在该格子上其实也有一定能量，硬归给胜出方岂不是既混入了杂质、又丢掉了自己的弱分量？

**但真实听感却颠覆直觉**：课堂现场播放了吴元魁同学基于 TIMIT 语句 *"She had your dark suit in greasy wash water all year"*（一男一女同时读同一句话）所做的 IBM 实验音频：
- 将混合声谱图与男声对应的二值 IBM 做逐元素相乘并还原回波形后，**听起来几乎与原始干净男声一模一样**（老师坦言自己第一次听时甚至怀疑是不是不小心把原声拷贝了两次）。
- 如果把还原后的声谱图画出来，确实能看到大量格子被直接挖空补零，与原声谱图并不相同；但**由于语音信号在时频域具有极强的稀疏性（W-disjoint Orthogonality）以及人耳的听觉掩蔽效应，只要二值 Mask 足够准，听感就已经接近完美**。

![Ideal Binary Mask 构造方式及逐元素相乘还原目标语音的效果](slides/slide_13_ibm_example.webp)

### 5.3 从 IBM 回到 Permutation Problem

在推理（Testing / Inference）时，我们并没有 Ground Truth，无法直接比较谁大谁小，因此需要训练一个 **Mask Generation 模型**，在训练期利用已知的 Ground Truth 计算出 IBM 作为学习目标，让模型学会仅根据混合语音 $X$ 预测 IBM。

然而，**仅仅引入 IBM 并没有解决 Permutation Problem**：因为每条样本依然对应两个互补的二值矩阵（一个矩阵为 $1$ 的位置，另一个矩阵必然为 $0$），网络依然面临「到底哪一个 IBM 算 $M_1$、哪一个算 $M_2$」的排列歧义。Deep Clustering 的天才之处，就在于**绕开直接预测 $M_1, M_2$ 的顺序，把问题转化为时频格子的聚类（Clustering）**。

![将 IBM 作为 Mask Generation 模型的训练目标](slides/slide_14_learning_ibm.webp)

### 5.4 Deep Clustering 的推理（Inference）流程

Deep Clustering（Hershey et al., ICASSP 2016）的核心组件不是 Mask Generator，而是一个可训练的 **Embedding Generation 网络**（论文中使用双向 LSTM）：

1. **输入声谱图**：一段尺寸为 $D \times T$ 的混合语音声谱图矩阵，共有 $D \times T$ 个时频格子（grid）。
2. **Embedding 生成**：将 $D \times T$ 矩阵送入可训练的神经网络（Embedding Generation），网络会综合**每个格子自身的值及其周围上下文格子的信息**，把每个标量格子映射为一个 **$A$ 维的嵌入向量（Embedding Vector）**。整个输出变成一个尺寸为 **$D \times T \times A$ 的三维张量（立方体）**。
3. **K-means 聚类**：取出这 $D \times T$ 个 $A$ 维向量，直接运行 **K-means Clustering**，将它们自动聚成 **$K$ 群**（$K$ 为说话人数量，双语者时 $K = 2$）。聚类原则就是距离相近的向量归为同一群（标为 `1` 或 `2`）。
4. **生成二值 Mask 并分离**：根据聚类标签直接导出 $K$ 张二值 Mask——属于第 1 群的格子在 $M_1$ 中置为 $1$（其余置 $0$），属于第 2 群的格子在 $M_2$ 中置为 $1$（其余置 $0$）；如果 $K = 3$ 则自然生成 3 张 Mask。最后将每张 Mask 与原始输入矩阵 $X$ 逐元素相乘，即完成语音分离。

![Deep Clustering 推理流程：声谱图转嵌入张量后经 K-means 聚类生成二值 Mask](slides/slide_15_deep_clustering_inference.webp)

### 5.5 Deep Clustering 的训练（Training）原理

在标准 Deep Clustering 中，**K-means 是一个固定的非可微聚类算法，不参与梯度更新；整个系统唯一需要训练的只有前面的 Embedding Generation 网络**。（老师补充提到，后续进阶版论文如 Deep Attractor Network 等设法让聚类步骤也可训练，但基础版只训练 Embedding 网络。）

**训练目标极其直观——完全消除了 Permutation Problem**：
在训练阶段，我们可以通过 Ground Truth 事先算出当前混合语音的 IBM。对于任意两个时频格子，我们**完全不需要关心它们具体是「第 1 个说话人」还是「第 2 个说话人」**，只需要看它们在 IBM 中是否属于同一个说话人：

1. **不同说话人的格子 $\to$ 向量拉远（Far away）**：
   - 例如第一行第 2 个格子与第 3 个格子在 IBM 中的取值不同（一个属于红语者，一个属于蓝语者），训练目标就要求 Embedding 网络输出的两个 $A$ 维向量**距离越远越好**，这样在做 K-means 时它们就会被分到**不同的群（Different Clusters）**，最终在 Mask 上呈现一 `0` 一 `1`。

![Deep Clustering 训练直觉一：属于不同说话人的时频格子嵌入向量要尽量拉远](slides/slide_16_dc_training_diff_speakers.webp)

2. **同一说话人的格子 $\to$ 向量拉近（Close）**：
   - 例如第一行第 1 个格子与第 2 个格子在 IBM 中的取值相同（同属红语者），训练目标就要求它们对应的两个 $A$ 维向量**距离越近越好**，这样在做 K-means 时就会被分到**同一个群（Same Clusters）**，最终在 Mask 上同为 `1` 或同为 `0`。

![Deep Clustering 训练直觉二：属于同一说话人的时频格子嵌入向量要尽量拉近](slides/slide_17_dc_training_same_speakers.webp)

> **补充：Deep Clustering 原论文（Hershey et al., ICASSP 2016）的数学损失函数推导**
>
> 为了将上述「同类拉近、异类拉远」写成严格可微且计算高效的损失函数，原论文定义：
> - 令 $N = D \times T$ 为时频格子总数，将所有单位归一化（$\|v_i\|_2 = 1$）后的嵌入向量按行拼成嵌入矩阵 $V \in \mathbb{R}^{N \times A}$；
> - 将真实 IBM 标签按行拼成 one-hot 指示矩阵 $Y \in \{0, 1\}^{N \times K}$（若第 $i$ 个格子归属第 $k$ 个说话人，则 $Y_{i,k} = 1$，其余为 $0$）。
> - 定义**亲和矩阵（Affinity Matrix）**：预测亲和矩阵为 $V V^T \in \mathbb{R}^{N \times N}$（第 $(i,j)$ 项为两格子向量的内积 $v_i^T v_j$），真实亲和矩阵为 $Y Y^T \in \{0, 1\}^{N \times N}$（当且仅当格子 $i, j$ 属于同一说话人时为 $1$，否则为 $0$）。
> - **核心置换不变性**：对 $Y$ 的列做任意说话人顺序置换（$Y \mapsto Y P$，其中 $P$ 为 $K \times K$ 置换矩阵，满足 $P P^T = I$），真实亲和矩阵完全不变：
>
> $$(Y P)(Y P)^T = Y (P P^T) Y^T = Y Y^T$$
>
> - **训练损失函数（Frobenius 范数平方）**：
>
> $$\mathcal{L}_{\text{DC}}(V, Y) = \| V V^T - Y Y^T \|_F^2 = \sum_{i=1}^N \sum_{j=1}^N \left( v_i^T v_j - y_i^T y_j \right)^2$$
>
> - **工程计算技巧（避免 $O(N^2)$ 显存爆炸）**：直接构造 $N \times N$ 矩阵开销极大，利用迹（Trace）的循环性质展开：
>
> $$\| V V^T - Y Y^T \|_F^2 = \| V^T V \|_F^2 - 2 \| V^T Y \|_F^2 + \| Y^T Y \|_F^2$$
>
> 由于 $A \ll N$ 且 $K \ll N$（通常 $A \approx 40$，$K = 2$），矩阵 $V^T V \in \mathbb{R}^{A \times A}$、$V^T Y \in \mathbb{R}^{A \times K}$ 极小，从而将计算与显存复杂度从 $O(N^2)$ 骤降至 **$O(N A^2)$**！

### 5.6 Deep Clustering 的神奇泛化能力、现场 Demo 与核心局限

1. **神奇的跨人数泛化能力（Train on 2, Test on 3）**：
   - 原论文中一个非常惊人的实验结论是：**训练时所有数据都只有 2 个说话人，但测试时输入 3 个说话人的混合录音，只要把 K-means 的聚类数设为 $K = 3$，模型竟然也能把三个人成功分离开！**
   - **背后直觉**：Embedding Generation 网络实际上学会了「根据每个时频格子及其邻域上下文，抽取出代表该格子所属说话人的声学特征向量」。这种局部语者特征表征并不绑定死「2 个人」，因此在测试时遇到 3 个人，嵌入空间中自然会形成 3 团簇，K-means 设 $K=3$ 就能把 3 张 Mask 分出来。

2. **ASRU 2017 冲绳现场 Demo 趣闻**：
   - 老师回忆，2017 年在日本冲绳举办的 **ASRU 2017** 国际语音会议上，MERL 团队直接做了 Deep Clustering 的**现场实时 Demo**。语音分离领域极少有人敢做现场 Demo（太容易翻车），但 MERL 团队直接从台下随机请了两位事先未套好招的观众上台，让他们同时随便说两句话，结果系统当场就把两人的声音干净分离开来，令全场学者极为震撼。

3. **Deep Clustering 的主要缺点（非 End-to-End）**：
   - 尽管有效，但 Deep Clustering **不是真正的 End-to-End（端到端）训练**：中间夹杂了不可微的 K-means 聚类后处理，且只能先优化嵌入相似度、再间接生成二值 IBM，而 IBM 本身存在理论上限（无法恢复被掩蔽的弱分量，也无法直接对最终波形的 SI-SDR 优化）。

![Deep Clustering 训练目标总结及 2 人训练、3 人测试的泛化能力](slides/slide_18_dc_training_summary.webp)

---

## 六、方法二：Permutation Invariant Training（PIT）

为了克服 Deep Clustering 非端到端的缺陷，真正实现**端到端（End-to-End）的语者无关语音分离训练**，**Permutation Invariant Training（PIT）** 被提了出来（由腾讯 AI Lab 俞栋团队等提出，代表文献 Kolbæk et al., IEEE/ACM TASLP 2017）。

### 6.1 PIT 的核心直觉：鸡生蛋，蛋生鸡？

PIT 的出发点非常朴素却极其有效：**假如我们手里已经有一个（哪怕还不完美的）语音分离模型 $\theta^i$，其实模型自己就能帮我们决定 Ground Truth 该怎么摆放！**

具体做法如下（以双语者为例）：
- 将混合语音送入当前模型 $\theta^i$，得到两路预测输出 $(X_1, X_2)$；
- 尝试**所有可能的 Ground Truth 排列方式**并分别计算损失：
  - **排列 1**：$X_1$ 对红色真值、$X_2$ 对蓝色真值 $\to$ 计算损失 $\mathcal{L}_1$；
  - **排列 2**：$X_1$ 对蓝色真值、$X_2$ 对红色真值 $\to$ 计算损失 $\mathcal{L}_2$；
- **选择损失更小的那一种排列**（$\min(\mathcal{L}_1, \mathcal{L}_2)$），作为当前模型在该样本上最合适的标签分配（Label Assignment），然后只针对这组最小损失做反向传播更新参数。

对于一般 $K$ 个说话人的混合，PIT 的损失函数可以严谨写为：

$$\mathcal{L}_{\text{PIT}} = \min_{\pi \in \mathcal{P}_K} \frac{1}{K} \sum_{k=1}^{K} \ell\left( X_k, \; \hat{X}_{\pi(k)} \right)$$

其中 $\mathcal{P}_K$ 是 $\{1, \dots, K\}$ 上所有 $K!$ 种置换的集合，$\ell(\cdot, \cdot)$ 可以是声谱图的 $L_1 / L_2$ 损失，也可以直接是时域波形的 $-\text{SI-SDR}$ 损失。

> **复杂度说明**：枚举所有置换的代价为 $O(K!)$。对于常见场景 $K=2$ 只需比较 $2! = 2$ 种，$K=3$ 只需比较 $3! = 6$ 种，计算开销极小；当 $K$ 较大时，可将最小权匹配转化为二分图最优匹配问题，用**匈牙利算法（Hungarian Algorithm）**将复杂度降至 $O(K^3)$。此外，在 Kolbæk et al. (TASLP 2017) 中，若整句话共用同一个最优置换，则称为 **Utterance-level PIT（uPIT）**，避免了逐帧 PIT 导致同一句话前后半段说话人通道突然互换的「追踪漂移」问题。

这就带来了一个经典的**「鸡生蛋、蛋生鸡」困境**：
- 要决定 Ground Truth 的排列方式 $\to$ 需要先有一个分离模型 $\theta^i$；
- 要训练出一个分离模型 $\theta^i$ $\to$ 需要先知道 Ground Truth 的排列方式。

![PIT 的核心直觉：给定模型参数可挑出最小损失的排列，但引出鸡生蛋困境](slides/slide_19_pit_idea.webp)

### 6.2 交替优化循环与训练初期的不稳定性

PIT 破解鸡生蛋问题的方式在工程上非常直接，且在实践中被证明**完全能够收敛**：

1. **随机初始化（Random Initialize）**：一开始不必纠结顺序，直接随机初始化网络参数（等价于初始随机分配标签顺序）。
2. **交替循环（Alternating Optimization）**：
   - **Step A（Determine Label Assignment）**：用当前网络参数对每个样本算出所有排列的损失，选出损失最小的那种标签摆放方式；
   - **Step B（Training Speaker Separation Network）**：固定这一步选出的标签摆放方式，计算梯度并更新网络参数；
   - 更新完参数后，网络变了，对某些样本的最优摆放方式也会跟着变化，于是回到 Step A 重新决定标签分配，不断循环往复，直到收敛。

**训练初期的标签切换不稳定性（Label Assignment Switches）**：
老师展示了台大语音实验室的真实实验结果（**Yang et al., ICASSP 2020**），图中同时画出了两条随 Epoch 变化的曲线：
- **蓝线（右轴）**：验证集上的 $\text{SDR}_i$（SI-SDR 提升量），最终收敛在 **16.17 dB**；
- **黑线（左轴）**：每个 Epoch 中，相比上一个 Epoch **发生标签分配互换的样本数量与比例（`# (%) of switches`）**。

可以清晰看到：
- **前 0–35 个 Epoch（训练初期）**：因为初始参数是随机的，模型还没形成稳定的通道分工，标签分配发生剧烈震荡——**单轮切换比例高达 15%–20%（3000–4000 条样本）**，同期蓝线 $\text{SDR}_i$ 也出现明显的上下抖动。
- **40 Epoch 之后**：模型逐渐自发摸索出一致的通道划分规律，标签切换率骤降至接近 0%，$\text{SDR}_i$ 曲线趋于平滑并稳定收敛。

![PIT 交替优化循环与训练初期标签切换不稳定性的实验曲线](slides/slide_20_pit_loop_and_instability.webp)

### 6.3 关键实验对比：PIT vs. 启发式固定标签 vs. 级联 PIT（Cascaded PIT–fixed–PIT）

课程最后，老师通过实验室发表在 **ICASSP 2020（Yang et al.）** 的完整对比实验，展示了不同标签分配策略在验证集 **Valid $\text{SDR}_i$（dB）** 上的真实差距：

| 曲线编号 | 标签分配策略 | 最高 Valid $\text{SDR}_i$ | 核心结论 |
| :--- | :--- | :---: | :--- |
| **(a) 橙线** | `fixed labels, Energy-Based`（按混合语音中能量大小固定顺序：大在上、小在下） | **14.17 dB** | 最差；能量相近时规则失效，人为启发式难以契合网络特征空间 |
| **(b) 黑线** | `fixed labels, Spk-Emb-Based (d-vector)`（先用说话人嵌入向量 d-vector 将语者聚成两群，一群固定在上、一群固定在下） | **15.18 dB** | 比按能量好约 1 dB，说明引入语者特征有帮助，但仍受限于人工聚类划分 |
| **(c) 蓝线** | `dynamic labels, PIT`（标准动态标签 PIT，训练 100 Epoch） | **16.17 dB** | **显著胜过能量与 d-vector 启发式规则**（+1.0 到 +2.0 dB），证明 PIT 确实必要且有效 |
| **(d) 粉线** | `fixed labels, from PIT (L=100)`（先跑完 100 轮 PIT，冻结 PIT 学到的最终标签分配，再**从头训练一个全新的网络**） | **17.31 dB** | **比标准 PIT 暴涨 +1.14 dB**！消除初期标签剧烈跳动后，模型收敛到好得多的极值点 |
| **(e) 红线** | `2nd section: fixed labels, from PIT (L=80)`（第 101–200 轮：用第 80 轮 PIT 产出的固定标签重新训练） | **17.66 dB** | 在第二阶段继续稳定提升至 17.66 dB |
| **(f) 绿线** | `3rd section: PIT after the 2nd section`（第 201–300 轮：在固定标签训稳后，重新开启动态 PIT 微调，构成 **Cascaded: PIT–fixed–PIT**） | **17.99 dB** | 最终达到 **17.99 dB**，比原始 PIT（16.17 dB）累计提升 **+1.82 dB** |

**背后的深刻洞见**：
PIT 虽然能通过**数据驱动（Data-Driven）**的方式自动找到远优于人工规则的标签摆放方式，但**前期剧烈的标签切换会损害网络早期特征学习，导致最终陷入次优局部极值**。如果把 PIT 当作一个「自动标签排列发现器」，取出它收敛后学到的标签分配方案，固定下来后**重新从头训练一个干净的新网络**（甚至进一步级联为 `PIT -> fixed -> PIT`），就能既享受数据驱动的合理排列，又避开训练初期的震荡，从而获得大幅度的性能跃升。

![Yang et al. ICASSP 2020 实验：Energy、d-vector、PIT 与级联 PIT-fixed-PIT 曲线对比](slides/slide_21_pit_yang_icassp20_curves.webp)

> **后续课程预告**：本讲为《Speech Separation》的第一部分，聚焦单麦克风、语者无关语音分离的指标设计与两大置换不变范式（Deep Clustering 与 PIT）。更多进阶主题（如时域端到端模型 TasNet、多麦克风分离、以及目标说话人抽取 / 视觉辅助语音分离等）将在下一讲《Speech Separation (2/2)》中展开。

---

## 核心直觉与工程经验

1. **利用任务的物理结构先验，避免「杀鸡用牛刀」**：
   - 输入输出天然等长 $\Rightarrow$ 不必使用 Seq2Seq，直接采用帧级非自回归结构；
   - 分离输出是输入混合信号的分解子集（$X = X_1 + X_2$）$\Rightarrow$ 预测 Mask 并与输入逐元素相乘，比直接回归完整声谱图容易得多。
2. **评估指标与损失函数必须具备尺度不变性（Scale Invariance）**：
   - 在音频重建与分离任务中，绝对幅值缩放只改变音量而不改变听感内容；使用普通 SNR 或未归一化的 MSE 会被音量大小误导，工程实践应优先采用 **SI-SDR / $-\text{SI-SDR}$** 作为训练目标，并以 **$\text{SI-SDR}_i$（提升量）** 配合 **PESQ / STOI** 综合评估。
3. **遇到「多输出无固定顺序」的集合预测问题，核心思路只有两条**：
   - **空间聚类范式（Deep Clustering）**：把离散顺序标签转化为点对之间的「同类近、异类远」亲和矩阵 $Y Y^T$，天然对标签置换不变，且具备跨目标数（2 人训练 $\to$ 3 人测试）的零样本泛化潜力；
   - **最小置换匹配范式（PIT）**：前向输出多路结果后动态寻找最小损失置换，支持完全端到端直接优化最终波形指标（如 SI-SDR）。
4. **PIT 工程调优利器——两阶段/级联训练（Interrupted & Cascaded PIT）**：
   - 监控训练初期的 **Label Assignment Switch Rate（标签切换率）** 是排查 PIT 不收敛的重要手段；
   - 若算力允许，采用 `PIT（发现数据驱动排列）-> 固定标签重训（消除早期震荡）-> PIT 微调` 的级联策略，无需改动任何网络结构即可稳定获得 **1–1.8 dB** 的 $\text{SI-SDR}_i$ 增益。

---

## 公式与数字核对 / 口播勘误

1. **口播勘误一（约 14:00，SI-SDR 投影公式分母）**：
   - 老师在口播解释 $X_T$ 时顺口说成了「$X^*$ 跟 $\hat{X}$ 的 inner product 再除掉 $\hat{X}$ 的长度，再乘上 $\hat{X}$」；
   - **正确公式**以幻灯片为准，分母应为 **$\hat{X}$ 长度的平方** $\|\hat{X}\|^2$，即 $X_T = \frac{X^* \cdot \hat{X}}{\|\hat{X}\|^2}\hat{X}$（否则量纲不匹配，投影结果会多乘一个 $\|\hat{X}\|$）。
2. **口播勘误二（约 18:41，SI-SDR 优化方向）**：
   - 老师在口播中说「直接训练你的 Speaker Separation 去 **minimize** 它的 output 跟 ground truth 之间的 SI-SDR」；
   - **正确表述**：SI-SDR 是**越大越好**的信噪比指标，训练时应 **maximize SI-SDR**（即 **minimize $-\text{SI-SDR}$**）。
3. **口播勘误三（约 12:40，SI-SDR 全称）**：
   - 老师口播中一度把 SI-SDR 念成「Scale-invariant signal-to-noise ratio」，随后立即在幻灯片上对照说明文献中有人叫 **SI-SDR（Signal-to-Distortion Ratio）**、也有人叫 **SI-SNR（Signal-to-Noise Ratio）**，两者计算公式完全一致。
4. **课堂实验核心数字核对**：
   - 采样率示例：16 kHz $\Rightarrow$ 每秒 16,000 维向量；
   - **PESQ** 取值范围：$-0.5 \sim 4.5$（衡量 Quality）；**STOI** 取值范围：$0 \sim 1$（衡量 Intelligibility）；
   - **Yang et al. (ICASSP 2020) Valid $\text{SDR}_i$ 完整核对**：
     - (a) Energy-Based 固定标签：**14.17 dB**；
     - (b) d-vector 固定标签：**15.18 dB**；
     - (c) 动态 PIT：**16.17 dB**；
     - (d) 基于 PIT ($L=100$) 固定标签重训：**17.31 dB**；
     - (e) 级联第 2 阶段（基于 PIT $L=80$ 固定标签）：**17.66 dB**；
     - (f) 级联第 3 阶段（PIT 微调）：**17.99 dB**。
