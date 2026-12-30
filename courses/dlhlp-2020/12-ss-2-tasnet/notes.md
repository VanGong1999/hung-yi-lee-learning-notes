# [DLHLP 2020] 第 12 讲：Speech Separation (2/2) — TasNet 完整学习笔记

> **课程**：李宏毅《Deep Learning for Human Language Processing (DLHLP 2020)》  
> **视频**：[Speech Separation (2/2) - TasNet](https://www.youtube.com/watch?v=G0O1A7lONSY)（时长 41:04）  
> **本讲主题**：深度剖析端到端时域语音分离代表作 **TasNet / Conv-TasNet** 的三段式架构（Encoder / Dilated TCN Separator / Decoder）、关键消融实验与感受野设计、Conv-TasNet 取代 LSTM-TasNet 的平移不变性实证、WSJ0-2mix 基准演进与跨域泛化陷阱，以及未知语者数、多麦克风阵列、音视频多模态融合与任务导向优化四大前沿方向。

---

## 全讲知识脉络总览

| 模块 | 核心问题 | 关键技术 / 结论 |
| :--- | :--- | :--- |
| **一、TasNet 总体架构** | 如何绕开频域 STFT 人工基底与复数相位难题？ | **端到端时域波形输入输出**，三段式：**Encoder（可学习变换）→ Separator（估计 Mask）→ Decoder（可学习逆变换）**，配合 **PIT + SI-SDR** 训练 |
| **二、Encoder 与 Decoder** | 线性变换矩阵如何替代 STFT/ISTFT？ | **16 samples (2 ms) → 512-d**；无需非负约束（ReLU）、无需互逆约束；自动学出**低频密集分布**且**隐式编码相位**的 512 个基函数 |
| **三、Separator（Dilated TCN）** | 单帧仅 2 ms，如何获得足够长的语者上下文？ | 借鉴 WaveNet 的 **Dilated 1-D Conv（$d=1,2,\dots,128$）重复堆叠 3~4 次**（Repeat=3 时感受野达 **1.53 秒**），结合 **Depthwise Separable Conv** 轻量化 |
| **四、Conv vs LSTM 实验** | 为什么新版 Conv-TasNet 放弃了早期的 LSTM？ | LSTM 严重过拟合句子起始位置，截断开头后 SDRi 剧烈抖动；**CNN 具备平移不变性**，对输入起点完全不敏感 |
| **五、基准排行与泛化反思** | WSJ0-2mix 分数高达 15~20 dB，问题解决了吗？ | **高域内分数 ≠ 强跨域泛化**：英文 WSJ0 上训练的模型测中文混合时，TasNet 失效而 Deep Clustering 反而成功分离 |
| **六、四大前沿延伸方向** | 真实落地还缺什么？ | **未知语者数（One-and-Rest 递归）**、**多麦克风阵列（NCC+TCN Beamforming）**、**视觉辅助（Looking to Listen，无需 PIT）**、**任务导向优化（人听 vs 机器听）** |

---

## 一、为什么从频域转向时域：TasNet 总体架构概览

### 1.1 传统频域（STFT）方法的瓶颈与时域转向

在上一讲（Speech Separation 1/2）中，经典的语音分离流程是先对混合波形做**短时傅里叶变换（STFT）**，得到复数谱（包含幅度 Magnitude 与相位 Phase），然后往往**丢弃相位信息，只对幅度谱（Spectrogram）估计 Mask**，最后借用混合语音的原始相位做逆短时傅里叶变换（ISTFT）还原波形。这种做法存在两大天然瓶颈：

1. **相位重建上限问题**：混合信号的相位并不等于各个干净语者的真实相位，忽略相位或难以准确估计复数相位，会直接限制分离音质的上限。
2. **人工固定基底的次优性**：傅里叶变换使用固定频率网格的正余弦基底，且面临时间分辨率与频率分辨率的折中（通常需要 20–32 ms 的较长窗口才能获得足够的频率分辨率），这并不一定是针对语音分离任务最优的特征表示。

为了突破这些限制，本讲重点介绍 **TasNet（Time-domain Audio Separation Network，时域音频分离网络）**（Luo, et al., TASLP'19）。它提出于 2019 年，也是本课程语音分离作业的核心网络架构。

### 1.2 TasNet 的三段式端到端架构

![TasNet 时域音频分离网络三段式总体架构](slides/01_tasnet_overview.webp)

TasNet 最核心、最神奇的设计在于：**它的输入与输出直接就是原始声音信号的采样点（Waveform samples），完全不提取任何人工声学特征（Acoustic Features）**。从序列建模的视角来看，输入音频就是一串极长的实数值，你依然可以把它视为一个向量序列（Vector Sequence），只不过**每个时间步向量的维度就是 1**。

整个 TasNet 清晰地划分为三大模块：

1. **Encoder（编码器）**：
   - 将混合语音波形（Mixed audio）编码为一个二维矩阵（Feature Map）。
   - 它的角色**非常类似于傅里叶变换（Fourier Transform）**，只不过不是人工写死的数学公式，而是**神经网络端到端自动学出来的变换（Learned Fourier Transform）**。
2. **Separator（分离器）**：
   - 读取 Encoder 输出的 Feature Map，预测出对应各个语者的 **Mask（例如两人混合时产生 Mask 1 和 Mask 2）**。
   - 老师特别强调：尽管 TasNet 抛弃了传统 STFT，但**它依然保留了语音分离领域古老而经典的核心精神——Masking（掩码机制）**。
   - 将预测出的 Mask 1 和 Mask 2 **分别与 Encoder 的输出做逐元素相乘（Element-wise multiplication，记作 $\odot$）**，得到两份被过滤后的特征表示。
3. **Decoder（解码器）**：
   - 角色**类似于逆傅里叶变换（Inverse Fourier Transform）**。
   - 将乘完 Mask 后的两份特征分别输入同一个 Decoder，直接重建输出两段分离后的干净一维语音波形（Separated audio）。

用数学语言概括 TasNet 的前向传播流程（以 $C$ 名语者混合为例，课堂示例 $C=2$）：
- 设混合波形分段后第 $k$ 帧为 $\mathbf{x}_k \in \mathbb{R}^{1 \times L}$（窗长 $L$ 个采样点），Encoder 基矩阵为 $\mathbf{U} \in \mathbb{R}^{L \times N}$：
  $$\mathbf{w}_k = \mathbf{x}_k \mathbf{U} \in \mathbb{R}^{1 \times N}$$
- 将所有帧拼成特征矩阵 $\mathbf{W} \in \mathbb{R}^{K \times N}$，送入 Separator 预测 $C$ 个掩码矩阵 $\mathbf{M}_i \in \mathbb{R}^{K \times N}\;(i=1,\dots,C)$，与特征逐元素相乘：
  $$\mathbf{D}_i = \mathbf{W} \odot \mathbf{M}_i$$
- Decoder 基矩阵为 $\mathbf{V} \in \mathbb{R}^{N \times L}$，将每个语者第 $k$ 帧特征 $\mathbf{d}_{i,k}$ 映射回波形片段，再经重叠相加（Overlap-Add）重建完整分离波形 $\hat{\mathbf{s}}_i$：
  $$\hat{\mathbf{s}}_{i,k} = \mathbf{d}_{i,k} \mathbf{V} \in \mathbb{R}^{1 \times L}$$

### 1.3 端到端训练、PIT 与 SI-SDR（SI-SNR）损失函数

TasNet 的三大模块（Encoder、Separator、Decoder）是**完全端到端（End-to-End）联合训练**的：训练时只需输入混合语音，监督目标为分离后的多段干净参考语音，反向传播会自动同步优化三部分的所有参数。

- **何时需要 PIT（Permutation Invariant Training，排列不变训练）？**
  - 老师结合课程作业的两道小题给出了非常清晰的界定：
    - **小题 1（固定相同语者）**：如果训练集和测试集永远都是**固定的那两位说话人**（例如通道 1 永远对应甲、通道 2 永远对应乙），则**可以不用 PIT**，直接固定对应关系训练，收敛更轻松。
    - **小题 2（开放/未见语者）**：如果训练集和测试集是**不同的说话人**（泛化到任意两人混合），模型输出的两个通道与真实标签之间不存在固定顺序，此时**必须使用 PIT**。
  - **PIT 损失函数公式**：设 $C$ 个真实干净语音为 $\{\mathbf{s}_1, \dots, \mathbf{s}_C\}$，网络输出为 $\{\hat{\mathbf{s}}_1, \dots, \hat{\mathbf{s}}_C\}$，$\mathcal{P}_C$ 为 $\{1,\dots,C\}$ 的全部排列集合，PIT 在所有排列中取损失最小（或指标最大）的配对进行梯度更新：
    $$\mathcal{L}_{\text{PIT}} = \min_{\pi \in \mathcal{P}_C} \frac{1}{C} \sum_{i=1}^{C} \mathcal{L}\left(\hat{\mathbf{s}}_i, \mathbf{s}_{\pi(i)}\right)$$

- **SI-SDR / SI-SNR（Scale-Invariant Signal-to-Distortion/Noise Ratio，尺度不变信噪比）完整推导**：  
  在时域语音分离（包括 TasNet 原论文及本讲后续的 WSJ0-2mix 评测基准）中，直接最小化波形 L1/L2 误差对音量缩放过于敏感（即使波形形状完全一致、仅音量乘以常数 $\alpha$，L2 误差也会很大）。因此标准训练目标与评测指标均为最大化 **SI-SDR（文献中常等价称为 SI-SNR）**。
  1. 先对干净目标信号 $\mathbf{s} \in \mathbb{R}^T$ 与模型估计信号 $\hat{\mathbf{s}} \in \mathbb{R}^T$ 做零均值化处理（Zero-mean normalization）。
  2. 将估计信号 $\hat{\mathbf{s}}$ **正交投影到目标信号 $\mathbf{s}$ 的方向上**，得到与目标成比例的“有效目标分量” $\mathbf{s}_{\text{target}}$：
     $$\mathbf{s}_{\text{target}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2} \mathbf{s}$$
  3. 估计信号减去该投影，即得到与目标信号正交的“残余噪声/失真分量” $\mathbf{e}_{\text{noise}}$：
     $$\mathbf{e}_{\text{noise}} = \hat{\mathbf{s}} - \mathbf{s}_{\text{target}}$$
     由于 $\langle \mathbf{s}_{\text{target}}, \mathbf{e}_{\text{noise}} \rangle = 0$，有效信号与失真分量严格正交。
  4. 计算能量比并取分贝（dB）：
     $$\text{SI-SDR}(\hat{\mathbf{s}}, \mathbf{s}) = 10 \log_{10} \frac{\|\mathbf{s}_{\text{target}}\|_2^2}{\|\mathbf{e}_{\text{noise}}\|_2^2} = 10 \log_{10} \frac{\left\|\frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}\mathbf{s}\right\|_2^2}{\left\|\hat{\mathbf{s}} - \frac{\langle \hat{\mathbf{s}}, \mathbf{s} \rangle}{\|\mathbf{s}\|_2^2}\mathbf{s}\right\|_2^2}$$
  5. **尺度不变性验证**：若将估计信号整体放大任意非零倍数 $c \hat{\mathbf{s}}$，分子分母同乘 $c^2$ 后完全消去，指标值严格不变。训练时最小化 $\mathcal{L}_{\text{SI-SDR}} = -\text{SI-SDR}(\hat{\mathbf{s}}, \mathbf{s})$；评测时常用相对于混合输入语音的提升量 $\Delta\text{SI-SDR} = \text{SI-SDR}(\hat{\mathbf{s}}, \mathbf{s}) - \text{SI-SDR}(\mathbf{x}, \mathbf{s})$（又称 SI-SDRi / SDRi）。

---

## 二、Encoder 与 Decoder 深度解析：可学习基函数与隐式相位编码

### 2.1 Encoder 与 Decoder 的线性本质与两大反直觉消融结论

![Encoder 与 Decoder 线性变换细节及两大关键设计问题](slides/02_encoder_decoder_detail.webp)

从实现角度看，**Encoder 和 Decoder 根本不是什么复杂神秘的结构，它们各自就是一个简单的线性变换（Linear Transform，即矩阵乘法 / 1D 卷积）**：

- **Encoder**：输入是一小段极短的声音信号，仅包含 **16 个采样点（16 samples）**（在 8 kHz 采样率下仅对应 **2 ms**），可看作一个 **16 维向量**。将其乘以一个 $16 \times 512$ 的权重矩阵，输出一个 **512 维向量**（实际在整段音频上以 50% 重叠滑动，即 1D Convolution，kernel size=16，stride=8，out_channels=512）。
- **Decoder**：输入乘完 Mask 后的 **512 维向量**，乘以一个 $512 \times 16$ 的权重矩阵，还原出对应的 **16 个采样点**（对应 1D Transposed Convolution + Overlap-Add 拼回连续波形）。

围绕这个极简的线性编解码器，直觉上会立刻产生两个非常自然的问题，而 **TasNet 原论文通过严格的消融实验给出了反直觉的答案**：

1. **问题一（Positive?）：Encoder 的 512 维输出需不需要限制为非负值？**
   - **直觉来源**：传统 STFT 之后我们处理的 Spectrogram 是幅度谱（Magnitude），物理上全是非负数。
   - **论文实测**：作者曾尝试在 Encoder 输出后接 **ReLU**，强制所有元素非负（Non-negative）。结果发现**加上 ReLU 并没有更好，反而让输出有正有负（不加非负限制）的效果略微更好一些**。
   - **本质理解**：端到端自动学出来的变换**没必要强行模仿幅度谱**，保留正负号反而能携带更丰富的符号/相位信息。

2. **问题二（Inverse?）：Encoder 和 Decoder 需不需要强制互为逆变换？**
   - **直觉来源**：傅里叶变换（FT）与逆傅里叶变换（IFT）严格互为逆运算——把 16 个采样点丢进 Encoder 变成 512 维，再原封不动丢进 Decoder，理应还原出一模一样的 16 个采样点。
   - **论文实测**：作者在训练时故意给 Encoder 和 Decoder 加上“互为逆变换”的约束条件，结果**不仅没有变好，反而明显变差了！**
   - **本质理解**：**不要用人类的先验假设去过度束缚神经网络**；给予 Encoder 和 Decoder 各自独立的权重矩阵（更大的自由度 / Flexibility），让端到端优化自行寻找最利于分离任务的配对变换，效果反而显著更好。

### 2.2 学到的 512 个基函数可视化：频率选择性与隐式相位编码

![Encoder 学到的 512 个基函数时域权重与 FFT 频谱分布可视化](slides/03_encoder_basis_weights_fft.webp)

那么，端到端学出来的 Encoder 矩阵到底长什么样？我们可以把 $16 \times 512$ 的矩阵看作 **512 个基函数（Basis Signals）**，每一行就是一个长度为 16 samples（2 ms）的基向量。如果熟悉通信系统，**每一行本质上就是一个匹配滤波器（Matched Filter）**——把 2 ms 的声音片段依次通过 512 个匹配滤波器，就得到 512 个响应值。

将这 512 个学出来的基函数按主频排序，左边画出它们的时域权重（Weights，横轴 0–2 ms，红正蓝负），右边对每个基函数做傅里叶变换画出频谱幅值（$\|\text{FFT}\|$，横轴 0.5–4 kHz），可以观察到**三个极具启发性的现象**：

1. **自发分化出带通滤波器组**：每个基函数都在编码特定频段的信号，从底部的低频段一路平滑过渡到顶部的高频段，完美复现了类似傅里叶/小波滤波器组的结构。
2. **低频基函数远多于高频基函数**：观察右侧 $\|\text{FFT}\|$ 图可见，超过一半的基函数都密集集中在 **0.5–1.5 kHz 的低频区域**。原因在于**人类语音的核心声学信息（基频、第一/第二共振峰等）高度集中在低频**，神经网络在纯数据驱动下，无需人类设计 Mel 刻度，自己就学会把更多表征容量分配给低频！
3. **自动隐式编码了相位（Phase）信息**：仔细观察左侧时域 Weights 图中处于相近频段的相邻几行——它们在右侧对应的通带频率几乎完全一样，但**在左侧 0–2 ms 的波形起伏位置（即相位）明显相互错开**！这意味着：**传统 STFT 丢弃了相位只留幅度，而 TasNet 通过过完备的 512 维实数基函数，把不同频率下的不同相位全都编码进了 512 维向量里**。这正是时域方法突破频域相位瓶颈的深层原因。

---

## 三、Separator 深度解析：Dilated TCN、感受野与 Conv vs LSTM

### 3.1 为什么必须用超深 Dilated 1-D Conv（WaveNet / TCN 架构）？

Encoder 输出的是一个由 512 维向量组成的长序列，Separator 要吃进这整排向量并输出两个 Mask。这里面临一个严峻的挑战：**Encoder 的每一个输出向量只看了 16 个采样点（仅 2 ms）**，信息量微乎其微，单看 2 ms 根本无法分辨哪个声音属于谁。因此，Separator 必须具备**极长的时间感受野（Receptive Field）**。

![Separator 的 Dilated 1-D Convolution 与 Mask 生成机制](slides/04_separator_dilated_conv.webp)

TasNet（具体指 Conv-TasNet）的 Separator 采用了大家在语音合成 **WaveNet** 中非常熟悉的 **Dilated 1-D Convolution（空洞一维卷积 / 时序卷积网络 TCN）** 架构：

- 图中每一个圆点都代表一个向量。
- **第 1 层（$d = 1$）**：将**相邻**的输入向量分组（图中示意每 2 个一组；原论文中常用卷积核大小 $P=3$），通过一排 1D 卷积滤波器输出新的一排向量。
- **第 2 层（$d = 2$）**：开始使用空洞卷积，**中间跳过 1 格（步跨 2）**采样两个向量，计算得到新向量。
- **第 3 层（$d = 4$）**：**中间跳过 3 格（步跨 4）**采样输入向量。
- **逐层指数扩张**：接下来 $d = 8, 16, 32, \dots$ 不断翻倍。

设卷积核大小为 $P$、扩张系数（Dilation factor）为 $d$，一维空洞卷积在第 $t$ 个时间步的计算可写为：
$$(\mathbf{h} *_d \mathbf{k})[t] = \sum_{j=0}^{P-1} \mathbf{k}[j] \cdot \mathbf{h}[t - d \cdot j]$$
通过指数级增长的 $d$，只需极少的层数，顶层输出的每一个向量就能汇总到前方非常长一段声音的上下文信息。

### 3.2 Mask 生成机制与两大设计拷问

经过深层 Dilated CNN 处理后，顶层得到一个新的特征向量。接下来：
1. 将该向量分别乘上**两个不同的线性变换矩阵（transform）**，再经过 **Sigmoid** 激活函数，生成 **Mask 1** 与 **Mask 2**（每个元素值域在 $(0, 1)$ 之间）。
2. 将 Mask 1 和 Mask 2 分别与原始 Encoder 的输出做逐元素相乘，再送入 Decoder 重建波形。

从直觉上看，Sigmoid 把 Mask 限制在 $0 \sim 1$ 之间非常合理——表示 Encoder 输出的每一个维度中，有多少比例属于 Speaker 1、多少比例属于 Speaker 2。然而，原论文同样对 Mask 约束做了两组关键消融实验：

- **设计拷问 A：Sigmoid 是必需的吗？**
  - **实验结论**：**并非非常必要**。去掉 Sigmoid 让机器自己决定 Mask 数值，**甚至允许 Mask 出现负号，系统依然能够良好运作**。
- **设计拷问 B（Sum to 1?）：Mask 1 与 Mask 2 在同一维度上的值需要加和为 1 吗？**
  - **直觉来源**：如果某维度 0.7 属于 Speaker 1，似乎理应 0.3 属于 Speaker 2（即对两路 Mask 做 Softmax 强制和为 1）。
  - **实验结论**：原论文实验发现，用 Softmax 强行令两路 Mask 同维度和为 1，**对最终性能没有任何帮助**。放手让网络自由学习适当的 Mask 即可，无需强加额外约束。

### 3.3 TCN 堆叠重复（Repeat）与 1.53 秒超长感受野

![Dilated 1-D Conv 从 d=1 堆叠至 d=128 的感受野展开](slides/05_separator_tcn_stack.webp)

上面展示的 $d=1, 2, 4$ 只是简化示意。真正的 Conv-TasNet Separator 要深得多：

1. **单次循环（1 Repeat）**：从 Encoder 输出开始，连续堆叠 8 层 Dilated 1-D Conv，扩张系数依次为：
   $$d = 1, 2, 4, 8, 16, 32, 64, 128$$
2. **多次重复（Repeat 3~4 次）**：当走到 $d = 128$ 时，**并不是直接去生成 Mask，而是从头再以 $d = 1, 2, \dots, 128$ 重新堆叠一遍！** 这样一个 $d=1 \to 128$ 的块称为一个 **Repeat**，通常重复 **3 到 4 次**（Repeat 次数是可调超参数）。因此整个 Separator 是一个**超过 24 层（$8 \times 3 = 24$ 层，若 Repeat=4 则 32 层）的超深 CNN**。

![TCN Repeat 3 次（1.53s 感受野）与 Depthwise Separable Convolution](slides/06_tcn_repeats_depthwise.webp)

- **为什么要叠这么深？——感受野定量账本**：
  - 单个 1D Conv Block（核宽 $P=3$，膨胀率 $d$）贡献的帧感受野增量为 $(P-1)d = 2d$。
  - 一个 Repeat（$X=8$ 层，$d=2^0, \dots, 2^7$）增加的帧数为 $\sum_{x=0}^{7} 2 \cdot 2^x = 2 \times 255 = 510$ 帧。
  - 重复 **$R=3$ 个 Repeat** 后，总帧感受野为 $1 + 3 \times 510 = 1531$ 帧。
  - 已知 Encoder 窗长 16 samples（2 ms）、步长（stride）为 8 samples（**1 ms** @ 8 kHz），因此总时间感受野为：
    $$\text{Receptive Field} \approx (1531 - 1) \times 1\text{ ms} + 2\text{ ms} = 1532\text{ ms} \approx \mathbf{1.53\text{ s}}$$
  - **核心直觉**：虽然 Encoder 每次编码的时间粒度细到仅有 **2 ms**（保留极高时间分辨率），但只要把 Dilated CNN 叠得够深，**Separator 在决定每一个 2 ms 帧的 Mask 时，实际上已经完整地“听”了长达 1.53 秒的语音上下文！**

### 3.4 模型轻量化：Depthwise Separable Convolution（深度可分离卷积）

如果 24~32 层全用标准 1D 卷积，参数量与计算量会非常庞大。因此 Conv-TasNet 在每一层卷积模块中都采用了网络压缩（Network Reduction）技巧——**Depthwise Separable Convolution（深度可分离卷积）**（老师在 PPT 中附上了自己《Machine Learning》课程关于模型轻量化的视频链接：[https://youtu.be/L0TOXlNpCJ8](https://youtu.be/L0TOXlNpCJ8)）。

- **数学原理与参数量压缩比**：
  - 设输入输出通道数均为 $H$、卷积核大小为 $P$：
    - **标准 1D 卷积**：需要同时对空间（时间轴）和通道进行联合滤波，参数量为 $P \cdot H \cdot H = P H^2$。
    - **深度可分离 1D 卷积**：拆分为两步：
      1. **Depthwise 1D Conv**：每个通道各自独立做长度为 $P$ 的空洞 1D 卷积，参数量仅为 $P \cdot H$；
      2. **Pointwise $1 \times 1$ Conv**：跨通道做 $1 \times 1$ 线性组合，参数量为 $H^2$。
  - 参数量之比为：
    $$\frac{P H + H^2}{P H^2} = \frac{1}{H} + \frac{1}{P} \approx \frac{1}{P}$$
  - 在 $P=3, H=512$ 的典型配置下，参数量与计算量直接压缩至原来的约 **1/3**，使超深 TCN 既轻量又高效。

### 3.5 为什么用 Conv-TasNet 取代早期的 LSTM-TasNet？

![Conv-TasNet vs LSTM-TasNet 对输入起始点敏感度对比实验 Fig. 4](slides/07_conv_vs_lstm_tasnet.webp)

TasNet 其实有两个历史版本：最早一版使用 **LSTM（blstm-TasNet / LSTM-TasNet）**，而第二代新版 **Conv-TasNet** 将 Separator 全面换成了 **Dilated CNN**。除了并行计算快、参数少之外，原论文的 **Fig. 4** 揭示了一个非常深刻的原因——**LSTM 对输入起始位置的脆弱过拟合**：

- **实验设计**：推理测试时，人为把混合音频最前面的一小段截掉（比如截掉 50、100、150、200 个采样点），让模型从句子中间的某个起始采样点（Input starting sample，横轴）开始读入并分离，观察纵轴的 **SDRi（dB）** 变化。
- **LSTM-TasNet（绿色曲线）的惊人退化**：
  - 性能随起始位置发生**剧烈的上下抖动**！在某些起始点（如第 ~30、~60、~140 个 sample）上，SDRi 会从 ~12 dB **断崖式暴跌到 2 dB 以下**；
  - 右图（Fig. 4B）统计了整个 WSJ0-2mix 测试集上改变起始点时的 SDRi 标准差，**LSTM 的箱线图上限超过 5 dB**，极不稳定。
  - **原因剖析**：训练时 LSTM 总是规规矩矩地从每句话的第 1 个采样点读到结尾，导致它**隐式过拟合（Overfit）了“输入必须从句首开始”这一先验**；一旦测试时从半路切入，隐状态初始化分布失配，表现就彻底崩溃。
- **Causal Conv-TasNet（红色曲线）的稳健表现**：
  - 无论截掉前面多少个采样点，红线几乎是一条笔直的水平线（稳定在 **~13.5 dB**），跨起始点标准差极小。
  - **本质原因**：**卷积操作天然具有平移不变性（Translation Invariance）**——卷积核在时间轴上滑动时共享权重，从序列的哪一个位置开始读起根本没有差别，因此完全不会过拟合起始位置，更适合真实流式/任意截断的音频场景。

### 3.6 真实案例可视化：完整复盘 TasNet 工作流

![TasNet 完整工作流程与真实混合音频中间特征和 Mask 可视化](slides/08_tasnet_pipeline_visualization.webp)

老师借用论文中的真实案例（一段 500 ms 的双语者混合音频，**蓝色代表 Spk1，红色代表 Spk2**）串讲了一遍全流程：
1. **Encoder**：混合波形经过 512×2ms 的 Encoder 权重矩阵，输出一张 $512 \times 500\text{ ms}$ 的**类语谱图矩阵（Encoder output）**（不能严格叫 Spectrogram，因为不是 FT）。图中蓝红颜色标示了在该特征空间中两位语者各自的能量主导区域。
2. **Separator**：读取该特征矩阵后，精准输出两张互补的掩码：
   - **Spk2 mask（红）**：在音频开头与中后段能量较强的位置给出接近 1 的高亮响应（黑色区域），其余位置趋近于 0；
   - **Spk1 mask（蓝）**：恰好在 Spk1 主导的时间与基函数维度上给出接近 1 的响应。
3. **Masking + Decoder**：将两张 Mask 分别与 Encoder output 逐元素相乘，再通过 Decoder weights（类逆变换矩阵），最终清晰重建出红色与蓝色两段干净分离的波形。

---

## 四、WSJ0-2mix 基准测试全景与“泛化陷阱”反思

### 4.1 主流语音分离模型性能排行榜（WSJ0-2mix）

在语音分离领域，学术界公认的标准基准数据集是 **WSJ0-2mix**（由《华尔街日报》英文朗读语料库 Wall Street Journal 混合而成的双语者数据集）。老师引用了 2020 年最新论文 **Wavesplit**（[https://arxiv.org/pdf/2002.08933.pdf](https://arxiv.org/pdf/2002.08933.pdf)）中的 Table 2，全面梳理了 2016–2020 年的技术演进：

![WSJ0-2mix 基准各主流语音分离模型 ΔSI-SDR 与 ΔSDR 性能对比表](slides/09_wsj0_2mix_benchmark_table.webp)

| 模型（Model） | 论文来源 | $\Delta\text{SI-SDR}$ (dB) | $\Delta\text{SDR}$ (dB) | 备注 / 技术定位 |
| :--- | :--- | :---: | :---: | :--- |
| Deep Clustering | Isik et al., 2016 | 10.8 | — | 开创性深度聚类方法，当年 10.8 dB 震惊学界 |
| uPIT-blstm-st | Kolbaek et al., 2017 | — | 10.0 | 经典频域 PIT 基线 |
| Deep Attractor Net. | Chen et al., 2017 | 10.5 | — | 深度吸引子网络 |
| Anchored Deep Attr. | Luo et al., 2018 | 10.4 | 10.8 | 锚点吸引子网络 |
| Grid LSTM PIT | Xu et al., 2018 | — | 10.2 | 网格 LSTM + PIT |
| ConvLSTM-GAT | Li et al., 2018 | — | 11.0 | 卷积 LSTM 门控注意 |
| Chimera++ | Wang et al., 2018b | 11.5 | 12.0 | 结合 Deep Clustering 与 Masking |
| WA-MISI-5 | Wang et al., 2018c | 12.6 | 13.1 | 端到端迭代相位重建 |
| **blstm-TasNet** | **Luo & Mesgarani, 2018** | **13.2** | **13.6** | **第一代 LSTM 版时域 TasNet** |
| **Conv-TasNet** | **Luo & Mesgarani, 2019** | **15.3** | **15.6** | **本讲主角：TCN 时域分离，听感已近乎完美** |
| Conv-TasNet+MBT | Lam et al., 2019 | 15.5 | 15.9 | Conv-TasNet 改进版 |
| DeepCASA | Liu & Wang, 2019 | 17.7 | 18.0 | 计算听觉场景分析深度化 |
| FurcaNeXt | Zhang et al., 2020 | — | 18.4 | 门控卷积时域集成 |
| **DualPathRNN (DPRNN)** | **Luo et al., 2019** | **18.8** | **19.0** | **TasNet 作者后续力作：分块双路径 RNN 突破超长序列建模** |
| **Wavesplit** | **Zeghidour et al., 2020** | **19.0** | **19.2** | **2020 年 SOTA，先聚类推断语者表征再条件分离** |
| **Wavesplit + Dynamic mixing** | **Zeghidour et al., 2020** | **20.4** | **20.6** | **配合动态混合数据增强，突破 20 dB 大关** |

> **听感标尺**：老师分享经验指出，当 $\Delta\text{SI-SDR}$ 达到 **15+ dB（Conv-TasNet 水平）**时，人耳听起来分离效果就已经非常接近完美了（同学在作业里可以亲耳验证）；而 Wavesplit 甚至将指标推到了 **20.4 dB**，难以想象其纯净程度。

### 4.2 灵魂拷问：Are all the problems solved?（真实跨域实测大反转）

![Are all the problems solved? 真实中文混合语音上 TasNet 与 Deep Clustering 的实测对比](slides/10_are_all_problems_solved.webp)

看完上面的表格，任何人都会觉得：“TasNet（15.3 dB）简直把 Deep Clustering（10.8 dB）按在地上摩擦，语音分离是不是已经彻底解决了？”

老师现场播放了一组由 **Taiwan AI Labs Machine Learning Engineer 林资伟同学**提供的真实对比实验音频，给出了振聋发聩的反转：
- **测试音频**：一段**中文混合语音**（其中一位语者说的是：“Deep Learning 很热门，所以大家都去尝试看一些 Deep Learning 的 paper，然后尝试把它们 implement 出来……”）。
- **两模型均在英文 WSJ0-2mix 上训练**：
  - **TasNet 分离结果**：**完全失败！** 两路输出几乎没有做到语音分离。
  - **Deep Clustering 分离结果**：虽然背景中依然能隐约听到另一个人的声音（纯净度不如域内高分模型），但**它确确实实地把两位中文语者分开了！**

**核心反思与作业 Bonus**：
- 一开始你可能会为 TasNet 辩护：“WSJ0 是英文，测试是中文，深度学习本来就容易过拟合跨语言数据嘛。”——但**同样只在英文 WSJ0 上训练的 Deep Clustering 却能工作！**
- 这揭示了一个关键研究课题：**在单一标准数据集上分数极高的模型（如时域端到端 TasNet），其跨领域/跨语种的泛化能力（Out-of-Domain Generalization）未必优于某些音质略逊的旧方法（如频域 Deep Clustering）**。因此本课程作业特意设置了 Bonus 题，鼓励大家自己找音频混合测试自己训练的 TasNet，亲身探索模型泛化的边界。

---

## 五、语音分离的前沿延伸方向（More ...）

老师强调，本讲涵盖的只是语音分离浩瀚文献中的沧海一粟。接下来重点剖析了四个极具价值的前沿与工程方向：

### 5.1 方向一：未知语者数量（Unknown Number of Speakers）

![Unknown number of speakers：One-and-Rest 递归语音分离架构](slides/11_unknown_num_speakers.webp)

- **问题痛点**：
  - 真实场景中我们往往**不知道同时有几个人在说话**。
  - **Deep Clustering** 天然有一定机会应对（训练时 2 人混合，测试时 3 人混合只需将聚类中心数 $K$ 设为 3）；
  - 但 **TasNet 的输出 Mask 数量是网络架构预先写死的**——训练时固定输出 2 个 Mask，测试遇到 3 个人混合就束手无策。
- **解决思路：One-and-Rest 递归分离（Takahashi, et al., INTERSPEECH'19，[https://arxiv.org/pdf/1904.03065.pdf](https://arxiv.org/pdf/1904.03065.pdf)）**：
  - 训练一个专门的神经网络，无论输入混合了多少人的声音 $x(t)$，它的任务永远只有一个：**每次只抽取其中 1 位语者的声音 $\hat{s}_1(t)$（具体先抽谁，由网络自己决定），并将剩余所有人的混合声音归为另一路输出 $\hat{r}_1(t)$**。
  - **迭代流程（以蓝、红、绿 3 人混合为例）**：
    1. **第 1 轮迭代（1st iteration）**：输入 3 人混合 $x(t)$ → 网络抽出蓝色语者 $\hat{s}_1(t)$，剩余绿色+红色混合信号 $\hat{r}_1(t)$。
    2. **第 2 轮迭代（2nd iteration）**：把剩余混合 $\hat{r}_1(t)$ **再次送入同一个网络** → 网络抽出红色语者 $\hat{s}_2(t)$，剩下绿色语者 $\hat{r}_2(t)$。
  - **关键难点——停止准则（Stopping Criterion）**：因为事先不知道有几个人，你必须额外设计一个判别机制，用来检测**“剩余信号 $\hat{r}_k(t)$ 何时只剩 1 个人，或者只剩下无语者的纯背景噪声”**，从而决定何时终止递归。

> **课堂直播问答（Q&A）**  
> **同学提问**：在 One-and-Rest 递归分离中，有没有可能不是刚好蓝色在一边、红绿在一边，而是把绿色语者的一部分声音拆到两边去了？  
> **老师解答**：**不是没有可能——如果你的网络没有训练好，确实可能把同一个语者的声音泄漏到两边去**。但从**训练目标（Training Objective）**的设计上，你明确监督模型做到“某一个完整语者放一边，其余所有语者放另一边”。因此出现同一语者被拆分，属于模型欠拟合/训练不佳的误差，并非训练目标允许的行为。

### 5.2 方向二：多麦克风阵列（Multiple Microphones）

![Multiple Microphones：基于 NCC 与 TCN 的两阶段端到端波束成形](slides/12_multiple_microphones.webp)

- **物理直觉**：人有两只耳朵所以能在嘈杂中定位听清，现代手机也普遍配备 2 个以上的麦克风。
- **传统方法 vs 深度学习方法**：传统信号处理有一整套成熟的麦克风阵列与波束成形（Beamforming）理论；而深度学习的思路非常直接——**把单通道输入换成 $N$ 个麦克风的 $N$ 路声音信号，直接端到端（End-to-End）训练输出干净语音**。
- **代表架构解读（Luo, et al., ASRU'19，[https://arxiv.org/pdf/1909.13387.pdf](https://arxiv.org/pdf/1909.13387.pdf)，即 TasNet 作者团队工作）**：
  - **Step 1（Denoising the reference mic signal）**：选取一个参考麦克风（Reference mic），计算其与其余麦克风（Mic $1 \dots N$）之间的**归一化互相关（Normalized Cross-Correlation, NCC）**捕捉通道间时延与空间线索，经 Mean Pooling 后送入 **TCN 1**，预测出长度为 $2L+1$ 的参考麦克风波束成形滤波器，卷积得到降噪后的参考信号。
  - **Step 2（Creating the beamformed signal）**：利用降噪后的参考信号与每个麦克风 Mic $i$ 再次计算 NCC，经 **TCN 2** 为每个麦克风生成专属的 $2L+1$ 维波束成形滤波器，滤波后求和输出最终高质量的波束成形信号。

### 5.3 方向三：视觉信息辅助（Visual Information / Audio-Visual Speech Separation）

![Visual Information：Google Looking to Listen 音视频语音分离演示](slides/13_visual_looking_to_listen_demo.webp)

人类在鸡尾酒会环境下不仅靠耳朵听，还会**看说话人的脸和嘴唇动作**。老师现场展示了 Google 著名的 **Looking to Listen** 演示（[https://ai.googleblog.com/2018/04/looking-to-listen-audio-visual-speech.html](https://ai.googleblog.com/2018/04/looking-to-listen-audio-visual-speech.html)）：两名男子同时开口说话时，只要在画面中选中左侧或右侧的人脸框，系统就能立刻只输出对应那位说话人的清晰语音。

![Visual Information：Looking to Listen 音视频融合网络架构](slides/14_visual_looking_to_listen_arch.webp)

**网络架构详解（Ephrat, et al., SIGGRAPH'18，[https://arxiv.org/pdf/1804.03619.pdf](https://arxiv.org/pdf/1804.03619.pdf)）**：
1. **双模态输入**：
   - **视觉流（Visual streams，蓝色）**：为画面中 $N$ 名说话人分别裁剪出人脸头像视频帧（3 秒共 75 帧）→ 经预训练人脸模型提取 **Face Embedding** → 送入**权重共享的 Dilated Convolution Network**（上采样对齐到 298 帧，每帧 256 维）。
   - **音频流（Audio stream，绿色）**：3 秒混合音频经 **STFT** 转为 $298 \times 257 \times 2$ 复数谱特征 → 经过多层 2D 卷积提取音频特征。
2. **跨模态融合与解码（AV fused，灰色）**：
   - 将音频特征与 $N$ 路人脸视觉特征在特征维度拼接（Audio-visual fusion），送入 **Bidirectional LSTM**（400 维）及 3 层 **FC layers**（600 维）。
3. **复数掩码（Complex Masks）与波形重建**：
   - 输出 $N$ 组 **Complex Masks（复数掩码，$298 \times 257 \times 2$）**（同时修正幅度与相位，比纯幅度 Mask 更精细），分别与原始混合音频的 STFT 复数谱做逐元素相乘，最后经 **ISTFT** 还原出每位说话人的独立波形。
4. **一个极其重要的工程红利——彻底告别 PIT！**
   - 老师特别点出：**加入视觉头像后，训练时完全不需要 PIT！** 因为你已经在视觉分支 1 放了说话人 A 的头像、分支 2 放了说话人 B 的头像，这等于明确告诉网络“通道 1 必须输出 A 的声音，通道 2 必须输出 B 的声音”，语者排列歧义自然消失，全链路端到端直接训练即可。

### 5.4 方向四：任务导向优化（Task-oriented Optimization）

![Task-oriented Optimization：面向人类听感与面向下游机器任务的差异化优化目标](slides/15_task_oriented_optimization.webp)

在整讲的最后，老师抛出了一个极具工程深度的终极问题：**“做完语音增强或语音分离后，究竟是谁去听这个结果？（Who would listen to the results?）”** 优化目标绝不能千篇一律地只盯着 L1、L2 或 SI-SDR！

#### 场景 A：给人听（for human）
- 人类在乎的是**主观音质（Quality）**和**语音可懂度（Intelligibility，即听不听得懂）**。
- 学术界设计了专门模拟人类听觉感知的客观评测指标，如 **PESQ**（语音质量）与 **STOI**（语音可懂度）。
- **核心难题**：与天然可微分的 SI-SDR 不同，**PESQ 等感知指标极其复杂、是不可微分（Non-differentiable）的黑盒函数**（输入两段音频吐出一个分数，无法直接算梯度做反向传播）。
- **前沿解法**：引用 **Fu, et al., ICML'19**（MetricGAN 等思路，通过训练可微分的代理评判网络或强化学习来间接优化不可微感知指标）。

#### 场景 B：给机器听（for machine，如 ASR 语音识别、Speaker Verification 语者验证）
- **极其常见且致命的工业界反直觉现象**：
  - 很多时候，你把带噪/混合语音先做 Denoise 或 Speech Separation，**人耳听起来确实干净好听多了，但直接丢给后端的语音识别（ASR）或语者验证系统后，识别正确率反而变差了！**
- **底层原因**：
  - 以 L1 / L2 / SI-SDR 为目标训练的分离模型，在压制噪声和干扰的过程中，**可能抹除了人耳察觉不到、但对 ASR/语者验证极其关键的细微声学特征**，或者引入了后端模型从未见过的非线性失真伪影。
- **正确工程范式**：
  - **千万不要把 Denoise / Separation 模型和 ASR 简单硬拼（Cascade）了事**。
  - 正确做法是：**把前端语音增强/分离模型与后端 ASR（或语者验证）模型串联在一起，进行端到端联合微调（End-to-End Fine-tuning）**，直接以**最小化下游 ASR 的 WER（Word Error Rate）**或**最大化语者验证准确率**作为真正的优化目标（参考 **Shon, et al., INTERSPEECH'19**）。

---

## 六、延伸阅读文献清单（To learn more）

![To learn more 延伸阅读经典文献列表](slides/16_to_learn_more_references.webp)

老师在课尾列出了 6 篇值得深入精读的语音增强与分离里程碑文献：

1. **Denoise Wavenet**（Rethage, et al., ICASSP'18）：将 WaveNet 思想引入时域端到端语音降噪的早期代表作。
2. **Chimera++**（Wang, et al., ICASSP'18）：融合 Deep Clustering 嵌入损失与 Mask 估计损失的双头联合训练架构。
3. **Phase Reconstruction Model**（Wang, et al., ICASSP'19）：在频域框架下显式建模并重建高质量相位信息的代表工作。
4. **Deep Complex U-Net: Complex masking**（Choi, et al., ICLR'19）：系统研究复数卷积网络与复数理想比率掩码（Complex Masking）。
5. **Deep CASA: Make CASA great again!**（Liu, et al., TASLP'19）：将经典计算听觉场景分析（CASA）的两阶段“同时分组 + 序列分组”思想与深度学习结合（WSJ0-2mix 达 17.7/18.0 dB）。
6. **Wavesplit: state-of-the-art on benchmark corpus WSJ0-2mix**（Zeghidour, et al., arXiv'20）：通过语者向量聚类 + 条件分离栈刷新 WSJ0-2mix SOTA（配合 Dynamic mixing 突破 20.4/20.6 dB）。

---

## 七、核心直觉与工程经验

1. **时域端到端分离的核心密码不是“抛弃频域”，而是“学出更优的过完备基”**：Conv-TasNet 用极短的 2 ms（16 samples）线性窗口映射到 512 维，既保留了极高时间分辨率，又通过 512 个基函数自发学出了低频密集的滤波器组，并**把相位信息隐式编码进了实数向量空间**。
2. **少给神经网络加“看似合理”的人为限制**：在 Conv-TasNet 消融实验中，**强制 Encoder 非负（ReLU）、强制 Encoder/Decoder 互为逆矩阵、强制两路 Mask 加和为 1（Softmax）**，全都是“直觉上很合理、实测却没帮助甚至明显掉点”的典型案例。端到端训练时，优先给足模型表达自由度。
3. **极短编码帧必须搭配超长感受野分离器**：2 ms 的局部帧无法判断语者身份，必须通过指数扩张的 Dilated TCN（$d=1 \to 128$ 重复 3~4 轮）将感受野拉长到 **1.53 秒**，同时配合 **Depthwise Separable Convolution** 将参数量压缩约 $3\times$。
4. **流式或任意截断音频场景，优先选平移不变的卷积/注意力架构而非纯 LSTM**：LSTM 极易过拟合训练数据的起始对齐位置，测试时截掉几十个采样点就可能性能腰斩；CNN 天然具备平移不变性，鲁棒性高一个量级。
5. **警惕单一 Benchmark 刷分带来的泛化幻觉**：WSJ0-2mix 上高达 15+ dB 的模型，换到中文或真实录音环境可能完全失效；上线前务必用真实目标领域、跨语种/跨录制条件的混合样本做 Out-of-Domain 实测（这也是本课 Bonus 作业的用意）。
6. **引入锚定模态（如人脸视频）可以直接消灭 PIT 难题**：纯音频多语者分离之所以需要 PIT，是因为通道与语者无对应关系；一旦引入视觉人脸流（Looking to Listen）或参考声纹，输出通道与目标语者一一绑定，训练更稳定且支持按需点选目标人声。
7. **未知语者数场景的工程折中**：固定 Mask 数的架构（如标准 TasNet）可通过 **One-and-Rest 递归框架**扩展至任意语者数，但落地成败高度取决于**停止准则（Stopping Criterion）**的准确度与误差累积控制。
8. **前端语音增强/分离对接 ASR 时，必须端到端联合微调**：人耳觉得变好听（高 SI-SDR / PESQ）不代表机器更容易识别；若最终目标是降低 WER，务必把前端分离网络与后端 ASR 串接起来做联合优化，避免级联性能倒退。

---

## 八、公式与数字核对 / 口播勘误

### 8.1 关键超参数与数值核对表

| 项目 | 课程 / 原论文精确数值 | 说明 |
| :--- | :--- | :--- |
| Encoder 窗长 $L$ | **16 samples = 2 ms** | 默认 8 kHz 采样率下 $16 / 8000 = 2\text{ ms}$，通常 50% 重叠（stride = 8 samples = 1 ms） |
| Encoder 特征维度 $N$ | **512-d** | 过完备线性变换：$16 \to 512$；Decoder 为 $512 \to 16$ |
| 基函数 FFT 频谱范围 | **0.5 – 4 kHz** | 8 kHz 采样率的奈奎斯特频率为 4 kHz，基函数高度集中在低频段 |
| TCN Dilation 范围 | **$d = 1, 2, 4, 8, 16, 32, 64, 128$** | 每个 Repeat 含 8 层 Dilated 1-D Conv |
| TCN Repeat 次数与感受野 | **Repeat = 3 → 1.53 s** | 总层数 $8 \times 3 = 24$ 层；超参数通常在 3~4 次之间调节 |
| Conv-TasNet (WSJ0-2mix) | **$\Delta\text{SI-SDR} = 15.3\text{ dB}$，$\Delta\text{SDR} = 15.6\text{ dB}$** | 对比 blstm-TasNet（13.2 / 13.6 dB）、Deep Clustering（10.8 dB） |
| DPRNN / Wavesplit (WSJ0-2mix) | **DPRNN: 18.8 / 19.0 dB；Wavesplit+DM: 20.4 / 20.6 dB** | 出自 Wavesplit 论文 Table 2（arxiv.org/pdf/2002.08933.pdf） |
| Looking to Listen 输入规格 | **3 秒音频（STFT $298 \times 257 \times 2$）+ 75 帧人脸视频** | 25 fps × 3 s = 75 frames，输出 Complex Masks |

### 8.2 课堂口播勘误与术语说明

1. **18:36 处的即时口误**：老师在复盘 08_tasnet_pipeline_visualization.webp 时，一开始顺口说“输入是两秒的……”，随后立即自行纠正为“**不，两秒，输入是两个 millisecond（2 ms）的声音讯号**”。笔记已统一写作精确值 **2 ms**。
2. **SI-SDR 与 SI-SNR 术语等价说明**：本讲口播与 PPT 表格中均使用 **SI-SDR / $\Delta\text{SI-SDR}$**（Scale-Invariant Signal-to-Distortion Ratio），在 Conv-TasNet 原论文（Luo & Mesgarani, TASLP'19）及诸多语音分离文献中，该指标亦常被称为 **SI-SNR（Scale-Invariant Signal-to-Noise Ratio）**，二者数学定义完全一致。
3. **PPT 参考链接精确核对**：第 6 张图（Depthwise Separable Convolution）中的 YouTube 链接经高清原图核验为 [https://youtu.be/L0TOXlNpCJ8](https://youtu.be/L0TOXlNpCJ8)（注意其中为小写字母 l 与大写字母 J）。
4. **课堂演示音频**：第 10 张图（Are all the problems solved?）与第 13 张图（Looking to Listen Demo）在视频中播放了真实分离对比音频与 Google 音视频演示片段，笔记已结合转写内容完整还原其实验设定与对比结论。
