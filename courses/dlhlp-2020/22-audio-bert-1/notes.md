# 李宏毅《DLHLP 2020》第 22 讲：Audio BERT (1/2)

- **课程**：Deep Learning for Human Language Processing（DLHLP 2020），台湾大学
- **讲者**：助教劉廷緯同学
- **视频**：https://www.youtube.com/watch?v=NN9Q9Jhtvvg
- **时长**：51:41
- **主题**：语音自监督学习全景，重点是把 BERT 搬到语音上的 **Mockingjay（Audio BERT）**，以及 TERA、对抗防御等延伸

本讲把当时语音自监督学习的方法分成三大流派来讲：**对比预测损失（Contrastive Predictive Losses）**、**重建损失（Reconstruction Losses）**，以及本讲重点 **BERT 风格的掩码预训练**。讲者说这一讲大约会介绍二十多个相关方法，并逐一说明它们的直觉、结构和实验设置。

---

## 1. 语音上的自监督学习是什么

![语音自监督学习：用大量无标注语音预训练，再帮助有监督的 ASR](slides/slide_01.webp)

**监督学习**需要成对标注数据。以语音识别为例，输入是人类语音 $x$，输出是文字转录 $y$（例如 “Tell me the weather”），系统就是 ASR，背后的应用包括小布（Xiao-Bu）、Siri、Alexa 这类语音助手。

**自监督学习**的精神是：

1. 手上有**大量没有标注的人类语音** $x'$。
2. 用这些语音**预训练**一个模型，让它从无标注数据里获得知识。
3. 再把这个预训练模型接到下游的 ASR（或其他语音任务）上，使它比“只用成对标注数据训练”更好。

图中特别标出：**预训练模型是在下游任务上被评估的**。也就是说，自监督预训练本身没有标签，好坏要看它能不能让后面的有监督系统变强。

---

## 2. 方法地图：两大流派，再加上 BERT 风格

![语音自监督方法总览：对比预测损失与重建损失](slides/slide_02.webp)

一开始主要分成两大类，像两个门派：

| 流派 | 代表 | 损失类型 | 来源 |
|---|---|---|---|
| **Contrastive Predictive Losses** | CPC、wav2vec、Bidir CPC、Modified CPC | 对比式（contrastive） | CPC、Bidir CPC 来自 DeepMind；wav2vec、Modified CPC 来自 Facebook |
| **Reconstruction Losses** | APC、Multi-Target APC、DeCoAR、Autoencoder、Audio2Vec、Phase | 重建式（reconstruction） | APC、Multi-Target APC 来自 MIT；DeCoAR 来自 Amazon；Autoencoder、Audio2Vec、Phase 来自 Google |

后面还会加入第三类 **BERT-Style**，以及实验室正在做的 TERA。

---

## 3. 对比预测损失：CPC 及其变体

### 3.1 CPC（Contrastive Predictive Coding）

![CPC：用上下文向量预测未来帧，并区分正负样本](slides/slide_03.webp)

**CPC** 的直觉是：**把时间上相近的表示拉近，把时间上相距较远（或不属于同一句）的表示推远。**

结构分两层：

1. **Encoder Network**：一个 **5 层卷积神经网络（CNN）**，扫过一排声音帧 $x_{t-3}, x_{t-2}, \ldots, x_{t+4}$，得到局部编码 $z$。
2. **Context Network**：一层 **门控循环单元（GRU）**，再把这些 $z$ 编码成上下文向量 $c_t$。

训练时，用当前的 $c_t$ 去**预测未来**的 $z_{t+1}, z_{t+2}, z_{t+3}, z_{t+4}$。预测不是回归出未来帧本身，而是判断：这个未来向量是不是和当前上下文**属于同一句**。

- 训练时会随机采样一些**假的**未来向量当负样本。
- 若红色的上下文和某个蓝色向量来自同一句，就希望它们在向量空间里**越近越好**。
- 若来自不同句子，或者是同一个说话人但讲的是不同内容，就希望它们**离得越远越好**。

讲者提到，这种对比目标有数学上的解释：**它在最大化两者之间的互信息（mutual information）**。

最终要学到的是上下文向量 $c_t$。CPC 原文的重要实验是 **音素分类（Phone Classification）** 和 **说话人分类（Speaker Classification）**。这两个设定后来成了比较标准的评测，后面很多工作都拿来和它比。CPC 本身也做过图像、文字等非语音任务，本讲只聚焦语音。

### 3.2 wav2vec：把 CPC 接到 ASR

![wav2vec：用 CPC 式表示替换声学特征，改进有监督 ASR](slides/slide_04.webp)

CPC 原文没有做 ASR，只做了分类。**Facebook 的 wav2vec** 把 CPC 学到的表示拿来当 ASR 的输入，**替换原本的声学特征**。

和 CPC 相比，结构上的差别是：上下文网络从 1 层 GRU 换成了 **9 层 CNN**，编码器仍是 5 层 CNN。损失仍然是 CPC 那一套对比预测。

贡献写在幻灯片上：**自监督预训练被证明可以改进有监督 ASR**。重要实验是 **WSJ / TIMIT 上的 ASR**。

### 3.3 Bidir CPC：双向上下文

![Bidir CPC：前向与后向 CPC 拼接，得到双向上下文](slides/slide_05.webp)

CPC 是**单向**的，只从过去看未来。**DeepMind 的 Bidir CPC（bidirectional CPC）** 在原来的前向 CPC 之外，再加一个**后向**版本：

- 右边是 **Forward**，从过去预测未来；
- 左边是 **Backward**，从未来预测过去；
- 两边的 CNN 和循环网络是分开的；
- 推理时把前向和后向的上下文 **concat** 起来。

这和文字上的 **ELMo** 很像：ELMo 也是把前向、后向语言模型的隐状态拼在一起。Bidir CPC 同样用于 ASR。

幻灯片上的贡献：

- **双向上下文 + ASR**；
- 从大量无标注数据（**8000 小时**）学到的表示，可以改进 **out-of-domain** 的迁移，包括不同数据集、跨语言。

重要实验是 **LibriSpeech 上的 ASR**。

### 3.4 Modified CPC：三处结构改进

![Modified CPC 的三项改动](slides/slide_06.webp)

**Facebook 的 Modified CPC** 针对原始 CPC 做了三处修改，实验后效果比原来更好：

1. 把原来的 **batch normalization** 改成 **channel-wise normalization**；
2. 把线性的 **prediction layer** 换成 **Transformer layer**；
3. 把上下文网络里的 **GRU** 换成 **LSTM**。

重要实验是 **音素分类**。

到这里，对比预测这一支的四个方法讲完：CPC、wav2vec、Bidir CPC、Modified CPC。

---

## 4. 重建损失：APC 及其变体

### 4.1 APC：语音版的语言模型

![APC：把文字语言模型改成预测下一帧声学特征](slides/slide_07.webp)

**APC（Autoregressive Predictive Coding，MIT）** 的想法更直接：文字上可以做语言模型，输入 word$_1$ 预测 word$_2$，下一步输入 word$_2$ 预测 word$_3$。语音版就是：

- 输入第 1 帧，输出第 2 帧；
- 下一步输入第 2 帧，输出第 3 帧；
- 以此类推。

也就是 **用过去的帧重建未来的帧**。

实现上，把文字语言模型最后的 **softmax 分类层换成回归层**，因为要还原的是连续的声学帧，而不是词表上的类别。

APC 同样用 **音素分类和说话人分类** 来验证学到的表示好不好。

### 4.2 Multi-Target APC：同时预测未来和过去

![Multi-Target APC：前向预测未来，并用辅助 RNN 重建过去](slides/slide_08.webp)

**Multi-Target APC（MIT）** 是同一批作者对 APC 的改良。原来的 APC 只有前向。这里在时刻 $t$ 的隐状态 $h_t$ 上加两个目标：

1. **预测未来**：根据当前及之前的输入，预测 $t+1$ 及之后的帧；
2. **重建过去**：把 $h_t$ 当作另一个辅助 RNN 的初始状态，从过去的方向一路重建 $t-3, t-2, t-1$ 等过去的帧。幻灯片上辅助 RNN 的输入从 $x_{t-4}$ 一带开始。

用意是：表示里**不仅要记得未来的信息，也要记得过去的信息**。两个目标都用重建损失，和 APC 一样。讲者说，**同时用过去和未来两个目标来训练，可以提升模型效能**。

### 4.3 DeCoAR：APC 加上 ELMo 的双向性

![DeCoAR：双向 LSTM 编码后，重建一段窗口内的声学帧](slides/slide_09.webp)

**DeCoAR** 是 **Deep Contextualized Acoustic Representations** 的缩写，来自 Amazon。它把 **APC 的重建目标**和 **ELMo 的双向性**合在一起。

做法：

1. 输入一串声学特征（图中是 filterbank feature）；
2. 经过多层 **前向 LSTM** 和 **后向 LSTM**，得到两个方向的表示；
3. 像 ELMo 一样把它们 **concat**；
4. 一次重建一个窗口里的帧，例如从 $x_t$ 到 $x_{t+K}$；
5. 从时间步 0 一路扫到最后一个时间步，把所有位置都重建一遍。

所以 DeCoAR 仍然是 **reconstruction-based** 的方法，只是上下文是双向的。重要实验是 **WSJ / LibriSpeech 上的 ASR**。

### 4.4 Autoencoder 与 Phase：瓶颈重建

![Autoencoder 与 Phase：用 ASR 编码器加 TTS 解码器做重建](slides/slide_10.webp)

另外三篇重建方法都来自 **Google**：Autoencoder、Audio2Vec、Phase。

**Autoencoder** 和 **Phase** 结构很像：

- 输入声学特征 $x$，经过编码器压成隐表示；
- 解码器用 **WaveNet**，把隐表示还原回输入；
- 对输入和重建结果计算重建损失。

差别在重建目标：

- **Autoencoder** 还原的是原来的声学特征（例如 mel / 频谱类特征）；
- **Phase** 还原的是 **相位（phase）**。

通过不同的重建目标，中间的瓶颈表示会保留对语音有意义的信息，再拿去帮助下游任务。

讲者指出，这个架构和很多 **语音转换（voice conversion）** 很像：语音转换也常用 **ASR encoder + TTS decoder** 的自编码器，中间再加约束。Google 这组自编码器同样有不同的约束变化。Autoencoder 的重要实验是音素分类；Phase 的重要实验是线性分类。

### 4.5 Audio2Vec：语音版的 Word2Vec

![Audio2Vec：CBoW、Skip-gram 与 Temporal gap 三个任务](slides/slide_11.webp)

**Audio2Vec（Google）** 是 **Word2Vec 的语音版**。熟悉 NLP 的话，Word2Vec 有两种经典任务，这里都换成对声学帧操作：

1. **CBoW**：看过去的帧和未来的帧，**预测中间这一块**。
2. **Skip-gram**：编码中间的帧，再**解码出左右两边**过去和未来的帧。
3. 另外提出第三个任务 **Temporal gap**：随机让编码器看两段音频，**预测它们之间隔了多少时间**。

这三个任务主要训练的是**编码器**。学好的编码器可以拿来初始化 ASR 的编码器，或者从中抽取表示给下游用。重要实验是线性分类。

到这里，对比预测和重建损失两大类都讲完了。接下来进入本讲重点：**BERT 怎样用到语音上**。

---

## 5. BERT 风格的语音预训练

![BERT 风格方法地图：vq-wav2vec、SLU BERT，以及四个直接做掩码重建的工作](slides/slide_12.webp)

BERT 用在语音上的做法也很多。地图右侧分成几块：

- **vq-wav2vec → vq-wav2vec-FT**（Facebook）：从对比预测这一支延伸出来，先把语音离散化，再训练文字版 BERT。
- **SLU BERT**（阿里巴巴）：夹在中间，既不完全属于对比，也不完全属于重建，而且**需要标签**。
- 紫色框里的四个工作：**Speech XLNet**（腾讯）、**Speech Encoder**（Amazon）、**MPC**（滴滴出行）、**Mockingjay**（李宏毅实验室）。它们把 BERT 的掩码思想直接用在连续声学特征上。

### 5.1 复习 BERT

![BERT：掩码语言模型，用 Transformer 编码器预测被遮住的词](slides/slide_13.webp)

**BERT（Bidirectional Encoder Representations from Transformers）** 是 Google 提出的 NLP 预训练方法，发表时在 **11 个 SOTA** 任务上取得当时最好结果。

核心训练任务是 **Masked LM（掩码语言模型）**，也就是完形填空：

- 输入一个句子，例如 “How are you today ?”；
- 把中间某个词换成 [M]，变成 “How are [M] today ?”；
- 模型根据上下文表示，预测被遮住的词是 **you**。

BERT 的主体是 **Transformer Encoder**，里面有 Multi-Head Attention、Add & Norm、Feed Forward。输出的 $R$ 就是 Transformer 的隐表示。分类头是一个覆盖整个词表的线性多类分类器，用来预测被 mask 的词。

### 5.2 BERT 本身也是自监督学习

![把 BERT 放进自监督学习框架：大量无标注文字帮助 QA](slides/slide_14.webp)

把 BERT 放回开头那张自监督示意图：

- **监督学习**：QA 模型需要成对标注，也就是文章（passage）、问题（question）和答案（answer）。例如读一段文章，回答 “Covid-19 outbreaks in year 2020”。
- **自监督**：用**大量原始文字** $x'$ 训练 BERT，让它从无标注文本里获得知识；再把 BERT 当作 QA 模型的初始化去做 fine-tune，QA 就会更强。

所以 **BERT 也是一种自监督方法**。语音版要做的，就是把“大量原始文字”换成“大量无标注语音”。

### 5.3 vq-wav2vec：先离散化，再训练文字版 BERT

![vq-wav2vec：向量量化后，用离散语音单元训练 BERT](slides/slide_15.webp)

**vq-wav2vec** 和它的 fine-tune 版本 **vq-wav2vec-FT** 都是 Facebook 的工作。

结构可以看成 **wav2vec 加上向量量化（VQ）**：

1. 底层仍是 wav2vec / CPC 那一套 CNN 编码器，损失也沿用 CPC 的对比损失。
2. 中间插入 **VQ**。随着时间步，编码器得到连续的隐向量 $z$。
3. 把 $z$ 投影成一组 logits。若示意里 codebook 大小是 4，就得到 4 维 logits，再变成概率。
4. 取概率最大的那一个，得到 one-hot，再从 **codebook** 里选出对应的码向量。训练时也可用 Gumbel 方式做可微的近似选择。
5. 选出的离散向量再送去算 CPC 损失。

**向量量化的意思**是：原本连续的向量可以取任意数值；现在限制它**只能是 codebook 里有限个向量中的一个**。codebook 大小可以是一万、两万、三万等。**这篇用的是 3 万**。于是所有语音都只用 3 万个不同向量来表示。

有了有限个离散单元之后，就可以训练一个**文字版 BERT**：

- 先用 vq-wav2vec 得到离散化的语音表示；
- 再像训练词级 BERT 一样训练 BERT。词级词典本来也常常是两三万个单位，所以 3 万个语音码和文字词典的规模是可比的；
- BERT 的输出是在这 3 万个离散符号上做预测；
- 训练好的表示可以当作声学模型，接到 ASR 编码器，或用来抽取特征。

**这是两阶段学习**：第一阶段做 VQ，第二阶段训练 BERT，之后才能用。下面那些直接在声学特征上做 BERT 的方法是**一阶段**的，一次就把 BERT 用上去。

### 5.4 SLU BERT：需要标签的 BERT 式训练

![SLU BERT：先用 CTC 训练声学模型，再把音素后验送进 BERT](slides/slide_16.webp)

**SLU BERT（阿里巴巴）** 比较特别，它和前面那些方法最大的不同是：**不是完全自监督，训练需要标签**。

流程：

1. 音频先经过一个由 CNN 和 GRU 组成的**声学模型（AM）**；
2. 这个声学模型用 **CTC loss** 对着真实音素训练，所以这一步需要标注；
3. 声学模型输出的是**音素后验（phoneme posterior）**，再把这些后验当作 BERT / Transformer 的输入；
4. 做 mask 时，被遮住的位置换成一个默认后验向量：占位音素 **[PAD]** 的概率设为 1；
5. Transformer 之后接 SLU 部分，用 BERT/XLNet 的损失，以及 pooling 后的分类损失。

也就是说，要先训练一个类似 ASR 声学模型的东西，再拿它的输出去训练 BERT。

### 5.5 同一时期冒出来的语音 BERT

![2019 年 10 月前后出现的 BERT 风格语音预训练](slides/slide_17.webp)

幻灯片写明：**这些工作大约都在 2019 年 10 月前后出现，并且都投了 ICASSP 2020**。其中 **Speech XLNet 和 MPC 没有被接收**，另外两篇被接收。Mockingjay 是李宏毅实验室的工作。

讲者接下来重点讲 Mockingjay：怎样把 BERT **直接**变成语音版 BERT。

---

## 6. Mockingjay：直接在声学帧上做 BERT

### 6.1 从文字 BERT 到 Speech BERT

![文字 BERT 与语音 BERT 的对应关系](slides/slide_18.webp)

| | NLP BERT | Speech BERT |
|---|---|---|
| 学习目标 | 语言表示学习 | 语音表示学习 |
| 预训练数据 | 无监督地在文字上预训练 | 无监督地在语音上预训练 |
| 输入 | 词 token A B C D E | 声学帧 |
| 输出 | 表示 $R$，可抽取给下游 NLP，也可 fine-tune | 表示，可抽取给下游语音任务，也可 fine-tune |

文字 BERT 预训练在文字上，之后可以用于很多下游任务。语音 BERT 直接预训练在声学帧上，输入是 frame，输出是 representation，同样可以接到不同的语音任务。

### 6.2 Mockingjay 在自监督框架里的位置

![Mockingjay：用大量无标注语音帮助音素或说话人分类](slides/slide_19.webp)

把开头的示意图换成 Mockingjay：

- 上面仍是监督学习：语音 $x$ 经过音素 / 说话人分类器，得到类别；
- 中间用大量无标注语音 $x'$ 预训练 Mockingjay；
- 下面把 Mockingjay 接到分类器上，提升音素分类或说话人分类。

这篇里的下游任务主要是 **phone / speaker classification**。

### 6.3 预训练任务：Masked Acoustic Model

![Masked Acoustic Model：遮住部分帧，再用 L1 损失重建](slides/slide_20.webp)

Mockingjay 的预训练任务叫 **Masked Acoustic Model（MAM）**。

1. 有一排真实的声学帧，对应一句话的频谱图，记为 A B C D E F G H I J K。
2. 一个 masking policy 随机把其中一些帧**设成 0**，得到例如 A B 0 D E 0 0 H 0 J K。
3. 被破坏的输入经过多层 **Transformer Encoder**。这里的 self-attention 是**双向**的。
4. 得到 Mockingjay representations。
5. 再经过一个 **prediction head**（前馈网络），还原出原本的帧。
6. 只在被预测的那些帧上，计算还原结果和真实帧之间的 **L1 loss**。

输入是被 mask 成 0 的帧，输出要还原原本的帧。蓝色表示要同时看左边和右边，才能知道中间被遮住的地方应该是什么，因此学到的是**考虑了整句话的双向上下文表示**。

### 6.4 掩码的概率策略

![与 BERT 相同的 15% / 80% / 10% / 10% 掩码策略](slides/slide_21.webp)

具体的 mask 方式和 BERT 一样：

1. 在整句里先选出 **15%** 的帧作为预测目标。
2. 对所有被选中的帧：
   - **80%** 的时候 mask 成 0；
   - **10%** 的时候替换成随机帧；
   - **10%** 的时候保持不动。

三种情况每次只发生一种，但每次都会选出 15% 的帧来处理。这样做是为了让模型不能只依赖“看到 0 就知道这里被遮住”，也要能处理被替换或看起来没变、但仍被要求预测的位置。

### 6.5 输入特征：被 mask 的频谱图

![80 维 mel 频谱加一阶差分，黄色竖线标出被置零的帧](slides/slide_22.webp)

实际输入是声学特征：

- **80 维 mel-spectrogram**；
- 再加上它的**一阶差分（first derivative）**。

所以纵轴的 channel 大约到 160，中间有一条分界，上半和下半分别对应 mel 与一阶差分。横轴是 frames，例子里大约有 300 多帧。

黄色竖线标出的位置被 **Masked to Zero**。因为掩码区间可以重叠，有的竖条比较细，有的比较粗。

### 6.6 重建可视化

![从被 mask 的频谱，经 Mockingjay 表示，再由 prediction head 还原](slides/slide_23.webp)

可视化从上到下是：

- **Real**：真实频谱；
- **Pred**：prediction head 还原出来的频谱；
- 中间的 **Repr.**：Mockingjay 的隐表示，人眼看不出明确含义；
- 底部的 **Masked Frames**：输入时被遮住的频谱。

模型能够从隐表示重建出和真实频谱很像的结果。幻灯片写着：**模型可以从隐表示重建出频谱图形式的内容**。还原结果和隐表示本身差别很大，说明 prediction head 确实把表示解码回了声学特征。

### 6.7 从文字迁移到语音：下采样与连续掩码

![声学特征又长又平滑，因此需要下采样和连续掩码](slides/slide_24.webp)

文字 BERT 和语音 BERT 的输入不一样：一个是离散 token，一个是连续语音。声学特征有两个特点：

- **序列很长**；
- **局部很平滑**，因为 STFT 的窗是有重叠的。

随便一句话的长度就可能超过 500 帧。BERT 的输入长度通常限制在 **不超过 512**。语音句子动辄上千帧，直接套用会很难。

因此需要两件事：

1. **缩短序列**；
2. **一次 mask 更长的一段**。

对应两个技巧：

**Downsampling（下采样），$R=3$**

- 一排长度为 9 的输入，每 3 帧叠在一起；
- 序列长度缩短为原来的 $1/3$；
- **没有丢掉信息**，只是把相邻帧堆到特征维度上。

这个改动主要是为了 Transformer 的 self-attention。self-attention 会对整个输入做 query，序列越长，**显存占用越大**，所以要先缩短长度。

**Consecutive masking（连续掩码），$C=3$**

- 如果只 mask 单独一帧，左右相邻帧往往还包含这一帧的信息，因为语音局部很平滑，模型可以轻易从旁边抄过来，学不到东西；
- 因此要 mask 更长的范围。$C=3$ 时，连续 3 帧一起设成 0；
- 下采样之后再做连续掩码，图中标成 $R=3, C=3$。

### 6.8 模型结构与训练设置

![Mockingjay 的 Transformer 结构、BASE/LARGE 规模与训练步数](slides/slide_25.webp)

Mockingjay 里的 Transformer Encoder 和 BERT 相同：

- Multi-Head Attention → Add & Norm → Feed Forward → Add & Norm；
- 堆叠 $L_{\text{num}}$ 层。

两种规模：

| 模型 | 层数 $L_{\text{num}}$ |
|---|---|
| **BASE** | 3 |
| **LARGE** | 12 |

其他超参数：

- 隐层维度 $H_{\text{dim}} = 768$；
- 前馈层维度 $F_{\text{dim}} = 3072$；
- 注意力头数 $A_{\text{num}} = 12$。

训练设置：

- 在 **LibriSpeech 360 小时** 上训练；
- 预训练步数 **500k**；
- fine-tune 步数 **50k**，约 **2 个 epoch**。

讲到这里，讲者停下来问有没有问题，可以在留言区提问。没有问题就继续讲下游用法。

---

## 7. 怎样接到下游任务

文字 BERT 可以 fine-tune，也可以当词表示来用。语音上 Mockingjay 有三种接法。

### 7.1 特征抽取

![特征抽取：冻结 Mockingjay，把表示交给分类器](slides/slide_26.webp)

**1）Feature Extraction**

- 预训练好的 Mockingjay **冻结（Frozen）**，参数不再更新；
- 输入声学特征，输出 Mockingjay representations；
- 这些表示直接当作下游分类器的输入。分类器本来吃声学特征，现在改吃 Mockingjay 的表示；
- 分类器只用**少量成对标注数据**训练。

### 7.2 各层加权和

![各层加权和：冻结模型，只学习各层的权重](slides/slide_27.webp)

**2）Weighted Sum from All Layers（WS）**

- Mockingjay 有很多层，从**每一层**都取出表示；
- 用一组从数据中学出来的权重做加权和，得到最终向量。图中示意权重为 Layer1 的 0.5、Layer2 的 0.2、Layer3 的 0.3；
- 这个做法和 NLP 里的 **ELMo** 很像；
- Mockingjay 本身仍然 **冻结**，只有这些加权系数会从数据中学习；
- 分类器同样用少量标注数据训练。

### 7.3 Fine-tune

![Fine-tune：用预训练参数初始化，分类器和 Mockingjay 一起更新](slides/slide_28.webp)

**3）Fine-tune（FT2）**

- 用预训练好的 Mockingjay **初始化**下游模型；
- **不冻结（Not Frozen）**；
- 分类器和整个 Mockingjay 一起，用少量成对数据更新。

这和大家熟悉的 BERT fine-tuning 相同。FT2 表示 fine-tune 2 个 epoch。

---

## 8. 实验结果

### 8.1 三个任务上的整体比较

![三个任务上 Mel、BASE、LARGE 的准确率](slides/slide_29.webp)

| 声学特征 | Phoneme Classification | Speaker Recognition | Sentiment Classification |
|---|---:|---:|---:|
| Mel Features | 49.1 | 70.1 | 64.6 |
| BASE | 60.9 | 94.5 | 67.4 |
| LARGE | **64.3** | **96.3** | **70.1** |

三个任务上的结论一致：

$$
\text{Mel} < \text{BASE} < \text{LARGE}
$$

也就是说，普通 mel 特征最差，较小的 BASE 更好，更大的 LARGE 又更好。

![加上各层加权和之后，LARGE-WS 在三个任务上都最好](slides/slide_30.webp)

| 声学特征 | Phoneme Classification | Speaker Recognition | Sentiment Classification |
|---|---:|---:|---:|
| Mel Features | 49.1 | 70.1 | 64.6 |
| BASE | 60.9 | 94.5 | 67.4 |
| LARGE | 64.3 | 96.3 | 70.1 |
| LARGE-WS | **69.9** | **96.4** | **71.1** |

从各层抽取表示再加权求和之后，效果更好：

$$
\text{LARGE} < \text{LARGE-WS}
$$

### 8.2 低资源实验：标注越少，预训练越值钱

低资源实验看的是：减少标注量之后，不同表示的音素分类准确率如何变化。横轴是标注数据量，从 train-clean-360 的 **360 小时**一路减到 **0.36 小时（约 36 分钟）**。纵轴是 test-clean 上的音素准确率。标注越少，曲线整体会往右下方掉。

![低资源：mel 特征随标注减少而下降](slides/slide_31.webp)

Mel 特征：

| 标注时长（小时） | 360 | 45 | 18 | 3.6 | 1.8 | 0.36 |
|---|---:|---:|---:|---:|---:|---:|
| Mel-feature | 49.1 | 49.1 | 49.2 | 44.9 | 41.7 | 35.2 |

![低资源：BASE 全面高于 mel](slides/slide_32.webp)

BASE：

| 标注时长（小时） | 360 | 45 | 18 | 3.6 | 1.8 | 0.36 |
|---|---:|---:|---:|---:|---:|---:|
| BASE | 60.9 | 59.9 | 59.9 | 57.7 | 54.8 | 45.1 |

BASE 整条线都比 mel 高一截，虽然标注变少时也会下降。结论：**Mel < BASE**。

![低资源：LARGE 在标注较多时优于 BASE](slides/slide_33.webp)

LARGE：

| 标注时长（小时） | 360 | 45 | 18 | 3.6 | 1.8 | 0.36 |
|---|---:|---:|---:|---:|---:|---:|
| LARGE | 64.3 | 63.9 | 62.4 | 55.5 | 52.1 | 46.6 |

标注较多时，LARGE 比 BASE 好。标注降到 3.6 小时及以下时，LARGE 反而落到 BASE 下面：3.6 小时处 LARGE 为 55.5、BASE 为 57.7；1.8 小时处为 52.1 对 54.8；0.36 小时处为 46.6 对 45.1，两者又接近。幻灯片给出的总体结论仍是：**Mel < BASE < LARGE**。

![低资源：LARGE-WS 只用 0.1% 标注就超过用全部标注的 mel](slides/slide_34.webp)

LARGE-WS：

| 标注时长（小时） | 360 | 45 | 18 | 3.6 | 1.8 | 0.36 |
|---|---:|---:|---:|---:|---:|---:|
| LARGE-WS | 69.9 | 68.4 | 66.5 | 62.0 | 59.7 | 52.8 |

红色的 LARGE-WS 比前面几条都好。最右边有一个很醒目的对比：

> **只用 0.1% 的标注，LARGE-WS（52.8%）超过了使用 100% 标注数据的 Mel（49.1%）。**

这说明自监督预训练非常有效：先用大量无标注语音预训练，下游即使只有极少标注，也可以超过“mel 特征 + 全部标注”。这也是 BERT 强的地方，语音上同样成立。

![低资源：fine-tune 两个 epoch 的 BASE-FT2 超过前面所有设定](slides/slide_35.webp)

再加上 fine-tune：

| 标注时长（小时） | 360 | 45 | 18 | 3.6 | 1.8 | 0.36 |
|---|---:|---:|---:|---:|---:|---:|
| BASE-FT2 | 84.3 | 82.9 | 79.7 | 72.4 | 68.7 | 57.9 |
| BASE-FT500 | 88.2 | — | — | — | — | — |

- 粉红色的 **BASE-FT500** 是 fine-tune **50 万步**的上限，在 360 小时标注时达到 **88.2**；
- **BASE-FT2** 是 fine-tune **2 个 epoch**，已经拿到了大部分进步，从冻结特征那一档明显升到紫色这条线；
- 有 fine-tune 时，效果比前面所有没有 fine-tune 的设定都好。结论：**All < BASE-FT2**。

![低资源：BASE-FT2 只用 0.1% 标注也超过用全部标注的 mel](slides/slide_36.webp)

同样可以观察到：

> **只用 0.1% 的标注，BASE-FT2（57.9%）超过了使用 100% 标注数据的 Mel（49.1%）。**

---

## 9. 回到方法地图，并引出 TERA

![Audio BERT 的共同直觉：能预测被遮住的局部语音，就学到了双向上下文](slides/slide_37.webp)

红色框里的四个 Audio BERT 做法大同小异，细节不同，但主要概念都是左边这张图：

- 把部分帧 mask 成 0；
- 输出端用重建损失还原被遮住的帧。

**核心直觉**：如果模型能够预测中间被遮住的一小段语音，它就必须理解这段语音的前文和后文，于是蓝色表示里会包含双向上下文。实验也表明这样得到的向量是好的。

![TERA：Transformer Encoder Representations from Alteration](slides/slide_38.webp)

实验室当时正在做 Mockingjay 的进阶版，叫做 **TERA（Transformer Encoder Representations from Alteration）**。它把 Mockingjay 扩展成**在三个维度上做多目标学习**。

### 9.1 不只在时间轴上改动输入

![回顾时间轴掩码，并考虑在 fMLLR 的三个轴上做改动](slides/slide_39.webp)

原来的 BERT / Mockingjay 是在**时间轴**上 mask mel 频谱。频谱其实还有另外两个轴：

- **时间轴（Temporal Axis）**；
- **通道轴（Channel Axis）**；
- **幅度轴（Magnitude Axis）**。

TERA 在三个轴上都可以改动输入。这篇使用的是 **fMLLR** 特征。讲者也说，原则上用哪一种声学特征都可以。

### 9.2 三个轴上的 alteration

![TERA 的多目标预训练：时间掩码、通道掩码、幅度噪声及其组合](slides/slide_40.webp)

| 子图 | 做法 |
|---|---|
| A | 原始 fMLLR 特征 |
| B | 沿**时间轴**把连续片段 mask 成 0。这就是 Mockingjay / Audio BERT 做的事 |
| C | 沿时间轴把连续片段**替换成随机片段** |
| D | 沿**通道轴**把连续片段 mask 成 0，也就是横着遮掉一整排通道 |
| E | 在**幅度**上加上采样得到的高斯噪声 |
| F | 把 B、D、E 三种改动**组合**在一起 |

采样出来的噪声很小，肉眼不容易看出来；组合之后，原本被置零的位置上可以看到一些噪声。

目标仍然是：从被改动过的输入，**还原出干净的特征**。这样模型学到的不只是时间上的双向上下文，也包括通道方向的信息。

实验上的观察：

- **通道轴上的 mask** 可以帮助学到说话人相关的信息；
- **时间轴上的 mask** 可以帮助学到双向的音素信息；
- **幅度上的增减扰动** 可以让模型在整体任务上都有提升。

### 9.3 TERA 同样放进自监督框架

![TERA 用无标注语音改进 ASR、音素分类或说话人分类](slides/slide_41.webp)

把 TERA 放回自监督示意图：大量无标注语音预训练 TERA，再帮助 ASR、音素分类或说话人分类。下游输出可以是文字转录，例如 “Tell me the weather”。

---

## 10. 小结：辅助任务决定模型学到什么

![按预测方向和损失类型整理全部方法](slides/slide_42.webp)

幻灯片上的一句话很重要：

> **辅助任务的设计，从根本上决定了模型学到什么。**

可以按“用什么去预测什么”来分：

- **只用过去预测未来**：CPC、wav2vec、APC、Autoencoder、Phase 等偏单向或重建未来的方法；
- **同时利用过去和未来，预测当前**：双向方法，以及 BERT 风格的掩码重建。

颜色对应前面的地图：

- 绿色：对比预测，CPC 一系；
- 紫色：重建损失，APC 一系；
- 橘色：BERT 风格的预训练。

到这里，地图上的自监督方法都讲完了。

---

## 11. Mockingjay 还能做什么

![Mockingjay 之后的三个延伸方向](slides/slide_43.webp)

Mockingjay 发表于 **ICASSP 2020**。之后还有三个在 **2020 年 5 月 15 日**投稿到 **InterSpeech 2020** 的工作：

1. **Mockingjay for Adversarial Defence**
2. **Improving Mockingjay: Speech ALBERT**
3. **Understanding Self-Attention**

本讲详细讲第一个。后两个分别由对应的同学在后续内容中介绍。

![还可以用 Mockingjay 做对抗防御](slides/slide_44.webp)

第一个方向：用 Mockingjay 保护模型，抵御对抗攻击。

---

## 12. 对抗攻击与 Mockingjay 防御

### 12.1 什么是对抗攻击

![熊猫图像加上很小的噪声后，被高置信度识别成长臂猿](slides/slide_45.webp)

经典图像例子：

- 原图是熊猫，模型以 **57.7%** 的置信度判断为 “panda”；
- 加上 **0.007** 倍的噪声后，人眼看起来仍然是熊猫；
- 模型却以 **99.3%** 的置信度判断为 “gibbon”（长臂猿）。

这就是攻击成功：**对人来说几乎没有差别，对机器来说识别结果被改掉，而且置信度还很高。**

这类攻击可以针对人脸识别、声纹识别等 AI 安全系统。攻击方法很多，基本上都是**基于梯度**的：学习一个噪声，加到输入上。防御则是想办法让加上噪声之后，识别结果不受影响。

### 12.2 语音上的声纹锁与重放

![声纹锁：路人被拒绝，目标说话人被允许；录音重放可能骗过系统](slides/slide_46.webp)

语音场景里，假设有一个声纹锁。路人说一句话，因为不是目标说话人，结果是 **ACCESS DENIED**。目标说话人本人来说，应该是 **ACCESS GRANTED**。

但如果用 **audio playback**，也就是播放目标说话人的录音，或者用 TTS 合成他的声音，去尝试开锁，就有可能成功。因为播放录音和本人真实说话，对机器来说很像，不容易分开。

### 12.3 Anti-Spoofing 模型

![在说话人验证之前，先用防欺骗模型丢掉录音或合成语音](slides/slide_47.webp)

因此会在 **Speaker Verification Model** 前面再加一个 **Anti-Spoofing Model**：

- 如果声音被人为改动过，例如录音重放或 TTS 合成，就判定为 **Spoofing**，直接丢掉，不再交给后面的说话人验证；
- 如果声音没有被改动，是 **Non-Spoofing**，才交给说话人验证模型继续确认。

它是一道预防：防止被改动过的声音、录音或合成语音来攻击声纹锁。正常的 audio playback 会被判成 spoofing 并丢弃。

### 12.4 怎样攻击防欺骗模型

![对防欺骗模型加入对抗噪声，使 spoofing 被判成 non-spoofing](slides/slide_48.webp)

攻击目标是：原本的 audio playback $x$ 会被防欺骗模型判成 **Spoofing**，攻击者希望加上扰动后，它被判成 **Non-Spoofing**。

$$
\tilde{x} = x + \delta
$$

- $\delta$ 是对抗噪声；
- $\tilde{x}$ 是对抗样本；
- 对人耳来说，$\tilde{x}$ 和 $x$ 可能听起来一样。

优化时比较 $f(x)$ 和 $f(\tilde{x})$ 的差异 $\text{Diff}(f(x), f(\tilde{x}))$，再用 **梯度下降** 更新。这里的梯度下降**不是用来更新模型参数**，而是用来更新噪声 $\delta$，学习这个噪声应该长什么样。

攻击希望 $f(\tilde{x})$ 离开原来的 spoofing 判断，变成 non-spoofing。讲者说，这类攻击的成功率相当高。问题于是变成：怎样防御。

### 12.5 把 Mockingjay 挡在前面

![把 Mockingjay 放在防欺骗模型之前，作为防御](slides/slide_49.webp)

做法是把 Mockingjay **直接挡在 Anti-Spoofing Model 前面**。输入先经过 Mockingjay，再进入防欺骗模型。希望 Mockingjay 把对抗信号过滤掉，让后面的模型仍然能正确判断 spoofing / non-spoofing。

### 12.6 防御实验

![四种攻击设定下，Mockingjay 的准确率几乎不随攻击强度下降](slides/slide_50.webp)

四张图分别是两个模型、两种攻击方法：

- A）用 **PGD** 攻击 **LCNN**
- B）用 **FGSM** 攻击 **LCNN**
- C）用 **PGD** 攻击 **SENET**
- D）用 **FGSM** 攻击 **SENET**

横轴是攻击信号强度 $\epsilon$，从 0 增大到 16。纵轴是防欺骗模型的准确率。准确率掉下去，表示被攻击成功；准确率保持很高，表示没有被攻击成功。

图例包括 Mock、rand、mel、medium、mean、guassian、scratch：

- **红色 Mock**：预训练过的 Mockingjay。在不同攻击强度下几乎持平，**不受攻击影响**；
- 其他方法多半是基于滤波的防御，例如 median、mean filter、高斯滤波；
- **绿色高斯滤波**在一部分攻击强度下也很稳，但在某些设定里仍会被影响；
- **灰色**的特征类基线比较差；
- **橘色 rand**：结构相同但**随机初始化、没有预训练**的 Mockingjay。它和红色的差别，就是有没有预训练。橘色在一些图里非常弱，说明效果好**不是因为前面多叠了一堆层**，而是因为**预训练过**；
- **蓝色 scratch**：把 Mockingjay 接到防欺骗模型前面，但从头训练。这样不行，准确率大约只有五十几，和没有有效防御差不多。

红色曲线说明：**预训练过的 Audio BERT / Mockingjay 才能起到防御作用。**

### 12.7 逐层观察对抗信号被滤掉

![LNSR：对抗样本与干净样本的隐状态差异随层数下降](slides/slide_51.webp)

另一个实验计算 **layer-wise noise-to-signal ratio（LNSR）**，衡量攻击信号在各层之间是否递减。

对每一层，分别把正常声音和被攻击的声音送进去，比较该层隐状态 $h_i^n$ 与被攻击后的隐状态 $\tilde{h}_i^n$，再用原本隐状态的大小做归一化：

$$
\text{LNSR}_i = \sum_{n=1}^{N} \frac{\|\tilde{h}_i^n - h_i^n\|_2}{\|h_i^n\|_2}
$$

图中比较了 PGD8、PGD16、FGSM8、FGSM16。

- 横轴 0 是输入所在的位置。输入处，干净的 $x$ 和对抗的 $\tilde{x}$ 差很多，所以 LNSR 较高；
- 一进入模型，LNSR 就开始下降；
- 层数增加后，LNSR 越来越小。

也就是说，**攻击信号随着 Mockingjay 的层数增加被过滤掉了**。这解释了 Mockingjay 为什么能做防御。

---

## 13. 另外两个延伸，以及总结

![Talk 2：Audio ALBERT / Speech ALBERT](slides/slide_52.webp)

第二个延伸是 **Audio ALBERT**。既然已经有语音版 BERT，也就是 Mockingjay，那么能不能做一个语音版的 **ALBERT**？答案是可以。这部分由后续同学介绍。图中画出 Speech ALBERT 和 Transformer Encoder 的层结构，关注的是层数 $L_{\text{num}}$ 以及参数共享这类 ALBERT 式改动所在的编码器。

![Talk 3：理解 Mockingjay 里的 Self-Attention](slides/slide_53.webp)

第三个延伸是 **Understanding Self-Attention**：理解 self-attention 到底在做什么，模型到底学到了什么。这部分也由后续同学介绍。图中特别框出 Transformer Encoder 里的 Multi-Head Attention。

![结论：自监督学习是一个有很多想法可以做的新题目](slides/slide_54.webp)

总结：

> **Self-supervised learning, a brand new topic with lots of ideas that we can work on!**

语音自监督学习还有许多点子和研究方向可以做。

---

## 14. 核心直觉与工程经验

1. **自监督的价值在下游。** 预训练不需要标签，但要用下游的 ASR、音素分类、说话人识别来检验。大量无标注语音的意义，是让少量标注也能训出好系统。

2. **辅助任务决定表示里有什么。** 只预测未来，表示偏向前向上下文；同时重建过去和未来，或遮住中间再还原，表示才会带上双向上下文。TERA 进一步说明：在通道轴上 mask，更容易学到说话人信息；在时间轴上 mask，更容易学到音素信息。

3. **对比学习和重建学习是两条不同的路。** CPC 一类不要求还原波形或频谱，而是让同一句里时间相近的表示靠近、让负样本远离。APC 一类则直接重建声学帧。BERT 风格则是遮住一部分，再重建被遮住的部分，从而逼出双向上下文。

4. **语音不能原样照搬文字 BERT。** 声学帧是连续值，所以输出头是回归，损失用 L1，而不是词表上的 softmax。序列又长又平滑，所以要 **下采样缩短长度**，并 **连续 mask 一段**，否则模型可以从左右邻帧直接抄答案。下采样是把相邻帧叠起来，长度变短但信息不丢，主要是为了降低 self-attention 的显存。

5. **离散化是另一条把 BERT 用到语音上的路，但要两阶段。** vq-wav2vec 用大小约 3 万的 codebook，把连续语音变成有限符号，再训练文字版 BERT。直接在声学特征上做掩码重建则是一阶段。

6. **不是所有叫 BERT 的语音模型都是自监督。** SLU BERT 先用 CTC 和音素标签训练声学模型，再把音素后验送进 BERT，因此依赖标注。

7. **下游接法要按标注量和算力选。**
   - 特征抽取：冻结预训练模型，只训分类器，最省；
   - 各层加权和：仍然冻结主干，只学各层权重，往往比只取最后一层更好；
   - Fine-tune：主干和分类器一起更新，效果最好。fine-tune 2 个 epoch 就能拿到大部分收益，更长的 fine-tune 还能再高一些。

8. **低资源时，预训练可以抵掉大量标注。** LARGE-WS 只用 0.1% 标注得到 52.8%，高于 mel 用 100% 标注的 49.1%；BASE-FT2 只用 0.1% 标注得到 57.9%，同样高于 49.1%。

9. **防御效果来自预训练，而不是多叠几层。** 随机初始化的同结构模型、以及从头训练接到防欺骗模型前面的做法，都挡不住攻击。只有预训练过的 Mockingjay 在 PGD / FGSM 增强时准确率保持平稳。LNSR 随层数下降，说明对抗扰动在网络内部被逐步削弱。

10. **掩码策略要保留 BERT 的 80/10/10。** 被选中的 15% 里，大部分置零，少部分换成随机帧，少部分保持原样，避免模型只学会识别“这里是 0”。

---

## 15. 公式与数字核对 / 口播勘误

1. **预训练步数。** 口播听起来像“550 万个 step”。幻灯片写的是 **Pre-train steps = 500k**，即 50 万步。以幻灯片为准。fine-tune 为 **50k steps（2 epochs）**。

2. **BASE / LARGE 层数。** 口播把层数说得含糊。幻灯片明确写 **BASE (L=3)**、**LARGE (L=12)**。

3. **fine-tune 的准确率。** 口播说 fine-tune 可以到“84 趴”。图上 360 小时处，**BASE-FT2 = 84.3**，而 fine-tune 50 万步的 **BASE-FT500 = 88.2**。口播的 84 对应的是 FT2 的起点，不是 50 万步那条上限。

4. **0.1% 标注的对比。** 图注写明：0.36 小时约为 360 小时的 0.1%。LARGE-WS 为 **52.8%**，BASE-FT2 为 **57.9%**，mel 使用全部标注为 **49.1%**。

5. **vq-wav2vec 的 codebook。** 口播说这篇用 3 万。与幻灯片讲解一致：离散单元规模和文字词典的两三万可比。

6. **Bidir CPC 的无标注数据量。** 幻灯片写 **8000 hrs**，用于说明大量无标注数据有助于 out-of-domain、跨数据集和跨语言迁移。

7. **攻击例子的数字。** 熊猫置信度 **57.7%**，加上 **0.007** 倍噪声后，被判为 gibbon，置信度 **99.3%**。

8. **对抗优化的方向。** 口播先说要 minimize 两者的 difference，随后又说希望 $f(\tilde{x})$ 和 $f(x)$ 离得越远越好，因为它要把 spoofing 判成 non-spoofing。按任务含义，攻击是让对抗样本的输出**偏离**原来的 spoofing 判断。幻灯片只标了 $\text{Diff}(f(x), f(\tilde{x}))$ 和 Gradient Descent，并标明梯度是用来更新噪声 $\delta$，不是更新模型参数。

9. **LNSR。** 口播把它说成 layer-wise 的差异并按原本隐状态归一化。公式按幻灯片写作：

$$
\text{LNSR}_i = \sum_{n=1}^{N} \frac{\|\tilde{h}_i^n - h_i^n\|_2}{\|h_i^n\|_2}
$$

10. **方法数量。** 开场口播说大约会讲 24 个方法。正文按幻灯片地图逐一覆盖：对比预测 4 个、重建 6 个、BERT 风格中的 vq-wav2vec 及其 FT、SLU BERT、Speech XLNet、Speech Encoder、MPC、Mockingjay，以及 TERA。数量以地图上实际出现的方法为准，不把口播的约数当成精确清单。

11. **投稿信息。** BERT 风格语音工作大约出现在 **2019 年 10 月**，并投稿 ICASSP 2020；Speech XLNet 和 MPC 未被接收。三个延伸工作的投稿时间是 **2020 年 5 月 15 日**，目标会议 InterSpeech 2020。

12. **输入特征维度。** Mockingjay 输入是 **80 维 mel-spectrogram 加一阶差分**，因此通道维约为 160。TERA 使用 **fMLLR**。
