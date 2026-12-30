# [DLHLP 2020] 第 14 讲：Speech Synthesis (2/2) — More than Tacotron 完整学习笔记

> **课程来源**：李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》  
> **视频链接**：https://www.youtube.com/watch?v=Eau1Fr2x86Y  
> **视频时长**：58:23（原始分辨率 960×720，已按 16:9 完整保留无裁切整理为 1920×1080 截图）  
> **课程配套讲义**：`TTS (v4).pdf`  
> **本讲主题**：在上一讲（Tacotron 端到端语音合成）的基础上，系统剖析 **Tacotron 2 尚未解决的核心痛点**（发音错误、注意力崩坏、长句退化、漏词与重复、不可控风格），并依次展开 **Beyond Tacotron**（字符/音素混合输入、句法与 BERT 特征增强、多种注意力约束与改进、非自回归模型 FastSpeech / DurIAN、ASR 与 TTS 对偶学习 Speech Chain）与 **Controllable TTS**（声纹克隆 Speaker Embedding、Global Style Tokens / GST-Tacotron、两阶段训练 Two-stage Training）以及课堂深度问答。

---

## 目录

- [1. 课程总览（Outline）](#1-课程总览outline)
- [2. 发音错误问题（Mispronunciation）与混合输入](#2-发音错误问题mispronunciation与混合输入)
  - [2.1 为什么音质逼近真人，人类仍觉得 Tacotron 2 较差？](#21-为什么音质逼近真人人类仍觉得-tacotron-2-较差)
  - [2.2 主流 TTS 语料库规模与词汇量瓶颈](#22-主流-tts-语料库规模与词汇量瓶颈)
  - [2.3 解决方案：Character and Phoneme Hybrid Input](#23-解决方案character-and-phoneme-hybrid-input)
- [3. 为 Encoder 注入更多先验信息（More Information for Encoder）](#3-为-encoder-注入更多先验信息more-information-for-encoder)
  - [3.1 句法信息（Syntactic Information）与短语停顿](#31-句法信息syntactic-information与短语停顿)
  - [3.2 BERT Embedding 作为输入](#32-bert-embedding-作为输入)
- [4. 注意力机制的改进与约束（Attention Improvements）](#4-注意力机制的改进与约束attention-improvements)
  - [4.1 Guided Attention（引导注意力）](#41-guided-attention引导注意力)
  - [4.2 Monotonic Attention 与 Location-aware Attention](#42-monotonic-attention-与-location-aware-attention)
  - [4.3 长句注意力鲁棒性对比（Battenberg et al., ICASSP'20）](#43-长句注意力鲁棒性对比battenberg-et-al-icassp20)
  - [4.4 Deep Voice 3 的注意力约束技巧](#44-deep-voice-3-的注意力约束技巧)
- [5. 显式时长建模与非自回归合成：FastSpeech 与 DurIAN](#5-显式时长建模与非自回归合成fastspeech-与-durian)
  - [5.1 为什么传统 Seq2Seq 注意力容易漏词与重复？](#51-为什么传统-seq2seq-注意力容易漏词与重复)
  - [5.2 FastSpeech / DurIAN 架构与长度调节机制](#52-fastspeech--durian-架构与长度调节机制)
  - [5.3 离散时长不可微问题与训练策略](#53-离散时长不可微问题与训练策略)
  - [5.4 实验结果对比与客观解读](#54-实验结果对比与客观解读)
- [6. 对偶学习：TTS 与 ASR 联合循环（Speech Chain）](#6-对偶学习tts-与-asr-联合循环speech-chain)
  - [6.1 Speech Chain 的闭环思想](#61-speech-chain-的闭环思想)
  - [6.2 利用无配对数据的两种自监督循环](#62-利用无配对数据的两种自监督循环)
  - [6.3 Speech Chain 实验数据解读](#63-speech-chain-实验数据解读)
- [7. 可控语音合成（Controllable TTS）](#7-可控语音合成controllable-tts)
  - [7.1 语音的三大构成维度：说什么、谁在说、怎么说](#71-语音的三大构成维度说什么谁在说怎么说)
  - [7.2 什么是韵律（Prosody）？如何定义与控制？](#72-什么是韵律prosody如何定义与控制)
  - [7.3 Controllable TTS 与 Voice Conversion（VC）的对比](#73-controllable-tts-与-voice-conversionvc的对比)
  - [7.4 训练期的核心陷阱：复制捷径（Ignore Text / Copy Shortcut）](#74-训练期的核心陷阱复制捷径ignore-text--copy-shortcut)
- [8. 阻断内容泄漏的三大方法](#8-阻断内容泄漏的三大方法)
  - [8.1 方法一：冻结的预训练 Speaker Embedding](#81-方法一冻结的预训练-speaker-embedding)
  - [8.2 方法二：GST-Tacotron（Global Style Tokens）](#82-方法二gst-tacotronglobal-style-tokens)
  - [8.3 方法三：Two-stage Training（两阶段训练）](#83-方法三two-stage-training两阶段训练)
- [9. 总结与课堂深度问答（Concluding Remarks & Q&A）](#9-总结与课堂深度问答concluding-remarks--qa)
- [10. 核心直觉与工程经验](#10-核心直觉与工程经验)
- [11. 公式与数字核对 / 口播勘误](#11-公式与数字核对--口播勘误)

---

## 1. 课程总览（Outline）

上一讲介绍了传统拼接/参数化 TTS（TTS before End-to-end）与端到端代表作 **Tacotron / Tacotron 2**。本讲从 00:00 切入核心问题：**有了 Tacotron 之后，语音合成的所有问题是不是就彻底解决了？**

答案显然是否定的。本讲覆盖整个语音合成章节的后半部分两大板块：
1. **Beyond Tacotron**：围绕 Tacotron 在实际应用中暴露出的**发音错误（Mispronunciation）**、**缺少语言学/语义先验**、**注意力不稳导致长句崩坏与漏词/重复**、**配对数据受限**等核心痛点，逐一剖析学术界与工业界的代表性解法（Hybrid Input、Syntactic/BERT 特征、Guided/Monotonic/Location-aware/GMMv2b/DCA 注意力、Deep Voice 3 窗口与位置编码约束、FastSpeech/DurIAN、Speech Chain）。
2. **Controllable TTS**：探讨如何突破“只控制说什么”，进一步控制**“谁在说”（Voice Cloning / Multi-speaker TTS）**和**“怎么说”（Prosody / 风格控制）**，重点剖析 Reference Audio 训练时的**复制捷径（Copy Shortcut）**难题及其三大经典解法（预训练冻结 Speaker Embedding、GST-Tacotron、Two-stage Training）。

![课程大纲 Outline：聚焦 Beyond Tacotron 与 Controllable TTS](slides/slide_01_outline.webp)

---

## 2. 发音错误问题（Mispronunciation）与混合输入

### 2.1 为什么音质逼近真人，人类仍觉得 Tacotron 2 较差？

在 Tacotron 2 的原始论文中已经明确提到一个极具启发性的现象：虽然 **Tacotron 2 合成语音的音质（audio quality）在听感上已经非常接近真实人类录音（Ground Truth）**，但评测人员（raters）在主观打分中依然认为真人声音明显优于 Tacotron 2。论文原文给出的首要原因非常直白：

> *“... occasional mispronunciation by our system is the primary reason ...”*  
> （**系统偶尔出现的发音错误，是评测者认为真人优于 Tacotron 2 的首要原因**。）

人类对机器语音的容忍度具有强烈的非对称性：**音质哪怕稍逊一筹尚可接受，但一旦某些单词念错音，听众的出戏感与不可信感会瞬间放大**。

### 2.2 主流 TTS 语料库规模与词汇量瓶颈

为什么端到端的 Tacotron 会念错字？老师从 **TTS 训练语料库的规模与词汇覆盖率** 给出了根本原因：

- **TTS 对录音总时长的需求远小于 ASR**：训练语音识别（ASR）往往需要上万小时语料；但训练一个特定语者的 TTS 系统，**单一语者收集十几个到二十几个小时的高质量录音，合成出的音质往往就已经非常够用**。
- **主流公开 TTS 语料库规模**（引用 *Taylor et al., INTERSPEECH'19*）：
  - **LJSpeech**：单一女性语者，约 **24 小时**，独立词汇量（Unique Words）不到 **15,000**（老师口播称“还不到 2 万”）。
  - **VCTK**：多语者合计约 **44 小时**，但因为很多语者念的是相同文本，独立词汇量仅约 **5,000–6,000**。
  - **Nancy**（Blizzard Challenge 常用语料）：约 **17 小时**，独立词汇量约 **18,500**（同样不到 2 万）。
  - **LibriTTS**：老师指出这是当时能看到的最大公开语音合成语料库，总时长高达 **585 小时**，但即便如此，其英文独立词汇量也仅有约 **85,000**（仍不到 10 万）。
- **与英文词典的巨大落差**：常见英文发音词典的词条数远超上述语料库——例如 **CMU 词典**约 **135,000** 词、**Combilex** 约 **150,000** 词、**Unisyn** 超过 **155,000** 词。

因此，当 Tacotron 直接以**英文字符（Character）**作为输入时，它相当于被迫在训练中顺带自学“从英文拼写到发音（Grapheme-to-Phoneme, G2P）”的映射规则。然而，**模型在十几小时数据里见过的词汇量可能连一本标准词典的 1/10 都不到**，面对生僻词、专有名词或新词时，仅凭有限经验猜测发音，出错几乎是必然的。

![Mispronunciation：主流 TTS 语料库时长与独立词汇量曲线对比](slides/slide_02_mispronunciation_corpus.webp)

### 2.3 解决方案：Character and Phoneme Hybrid Input

一个最直观的想法是：**不要把字符（Character）直接喂给 Tacotron，而是先通过发音词典（Lexicon）把单词查表转成音素（Phoneme），再以音素作为 Tacotron 的输入**。这样模型就不再需要死记硬背每个英文单词怎么读。

但纯词典方案立刻会遇到 **OOV（Out-of-Vocabulary，集外词）问题**：世界上每天都在诞生新词。老师以 2020 年当时的新词为例：

> 输入句子："What is nCoV"  
> - What 在词典中 → W AH T  
> - is 在词典中 → IH Z  
> - nCoV（新冠病毒缩写）**不在词典中（not in lexicon???）** → 机器不知道该念成字母拼读还是整词发音。

如果强依赖词典才能合成，那只要句子里出现一个词典没收录的新词，系统就无法工作。为此，百度在 **Deep Voice 3**（*Ping et al., ICLR'18*）中提出了一个简洁而高效的工程做法——**Character and Phoneme Hybrid Input（字符与音素混合输入）**：

1. **推理阶段（Inference）**：
   - 词典里**查得到的词**，转换成 **Phoneme 序列**输入（例如 What → W AH T，is → IH Z）；
   - 词典里**查不到的 OOV 词**，直接保留其**原始 Character 序列**（例如 n C o V）与前面的音素序列拼接，一并送入 Tacotron，让模型自己根据字母拼写猜测发音。
2. **训练阶段（Training）**：
   - 为了让模型同时具备“看音素发音”和“看字母猜音”的能力，**训练时必须对部分词汇随机跳过查词典（Randomly drop lexicon lookup）**，强行将其以字符形式输入，从而构造出真实的 Phoneme + Character 混合训练分布。
3. **运维可修复性（极大工程优势）**：
   - **如果上线后发现机器对某个生僻词或新词猜测的发音有误（例如事后专家确定了 nCoV 的标准读法），不需要重新训练神经网络，只需要把该词及其正确音素直接写入 Lexicon 词典，就能立即完成热修复（Hotfix）**！

![Mispronunciation 解决方案：Character and Phoneme Hybrid Input](slides/slide_03_mispronunciation_hybrid.webp)

---

## 3. 为 Encoder 注入更多先验信息（More Information for Encoder）

除了解决“单个词怎么念”，语音合成还需要解决“**句子在哪里停顿、哪里连读、语义重音落在哪**”的问题。纯字符/音素输入往往不足以让小规模 TTS 数据学出深层语言学规律，因此可以将外部 NLP 特征注入 Tacotron 的 Encoder。

### 3.1 句法信息（Syntactic Information）与短语停顿

参考 *Guo et al., INTERSPEECH'18*，可以将句法分析树（Syntactic Parse Tree）的结构信息作为额外特征输入 Encoder。句法树最直接的价值是**告诉模型哪些词构成一个短语（Phrase）以及短语的层级边界**：

- **英文示例**（讲义图示）：*"Both of these two boys like eating apple"* 中，these two boys 是名词短语（NP），eating apple 是动词短语，like eating apple 是更高层级的动词短语（VP）。
- **中文经典示例**：课堂上老师举了一个让人印象深刻的武侠段子——一日，小龙女对杨过说：
  > **“我也想过过过儿过过的生活。”**
  - 如果直接让缺乏句法断句信息的 TTS 念出这一串连续的“过”，机器很可能一口气平铺直叙地念成“过过过儿过过的生活”，听众完全听不懂。
  - 若注入句法短语边界信息，明确告诉模型：想过 / 过过（动词重叠，意为“体验一下”）/ 过儿（杨过）/ 过过的生活（定语+中心语）各自的短语结构，**TTS 就能在正确的短语边界加入微停顿与韵律切分**（“我也想 / 过过 / 过儿 / 过过的生活”），合成语音的可懂度与自然度立刻大幅提升。

### 3.2 BERT Embedding 作为输入

参考 *Hayashi et al., INTERSPEECH'19*，也可以直接引入在大规模纯文本语料上预训练好的语言模型 **BERT**，为输入句子的每一个词/字提取上下文相关的语义表征（**Contextual Representation / BERT Embedding**），将其作为 Tacotron Encoder 的附加输入。

由于 BERT 见过海量文本、蕴含极其丰富的语义、词性与上下文消歧信息（例如多音字、重音位置、情感倾向），将其拼入 Encoder 后，文献实验证明能够切实提升合成语音的自然度与韵律表现。

![More information for Encoder：句法信息与 BERT Embedding 输入](slides/slide_04_encoder_syntactic_bert.webp)

---

## 4. 注意力机制的改进与约束（Attention Improvements）

在 Tacotron 等自回归 Seq2Seq TTS 中，**Attention 实质上扮演了 Duration Model（时长/对齐模型）的角色**——它决定 Decoder 在生成第 $t$ 帧声学特征时，应该正在“念”Encoder 输出的第 $n$ 个字符/音素。

与机器翻译不同，语音合成的文本与声学序列之间存在极强的**单调对齐（Monotonic Alignment）先验**：人念一句话是从头念到尾、几乎不会回头倒念或大幅跳跃的。因此，理想的 Attention Matrix（纵轴为 Encoder step $n \in [0, N-1]$，横轴为 Decoder step $t \in [0, T-1]$）应当呈现一条**清晰、平滑、从左上到右下的近似对角线**。

### 4.1 Guided Attention（引导注意力）

既然我们明确期待 Attention Matrix 呈现对角线形态，何不在训练损失函数中直接加入这个先验约束？这就是 **Guided Attention**（*Tachibana et al., ICASSP'18*，DC-TTS 提出）的核心思想：

- 在原始 Tacotron 的声学重建损失之外，额外增加一个**非对角线惩罚正则项（Guided Attention Loss）**。
- 直观理解：在注意力矩阵中划定对角线之外的**“禁止进入区域”（图示深红色高亮区）**；只要 Attention Weight 落在了远离对角线的禁止区域内，就会产生较大的惩罚 Loss；如果注意力紧密集中在对角线附近，惩罚 Loss 就接近 0。
- 其标准数学形式为（对每个位置 $(n, t)$ 定义惩罚权重矩阵 $W_{n,t}$）：
  $$W_{n,t} = 1 - \exp\!\left(-\frac{\left(\frac{n}{N} - \frac{t}{T}\right)^2}{2g^2}\right)$$
  $$\mathcal{L}_{\text{GA}} = \frac{1}{NT}\sum_{n=0}^{N-1}\sum_{t=0}^{T-1} A_{n,t} W_{n,t}$$
  其中 $A_{n,t}$ 为注意力矩阵在 $(n, t)$ 处的权重，$N$ 为输入文本长度，$T$ 为输出声学帧数，$g$ 为控制对角线带宽的超参数（通常取 $0.2$ 左右）。最小化 $\mathcal{L}_{\text{GA}}$ 会直接引导模型在训练早期就快速收敛到单调对角对齐。

![Guided Attention：训练期对非对角线注意力区域施加惩罚](slides/slide_05_guided_attention.webp)

### 4.2 Monotonic Attention 与 Location-aware Attention

Guided Attention 只是训练期的“软引导（soft regularization）”，并不能从结构上**强制保证**推理时注意力一定不跑偏。为此还有两类经典结构改进：

1. **Monotonic Attention（单调注意力）**（*Raffel et al., ICML'17*）：
   - 从机制上**硬性要求注意力只能自左向右单调移动**（每一输出步要么停留在当前输入位置继续发音，要么向右推进，绝不允许回退），从根本上杜绝大幅回跳造成的重复念词。
2. **Location-aware Attention（位置感知注意力）**（*Chorowski et al.*，并被 **Tacotron 2** 采用）：
   - 与我们在 ASR 章节学过的完全一致：在计算当前时间步 $t$ 的注意力分布时，**不仅看内容相似度，还把前一时间步 $t-1$（及历史累积）的注意力权重通过卷积提取位置特征后一并输入**。
   - 这样模型就能明确知道“刚才念到哪里了”，从而顺理成章地往下一个音素推进。

![Monotonic Attention 与 Location-aware Attention](slides/slide_06_monotonic_location_attention.webp)

### 4.3 长句注意力鲁棒性对比（Battenberg et al., ICASSP'20）

为了说明“即便有了 Tacotron 2，注意力依然远未彻底解决”，老师重点解读了 *Battenberg et al., ICASSP'20* 的一项**长度泛化鲁棒性（Length Robustness）实验**：

- **实验设置**：
  - 训练集仅使用**短语音**——上图为 Lessac 语料中**长度 $< 5\text{ s}$** 的句子，下图为 LJSpeech 中**长度 $< 10\text{ s}$** 的句子。
  - 测试集故意挑选**《哈利·波特》（Harry Potter）中的超长段落**，让模型合成长达 **12 秒至 84 秒**（约 **200 至 1400 个字符**）的超长语音！
- **自动化客观评测方法**：如何自动衡量这么多超长合成语音有没有崩坏（漏词、重复、乱码）？论文没有靠人工逐句听，而是**把合成出的音频送入现成的 Google ASR 语音识别系统转成文字，再与原始输入文本比对计算 Character Error Rate（CER）**。前提是假设该外部 ASR 足够强，因此 CER 越高，说明 TTS 合成崩坏越严重。
- **实验结果（极度震撼）**：
  - **Content-Based Attention（纯内容点积注意力）**：随着长度增加 CER 迅速飙升，在 LJSpeech（$<10\text{ s}$ 训练）上超过 200 字符就开始恶化，到 600–1400 字符时 CER 高达 **70%–85%+**；在 Lessac（$<5\text{ s}$ 训练）上更是直接突破 **80%–100%**。
  - **Location-Sensitive Attention（Tacotron 2 所用的位置感知注意力）**：在 12–20 秒（$<350$ 字符）内表现良好（CER $<10\%$），但**一旦合成长度超过 20 秒（约 400 字符），就会断崖式崩坏**，CER 飙升至 **60%–80%**（Lessac $<5\text{ s}$ 上更是直接飙到 **90%–100%**）。
  - **GMMv2b（改进高斯混合模型注意力）与 DCA（Dynamic Convolution Attention）**：在整个 **12s–84s（200–1400 字符）** 的超长区间内，CER 始终稳稳保持在 **5%–10% 左右**，展现出极强的长句外推能力。

![More Attention：不同注意力机制在超长句合成上的 CER 鲁棒性对比](slides/slide_07_more_attention_robustness.webp)

### 4.4 Deep Voice 3 的注意力约束技巧

百度在 **Deep Voice 3**（*Ping et al., ICLR'18*）的 Attention Block 中还提出了两个非常实用的工程技巧：

1. **推理期硬窗口掩码（Inference Mask / Only attend in a fixed window）**：
   - 与 Guided Attention 在训练期加惩罚不同，Deep Voice 3 选择**完全不改训练过程，直接在推理（Inference）阶段动手**。
   - 在计算注意力权重时，把远离当前对角线窗口的上下两块三角形“禁止区域”的注意力权重**直接硬置为 0**（强制只在一个固定宽度窗口内做 Attention）。
   - 这种零训练成本的推理期 Trick，能立刻显著提升合成稳定性，防止注意力突然飞走。
2. **由 Speaker Embedding 调控的位置编码（Constraint Attention by Positional Encoding）**：
   - 在计算 Query 与 Key 的相似度之前，**同时给 Query（Decoder 位置）和 Key（Encoder 位置）加上正弦位置编码（Positional Encoding）**，显式告知注意力模块“当前 Key 在文本的第几个位置、当前 Query 在声学帧的第几个位置”。
   - **最精妙之处**：位置编码的角频率参数 $\omega_{\text{key}}$ 与 $\omega_{\text{query}}$ 并非写死为固定常数，而是**由 Speaker Embedding 经过全连接层与 Sigmoid 动态预测生成**！
   - **直觉解释**：不同语者的**语速（speaking rate）**天生不同——语速快的人，文本位置与声学帧位置推进的斜率较陡；语速慢的人斜率较缓。让 Speaker Embedding 调控位置编码频率，相当于为每个语者自适应定制了专属的对角线斜率，实现了个性化的注意力对齐。

![Deep Voice 3 注意力模块：推理期硬窗口掩码与 Speaker Embedding 调控的位置编码](slides/slide_08_deepvoice3_attention_constraint.webp)

---

## 5. 显式时长建模与非自回归合成：FastSpeech 与 DurIAN

### 5.1 为什么传统 Seq2Seq 注意力容易漏词与重复？

回顾一下，我们之所以在 Tacotron 里被迫引入复杂的 Seq2Seq + Attention 架构，**归根结底只是因为输入序列（字符/音素）与输出序列（梅尔频谱帧）的长度不相等**。

但把“对齐”和“时长控制”完全交给软性的自回归 Attention 来隐式学习，在工程上极其脆弱——一旦某一步注意力漂移，就会出现**漏词（Skips）**、**结巴重复（Repeats）**或中途停止发声。

于是，两个不同的研究团队在 2019 年几乎同一时间提出了高度一致的革新思路：
- **FastSpeech**（微软亚洲研究院 *Ren et al., NeurIPS'19*）
- **DurIAN**（腾讯 *Yu et al., arXiv'19*，全称 **Duration Informed Attention Network**，老师幽默调侃大家都是“模型命名大师”，DurIAN 正好谐音“榴莲”）

### 5.2 FastSpeech / DurIAN 架构与长度调节机制

FastSpeech 与 DurIAN 的核心思想极其干脆：**彻底拿掉 Encoder-Decoder 之间的软注意力机制，改用一个显式的 Duration Model（时长预测器）来预先拉齐输入与输出的长度**！

具体前向推理流程如下（以输入字符 c, a, t 为例）：
1. **Encoder**：将输入字符/音素序列 c, a, t 编码为等长的隐藏向量序列 $\mathbf{h}_1, \mathbf{h}_2, \mathbf{h}_3$（图示红、蓝、黄 3 个向量）。
2. **Duration Predictor（时长预测器）**：接收 Encoder 输出的每一个向量 $\mathbf{h}_i$，预测该字符/音素在最终语音中应该**持续多少帧（正整数 $d_i$）**。例如预测输出为 2, 3, 1。
3. **Length Regulator（长度调节器，图中标为 Add length）**：按照预测出的时长，将每个向量原地复制对应次数：
   - 红色向量 c 复制 **2 次**；
   - 蓝色向量 a 复制 **3 次**；
   - 黄色向量 t 复制 **1 次**。
   - 于是原本长度为 3 的向量序列被精确展开为长度为 $2+3+1=6$ 的序列，**其长度严格等于目标 Mel-spectrogram 的帧数**！
4. **Decoder**：直接将展开后的定长序列一次性并行映射为 **Mel-spectrogram**（无需像自回归模型那样一帧接一帧串行解码，因此推理速度极快，且每个音素绝不会被跳过或无故重复）。

### 5.3 离散时长不可微问题与训练策略

老师随即抛出一个非常关键的深度学习训练问题：**这个模型怎么做反向传播（Backpropagation）训练？**

- **痛点**：Duration Model 输出的是**离散正整数**（如 2, 3, 1），用于控制向量的“复制次数”。**“按整数复制”这一操作对时长参数是不可微的（Non-differentiable）**，梯度无法从 Decoder 的声学重建误差直接穿透 Length Regulator 反传回 Duration Model。
- 虽然理论上可以硬上强化学习（Reinforcement Learning）去训，但 FastSpeech 和 DurIAN 都采用了**更简单、更稳定的监督对齐方案**：
  1. **提取 Ground Truth 时长**：在训练 FastSpeech 之前，**先利用一个已训练好的外部模型来提取每个字符/音素对应的真实帧数（Ground Truth Duration）**。
     - **FastSpeech 原论文的做法**：先训练一个传统的自回归教师模型（如 Transformer TTS / Tacotron，老师口播以 Tacotron 为例），从该教师模型的注意力矩阵（Attention Alignment）中统计每个输入符号对应的声学帧数，作为 Ground Truth 时长（实际论文中还配合了 Knowledge Distillation，用教师模型生成的 Mel 谱作目标）。
     - **老师的补充思路**：理论上也可以直接拿一个现成的 **ASR 语音识别系统做强制对齐（Forced Alignment）**，算出哪些声学帧对应哪个字符/音素，同样能拿到时长标签（虽然 FastSpeech 原文用的是自回归 TTS 教师模型）。
  2. **训练期解耦双路径（Teacher Forcing）**：
     - **主干路径（Encoder → Add length → Decoder）**：在训练期，**不喂 Duration Model 预测出来的时长，而是直接把 Ground Truth 时长 2, 3, 1 喂给 Add length 模块**！这样 Add length 变成了确定的固定映射，不需要求导，Decoder 声学重建误差可以直接顺着复制路径端到端反传更新 Decoder 和 Encoder。
     - **时长预测分支（Encoder → Duration Model）**：直接以 Ground Truth 时长 2, 3, 1 为监督标签，变成一个普通的**回归问题（Regression Problem，通常在 log 域计算 MSE Loss）**，直接训练即可！
  3. **推理期切换**：推理时没有 Ground Truth，就切回使用训练好的 **Duration Model 的预测值**来驱动 Add length 展开序列。

![FastSpeech 与 DurIAN 架构图及训练期 Ground Truth 时长监督机制](slides/slide_09_fastspeech_architecture.webp)

### 5.4 实验结果对比与客观解读

讲义引用了 FastSpeech 原始论文（arXiv:1905.09263）在 **50 句专门挑选的困难测试集**上的对比结果：

| 模型（Method） | 重复次数（Repeats） | 漏词次数（Skips） | 出错句数（Error Sentences） | 句错误率（Error Rate） |
| :--- | :---: | :---: | :---: | :---: |
| **Tacotron 2** | 4 | 11 | 12 | **24%** |
| **Transformer TTS** | 7 | 15 | 17 | **34%** |
| **FastSpeech** | **0** | **0** | **0** | **0%** |

> 注：表中 **Transformer TTS** 即把 Tacotron 中的 RNN 编码器/解码器替换为 Transformer 的自回归 TTS 模型；虽然并行的训练速度更快，但其自回归注意力在极端句子上甚至比 Tacotron 2 更容易漏词与重复（错误率高达 34%）。

**老师极其客观的工程点评（避免被论文表格误导）**：
看到 Tacotron 2 在 50 句里居然有 12 句出错（24% 失败率），同学们可能会疑惑：“Tacotron 2 怎么这么弱？那当初论文怎么吹得那么强？”

老师解释道：**Tacotron 2 在常规、接近训练分布的正常句子上表现其实非常好**。FastSpeech 论文里的这 50 句是作者**“故意去为难”自回归模型**而专门筛选出来的极端困难句（Hard Cases），例如讲义底部展示的真实测试样本：
- 连续重复的数字串：*zero zero zero zero zero zero zero zero two seven nine eight F three forty zero zero zero zero zero six four two eight zero one eight*
- 系统错误码与十六进制串：*Calendaring agent failed with error code 0x80070005 while saving appointment .*
- 网址 URL 朗读：*h t t p colon slash slash teams slash sites slash T A G slash default dot aspx As always , any feedback , comments ,*

面对这种包含大量重复词（连续 8 个 zero）、无语义符号串和异常结构的句子，依赖内容相似度的软注意力极易迷失位置，导致漏词或死循环重复；而 **FastSpeech 通过显式时长模型对每个符号强加了单调且有限的持续时间约束，因此在这类极端场景下取得了 0 漏词、0 重复的压倒性鲁棒性**。

![FastSpeech 在 50 句极端困难测试集上的实验对比与测试句示例](slides/slide_10_fastspeech_results.webp)

---

## 6. 对偶学习：TTS 与 ASR 联合循环（Speech Chain）

### 6.1 Speech Chain 的闭环思想

学完 ASR（语音识别）与 TTS（语音合成）后，一个极具美感的对称性跃然纸上：
- **ASR**：输入语音（Speech）→ 输出文字（Text）；
- **TTS**：输入文字（Text）→ 输出语音（Speech）。

两者**互为表里、互为逆过程**，且底层都可以用 Seq2Seq + Attention 建模。把一个 ASR 和一个 TTS 首尾相连，就能构成一个自我闭环的循环系统——即 *Tjandra et al., ASRU 2017* 提出的 **Speech Chain**（注：讲义右下角幽默提示，图中上半部分倒置的图标是原论文故意画反以体现对称循环的）。

![Dual Learning：ASR 与 TTS 串联构成的 Speech Chain 循环](slides/slide_11_speech_chain.webp)

### 6.2 利用无配对数据的两种自监督循环

把 ASR 和 TTS 串成闭环的最大妙用，在于可以进行 **Dual Learning（对偶学习）**，从而利用海量廉价的**无配对数据（Unpaired Data）**让 ASR 与 TTS 互相提升：

假设我们手上已经用少量配对数据预训练好了初步可用的 TTS 和 ASR 模型：

1. **循环一：利用海量无标注语音（Speech without Text）提升 TTS**
   - 流程：从网上随便爬来大量没有文字转录的语音 $x$ → 先送入 **ASR** 识别出伪文本 $\hat{y}$ → 再把 $\hat{y}$ 送入 **TTS** 合成出重建语音 $\hat{x}$。
   - **视角理解**：
     - 一方面，相当于用 ASR 给无标注语音自动打了伪标签，凑出了 (Text, Speech) 数据对来训练 TTS；
     - 另一方面，**ASR + TTS 整体构成了一个 Autoencoder（自编码器）**：ASR 是 Encoder，TTS 是 Decoder，优化目标是让重建出的语音 $\hat{x}$ 与原始输入语音 $x$ **越接近越好（minimize reconstruction error）**，借此反传强化 TTS。

2. **循环二：利用海量纯文本（Text without Speech）提升 ASR**
   - 流程：拿来大量没有录音的纯文本 $y$ → 先送入 **TTS** 念出合成语音 $\hat{x}$ → 再把 $\hat{x}$ 送入 **ASR** 识别回文字 $\hat{y}$。
   - 优化目标：让 ASR 最终识别出的文字 $\hat{y}$ 与原始输入文本 $y$ **越接近越好**，借此扩充数据、反传强化 ASR。

![Dual Learning 两种无配对数据训练循环：Speech without Text 与 Text without Speech](slides/slide_12_dual_learning_asr_tts.webp)

### 6.3 Speech Chain 实验数据解读

讲义展示了 *Tjandra et al., ASRU 2017* 的 **Table 2（多语者测试集实验结果）**：
- **数据设定**：有标注的配对数据（Paired）仅 **1,600 条**（每语者 80 句）；其余 **7,200 条**作为无配对的纯语音与纯文本数据（Unpaired）。
- **超参数含义**：
  - $\alpha$：**Supervised Loss（监督损失）权重**；
  - $\beta$：**Unsupervised Loss（无监督对偶循环损失）权重**；
  - gen. mode：生成伪标签时的解码方式（greedy 贪婪解码 vs beam 5 束搜索）。
- **评价指标**：
  - **ASR**：CER（Character Error Rate，字符错误率，越低越好）；
  - **TTS**：Mel（梅尔频谱 MSE，越低越好）、Raw（原始波形/线性谱相关 MSE，越低越好）、Acc (%)（句尾停止符 End-of-utterance 预测准确率）。

| 训练数据（Data） | $\alpha$ | $\beta$ | 解码模式（gen. mode） | ASR CER (%) ↓ | TTS Mel MSE ↓ | TTS Raw MSE ↓ | TTS EoU Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Paired (1600 pairs, 80 utt/spk)** | - | - | - | 26.47 | 10.213 | 13.175 | 98.6 |
| **+ Unpaired (7200)** | 0.25 | 1 | greedy | 23.03 | **9.137** | 12.863 | **98.7** |
| **+ Unpaired (7200)** | 0.5 | 1 | greedy | 20.91 | 9.312 | 12.882 | 98.6 |
| **+ Unpaired (7200)** | 0.25 | 1 | beam 5 | 22.55 | 9.359 | **12.767** | 98.6 |
| **+ Unpaired (7200)** | 0.5 | 1 | beam 5 | **19.99** | 9.198 | 12.839 | 98.6 |

**核心结论**：仅用 1,600 条配对数据时，ASR 的 CER 高达 **26.47%**，TTS 的 Mel MSE 为 **10.213**；引入 7,200 条无配对数据进行 Speech Chain 对偶学习后，**ASR CER 大幅下降 6.48 个百分点至 19.99%**，同时 **TTS 的 Mel MSE 降至 9.137–9.198、Raw MSE 降至 12.767–12.839**，实现了 ASR 与 TTS 的双向共赢。

![Dual Learning 实验结果表（Tjandra et al., ASRU 2017 Table 2）](slides/slide_13_dual_learning_experiments.webp)

---

## 7. 可控语音合成（Controllable TTS）

### 7.1 语音的三大构成维度：说什么、谁在说、怎么说

从 32:50 开始进入本讲第二大主题：**Controllable TTS（可控语音合成）**。一段完整的人类语音信号并不仅仅包含“文字内容”，它至少由三大核心要素融合而成：

1. **说什么（Content）**：这段话的字面内容——这部分在标准 TTS 中已经可以通过**输入文本（Input Text）**精确控制。
2. **谁在说（Speaker Identity）**：说话人的音色与身份特征——对应 **Voice Cloning（声音克隆 / 多语者合成）**。
3. **怎么说（Speaking Style / Prosody）**：同一个人在说同一句话时，不同的语气、情绪、语调、重音与节奏。

**可控语音合成的核心命题就是：除了用文本控制“说什么”，我们能否同时精准控制“谁在说”和“怎么说”？**

![语音信号的三大构成要素：说什么、谁在说、怎么说](slides/slide_14_controllable_tts_factors.webp)

### 7.2 什么是韵律（Prosody）？如何定义与控制？

- **谁在说（Voice Cloning）的现实痛点**：
  - 如果能为目标语者收集到数小时的高质量单语者录音，直接微调（Fine-tune）TTS 系统当然可行；
  - 但在绝大多数现实场景中，**很难收集到目标语者几小时的干净录音**，我们需要仅凭极少量样本（甚至一句话）就能复制其声音的技术。
- **怎么说（Prosody，抑扬顿挫）的威力**：
  - 包含 **Intonation（语调）**、**Stress（重音）**、**Rhythm（韵律/节奏）** 等。
  - **老师的经典生活例子**：假设对方告诉你“我明天 7 点要起床，所以凌晨 1 点前别吵我”。同样一句话 **“那我也要去睡了”**：
    - 用平缓柔和的语气说 → 听起来非常和善体贴；
    - 用阴阳怪气、拖长重音的语气说 → 听起来就极具挑衅或讽刺意味（老师打趣称听起来像动画角色语气）。
- **如何给 Prosody 下一个严谨定义？**
  - 人类其实很难用语言把“抑扬顿挫”正面说清楚。*Skerry-Ryan et al., ICML'18* 给出了一个极其巧妙的**负面表列定义（排除法定义）**：
    > **Definition**: *Prosody is the variation in speech signals that remains after accounting for variation due to **phonetics** (内容), **speaker identity** (语者), and **channel effects** (i.e., the recording environment, 录音环境).*
  - 也就是说：**把语音信号中由“说什么（音素内容）”、“谁在说（语者身份）”以及“在哪录（通道/环境噪音）”所引起的变化全部扣除之后，剩下的所有声学变化，统称为 Prosody**！

![Controllable TTS：谁在说与怎么说，以及 Skerry-Ryan et al. (ICML'18) 对 Prosody 的定义](slides/slide_15_controllable_tts_prosody.webp)

### 7.3 Controllable TTS 与 Voice Conversion（VC）的对比

既然连人类自己都很难用文字精确描述想要的抑扬顿挫，要怎么告诉机器呢？最自然的方式是**示范法（Reference Audio）**：除了输入要念的文字，额外给 TTS 模型喂入一段 **Reference Audio（参考音频）**，相当于告诉机器：**“请你用这段参考音频的风格/音色（say it like this），来念我给你的这段文字！”**

对比上一章学过的 **Voice Conversion（VC，语音转换）**，两者在结构与训练方法上高度相似：
- **相同点**：两者都接收一段 **Reference Audio**，用于指定输出语音的风格或目标语者音色（“say it like this”）。
- **不同点**：**内容（Content）的来源不同**——在 **Controllable TTS** 中，内容由**输入文本**提供；在 **Voice Conversion** 中，内容由**另一段源语音（Audio to be converted）**提供。

![Controllable TTS 与 Voice Conversion (VC) 的架构对比](slides/slide_16_controllable_tts_vs_vc.webp)

### 7.4 训练期的核心陷阱：复制捷径（Ignore Text / Copy Shortcut）

既然有了 (Text, Reference Audio) → Output Audio 的架构，训练时最直接的想法是什么？
- **常规配对数据只有 (文本 "hello", 真人语音 "hello")**，并没有“用 "I love you" 的语气念 "hello"”的真实录音！
- 因此在训练阶段，只能把 **Ground Truth 语音本身直接当作 Reference Audio** 喂给模型：输入文本 "hello" + 参考音频 "hello" → 要求输出语音与 Ground Truth "hello" 的 L1 重建误差最小。
- **推理阶段（Inference）的期望**：把 Reference Audio 换成另一段风格/语者的语音（例如内容为 "I love you" 的参考音频），同时输入文本 "hello"，期待模型用 "I love you" 的风格念出 "hello"。

**灾难随之而来！**
仔细审视训练期的任务：输入一段声音 "hello" + 一段文字 "hello"，要求输出一模一样的声音 "hello"。**整个 Controllable TTS 模型在训练期本质上退化成了一个带文字条件的 Autoencoder（自编码器）！**

神经网络非常“偷懒”：它立刻就会发现，**根本不需要费劲去学怎么把文字转成语音，只要彻底无视输入文本（Ignore text），直接把 Reference Audio 原封不动地复制（Copy）到输出端，重建误差瞬间就能降到接近 0！**

一旦模型学会了这条**复制捷径（Copy Shortcut）**，到了推理阶段输入文本 "hello" + 参考音频 "I love you" 时，模型就会完全无视 "hello"，直接把 "I love you" 复读出来！

因此，**Controllable TTS 研究的核心主线之一，就是如何阻断“复制捷径”，强迫模型只能从 Reference Audio 中提取“语者与韵律风格”，绝不允许从中窃取“文字内容”**！

![Controllable TTS 训练期的核心难题：Ignore Text 与 Copy Shortcut](slides/slide_17_controllable_tts_copy_problem.webp)

---

## 8. 阻断内容泄漏的三大方法

### 8.1 方法一：冻结的预训练 Speaker Embedding

参考 Google 的经典工作 *Jia et al., NeurIPS'18*（*Transfer Learning from Speaker Verification to Multispeaker Text-To-Speech Synthesis*）：

- **核心做法**：在 Reference Audio 进入 TTS 模型之前，先经过一个**事先在说话人验证（Speaker Verification）任务上独立预训练好的特征提取器（Pre-trained Feature Extractor）**，并且**在训练 TTS 的全过程中将其参数完全固定（Fix / Freeze），不参与反向传播更新**。
- **为什么能阻断 Copy？**
  - 这个预训练网络被专门训练为“输入一段语音，只输出一个代表语者身份的固定维度向量 **Speaker Embedding**”，它本身就已经彻底丢弃了语音里的字词内容信息。
  - 由于它在 TTS 训练期间参数被冻结，TTS 无法通过梯度去篡改它让它偷偷夹带文本内容。**Reference Audio 通路只能提供“谁在说”，TTS 模型要想把原句重建出来，就别无选择，必须老老实实去看文本输入！**
- **工程优势（Zero-shot / Few-shot Voice Cloning）**：如果这个预训练的 Speaker Encoder 足够强，推理时只需要目标语者**极短的几秒钟音频**，就能抽出高质量的 Speaker Embedding，无需微调即可实现**零样本/少样本声音克隆**。

![方法一：冻结预训练 Speaker Embedding（Jia et al., NeurIPS'18）](slides/slide_18_speaker_embedding.webp)

### 8.2 方法二：GST-Tacotron（Global Style Tokens）

冻结 Speaker Embedding 只能控制“谁在说”，而且依赖外部标注的说话人验证数据。如果我们想**端到端联合训练**，并且连难以标注的 **Prosody（抑扬顿挫/风格）** 也能一起学出来，该怎么办？Google 提出了极具影响力的 **GST-Tacotron（Global Style Tokens）**（*Wang et al., ICML'18*）。

#### 1. 整体接入方式：单向量全局瓶颈
- 文本侧保持原版 Tacotron 的 Encoder 不变，输出每个字符对应的嵌入向量序列。
- Reference Audio 侧经过一个与 TTS **联合端到端训练**的 **Feature Extractor**，**强制只输出一个单一的全局向量（output only one vector）**。
- 将这唯一一个风格向量 **Duplicate（复制）**若干份，与文本 Encoder 输出的每一个时间步向量逐一**拼接（Concatenate）或直接相加（Add）**（老师指出文献中拼接和相加都有人用，经验上效果差不多），然后再送入常规的 Attention 与 Decoder。

![GST-Tacotron 整体接入架构：Feature Extractor 输出单一向量复制拼接到文本 Encoder](slides/slide_19_gst_bottleneck.webp)

#### 2. 核心设计：Style Tokens 低维线性组合瓶颈
仅仅把输出压缩成一个向量，还是有可能夹带部分短句内容。**GST-Tacotron 最巧妙的设计在于 Feature Extractor 的内部结构**：
- 内部包含一个 **Reference Encoder**（例如 CNN + LSTM），读取参考音频的声学帧序列。
- 但 Reference Encoder 的输出**并不直接作为最终的风格向量**！
- 模块内部还维护了一组**可学习的全局风格基向量集合（Vector Set / Global Style Tokens，简称 GST）**，例如图中的向量 $\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_C, \mathbf{e}_D$（它们本身就是神经网络的可训练参数）。
- Reference Encoder 的输出被用作 Query，与这组 Style Tokens 计算 **Attention Weights**（例如图中的 $w_A=0.2, w_B=0.1, w_C=0.3, w_D=0.4$）。
- 最终输出的全局风格向量 $\mathbf{s}$ 只能是这组固定数量 Style Tokens 的**加权线性组合**：
  $$\mathbf{s} = \sum_{k=1}^{K} w_k \, \mathbf{e}_k$$
- **为什么能有效阻断内容泄漏？**
  - 因为无论输入多么复杂的参考音频，Reference Encoder **只能输出几个标量权重 $w_k$ 去调配这组共享的风格基向量**。靠几个标量线性组合出一组全局基向量，几乎不可能编码出参考音频里千变万化的逐字文本内容（Content），它被迫只能把极其有限的容量用来表达**全局性的说话风格（如语速、基频高低、情绪起伏）**！

![GST-Tacotron 核心机制：Global Style Tokens 向量集合与 Attention Weight 加权组合](slides/slide_20_gst_style_tokens.webp)

#### 3. Style Tokens 的可解释性与手动控制效果
训练完成后，研究者惊喜地发现，这些**完全无监督学出来的 Style Tokens 竟然自动对应上了人类可理解的语音风格维度**！而且在推理时，我们甚至可以**完全不给 Reference Audio，直接手动调节各个 Token 的权重 $w_k$** 来精确控制合成语音的风格（图示源自原论文 arXiv:1803.09017）：
- 某个 Token 对应**更低的基频（lower pitch voice）**；
- 某个 Token 对应**下降语调（decreasing pitch）**；
- **Token A（speed）**：如上图 4 幅频谱所示，随着手动调大 Token A 的权重，同一句话的总帧数从约 370 帧一路压缩到约 210 帧，**说话语速越来越快（faster speaking rate）**；
- **Token B（animated）**：老师特别分享了自己读论文时的理解——一开始看到 animated 这个词不太懂，实际去听 Demo 后恍然大悟，它指的是**更具戏剧化、高低起伏更丰富的“演戏感”抑扬顿挫**（从下图频谱的谐波曲线起伏变化也能直观看到）。

![GST-Tacotron Token 控制效果：Token A（语速）与 Token B（戏剧化起伏）的频谱对比](slides/slide_21_gst_token_effects.webp)

### 8.3 方法三：Two-stage Training（两阶段训练）

前面两种方法都是靠“**限制 Reference Audio 通路的信息容量**”来防止 Copy；而 *Liu et al., SLT'18* 采取了完全不同的思路（与语音转换中的 Two-stage Training 非常类似）——**直接修改训练数据构造，打破“输入文本必等于参考音频内容”的同句假设**！

#### 1. 第 1 阶段与第 2 阶段的难题
- **Stage 1**：按常规方式，使用同句配对数据（文本 "hello" + 参考音频 "hello"）训练基础重构能力。
- **Stage 2**：刻意构造**内容不匹配的训练对（Mismatched Pairs）**——例如输入文本是 "good bye"，而喂入的 Reference Audio 却是 "I love you"！
- **面临的新难题**：对于“用 "I love you" 的风格念 "good bye"”，**我们手上根本没有 Ground Truth 录音（What is the target?）**，没法直接算音频重建误差！

![Two-stage Training 第 2 阶段：刻意输入内容不匹配的文本与参考音频，面临无目标音频难题](slides/slide_22_two_stage_training_target.webp)

#### 2. 用预训练 ASR 闭环监督 + Attention Consistency
没有真实音频目标，怎么告诉 TTS 它合成得对不对？答案是**在 TTS 后面接一个预先训练好的 ASR 语音识别系统**（这在直觉上与 GAN 判别器或 Speech Chain 异曲同工）：

1. **损失一：最小化语音识别错误（Minimize Recognition Error）**
   - 输入文本 a b c d + 任意不同内容的 Reference Audio → 经 **TTS** 合成语音 → 立即送入冻结的 **ASR** 识别出文字序列 → **要求 ASR 识别出的文字尽可能等于原始输入文本 a b c d**！
   - **效果**：如果 TTS 偷懒把 Reference Audio 的内容直接 Copy 了过去，ASR 识别出来的就会是参考音频的字，与输入 a b c d 严重不符，从而产生巨大的 Recognition Error 梯度反馈给 TTS，**强迫 TTS 必须忠实念出输入文本 a b c d 而不能抄袭参考音频的内容**！
2. **损失二：注意力一致性（Attention Consistency）**
   - 假设 TTS 和 ASR 都是基于 Attention 的 Seq2Seq 模型，两者各自都会产生一张文本与声学帧之间的注意力对齐矩阵。
   - **核心直觉**：如果 TTS 在念字符 b 时，注意力指向了合成语音的某一个时间片段（红框区域）；那么当 ASR 看到同一段合成语音的该红框片段时，它的注意力理应恰好指回字符 b！
   - 也就是说，**TTS 的注意力矩阵 $\mathbf{A}_{\text{TTS}}$ 与 ASR 的注意力矩阵的转置 $\mathbf{A}_{\text{ASR}}^\top$ 应当高度一致**：
     $$\mathcal{L}_{\text{AC}} = \left\| \mathbf{A}_{\text{TTS}} - \mathbf{A}_{\text{ASR}}^\top \right\|_F^2 \quad (\text{或对应分布散度})$$
   - 将 **Attention Consistency** 一并加入第 2 阶段的训练目标，既防止内容泄漏，又进一步加固了 TTS 的对齐稳定性。

![Two-stage Training 完整解法：ASR 最小化识别误差与 Attention Consistency 注意力一致性](slides/slide_23_two_stage_training_asr_consistency.webp)

---

## 9. 总结与课堂深度问答（Concluding Remarks & Q&A）

在课程收尾（54:52–58:23），老师总结了整个语音合成两大讲的知识脉络，并针对同学提出的极具深度的问题展开了精彩讨论：

### Q1：在 GST-Tacotron 中，如何保证学出来的 Token 代表的是 Prosody（韵律），而不是 Speaker Identity（语者身份）？

老师高度赞扬了这个问题，并指出这正是当时**尚未彻底解决的前沿研究难题**：
1. **为什么 Google 原版 GST-Tacotron 的 Token 看起来都是 Prosody？**
   - 关键在于**原论文训练时只使用了单一语者（Single Speaker）的数据集**！既然整个训练集只有一个人说话，根本不存在语者差异，Style Tokens 自然就不会去编码 Speaker Identity，全部容量都用来表示 Prosody 了。
2. **换成多语者数据后会发生什么？**
   - 老师团队自己实测过用多语者数据训练 GST-Tacotron，结果发现：**不同语者的声纹差异远比韵律差异更显著，因此大量 Style Tokens 会直接被语者信息占据**；而且训练完之后，你根本分不清哪些 Token 控制的是“谁在说”，哪些 Token 控制的是“怎么说”。
3. **如何解耦（Disentangle）Speaker 与 Prosody？**
   - 老师给出的可行思路是：**在训练阶段显式引入 Speaker Identity 标注**（告诉模型哪些句子是同一个人说的），迫使同一个语者的所有句子共享同一组专门的 Speaker Token / Speaker Embedding；把内容（由文本决定）和语者（由 Speaker 标注决定）都显式剥离出去之后，**剩下的变化才交由 Prosody Token 去吸收**。

### Q2：只用一个全局向量（Single Vector）去控制整句话的 Prosody，是不是太粗糙了？

老师在延伸讨论中主动指出了 GST 的另一大局限：
- GST-Tacotron 用**唯一一个固定维度的全局向量**去表示一整句话的风格，这对于短句或整体语速/音高变化尚可，但对于长句中**逐词的重音、局部停顿、句中情绪转折**而言，**单个向量显然过于粗糙（too coarse）**，很多精细的抑扬顿挫根本无法表达。
- 因此，学术界大量后续工作转向了**细粒度（Fine-grained）可控 TTS**：不再只抽一个全局向量，而是生成**一排与输入文本（或音素）等长的风格向量序列**，为句子里的每一小段语音分配独立的韵律控制向量，以实现真正精细的 Prosody 控制。

---

## 10. 核心直觉与工程经验

1. **TTS 工程落地的第一条铁律——发音准确性大于极致音质**：哪怕声码器把音质做到接近真人，只要偶尔念错常见词或新词，用户的信任感就会崩塌。工业界部署时，**Phoneme + Character Hybrid Input** 是极佳的工程范式：平时靠词典保证准确率，遇到 OOV 靠字符兜底，线上发现读错词只需**热更新 Lexicon 词典**而无需重训模型。
2. **训练数据量与模型能力的错配意识**：单语者 TTS 只需 10–25 小时就能出好音质，但这导致训练语料的词汇覆盖面极窄（往往不到标准词典的 1/10）。解决词汇与断句停顿问题不能只指望堆语音时长，**引入外部语言学先验（词典、句法短语边界、预训练 BERT 表征）**往往事半功倍。
3. **自回归注意力的本质脆弱性与外推陷阱**：Location-Sensitive Attention（Tacotron 2）在短句内表现极好，但在超出训练长度 2 倍以上的长句（如 $>20\text{ s}$）或包含重复数字/URL 的异常句上极易断崖式崩坏。工程上可按成本从低到高选择：
   - **零重训成本**：Deep Voice 3 的推理期硬窗口掩码（Inference Mask）；
   - **低改动成本**：训练期加 Guided Attention Loss，或将注意力换为 **GMMv2b / DCA**；
   - **架构级根治**：转向 **FastSpeech / DurIAN** 这类显式 Duration Predictor + Length Regulator 的非自回归架构，同时获得极高推理速度与近乎 0 漏词/重复的稳定性。
4. **“不可微模块”的经典工程解法——Teacher Alignment 解耦**：面对 FastSpeech 中“离散整数复制”不可微的问题，不要一上来就迷信端到端强化学习；用成熟的自回归教师模型（或 ASR Forced Alignment）提取伪 Ground Truth 时长，将问题拆解为**训练期 Teacher Forcing + 独立回归任务**，收敛速度与稳定性远胜 RL。
5. **无监督/半监督语音系统的黄金闭环**：ASR 与 TTS 互为逆映射，在标注成本高昂的垂直领域或小语种场景中，利用少量配对数据热启动后，通过 **Speech Chain（对偶学习）** 吸收大量无标注语音与纯文本，可以同时压低 ASR 的 CER 和 TTS 的频谱 MSE。
6. **表征解耦（Disentanglement）的核心矛盾——防止捷径泄漏**：在 Controllable TTS 中，直接把目标语音当 Reference Audio 训练几乎必然触发 **Copy Shortcut（无视文本直接复制）**。阻断捷径的三条通用设计原则值得迁移到所有多模态条件生成任务中：
   - **预训练冻结瓶颈**（如冻结 Speaker Embedding）；
   - **结构信息瓶颈**（如 GST 的低维基向量线性组合，严格限制通路容量）；
   - **跨模态循环一致性约束**（如 Two-stage Training 故意构造内容不匹配样本，并用预训练 ASR 施加 Recognition Error + Attention Consistency）。

---

## 11. 公式与数字核对 / 口播勘误

### 关键数字与实验指标核对
- **主流语料库规模（Slide 02）**：
  - VCTK：约 44 小时，独立词汇约 5,000–6,000；
  - LJSpeech：约 24 小时，独立词汇约 14,800（$< 15,000$）；
  - Nancy：约 17 小时，独立词汇约 18,500（$< 20,000$）；
  - LibriTTS：**585 小时**，独立词汇约 **85,000**（$< 100,000$）；
  - 对照词典：CMU 约 135,000、Combilex 约 150,000、Unisyn $> 155,000$。
- **长句鲁棒性测试（Slide 07，Battenberg et al., ICASSP'20）**：
  - 训练集限制：Lessac $< 5\text{ s}$、LJSpeech $< 10\text{ s}$；
  - 测试集范围：《哈利·波特》长句 **12s–84s**（约 200–1400 字符）；
  - Location-Sensitive Attention 在 LJSpeech 设定下超过 **20s**（约 400 字符）即开始崩坏，CER 飙升至 60%–80%+；GMMv2b 与 DCA 全程维持 $<10\%$。
- **FastSpeech 50 句极端测试对比（Slide 10，arXiv:1905.09263）**：
  - Tacotron 2：4 Repeats / 11 Skips / 12 Error Sentences / **24%** Error Rate；
  - Transformer TTS：7 Repeats / 15 Skips / 17 Error Sentences / **34%** Error Rate；
  - FastSpeech：**0 / 0 / 0 / 0%**。
- **Speech Chain 实验（Slide 13，Tjandra et al., ASRU 2017 Table 2）**：
  - 1,600 条配对数据（80 utt/spk）基线：ASR CER **26.47%**，TTS Mel MSE **10.213**，Raw MSE **13.175**，EoU Acc **98.6%**；
  - 加入 7,200 条无配对数据最佳 ASR（$\alpha=0.5, \beta=1$, beam 5）：ASR CER **19.99%**，Mel MSE **9.198**，Raw MSE **12.839**；最佳 Mel MSE 为 **9.137**（$\alpha=0.25, \beta=1$, greedy）。

### 公式来源说明
- 本讲 PPT 侧重架构图与直觉阐释，未在幻灯片中手写展开公式；正文中为方便理解补充了 **Guided Attention Loss**（$W_{n,t}, \mathcal{L}_{\text{GA}}$）、**GST 线性组合**（$\mathbf{s} = \sum_k w_k \mathbf{e}_k$）与 **Attention Consistency**（$\mathcal{L}_{\text{AC}}$）的标准数学表达式，均与原论文及老师口述定义严格一致。

### 口播与转写常见勘误提示
- 老师在讲解 **FastSpeech 50 句测试集**（28:30）时曾口误说了一句“觉得在做语音辨识的时候很容易踩……不是说语音辨识，在做语音合成的时候很容易惨掉的句子”，随后立即自行更正为“语音合成”。
- 老师讲解 **FastSpeech 提取 Ground Truth 时长**（24:23）时，口播简化为“先训练了一个 Tacotron 来算对齐”；实际上 FastSpeech 原论文（*Ren et al., NeurIPS'19*）使用的是自回归 **Transformer TTS** 作为教师模型提取注意力对齐与知识蒸馏目标，两者原理完全一致。
- 老师讲解 **DurIAN**（19:21）时谐音调侃为“榴莲（Durian）”，其论文全称为 **Duration Informed Attention Network**（*Yu et al., arXiv'19*）。
- 老师讲解 **GMMv2b** 与 **DCA**（15:46）时口播简称为“第二代的 GMM attention 和 DCA attention”，对应 *Battenberg et al., ICASSP'20* 图表中的 GMMv2b 与 DCA（Dynamic Convolution Attention）。
