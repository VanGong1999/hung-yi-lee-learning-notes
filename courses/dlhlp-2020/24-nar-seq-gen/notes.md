# [DLHLP 2020] 第 24 讲：Non-Autoregressive Sequence Generation（非自回归序列生成）完整学习笔记

> **课程信息**：国立台湾大学 李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》
> **讲授者**：助教 莊永松（Yung-Sung Chuang）
> **视频链接**：[https://www.youtube.com/watch?v=jvyKmU4OM3c](https://www.youtube.com/watch?v=jvyKmU4OM3c)
> **视频时长**：1 小时 01 分 53 秒
> **核心主题**：条件序列生成中的自回归（Autoregressive, AT）与非自回归（Non-Autoregressive, NAT）解码；NAT 的根本困难——**多模态问题（multi-modality problem）**；第一篇 NAT 机器翻译（Vanilla NAT, Gu et al., ICLR 2018）的三招：**Fertility 潜变量**、**序列级知识蒸馏（Sequence-level Knowledge Distillation）**、**带噪声并行解码（Noisy Parallel Decoding, NPD）**；NAT 的演进路线：**迭代精炼（Iterative Refinement：iNAT、Mask-Predict / CMLM）**、**基于插入（Insertion Transformer、KERMIT、Multilingual KERMIT）**、**插入 + 删除（Levenshtein Transformer 与模仿学习）**、**基于 CTC（CTC、Imputer）** 以及把 CTC/Imputer 用到文本生成；最后分析**知识蒸馏为什么对 NAT 有效**，以及不同 NAT 适合的教师模型大小。

![Non-Autoregressive Sequence Generation 课程封面](slides/slide_01.webp)

---

## 目录

1. [从作业一的语音辨识说起：什么是条件序列生成](#1-从作业一的语音辨识说起什么是条件序列生成)
2. [自回归模型的解码瓶颈](#2-自回归模型的解码瓶颈)
3. [非自回归模型的想法与它的根本问题](#3-非自回归模型的想法与它的根本问题)
   - [3.1 图像上的类比：L2 回归生成的是「平均图」](#31-图像上的类比l2-回归生成的是平均图)
   - [3.2 两个根源：输出之间没有依赖、模型内部没有随机机制](#32-两个根源输出之间没有依赖模型内部没有随机机制)
   - [3.3 文字上的多模态问题](#33-文字上的多模态问题)
   - [3.4 图像与文字的方法对照：为什么文字上只能改良 NAT](#34-图像与文字的方法对照为什么文字上只能改良-nat)
4. [Vanilla NAT：第一篇非自回归机器翻译](#4-vanilla-nat第一篇非自回归机器翻译)
   - [4.1 第一招：Fertility（繁殖率）作为潜变量](#41-第一招fertility繁殖率作为潜变量)
   - [4.2 第二招：序列级知识蒸馏](#42-第二招序列级知识蒸馏)
   - [4.3 第三招：Noisy Parallel Decoding（NPD）](#43-第三招noisy-parallel-decodingnpd)
   - [4.4 实验结果与消融实验](#44-实验结果与消融实验)
5. [NAT 的演进全景](#5-nat-的演进全景)
6. [迭代精炼（一）：NAT with Iterative Refinement（iNAT）](#6-迭代精炼一nat-with-iterative-refinementinat)
7. [迭代精炼（二）：Mask-Predict 与条件掩码语言模型 CMLM](#7-迭代精炼二mask-predict-与条件掩码语言模型-cmlm)
8. [基于插入（一）：Insertion Transformer](#8-基于插入一insertion-transformer)
9. [基于插入（二）：KERMIT 与 Multilingual KERMIT](#9-基于插入二kermit-与-multilingual-kermit)
10. [插入 + 删除：Levenshtein Transformer](#10-插入--删除levenshtein-transformer)
11. [基于 CTC：CTC 与 Imputer](#11-基于-ctcctc-与-imputer)
12. [把 CTC / Imputer 用到文本生成](#12-把-ctc--imputer-用到文本生成)
13. [知识蒸馏在 NAT 中为什么有效](#13-知识蒸馏在-nat-中为什么有效)
14. [参考文献与讲者点评](#14-参考文献与讲者点评)
15. [核心直觉与工程经验](#15-核心直觉与工程经验)
16. [公式与数字核对 / 口播勘误](#16-公式与数字核对--口播勘误)

---

## 1. 从作业一的语音辨识说起：什么是条件序列生成

![作业一的语音辨识是条件序列生成](slides/slide_02.webp)

讲者开场先回顾课程**作业一**里大家做过的语音辨识（speech recognition）。语音辨识模型本质上就是一个**条件序列生成（Conditional Sequence Generation）**模型：

- **条件（Condition）**：输入的语音讯号；
- **生成的序列**：输出的句子，也就是这段语音对应的文字。

图中模型用 Attention 机制，根据语音条件，从起始符号 `<s>` 开始，一个字一个字地生成「今天天氣好」。

![语音辨识同时包含序列建模](slides/slide_03.webp)

进一步看，语音辨识模型在生成输出的同时还在做**序列建模（Sequence Modeling）**：输出端上一个时间点吐出的字，会作为下一个时间点的输入（图上方「今天天氣好 `</s>`」）。这正是后面要讨论的**自回归**特性。

![更多条件序列生成任务：图像描述与机器翻译](slides/slide_04.webp)

除了语音辨识，还有很多任务属于条件序列生成：

- **图像描述生成（Image Caption Generation）**：输入一张图片，输出对应这张图片的描述文字，例如 “A woman is throwing a frisbee in a park.”；
- **机器翻译（Machine Translation）**：输入一段英文，输出对应的中文，例如 “Hello, World!” → 「你好，世界！」。

**本讲讨论 NAT 时，主要以机器翻译作为任务**，因为研究非自回归序列生成的论文通常都用机器翻译来做实验。

---

## 2. 自回归模型的解码瓶颈

![自回归模型的推理阶段：RNN 与 Transformer](slides/slide_05.webp)

平常做翻译用的都是**自回归（Autoregressive）模型**。

- 如果用 **RNN**：把输入序列丢进 encoder 编码成向量，再交给 decoder，decoder 在每个时间点吐出一个字；吐出来的字被拉到下一个位置作为输入，再吐出下一个字。
- 这就是**自回归解码**：decoder 在生成每一个字时，都要**依赖刚刚已经生成出来的字**。

自回归模型的概率分解为：

$$
p(Y \mid X) = \prod_{t=1}^{T} p(y_t \mid y_{<t}, X)
$$

**自回归的缺点**：要生成的句子越长，需要的时间就越长，**解码时间与输出句子的长度成正比**。

有了 **Transformer** 之后，能不能改善这件事？Transformer 不需要像 RNN 那样「吃完前一个时间点的东西才能吃下一个时间点的东西」，所以**编码阶段可以平行运算**，速度变快。

**但是解码阶段仍然遇到一样的问题**：必须等第一个位置的字吐出来之后，再把它拉到第二个位置的输入，才能吐出第二个字。所以 **Transformer 作为自回归 decoder 使用时，仍然和 RNN 一样，需要与句子长度成正比的时间才能把整句话解码出来**。

---

## 3. 非自回归模型的想法与它的根本问题

![非自回归模型：一次吐出整句话](slides/slide_06.webp)

既然 Transformer 可以平行运算，自然的想法是：**能不能让 Transformer 一口气把整句话吐出来？** 这样时间上就可以节省很多。这就是**非自回归模型（Non-autoregressive model）**，它大多基于 Transformer。

非自回归模型假设各个输出位置在给定输入后**条件独立**：

$$
p(Y \mid X) = \prod_{t=1}^{T} p(y_t \mid X)
$$

这里有一个疑问：**怎么决定一口气吐出来的句子要多长？** 最简单的想法是：

1. 先让模型**预测一个长度**；
2. decoder 的输入放上**位置编码（position embedding）** `[1] [2] [3] [4] [5] [6]`；
3. 希望 decoder 在**一个时间步**内吐出整个句子「你好，世界！」。

**但是如果照这样硬做，会遇到一个很大的问题。** 讲者先用图像上的例子来说明。

### 3.1 图像上的类比：L2 回归生成的是「平均图」

![图像生成问题：输出会是图像的平均](slides/slide_07.webp)

这页投影片来自老师在 MLDS 2018 课程中讲 Conditional GAN 的内容。假设不用 GAN，而用纯粹的**监督学习（回归）**方法训练一个 **text-to-image** 模型：

- 模型吃一段文字（例如描述一列火车），输出一张图片；
- 因为是监督学习，直接把输出图片与训练资料中的真实图片算 **L2 距离**，并最小化这个 L2 距离。

**这个方法的缺陷**：做出来的模型最后都会输出一张**比较模糊的图片**，因为输出会是**每一张可能图片的平均（Output would be average of images）**。

例如训练资料里 **70%** 是往左开的火车，**30%** 是往右开的火车。模型为了同时最小化对这两种火车的 L2 距离，最后会输出一张**双头的、很模糊的火车**。这显然不是我们要的结果。

### 3.2 两个根源：输出之间没有依赖、模型内部没有随机机制

![问题根源与解法：自回归模型与 GAN](slides/slide_08.webp)

为什么会遇到这个问题？讲者归纳出两个根源：

1. **输出结构之间没有依赖（No dependency on output structure）**：模型在输出第二个位置（例如某个像素）时，不知道第一个位置到底输出了什么，所以各个输出之间没办法建立依赖关系。
2. **没有潜变量（No Latent Variable）**：模型内部没有任何随机机制，没有一个潜变量让模型决定到底要输出往左的火车还是往右的火车。虽然模型在训练时可能已经知道 70% 是左边的火车、30% 是右边的火车，但因为内部没有随机机制，即使到最后，它仍然处于两种火车的**叠加状态**，只能输出一张模糊的图片。

**两种解法：**

- **自回归模型（例如 PixelRNN）**：在输出第二个位置时可以看到第一个位置的输出，因此能避开「输出之间没有依赖」的问题；而且自回归模型在**每个时间点的输出都会做一次采样（sampling）**，挑一个概率比较大的结果，把其他可能性排除掉。所以**自回归模型每个时间步的采样动作，本身就扮演了潜变量的角色**。
- **GAN**：不管是 Conditional GAN 还是一般的 GAN，输入时都要输入一个 **noise（噪声）**，这个噪声就是让模型**事先决定好生成方向**的潜变量。GAN 的训练方式是由 discriminator 给**整张图**打一个分数，再把分数反馈给 generator，所以 generator 会学会输出一个**完整、有结构的东西**，让 discriminator 难以分辨真假。

**因此，自回归模型和 GAN 都能避开这两个问题，而「朴素的非自回归」方法会同时遇到这两个问题。**

### 3.3 文字上的多模态问题

![文字上的多模态问题](slides/slide_09.webp)

回到文字。假设要训练一个 NAT 模型，把英文 “Hello!” 翻成中文。中文有很多种不同的讲法，「Hello」可以翻成「你好」或「哈囉」。假设训练资料里两种翻译各占 **50%**。

NAT 模型最后会学到：

- 看到英文 “Hello” 时，**第一个字**输出「哈」或「你」，两者概率差不多大；
- **第二个字**输出「囉」或「好」，两者概率也差不多大。

结果是：**错误的翻译「你囉」和「哈好」的概率也非常大，非常有可能被采样出来。**

**这个问题就叫做多模态问题（multi-modality problem）**：同一个输入可能对应到很多不同「模式（mode）」的输出，而如果 decoder 是非自回归的，它会把各种可能的模式**叠加在一起**当成输出。**这是本讲主题中主要要解决的问题。**

### 3.4 图像与文字的方法对照：为什么文字上只能改良 NAT

![图像与文字生成方法对照表](slides/slide_10.webp)

| 生成目标 / 方法 | 图像（Image） | 文字（Text） |
|---|---|---|
| 朴素方法（naive approach） | 反卷积层 + L2 loss → **图像的平均（不好）** | **非自回归 decoder** |
| 自回归（autoregressive） | 例如 PixelRNN、VQVAE-2 | 自回归 decoder |
| 生成对抗网络（GAN） | 用非自回归模型 + GAN | （文字上不成熟） |

小结：

- 用最简单的方法生成图片，会生成**很模糊的、每张图片平均**的图片；对应到文字上，就是用非自回归 decoder 一次吐出整句话，吐出来的东西可能是**各种可能输出的叠加状态**。
- 自回归方法在图片上可以生成品质很好的图片；对应到文字上就是一般的自回归 decoder。
- 图片上 **GAN** 也可以生成很高品质的图片。做 GAN 时，模型架构可以用第一种朴素方法的架构（简单的反卷积层），不需要用自回归模型，也能生成很好的图片。
- **但是文字上目前没有人这样做得很成功**：文字是**离散（discrete）**的，用 GAN 训练目前的研究都还没有得到很好的结果。

**所以对文字来说，要达成非自回归生成，还是要回到第一种方法（朴素的非自回归 decoder）。接下来介绍的内容，就是针对这个朴素 NAT 模型做改良。**

---

## 4. Vanilla NAT：第一篇非自回归机器翻译

![Vanilla NAT：预测 fertility 并复制输入词](slides/slide_11.webp)

第一篇做非自回归翻译的论文是 **Non-Autoregressive Neural Machine Translation**（Gu et al., ICLR 2018，arXiv:1711.02281）。后面把非自回归简称 **NAT**。这篇论文提出了几个改良 NAT 的方法。

### 4.1 第一招：Fertility（繁殖率）作为潜变量

**做法**：

1. 在 encoder 的地方，对**每一个输入字预测一个数字**，这个数字代表**这个输入字对应到输出的几个字**，称为 **fertility（繁殖率）**。
2. fertility predictor 是一个 **0~50 的分类（Softmax）**。
3. 预测完之后，把输入字**按照 fertility 复制**若干次，放到 decoder 的输入。

例子：输入 “Hello , world !”，预测出的 fertility 是 **2, 1, 2, 1**，于是 decoder 输入变成 “Hello Hello , world world !”，输出「你 好 ， 世 界 !」。

**这些 fertility 的总和就决定了输出句子的长度。**

**为什么要预测 fertility？** 它代表 decoder 对输出的**事前规划**，也就是**句子层级的「写作计划」（sentence-level plan before writing Y）**：

- 如果 decoder 的输入是 “Hello” 复制两次、“,” 复制一次、“world” 复制两次、“!” 复制一次，它就可能生成「你好，世界！」这样的输出；
- 如果 “Hello” 只复制了一次，decoder 可能发现不能翻成「你好」（「你好」有两个字），于是换成「嗨，世界！」。

**所以 fertility 起到了潜变量（latent variable）的作用，事先帮 decoder 决定好它要生成的方向。** 这正好对应前面图像例子中「模型内部没有随机机制」的问题。

![Fertility 的固定目标与 REINFORCE 微调](slides/slide_12.webp)

**怎么训练 fertility？**

**固定目标（Fixed targets）**，有两种来源：

1. **标签来自外部对齐工具（external aligner）**，例如 `fast_align`（https://github.com/clab/fast_align）。用对齐工具找出输入的每个字对应到输出的几个字，这个答案可以轻松得到。
2. **观察自回归模型的注意力权重（attention weights）**。就像作业一里可以看到哪一段语音讯号对应到输出的哪一个字（注意力图上有一条对角线），这里做的事情一样，只是用在翻译上。

**微调（Fine-tune，在 NAT 模型收敛之后）**：

- 如果都从外部得到答案来训练 fertility prediction，它的目标与「最后模型要输出一句不错的句子」这个目标是**不一致**的。
- 所以模型训练完之后会做一个 fine-tune：**用 REINFORCE 更新 fertility 分类器**，让 fertility 的预测直接服务于最终翻译品质。

图中对比了两种 fertility 带来的不同输出：输入 “Hello Hello , world world !” 生成「你好，世界！」，输入 “Hello , world world !” 生成「嗨，世界！」。

### 4.2 第二招：序列级知识蒸馏

![知识蒸馏示意](slides/slide_13.webp)

**知识蒸馏（Knowledge Distillation）**在之前的机器学习课程中介绍过：如果想训练一个小模型，又希望它的表现跟大模型一样好，就把小模型当 **student**、大模型当 **teacher**。训练小模型时，先把输入丢给大模型，让大模型输出它预测的概率分布，再让小模型去学这个概率分布，这样小模型会学得比较好。

![序列级知识蒸馏：用自回归教师的输出替换训练目标](slides/slide_14.webp)

**这里的情况有一点不一样**：

- **Teacher：自回归模型；Student：非自回归模型。**
- 不是去学 teacher 吐出来的概率分布，而是**让 teacher 模型把语料库（corpus）里的每一句话，用自回归解码的方式解码出一个句子**；
- 然后让 student 模型**把 teacher 解码出来的那句话当成正确答案**来训练。
- 也就是：**用自回归教师模型构造新的语料（Construct new corpus by autoregressive teacher model），教师的贪心解码输出作为学生的训练目标（Teacher's greedy decode output as student's training target）。** 这就是**序列级知识蒸馏（Sequence-level knowledge distillation）**。

**为什么知识蒸馏能解决多模态问题？**

- 多模态问题是：输出之间没有依赖，所以错误翻译的概率也会很大。图中 NAT decoder 在第一个位置可能输出「哈」或「你」，第二个位置可能输出「囉」或「好」，于是「哈好」这种错误组合也会出现。
- 如果资料先交给自回归的 teacher 模型解码：自回归模型在生成第二个字时，假如已经看到第一个字是「你」，第二个字就会倾向生成「好」，而不会生成「囉」。
- 所以让自回归模型解码整个语料库之后，**会去掉某些可能性**：正确答案里不会再同时有「哈囉」和「你好」两种可能，而**只会留下其中一种（例如「你好」）**。
- **这样做之后，资料集就变「干净」了，更容易让非自回归模型学习，因为不会再有多种可能。**

### 4.3 第三招：Noisy Parallel Decoding（NPD）

![Noisy Parallel Decoding：采样多组 fertility 并由自回归教师打分](slides/slide_15.webp)

**Noisy Parallel Decoding（NPD）**的概念：

1. **采样若干组 fertility 序列（Sample several fertility sequences）**，例如 (3, 0, 2, 1)、(1, 2, 2, 1)、(2, 1, 2, 1)；
2. **生成多个序列（Generate sequences）**：不同的 fertility 会生成不同的句子，例如「你好阿世界！」「嗨。，世界！」「你好，世界！」；
3. **用自回归模型打分（Score by a autoregressive model）**，选出最好的句子作为答案。

大家可能会觉得奇怪：这样不是又用了自回归模型，不是会变慢吗？

![自回归模型用 teacher forcing 一次算出整句概率](slides/slide_16.webp)

**其实如果只是让自回归模型计算一个已经生成出来的句子的概率，只需要一个时间步就能完成。** 如果用的是 Transformer decoder：

- 用 **teacher forcing** 的方式，把整句 “你 好 ， 世 界” 一次喂进 decoder；
- decoder 内部使用 **causal mask**，让每个字不能 attend 到后面的字；
- 于是可以一次输出：看到 `<s>` 时生成「你」的概率 0.7，看到 `<s> 你` 时生成「好」的概率 0.8，……依次得到 0.5、0.6、0.9；
- **这一排概率乘起来，就是整句话被生成出来的概率**，整个过程不需要自回归地一步步跑，**只需要一个时间步**。

$$
P_{\text{AT}}(Y \mid X) = \prod_{t=1}^{T} p(y_t \mid y_{<t}, X)
$$

### 4.4 实验结果与消融实验

![Vanilla NAT 实验结果](slides/slide_17.webp)

实验结果（BLEU）：

| 模型 | WMT14 En→De | WMT14 De→En | WMT16 En→Ro | WMT16 Ro→En | IWSLT16 En→De | 延迟 | 加速比 |
|---|---|---|---|---|---|---|---|
| NAT | 17.35 | 20.62 | 26.22 | 27.83 | 25.20 | 39 ms | 15.6× |
| NAT (+FT) | 17.69 | 21.47 | 27.29 | 29.06 | 26.52 | 39 ms | 15.6× |
| NAT (+FT + NPD $s=10$) | 18.66 | 22.41 | 29.02 | 30.76 | 27.44 | 79 ms | 7.68× |
| NAT (+FT + NPD $s=100$) | 19.17 | 23.20 | 29.79 | **31.44** | 28.16 | 257 ms | 2.36× |
| Autoregressive ($b=1$) | 22.71 | 26.39 | 31.35 | 31.03 | 28.89 | 408 ms | 1.49× |
| Autoregressive ($b=4$) | 23.45 | 27.02 | 31.91 | 31.76 | 29.70 | 607 ms | 1.00× |

讲者的解读：

- 自回归模型用 **beam size = 1** 和 **beam size = 4** 解码。以 beam size 4 的速度为 1，**NAT 可以加速到 15.6 倍，但是表现差了很多**。
- 加上 **FT**（fertility 训练完之后的 fine-tune），表现往上涨。
- 再加上 **NPD**，表现再进步，但**进步的同时速度也会变慢一些**：$s=10$ 时 7.68×，$s=100$ 时只剩 2.36×。
- 在 WMT16 Ro→En 上，NAT (+FT + NPD $s=100$) 达到 **31.44**，已经超过自回归 $b=1$ 的 31.03。

![Vanilla NAT 消融实验](slides/slide_18.webp)

**消融实验（Ablation）**回答：distillation、fertility、fertility fine-tune 这三件事到底对模型带来多大帮助。（表中 uniform 的意思是：**看对应长度，四舍五入直接复制输入**。）

| 蒸馏 $b=1$ | 蒸馏 $b=4$ | Decoder 输入 +uniform | +fertility | +PosAtt | 微调 $+\mathcal{L}_{\text{KD}}$ | $+\mathcal{L}_{\text{BP}}$ | $+\mathcal{L}_{\text{RL}}$ | BLEU | BLEU (T) |
|---|---|---|---|---|---|---|---|---|---|
| | | ✓ | | ✓ | | | | ≈ 2 | |
| | | ✓ | | ✓ | | | | 16.51 | |
| | | | ✓ | ✓ | | | | 18.87 | |
| ✓ | | ✓ | | ✓ | | | | 20.72 | |
| | ✓ | ✓ | | ✓ | | | | 21.12 | |
| ✓ | | | ✓ | | | | | 24.02 | 43.91 |
| ✓ | | | ✓ | ✓ | | | | 25.20 | 45.41 |
| ✓ | | ✓ | | ✓ | ✓ | ✓ | | 22.44 | |
| ✓ | | | ✓ | ✓ | | | ✓ | × | × |
| ✓ | | | ✓ | ✓ | | ✓ | | × | × |
| ✓ | | | ✓ | ✓ | ✓ | ✓ | | 25.76 | 46.11 |
| ✓ | | | ✓ | ✓ | ✓ | ✓ | ✓ | **26.52** | **47.38** |

讲者的解读：

- **第一行：没有蒸馏、没有 fertility、没有 fine-tune**，这时模型**基本上训练不起来**，BLEU 只有**大约 2**（BLEU 是翻译常用指标，越高越好）。
- 用了 **fertility**，进步到 **18.87**。
- 不用 fertility，而是直接看输入与输出的长度对应关系，决定每个字复制几次，这叫 **uniform copy**，也能到 **16.51**。
- 在 uniform 的基础上加上蒸馏，进步到 20.72（$b=1$）/ 21.12（$b=4$）。
- 加上蒸馏之后，fertility 版本可以一口气进步到 **25.20**。
- 再加上 fertility 的 fine-tune（$\mathcal{L}_{\text{KD}} + \mathcal{L}_{\text{BP}} + \mathcal{L}_{\text{RL}}$），进一步到 **26.52**。
- 表中 “×” 表示该组合无法训练成功。

**结论：fertility（长度/潜变量规划）和知识蒸馏都是让 NAT 能训练起来的关键，两者叠加效果最好。**

---

## 5. NAT 的演进全景

![NAT 的演进路线](slides/slide_19.webp)

自从第一篇非自回归翻译出来之后，后面冒出一系列不同的做法。**从 2018 年到现在（2020），几乎每个月都有不止一个新模型出来。** 演进路线如下：

1. **Vanilla NAT**（时间复杂度 $O(1)$）
   - Gu et al., ICLR'18
2. **Iterative Refinement（迭代精炼）**（时间复杂度 $O(1)$，迭代次数固定）
   - iNAT, Lee et al., EMNLP'18
   - Mask-Predict, Ghazvininejad et al., EMNLP'19
3. **Insertion-based（基于插入）**（时间复杂度 $O(\log N)$）
   - Insertion Transformer, Stern et al., ICML'19
   - KERMIT, Chan et al., arXiv'19
4. **Insert + Delete（插入 + 删除）**
   - Levenshtein Transformer, Gu et al., NeurIPS'19
5. **CTC-based（基于 CTC）**
   - E2E NAT w/ CTC, Libovický et al., EMNLP'18
   - NAT w/ Latent Alignments, Saharia et al., arXiv'20

各类方法的核心想法（讲者口述）：

- **Iterative Refinement**：如果想让模型一口气输出整段话，好像太勉强了。那能不能让它输出一句话之后，**把这句话拉回输入，再解码一次，修正刚刚的错误**？
- **Insertion-based**：很像 iterative refinement，只是**精炼的方式是通过插入**：有一句比较不完整的句子，决定每两个字之间要不要插入一个新的字。
  - 为什么要这样做？原本的 iterative refinement **句子长度是固定的**：第一次解码出来多长，精炼之后还是那么长，长度不会改变。
  - 用 insertion-based，**可以让模型自由决定句子的长度**，而且可以同时插入多个字，所以也有一定的平行化，但会比较慢一点。
  - 如果要生成一句话，最快的方法是**先生成最中间的字，再生成两边子序列各自最中间的字，最后把剩下的字补完**，所以最快大约 $\log$ 步就能生成完。
  - 因此 insertion-based 方法比较偏向**部分自回归（partially autoregressive）**，不是很「纯正」的 NAT。
- **Insert + Delete**：有了 insertion 之后会想到，**只要插入了一个错字，就不能再修改了**，不像 iterative refinement 那样，有一个字错了可以拉回来再修正。所以后来又有了**插入 + 删除**的模型，delete 就是预测每一个字要不要被删掉，错字可以被模型删掉。
- **CTC**：老师在语音辨识课里介绍过的 CTC，**其实也可以运用在文字上**。

---

## 6. 迭代精炼（一）：NAT with Iterative Refinement（iNAT）

![NAT with Iterative Refinement 架构与损失](slides/slide_20.webp)

论文：**Deterministic Non-Autoregressive Neural Sequence Modeling by Iterative Refinement**（Lee et al., EMNLP 2018，arXiv:1802.06901）。

**概念**：把句子 $X$ 翻译成 $Y$ 之后，还可以**做很多次「翻译」**，把它翻译成一个更好的 $Y$：

$$
X \rightarrow Y_0 \rightarrow Y_1 \rightarrow Y_2 \rightarrow \cdots \rightarrow Y_L = Y
$$

**模型结构**：

1. 一开始是 encoder，**预测目标长度（target length）**；
2. 把输入句子 $X$ **复制并扩展到目标长度（copy & extend to target length）**，得到 $X'$；
3. **Decoder_1** 解码出第一版翻译 $Y_0$。这一部分和第一篇 NAT 做的事情差不多；
4. 后面多加了 **Decoder_2**，它把上一个时间步的输出 $Y_{l-1}$ 拉到输入，做精炼，得到 $Y_l$，如此反复多次。

**怎么训练 Decoder_2？**

- 可以直接拿 $Y_0$ 放进来，让输出和正确答案算损失；
- 也可以**把正确答案加上一些噪声丢到输入，让 decoder 学习去噪（denoise）的过程**。

**加噪声的方式（Corruption Process）**：

1. 把 $y_{t+1}$ **替换**成 $y_t$（replace $y_{t+1}$ with $y_t$，即重复一个字）；
2. 把 $y_t$ **换成一个随机的 token**；
3. **交换** $y_t$ 和 $y_{t+1}$。

**随机混合损失函数（Stochastically mix cost function）**：让模型同时学习这两种来源，

$$
J(\theta) = -\sum_{l=0}^{L+1} \left( \alpha_l \sum_{t=1}^{T} \log p_\theta(y_t^* \mid \hat{Y}^{l-1}, X) + (1 - \alpha_l) \sum_{t=1}^{T} \log p_\theta(y_t^* \mid \tilde{Y}, X) \right)
$$

其中第一项是以上一轮输出 $\hat{Y}^{l-1}$ 为输入的精炼损失，第二项是以加噪后的正确答案 $\tilde{Y}$ 为输入的去噪损失，$\alpha_l$ 是混合权重。

![iNAT 实验结果](slides/slide_21.webp)

| 模型 | 设置 | IWSLT16 En-De En→ | De→ | GPU | CPU | WMT'16 En-Ro En→ | Ro→ | GPU | CPU | WMT'14 En-De En→ | De→ | GPU | CPU | MS COCO BLEU | GPU | CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| AR | $b=1$ | 28.64 | 34.11 | 70.3 | 32.2 | 31.93 | 31.55 | 55.6 | 15.7 | 23.77 | 28.15 | 54.0 | 15.8 | 23.47 | 4.3 | 2.1 |
| AR | $b=4$ | 28.98 | 34.81 | 63.8 | 14.6 | 32.40 | 32.06 | 43.3 | 7.3 | 24.57 | 28.47 | 44.9 | 7.0 | 24.78 | 3.6 | 1.0 |
| NAT | FT | 26.52 | – | – | – | 27.29 | 29.06 | – | – | 17.69 | 21.47 | – | – | – | – | – |
| NAT | FT+NPD | 28.16 | – | – | – | 29.79 | 31.44 | – | – | 19.17 | 23.30 | – | – | – | – | – |
| iNAT | $i_{\text{dec}}=1$ | 22.20 | 27.68 | 573.0 | 213.2 | 24.45 | 25.73 | 694.2 | 98.6 | 13.91 | 16.77 | 511.4 | 83.3 | 20.12 | 17.1 | 8.9 |
| iNAT | $i_{\text{dec}}=2$ | 24.82 | 30.23 | 423.8 | 110.9 | 27.10 | 28.15 | 332.7 | 62.8 | 16.95 | 20.39 | 393.6 | 49.6 | 20.88 | 12.0 | 5.7 |
| iNAT | $i_{\text{dec}}=5$ | 26.58 | 31.85 | 189.7 | 52.8 | 28.86 | 29.72 | 194.4 | 29.0 | 20.26 | 23.86 | 139.7 | 23.1 | 21.12 | 6.2 | 2.8 |
| iNAT | $i_{\text{dec}}=10$ | 27.11 | 32.31 | 98.8 | 24.1 | 29.32 | 30.19 | 93.1 | 14.8 | 21.61 | 25.48 | 90.4 | 12.3 | 21.24 | 2.0 | 1.2 |
| iNAT | Adaptive | 27.01 | 32.43 | 125.9 | 29.3 | 29.66 | 30.30 | 118.3 | 16.5 | 21.54 | 25.43 | 107.2 | 20.3 | 21.12 | 10.8 | 4.8 |

讲者的评价：**这个方法的表现其实没有特别好，和第一篇 NAT 差不多，好像只有在某些资料集上超过它。** 表中 GPU/CPU 列是解码速度相关数值，可以看到迭代次数越多，品质越好，但速度越慢。

---

## 7. 迭代精炼（二）：Mask-Predict 与条件掩码语言模型 CMLM

![CMLM：把 BERT 当作条件 decoder](slides/slide_22.webp)

论文：**Mask-Predict: Parallel Decoding of Conditional Masked Language Models**（Ghazvininejad et al., EMNLP 2019，arXiv:1904.09324）。

这一篇比较强，它是在 **BERT** 出来之后做的，用到了 BERT 的概念：

- BERT 把一句话里的一些字换成 `[MASK]` token，然后学会把被 mask 掉的字重建回来；
- 现在**把 BERT 加上一个 encoder，把 BERT 当作 decoder 来用**。这样在做 mask 预测时，**可以看到翻译之前的源句子**。
- 这种模型叫做**条件掩码语言模型（Conditional Masked Language Models, CMLM）**。图中源句 “Hello , world !”，目标侧 “你 [MASK] ， 世 [MASK] !”，模型预测被 mask 的「好」和「界」。

![Mask-Predict t=0：全部 mask，一次生成第一版翻译](slides/slide_23.webp)

**怎么使用训练好的 CMLM？**

- $t=0$：先让 encoder（输入 `[CLS] Hello , world !`）**预测长度**，例如预测出来是 **6**；
- 把 `[MASK]` token **复制 6 次**，丢进模型；
- 模型输出第一版翻译，例如「你 囉 ， ， 界 !」。这一版可能比较差，因为它只用一个时间步就输出了。

![Mask-Predict t=1：重新 mask 概率最低的 n 个字](slides/slide_24.webp)

- $t=1$：把这版比较差的翻译拉回输入，**看哪些字在刚刚的生成中概率比较低，把概率最低的 $n$ 个字换成 `[MASK]`**；
- 再让模型重新预测被 mask 掉的字。这时输出会比较好，因为**模型可以看到旁边已经生成出来的字长什么样子**。

**每次要 mask 掉几个字？** 使用**线性递减（linearly decay）**的策略：

- **最开始要 mask 多一点字**；
- 如果总共解码 $T$ 次，到后面的迭代就不要 mask 太多字（$T$ 是你想要的总步数）。

![Mask-Predict 例子：目标长度固定](slides/slide_25.webp)

例子（**目标长度固定**）：

| | 句子 |
|---|---|
| src | Der Abzug der franzsischen Kampftruppen wurde am 20. November abgeschlossen . |
| $t=0$ | The **departure of the French** combat **completed completed** on 20 November . |
| $t=1$ | The **departure** of French combat troops was **completed** on **20 November** . |
| $t=2$ | The withdrawal of French combat troops was completed on November 20th . |

- $t=0$ 一口气吐出整段文字，因为是一口气吐出来的，所以不够好，例如出现两个重复的 “completed”；
- 把概率比较低的字（黄色标注）mask 起来，再让模型吐一次，就会做一些修正；
- 再把概率低的字 mask 掉、再吐一次，句子品质更好，最后得到正确的 “The withdrawal of French combat troops was completed on November 20th .”。

![Mask-Predict 实验结果](slides/slide_26.webp)

| 模型 | 维度（Model/Hidden） | 迭代次数 | WMT'14 EN-DE | WMT'14 DE-EN | WMT'16 EN-RO | WMT'16 RO-EN |
|---|---|---|---|---|---|---|
| NAT w/ Fertility (Gu et al., 2018) | 512/512 | 1 | 19.17 | 23.20 | 29.79 | 31.44 |
| CTC Loss (Libovický and Helcl, 2018) | 512/4096 | 1 | 17.68 | 19.80 | 19.93 | 24.71 |
| Iterative Refinement (Lee et al., 2018) | 512/512 | 1 | 13.91 | 16.77 | 24.45 | 25.73 |
| | 512/512 | 10 | 21.61 | 25.48 | 29.32 | 30.19 |
| （Dynamic #Iterations） | 512/512 | ? | 21.54 | 25.43 | 29.66 | 30.30 |
| *Small CMLM with Mask-Predict* | 512/512 | 1 | 15.06 | 19.26 | 20.12 | 20.36 |
| | 512/512 | 4 | **24.17** | **28.55** | **30.00** | 30.43 |
| | 512/512 | 10 | **25.51** | **29.47** | **31.65** | **32.27** |
| *Base CMLM with Mask-Predict* | 512/2048 | 1 | 18.05 | 21.83 | 27.32 | 28.20 |
| | 512/2048 | 4 | **25.94** | **29.90** | **32.53** | **33.23** |
| | 512/2048 | 10 | **27.03** | **30.53** | **33.08** | **33.31** |
| Base Transformer (Vaswani et al., 2017) | 512/2048 | $N$ | 27.30 | – | – | – |
| Base Transformer (Our Implementation) | 512/2048 | $N$ | 27.74 | 31.09 | 34.28 | 33.99 |
| Base Transformer (+Distillation) | 512/2048 | $N$ | 27.86 | 31.07 | – | – |
| Large Transformer (Vaswani et al., 2017) | 1024/4096 | $N$ | 28.40 | – | – | – |
| Large Transformer (Our Implementation) | 1024/4096 | $N$ | 28.60 | 31.71 | – | – |

讲者的评价：**这个方法其实还蛮厉害的，跟前面两个方法比起来，表现进步非常多，甚至这个大的（base）模型的表现快要接近自回归的 Transformer**（WMT'14 EN-DE 上 10 次迭代 27.03，对比 Base Transformer 的 27.30~27.74）。

---

## 8. 基于插入（一）：Insertion Transformer

![Insertion Transformer：在每个 slot 预测要插入的字](slides/slide_27.webp)

论文：**Insertion Transformer: Flexible Sequence Generation via Insertion Operations**（Stern et al., ICML 2019，arXiv:1902.03249）。它被称为**部分自回归模型（Partially Autoregressive Model）**。

**概念**：手上有一句**残缺的句子**（生成到一半的 partial hypothesis），例如 `[bos] 你 ， 界 ！ [eos]`，模型去预测**每两个字之间要不要插入一个字，以及要插入什么样的字**。

**怎么做**：

- decoder 输入有若干个字，就会输出同样数量的向量；
- 把**相邻的两个向量接起来（concatenate）**，这样每两个字中间就有一个表示（representation）；
- 用每两个字中间的表示来**预测要插入的字**；
- 如果那个位置已经不需要插入字，模型就预测 **`[end]`（end of slot）**，代表这个 slot 不需要插入字；
- 把预测出来的字插回原来的句子。图中预测结果为 `[end]`、好、世、`[end]`、`[end]`，插入后得到 `[bos] 你 好 ， 世 界 ！ [eos]`。

![训练样本构造：打乱、采样 k、取前 k 个字](slides/slide_28.webp)

**怎么训练？怎么制造训练样本？**

1. **origin**：资料集里有一段话 $y_1 y_2 dots y_{10}$；
2. **shuffled**：把这些字**打乱顺序**，例如 $y_7 y_{10} y_2 y_6 y_5 y_8 y_9 y_4 y_3 y_1$；
3. **random sample $k$**：随机挑一个数字 $k$；
4. **select first $k$ words**：只取打乱后的**前 $k$ 个字**，其余的字就是被丢掉的字；
5. **get slots to insert**：把这 $k$ 个字**还原回原来的顺序**，被丢掉的字所在的位置就形成 **slot**，也就是要插入字的位置。

![训练样本：每个 slot 的预测目标](slides/slide_29.webp)

得到训练样本后，只留下挑出的那些字，例如 decoder 输入 `[bos] y2 y5 y6 y7 y10 [eos]`。在每两个字中间的 slot 上，预测**原本被丢掉的是什么字**：

- 图中各 slot 的目标依次是 $y_1$、$y_3 y_4$、`[end]`、`[end]`、$y_8 y_9$、`[end]`；
- 如果某个 slot 原本被丢掉了**连续两个字**，那么这个 slot 的**两个字的损失都要计算**；
- 如果两个字中间本来就没有字，目标就是 `[end]`。

![一个 slot 有多个目标字时的两种策略](slides/slide_30.webp)

**一个 slot 里有多个目标字时怎么办？** 两种策略：

**均匀策略（Uniform Policy）**：把 slot 中所有目标字的损失平均起来：

$$
\text{slot-loss}(x, \hat{y}, l) = \frac{1}{j_l - i_l + 1} \sum_{i=i_l}^{j_l} -\log p(y_i, l \mid x, \hat{y}).
$$

**平衡二叉树策略（Balanced Binary Tree Policy）**：更好的策略是让模型**倾向先生成这个 slot 中靠中间的字**。权重用 softmax 形式给出：

$$
w_l(i) = \frac{\exp(-d_l(i)/\tau)}{\sum_{i'=i_l}^{j_l} \exp(-d_l(i')/\tau)}
\qquad\Longrightarrow\qquad
\text{slot-loss}(x, \hat{y}, l) = \sum_{i=i_l}^{j_l} -\log p(y_i, l \mid x, \hat{y}) \cdot w_l(i).
$$

其中 $d_l(i)$ 衡量位置 $i$ 离 slot 中心的距离，$\tau$ 是温度。**靠中间的字权重较大，靠旁边的字权重较小。**

**为什么要这样做？** 想象要生成一句话，并希望生成的步数越短越好，就会希望用**平衡二叉树**的方式解码：**只要每次都生成最中间的那个字**，解码步数就会接近平衡二叉树的深度。所以把靠中间的字给较大权重，**模型就会学到在插入时优先插入靠中间的字**。图上方示意：$[,] \rightarrow [D] \rightarrow [B, D, F] \rightarrow [A, B, C, D, E, F, G]$。柱状图对比了 A~O 各位置上 Uniform Loss 与 Balanced Binary Tree Loss 的大小。

![Insertion Transformer 解码例子：二叉树策略与均匀策略](slides/slide_31.webp)

**例子一：Parallel decode (binary tree loss)**

- Input: But on the other side of the state, that is not the impression many people have of their former governor.
- Output: Aber auf der anderen Seite des Staates ist das nicht der Eindruck, den viele von ihrem ehemaligen Gouverneur haben.

模型学过 binary tree loss 之后，解码这句话时**先生成最中间的字 “Eindruck”**；第二步又去生成两边子序列各自最中间的字；每一步生成的基本都是靠中间的字，所以**用很少的步数就能生成很长的句子**。

**例子二：Parallel decode (uniform loss)**

- Input: They want to create a post on the college's equal opportunities committee to ensure that their opinions can be aired freely.
- Output: Sie wollen einen Posten im Ausschuss für Chancengleichheit des Kollegiums einrichten, um sicherzustellen, dass ihre Meinungen frei zur Sprache gebracht werden können.

如果用 uniform loss 训练，第一步也会生成中间的字，但**后面的次序比较乱**，模型没有照着平衡二叉树的方式解码，需要更多步。

![解码阶段：串行生成与并行生成](slides/slide_32.webp)

**解码阶段（Decode stage）**的结构：左边是对当前 canvas 做 Self-Attention 的编码；右边把相邻位置的表示拼接（$B' C' D'langle s
angle'$），经过 Self-Attention + Cross-Attention，再经 Softmax 输出每个 slot 的 $A'$ 以及 ${E', F'}$。

| 串行生成 $t$ | Canvas | Insertion | 并行生成 $t$ | Canvas | Insertions |
|---|---|---|---|---|---|
| 0 | `[ ]` | (ate, 0) | 0 | `[ ]` | (ate, 0) |
| 1 | `[ate]` | (together, 1) | 1 | `[ate]` | (friends, 0), (together, 1) |
| 2 | `[ate, together]` | (friends, 0) | 2 | `[friends, ate, together]` | (three, 0), (lunch, 2) |
| 3 | `[friends, ate, together]` | (three, 0) | 3 | `[three, friends, ate, lunch, together]` | (`<EOS>`, 5) |
| 4 | `[three, friends, ate, together]` | (lunch, 3) | | | |
| 5 | `[three, friends, ate, lunch, together]` | (`<EOS>`, 5) | | | |
| | **$n$ operations** | | | **$\lfloor \log_2 n \rfloor + 1$ operations** | |

- 这个模型除了可以**平行解码**，也可以**每次只选概率最大的一个插入**来解码，但这样花的时间就和自回归模型一样，是 $n$ 步；
- 平行解码时，一步可以在多个 slot 同时插入，步数约为 $\lfloor \log_2 n \rfloor + 1$。

![Insertion Transformer 与其他模型的比较](slides/slide_33.webp)

| 模型 | BLEU | 迭代次数 |
|---|---|---|
| Autoregressive Left-to-Right：Transformer (Vaswani et al., 2017) | 27.3 | $n$ |
| Semi-Autoregressive Left-to-Right：SAT (Wang et al., 2018) | 24.83 | $n/6$ |
| Semi-Autoregressive Left-to-Right：Blockwise Parallel (Stern et al., 2018) | 27.40 | $\approx n/5$ |
| Non-Autoregressive：NAT (Gu et al., 2018) | 17.69 | 1 |
| Non-Autoregressive：Iterative Refinement (Lee et al., 2018) | 21.61 | 10 |
| Our Approach (Greedy)：Insertion Transformer + Left-to-Right | 23.94 | $n$ |
| Our Approach (Greedy)：Insertion Transformer + Binary Tree | 27.29 | $n$ |
| Our Approach (Greedy)：Insertion Transformer + Uniform | 27.12 | $n$ |
| Our Approach (Parallel)：Insertion Transformer + Binary Tree | **27.41** | $\approx \log_2 n$ |
| Our Approach (Parallel)：Insertion Transformer + Uniform | 26.72 | $\approx \log_2 n$ |

讲者的解读：比较每次只解码一个字和平行解码，**两者表现没有差非常多**；它们的表现**都赢过原本的 NAT 方法，甚至和自回归方法差不多**（平行 + Binary Tree 为 **27.41**，自回归 Transformer 为 **27.3**）。**所以这篇已经算是小小赢过了自回归模型。**

---

## 9. 基于插入（二）：KERMIT 与 Multilingual KERMIT

![KERMIT：从 P(y given x) 推广到联合与边缘分布](slides/slide_34.webp)

Insertion Transformer 之后又出现一篇 **KERMIT**（Chan et al., arXiv 2019，arXiv:1906.01604，KERMIT: Generative Insertion-Based Modeling for Sequences）。

- 名字全称是 **KERMIT: Kontextuell Encoder Representations Made by Insertion Transformations**。讲者提到 KERMIT 是芝麻街里的人物；为了凑出 KERMIT 这个名字，把 “Contextual” 换成了德文拼法 “Kontextuell”，所以开头是 K。
- 它把建模目标从 $P(y \mid x)$ 推广到 $P(x, y), P(x), P(y), P(x \mid y), P(y \mid x)$。

![KERMIT 的五种训练方式](slides/slide_35.webp)

**KERMIT 的概念和 Insertion Transformer 一模一样，唯一的不同是**：Insertion Transformer 有 encoder + decoder，而 **KERMIT 把 encoder 和 decoder 合在同一个模型里，就像 BERT 一样**。

- 如果要做中翻英，就把中文和英文接在一起，只在英文那半边做插入。

**为什么要这样做，而不是乖乖用 encoder + decoder？** 因为同一个模型可以同时训练多种任务：

1. **$P(y \mid x)$**：英翻中。把英文和中文接起来，在中文这边做插入；
2. **$P(x \mid y)$**：中翻英。后面放完整的中文，在英文部分做插入；
3. **$P(x, y)$**：**联合（joint）**训练。中文和英文接在一起，中文丢掉一些字，英文也丢掉一些字。预测英文的某个字时，会去看中文那边有什么字；预测中文的「好」时，可能是看到了 “hello”，所以才输出「好」。这样的训练会让模型优化英文和中文的联合分布；
4. **$P(x)$**：只放中文，做插入训练（单语）；
5. **$P(y)$**：只放英文，做插入训练（单语）。

**所以这个模型同时可以学五件事情。**

![KERMIT 翻译结果与多任务训练的效果](slides/slide_36.webp)

为什么要同时学五件事情？看实验结果（单向翻译，英文翻德文或德文翻英文）：

| 模型 | ↔ | En→De | De→En | 迭代次数 |
|---|---|---|---|---|
| Autoregressive：Transformer (Vaswani et al., 2017) | ✗ | 27.3 | | $n$ |
| Autoregressive：Transformer (Our Implementation) | ✗ | 27.8 | 31.2 | $n$ |
| Non-Autoregressive：NAT (Gu et al., 2018) | ✗ | 17.7 | 21.5 | 1 |
| Non-Autoregressive：Iterative Refinement (Lee et al., 2018) | ✗ | 21.6 | 25.5 | 10 |
| Non-Autoregressive：Blockwise Parallel (Stern et al., 2018) | ✗ | 27.4 | | $\approx n/5$ |
| Non-Autoregressive：Insertion Transformer (Stern et al., 2019) | ✗ | 27.4 | | $\approx \log_2 n \ll 10$ |
| KERMIT：Unidirectional ($p(y \mid x)$ or $p(x \mid y)$) | ✗ | 27.8 | 30.7 | $\approx \log_2 n \ll 10$ |
| KERMIT：Bidirectional ($p(y \mid x)$ and $p(x \mid y)$) | ✓ | 27.2 | 27.6 | $\approx \log_2 n \ll 10$ |
| KERMIT：Joint ($p(x, y)$) | ✓ | 25.6 | 27.4 | $\approx \log_2 n \ll 10$ |
| KERMIT：+ Marginal Refining ($p(x)$ and $p(y)$) | ✓ | 25.8 | 28.6 | $\approx \log_2 n \ll 10$ |
| KERMIT：**↪ Unidirectional Finetuning** | ✗ | **28.7** | **31.4** | $\approx \log_2 n \ll 10$ |
| KERMIT：↪ Bidirectional Finetuning | ✓ | 28.1 | 28.6 | $\approx \log_2 n \ll 10$ |

讲者的解读：

- 只训练**单向**翻译是 **27.8**；
- 同时训练英翻德和德翻英两个方向，表现**往下掉**（27.2），因为模型要学的事情变多了；
- 再学**联合分布**，表现又往下掉（25.6）；
- 再学**纯英文或纯德文的边缘分布**，表现也没有回升很多（25.8）；
- 但是学完这一系列 **5 个任务**之后，最后再对原本要做的英翻德任务做一次 **fine-tune**，表现**突然暴冲**到 **28.7**（De→En 为 31.4）。

**所以同时训练 5 个任务是有道理的：最后再 fine-tune，就可以超过原本只训练一个任务的表现。**

![KERMIT 在 GLUE 上的表现](slides/slide_37.webp)

KERMIT 用芝麻街人物命名，是因为它可以**扮演和 BERT 同样的角色**：也可以像 BERT 一样当作预训练模型，用来抽取特征或 fine-tune，直接做下游任务。

**GLUE** 是常用来评测 BERT 的 benchmark：

| 模型 | 是否生成式 | CoLA | SST-2 | MRPC | STS-B | QQP | MNLI-(m/mm) | QNLI | RTE | WNLI | AX | Score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT (Radford et al., 2018) | ✓ | 45.4 | 91.3 | 82.3/75.7 | 82.0/80.0 | 70.3/88.5 | 82.1/81.4 | 87.4 | 56.0 | 53.4 | 29.8 | 72.8 |
| BERT (Devlin et al., 2019) | ✗ | 60.5 | 94.9 | 89.3/85.4 | 87.6/86.5 | 72.1/89.3 | 86.7/85.9 | 92.7 | 70.1 | 65.1 | 39.6 | 80.5 |
| KERMIT | ✓ | 60.0 | 94.2 | 88.6/84.3 | 86.6/85.6 | 71.7/89.0 | 85.6/85.2 | 92.0 | 68.4 | 65.1 | 37.6 | 79.8 |

**拿 KERMIT 跑 GLUE，得到的表现竟然和 BERT 不相上下**（79.8 vs 80.5）。**BERT 本身不能做生成，但 KERMIT 既可以做生成，又可以做 GLUE 这类 benchmark。**

![KERMIT 的零样本完形填空问答](slides/slide_38.webp)

KERMIT 还有一个神奇的功用：**解完形填空式问答（Cloze QA）**。

- 给一个 QA 段落，中间有一个空格，要预测空格的正确答案；
- 用 **GPT-2**（从左到右的模型）来预测，问题是**没办法看到空格右边的内容**；
- 用 **BERT**，虽然可以看到左边和右边的内容，但**不知道这个空格要填入几个 `[MASK]` token**；
- **KERMIT 可以非常自然地在空格的地方插入新的字**，不需要事先知道答案长度。

例子：段落介绍 Plymouth 的历史，问题是 “What notable location was named a grade II listed building in 1998? ___ was named a grade II listed building in 1998.”

| 模型 | 答案 |
|---|---|
| GPT-2 | → “Plymouth” |
| GPT-2 + Oracle Length | → “A listed building” |
| BERT | → “plymouth” |
| BERT + Oracle Length | → “: the pool” |
| **KERMIT** | → **“the tinside pool”** |
| Correct | → “Tinside Pool” |

**SQuAD zero-shot cloze question answering**（Table 4）：

| 模型 | Exact Match | F1 |
|---|---|---|
| GPT-2 | 10.9 | 16.6 |
| GPT-2 + Oracle Length | 12.2 | 18.2 |
| BERT | 12.3 | 18.9 |
| BERT + Oracle Length | 16.2 | 23.1 |
| **KERMIT** | **20.9** | **30.3** |

**KERMIT 的表现赢过 GPT-2 和 BERT。** 这里是 **zero-shot**：这些模型在训练时都没有看过任何完形填空式 QA 的题目。

![Multilingual KERMIT](slides/slide_39.webp)

后面 KERMIT 又有一个新版本 **Multilingual KERMIT**（Multilingual KERMIT: It's Not Easy Being Generative, Chan et al., Perception as Generative Reasoning Workshop @NeurIPS 2019）。

- 它把**各种语言对的翻译资料全部放在同一个模型上**训练；
- KERMIT 可以用 **N 路平行资料、双语资料或单语资料**训练；
- 推理时，KERMIT 可以生成某一个目标语言的翻译，或者**同时平行生成最多 $N-1$ 种语言**。

讲者说大家有兴趣可以去看这篇论文。

---

## 10. 插入 + 删除：Levenshtein Transformer

![Levenshtein Transformer 架构：删除、插入占位符、填入 token](slides/slide_40.webp)

论文：**Levenshtein Transformer**（Gu et al., NeurIPS 2019，arXiv:1905.11006）。现在要把**插入加上删除**操作。

**推理时的步骤**：有一句中文「貓坐在墊子上」，要翻成英文。encoder 编码完句子后，decoder 分成三个部分：

1. **删除（Decoder + delete classifier）**：把一句翻译到一半、还不完整的句子（例如 `<s> cat sit mat </s>`）丢进 decoder，再经过 delete classifier，预测**每一个字要不要被删掉**（输出 $in [0, 1]$，✓ 保留、✗ 删除）。例子中 “sit” 被删掉，句子变成 `<s> cat mat </s>`。
2. **插入占位符（Decoder + insert classifier）**：把删除后的句子丢进 decoder，经过 insert classifier，预测**每两个字之间要插入多少个字**（输出 $in [0, 255]$）。例如某处要插入 1 个字就放 1 个 **placeholder `[PLH]`**，某处要插入 3 个字就放 3 个 placeholder，得到 `<s> [PLH] cat [PLH] [PLH] [PLH] mat </s>`。
3. **填入 token（Decoder + token classifier）**：把已经插入 placeholder 的句子丢进 decoder，经过 token classifier，预测**每一个 placeholder 要替换成什么字**（输出 $in [0, V]$），得到 `<s> a cat sat on the mat </s>`。

**怎么训练？用模仿学习（Imitation Learning）。**

![从专家学习：Levenshtein 距离算法](slides/slide_41.webp)

做模仿学习需要一个模仿的对象，也就是**专家（expert）**。这里的专家就是 **Levenshtein 距离算法**（大家在作业一玩 Kaggle 时应该用过），它计算两个句子之间的**编辑距离**。

~~~python
>>> import Levenshtein
>>> Levenshtein.distance("ABCEFGHJJ", "ABCDEFGHI")
3
>>> Levenshtein.editops("ABCEFGHJJ", "ABCDEFGHI")
[('insert', 3, 3), ('delete', 7, 8), ('replace', 8, 8)]
~~~

- 这两个序列之间的编辑距离是 **3**；
- 也可以让算法直接算出**怎么把第一个序列编辑成第二个序列**：在第 3 个位置插入，在第 7 个位置删除，在第 8 个位置替换；
- 这篇论文把 **replace 拆解成 delete + insert**，这样比较好处理。

![模仿学习：构造删除、插入与填词的训练样本](slides/slide_42.webp)

**怎么训练？**

首先在资料集里制造两类句子：

- **需要被删除的句子 $y_{del}$**：只有一个完整的句子时，**插入一些错的字**，它就变成需要被删除的句子；
- **需要被插入的句子 $y_{ins}$**：有一句完整的句子时，**删掉一些字**，它就变成需要被插入的句子。

然后：

1. **删除分类器**：例如 $y_{del}$ = `<s> This is is a pen . </s>`，“is” 重复了，所以需要删除。把这句话和原本的正确答案 “This is a pen .” 丢进 Levenshtein 算法，算法会输出哪个字需要被删除，得到标签 `0 0 1 0 0 0 0 0`，交给 **delete classifier** 学习。
2. **插入分类器**：例如 $y_{ins}$ = `<s> This pen . </s>`，算法看了正确答案之后告诉你这里要插入两个字，得到标签 `0 2 0 0`，交给 **insert classifier** 学习。
3. **token 分类器**：把这句话插入 placeholder，得到 $y'_{ins}$ = `<s> This [PLH] [PLH] pen . </s>`，看这些 placeholder 原本对应什么字，得到 `- - is a - - -`，交给 **token classifier** 学习。

![Levenshtein Transformer 解码例子](slides/slide_43.webp)

**解码时的情况**（英文翻日文）：

**(a)** 源句 “The __too __high __rotation __speed __produces __the __reverse __deformation .”，目标「しかし，回転速度が大きすぎると，逆向きの変形が生じる。」

- 第一个时间点句子是空的，所以没有东西要删除（nothing to delete）；
- 第一步一口气插入很多字，但因为是一口气生成的，有一些错误，**「回転」重复了**；
- 第二步把其中一个「回転」删掉（delete），插入时又加了新的字，例如「速度」中的「速」；
- 第三步：nothing to delete，继续插入，补上「度」等字，然后 nothing to delete, nothing to insert，**Terminate**。

**短短三步就解码出一句完整的话。**

**(b)** 源句 “__Some __possible __structures __and __circuits __were __proposed __and __verified .”，目标「いくつかの可能な構造と回路を提案し検証した。」

- 第一步 nothing to delete，插入，但「回路」重复了；
- 第二步删掉重复的「回路」，再插入「いくつかの」「と」等字；
- 然后 nothing to delete, nothing to insert，Terminate。

![Levenshtein Transformer 结果](slides/slide_44.webp)

| 数据集 | 指标 | Transformer greedy | Transformer beam4 | LevT oracle | LevT teacher |
|---|---|---|---|---|---|
| Ro-En | BLEU | 31.67 | 32.30 | **33.02** | – |
| En-De | BLEU | 26.02 | 26.56 | 24.43 | **26.67** |
| En-Ja | BLEU | 42.86 | **43.68** | 42.36 | 43.17 |
| Gigaword | ROUGE-1 | 34.91 | 35.19 | 35.57 | **36.08** |
| Gigaword | ROUGE-2 | 17.05 | 17.58 | 17.11 | **18.33** |
| Gigaword | ROUGE-L | 32.66 | 32.98 | 33.55 | **33.81** |
| Ro-En | 延迟 (ms) / $I_{\text{DEC}}$ | 326 / 27.1 | 349 / 27.1 | **97 / 2.19** | – |
| En-De | 延迟 (ms) / $I_{\text{DEC}}$ | 343 / 28.1 | 369 / 28.1 | 126 / 2.88 | **92 / 2.05** |
| En-Ja | 延迟 (ms) / $I_{\text{DEC}}$ | 261 / 22.6 | 306 / 22.6 | 112 / 2.61 | **106 / 1.97** |
| Gigaword | 延迟 (ms) / $I_{\text{DEC}}$ | 116 / 10.1 | 149 / 10.1 | 98 / 2.32 | **84 / 1.73** |

讲者的解读：

- 用自回归 Transformer，表现如表中所示；用 **Levenshtein Transformer，表现并没有差非常多**；
- 如果 Levenshtein Transformer **加上知识蒸馏**（用自回归 teacher 的输出训练，即 teacher 列），**表现可以超过 Transformer**；
- 看解码速度：一般的自回归模型要约 **300 毫秒**才能解码出句子，而 Levenshtein Transformer 只需要 **100 毫秒附近**；
- 它需要的解码步数**大约只要 2 点多个 step** 就可以解码出整句话，所以**还蛮有效率的**。

---

## 11. 基于 CTC：CTC 与 Imputer

![CTC 也是一种非自回归模型](slides/slide_45.webp)

最后讲**基于 CTC 的方法**。**CTC（Connectionist Temporal Classification）**大家在之前的语音辨识课都学过（Graves et al., ICML 2006）：

- encoder 可以直接输出，对**每一个 frame 输出一个 token**，token 中可以包含 **blank token**（图中用 `_` 表示）；
- 最后把 blank token 拿掉，再把**重复的字合并成一个字**，就得到输出句子。图中输出 `_ 你 _ _ 好 好 _ _ _ 棒 棒 _ _`，整理后得到「你好棒」。

要点：

- **CTC 也是一种非自回归模型**（用于语音辨识）；
- **语音资料没有严重的多模态问题（speech data doesn't have serious multi-modality problem!）**。

讲者解释：CTC 通常用在语音辨识上比较多。**语音辨识平常比较少看到有人讨论非自回归模型，因为 CTC 本身就已经是个不错的非自回归模型。** 而且对语音辨识来说，做非自回归时**不会遇到很严重的多模态问题**：同一段语音对应的输出文字通常只有一个正确答案，不会有各种可能的说法，所以比较不会遇到多模态问题。

![CTC 的两个缺点](slides/slide_46.webp)

**CTC 的缺点（shortcoming）：**

1. **输给 LAS（Falls behind LAS）**：虽然表现其实还不错，但还是会输给 seq2seq 的 **LAS（Listen, Attend and Spell）** 模型；
2. **不能被精炼（Can't be refined）**：CTC 虽然是非自回归模型，但**没办法做 refinement**。因为输入是语音而不是文字，输出的文字不能再拿来当作下一个时间点的输入去做精炼，**它只能解码一次**。

![CTC 输出错字后无法修正](slides/slide_47.webp)

例如 CTC 输出 `_ 你 _ _ 好 好 _ _ _ 棒 棒 _ _ 棒`，最后多了一个错误的「棒」（红色）。**如果输出了一个错字，这个错字没有机会被修正**：它不能因为看到旁边已经生成了「棒」，才发现这个字生成错了，然后把它删掉——**没有这种机制**。

![Imputer t=0：CTC 加上 Mask-Predict](slides/slide_48.webp)

为了改良这些问题，出现了一个新模型 **Imputer**（Imputer: Sequence Modelling via Imputation and Dynamic Programming, Chan et al., arXiv 2020，arXiv:2002.08926）。

**Imputer 的概念就是 CTC + Mask-Predict。** 这是一篇非常新的论文。

- 模型跟 CTC 很像，但在输入的地方**同时把 token 序列也加进来**；
- $t=0$ 时，token 序列（partial sentence）**全部都是 `[M]`（mask）token**，就像 Mask-Predict 一开始全部放 mask token 一样；
- 语音特征（speech features from conv layers）与 partial sentence 一起进入 Encoder；
- 第一个时间步会把一些位置换成真正的字，**也可以直接输出 blank token `_`**。

**blank token 和 mask token 不一样**：mask token 最后都会被换掉，而 blank token 是 CTC 用的、之后要被去掉的东西。

![Imputer t=1：把上一轮输出与语音一起输入](slides/slide_49.webp)

- $t=1$ 时，把刚刚输出的那句话（例如 `_ _ _ 你 你 _ 好 _ _ _ 棒 _ _`）**和语音讯号同时丢进 encoder**；
- 这时又会把一些 `[M]` token 换掉，最后得到更好的语音识别结果，例如 `_ _ _ _ 你 你 _ 好 _ _ _ 棒 _ _`。

![Imputer 的 Block Decoding](slides/slide_50.webp)

**Block Decoding 技巧**：

- 把输入的特征划分成若干 **block**，例如 **Decode Block Size = 3**，把输入特征每三个分成一块；
- **每次从一个 block 中挑一个位置来预测（pick one position in a block to predict each time）**，也就是每个时间点都限制模型**至少要把其中一个 token 换成真正的字（或 blank）**；
- 因此 **最大迭代次数 = block size（max iteration = block size）**。block size 为 3 时，模型在三步之内一定可以解码完整个句子：第一次确定一个位置，第二次再确定一个，第三次就可以全部确定完。

![Imputer 解码例子：HAVE TO LIVE WITH MYSELF](slides/slide_51.webp)

例子中 block size 是 **8**，每个 block 有 8 个特征位置，这些位置原本对应的都是 mask token（`∅`）。每一行 $b$ 表示一步：

| $b$ | 这一步之后出现的 token |
|---|---|
| 0 | 全部为 mask |
| 1 | HAVE、Y、L |
| 2 | HAVE、TO、L、IVE、Y、L |
| 3 | HAVE、TO、L、IVE、M、Y、SE、L、F |
| 4 | HAVE、TO、L、IVE、M、Y、SE、L、F（mask 更少） |
| 5 | HAVE、TO、L、IVE、M、Y、SE、L、F，其余为 blank 或 mask |
| 6 | HAVE、TO、L、IVE、WITH、M、Y、SE、L、F |
| 7 | HAVE、TO、L、IVE、WITH、M、Y、SE、L、F |
| 8 | HAVE、TO、L、IVE、WITH、M、Y、SE、L、F |

每个时间步都会挑一些位置换成真正的 token，也可以换成 blank token；到最后一步，所有位置都已经变成真正的 token 或 blank，没有 mask token，整理后得到 “HAVE TO LIVE WITH MYSELF”。

![Imputer 在 Wall Street Journal 上的结果](slides/slide_52.webp)

**Wall Street Journal 字符错误率（CER）与词错误率（WER）**：

| 模型 | CER | WER | 迭代次数 |
|---|---|---|---|
| seq2seq：Bahdanau et al. (2016a) | 6.4 | 18.6 | $n$ |
| seq2seq：Bahdanau et al. (2016b) | 5.9 | 18.0 | $n$ |
| seq2seq：Chorowski & Jaitly (2017) | - | 10.6 | $n$ |
| seq2seq：Zhang et al. (2017) | - | 10.5 | $n$ |
| seq2seq：Chan et al. (2017) | - | 9.6 | $n$ |
| seq2seq：Kim et al. (2017) | 7.4 | - | $n$ |
| seq2seq：Serdyuk et al. (2018) | 6.2 | - | $n$ |
| seq2seq：Tjandra et al. (2018) | 6.1 | - | $n$ |
| seq2seq：Sabour et al. (2019) | 3.1 | 9.3 | $n$ |
| CTC：Graves & Jaitly (2014) | 8.4 | 27.3 | 1 |
| CTC：Liu et al. (2017) | - | 16.7 | 1 |
| CTC：CTC (Our Work) | 5.6 | 15.2 | 1 |
| **Imputer (IM)** | 6.2 | 16.5 | 8 |
| **Imputer (DP)** | **4.9** | **12.7** | 8 |

讲者的评价：结果还算不错。错误率可以压到比较低；**用 CTC 没办法压到那么低，但用了 Imputer 之后可以赢过 CTC**（Imputer (DP) 的 CER 4.9、WER 12.7，优于 CTC (Our Work) 的 5.6、15.2）。不过最好的 seq2seq 模型（Sabour et al., 2019：CER 3.1、WER 9.3）仍然更低。

---

## 12. 把 CTC / Imputer 用到文本生成

![把 CTC 与 Imputer 应用到文本生成](slides/slide_53.webp)

CTC 或 Imputer 能不能用在**文字生成**上？有两篇论文在做这件事：

- **End-to-End Non-Autoregressive Neural Machine Translation with Connectionist Temporal Classification**（Libovický et al., EMNLP 2018，arXiv:1811.04719）；
- **Non-Autoregressive Machine Translation with Latent Alignments**（arXiv:2004.07437）。

**CTC 做翻译**：想做翻译任务（例如中文翻英文），直接让输入句子经过 encoder 之后，做一个 **upsampling（上采样）**，把**每一个特征分裂成多个特征**。这样序列就变长了，变得有点像语音讯号。再对这个变长的序列训练 CTC，就可以用 CTC 来做翻译、生成文字。左图中 decoder 输出 $w_1 w_2 w_3  \varnothing w_4  \varnothing w_5 w_6  \varnothing  \varnothing w_7 w_8  \varnothing w_9  \varnothing$。

**Imputer 做翻译**：Imputer 原本左边要放语音讯号，现在改成放**源句子（Source Sequence）**，后面的事情都和原本一样。右图中源序列 $x$ 经过 Embedding、**Upsample**，与先验对齐 $\tilde{a}$（包含被 mask 掉的 token）的 Embedding 相加，再经过 Self-Attention 和 Softmax，得到新的对齐后验 $p_\theta(a \mid x, \tilde{a})$。

![与单步模型比较](slides/slide_54.webp)

**与单步模型比较（compared with single step models）**：

| 方法 | 迭代次数 | WMT'14 En→De | WMT'14 De→En | WMT'16 En→Ro | WMT'16 Ro→En |
|---|---|---|---|---|---|
| Iterative Refinement (Lee et al., 2018) | 1 | 13.9 | 16.7 | 24.5 | 25.7 |
| NAT with Fertility (Gu et al., 2018) | 1 | 17.7 | 21.5 | 27.3 | 29.1 |
| CTC† (Libovicky and Helcl, 2018) | 1 | 17.7 | 19.8 | 19.9 | 24.7 |
| Mask-Predict (Ghazvininejad et al., 2019) | 1 | 18.0 | 19.3 | 27.3 | 28.2 |
| SMART (Ghazvininejad et al., 2020b) | 1 | 18.6 | 23.8 | - | - |
| Auxiliary Regularization (Wang et al., 2019) | 1 | 20.7 | 24.8 | - | - |
| Bag-of-ngrams Loss (Shao et al., 2020) | 1 | 20.9 | 24.6 | 28.3 | 29.3 |
| Hint-based Training (Li et al., 2019) | 1 | 21.1 | 25.2 | - | - |
| FlowSeq (Ma et al., 2019) | 1 | 21.5 | 26.2 | 29.3 | 30.4 |
| Bigram CRF (Sun et al., 2019) | 1 | 23.4 | 27.2 | - | - |
| AXE CMLM (Ghazvininejad et al., 2020a) | 1 | 23.5 | 27.9 | 30.8 | 31.5 |
| **Our Work：CTC†** | 1 | 25.7 | 28.1 | 32.2 | 31.6 |
| **Our Work：Imputer** | 1 | **25.8** | **28.4** | **32.3** | **31.7** |

讲者的解读：和所有**只要一步就解码出句子**的方法比较，**用 CTC 做翻译的表现可以赢过之前所有的模型，Imputer 又可以再更好一点**。

![与多步精炼模型比较](slides/slide_55.webp)

**与多步精炼模型比较（compared with multiple refine steps models）**：

| 方法 | 迭代次数 | WMT'14 En→De | WMT'14 De→En | WMT'16 En→Ro | WMT'16 Ro→En |
|---|---|---|---|---|---|
| Autoregressive：Base Transformer | $n$ | 27.8 | 31.2 | 34.3 | 34.0 |
| Insertion Transformer (Stern et al., 2019) | $\approx \log_2 n$ | 27.4 | - | - | - |
| KERMIT (Chan et al., 2019b) | $\approx \log_2 n$ | 27.8 | 30.7 | - | - |
| Iterative Refinement (Lee et al., 2018) | 10 | 21.6 | 25.5 | 29.3 | 30.2 |
| Mask-Predict (Ghazvininejad et al., 2019) | 4 | 25.9 | 29.9 | 32.5 | 33.2 |
| Mask-Predict (Ghazvininejad et al., 2019) | 10 | 27.0 | 30.5 | 33.1 | 33.3 |
| SMART (Ghazvininejad et al., 2020b) | 4 | 27.0 | 30.9 | - | - |
| SMART (Ghazvininejad et al., 2020b) | 10 | 27.7 | **31.3** | - | - |
| **Our Work：Imputer** | 2 | 27.5 | 30.2 | 33.7 | 33.4 |
| **Our Work：Imputer** | 4 | 28.0 | 31.0 | 34.3 | 34.0 |
| **Our Work：Imputer** | 8 | **28.2** | **31.3** | **34.4** | **34.1** |

讲者的解读：再和自回归模型，以及其他需要迭代的非自回归模型比较，**Imputer 在解码迭代次数多一点的时候，已经可以赢过自回归模型，也赢过之前所有基于插入或精炼的模型**。**这个方法其实还蛮强的，而且概念也蛮简单的。**

---

## 13. 知识蒸馏在 NAT 中为什么有效

![知识蒸馏对 NAT 多模态问题的影响](slides/slide_56.webp)

最后再讨论一个问题：**知识蒸馏到底为什么有用？** 这是一篇蛮新的论文：**Understanding Knowledge Distillation in Non-autoregressive Machine Translation**（Gu et al., ICLR 2020，arXiv:1911.02727）。

**实验设计**：让一个资料集同时具有**英文翻德文、英文翻西班牙文、英文翻法文**三种翻译，全部混合在同一个资料集里，然后训练翻译模型。图中每个点是模型输出的一句话，位置表示这句话里西班牙文（Es）、德文（De）、法文（Fr）所占的比例。

- **(a) AT Baseline**：自回归模型其实也分不清每次要吐出德文、西班牙文还是法文；但**只要一开始吐出德文，整句话里所有的字都会是德文的词汇**。所以要么整句话都是德文，要么整句话都是西班牙文，要么整句话都是法文，不太会出现同一句话混有三种语言的状况。点集中在三个角上。
- **(b) NAT Baseline**：用 NAT 模型学这个资料集，会发现它**常常输出同一句话里既有德文、也有西班牙文、也有法文**的结果。点散布在三角形中间。**这就是前面讲的多模态问题**，这里只是把多模态用不同语言来呈现，更容易分析。
- **(c) NAT Random Select**：把资料集里原本一句英文对应的德文、西班牙文、法文三个翻译**随机丢掉其中两个**，多模态问题会减轻一些，但中间仍有不少混合点。
- **(d) NAT Distill**：更有效的是**直接让 NAT 模型去学自回归模型的输出，也就是做蒸馏**。混合的状况减轻得更多，点重新聚集到三个角附近。

**所以知识蒸馏的效果在这个实验里得到了很好的呈现：它让训练目标变得更确定、更接近单一模式。**

![不同大小教师模型对各种 NAT 的影响](slides/slide_57.webp)

后面还做了一个分析：**在不同的 teacher 模型大小之下**（tiny、small、base、big，以及 real 即真实资料），让 NAT 模型去学不同 teacher 模型的输出。红色虚线是自回归 Transformer 本身的表现。

| 学生模型 | 图中标注的最佳蒸馏结果 | 对应教师大小 | real（不蒸馏） |
|---|---|---|---|
| Vanilla NAT (Gu et al., 2018) | 20.28 | small | 11.40 |
| FlowSeq (Ma et al., 2019) | 24.13 | base | 18.55 |
| iNAT (Lee et al., 2018) | 25.69 | base | 20.93 |
| InsT (Stern et al., 2019) | 25.69 | base | 20.93 |
| MaskT (Ghazvininejad et al., 2019) | 26.42 | big | 23.52 |
| LevT (Gu et al., 2019) | 27.43 | big | 25.18 |
| LevT-big | 27.82 | big | 26.47 |

- **不管跟哪一个 teacher 学，都会赢过不做蒸馏、直接用真实资料训练的结果**（real 处的点最低）。
- 对**最开始那篇 NAT（Vanilla NAT）**：跟 **small** teacher 学效果最好。
- 对 **FlowSeq、iNAT（Iterative Refinement）、InsT（Insertion Transformer）**：跟 **base** teacher 学比较好。
- 对 **MaskT（Mask-Predict）** 和 **LevT（Levenshtein Transformer）**：跟 **big** teacher 学比较好。

**所以每个模型都有适合它的 teacher 模型大小。** 另外可以发现，**Levenshtein Transformer 的表现已经和它的教师（自回归）模型差不多了**。

---

## 14. 参考文献与讲者点评

![参考文献一：Vanilla NAT 与知识蒸馏](slides/slide_58.webp)

1. **Vanilla NAT**（Gu et al., 2018）：Non-Autoregressive Neural Machine Translation, ICLR 2018
2. **Levenshtein Transformer**（LevT, Gu et al., 2019）：Levenshtein Transformer, NeurIPS 2019
3. **Knowledge Distillation in NAT**（Zhou et al., 2019）：Understanding Knowledge Distillation in Non-autoregressive Machine Translation, ICLR 2020

讲者点评：这里的几篇论文，包括第一篇 NAT 和最后一篇分析，都是 **Facebook AI Research 的 Jiatao Gu** 做的。

![参考文献二：插入、KERMIT、Imputer、潜在对齐](slides/slide_59.webp)

4. **Insertion Transformer (InsT, Stern et al., 2019)**：Insertion Transformer: Flexible Sequence Generation via Insertion Operations, ICML 2019
5. **KERMIT (Chan et al., 2019)**：KERMIT: Generative Insertion-Based Modeling for Sequences, Preprint
6. **Multilingual KERMIT (Chan et al., 2019)**：Multilingual KERMIT: It's Not Easy Being Generative, PGR@NeurIPS 2019
7. **Imputer (Chan et al., 2020)**：Imputer: Sequence Modelling via Imputation and Dynamic Programming, Preprint
8. **NAT with Latent Alignments (Saharia et al., 2020)**：Non-Autoregressive Machine Translation with Latent Alignments, Preprint

讲者点评：今天讲的 Insertion Transformer、KERMIT 等都是 **William Chan**（Google Brain）做的，他是 **Listen, Attend, Spell** 的第一作者，最近也在做非自回归相关的研究。

![参考文献三：迭代精炼、Mask-Predict、CTC](slides/slide_60.webp)

9. **NAT with Iterative Refinement (Lee et al., 2018)**：Deterministic Non-Autoregressive Neural Sequence Modeling by Iterative Refinement, EMNLP 2018
10. **MaskPredict (Ghazvininejad et al., 2019)**：Mask-Predict: Parallel Decoding of Conditional Masked Language Models, EMNLP 2019
11. **CTC (Graves et al., 2006)**：Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks, ICML 2006
12. **NAT with CTC (Libovický et al., 2018)**：End-to-End Non-Autoregressive Neural Machine Translation with Connectionist Temporal Classification, EMNLP 2018

讲者最后说今天就讲完了，并询问大家有没有问题；视频中没有记录具体的提问与回答。

---

## 15. 核心直觉与工程经验

1. **NAT 的动机是速度，代价是输出之间失去依赖。** 自回归解码时间与输出长度成正比；Transformer 只让编码平行化，解码仍然是串行的。NAT 想一次吐出整句，但因此丢掉了「看到前面输出再决定后面输出」的能力。

2. **多模态问题是 NAT 的核心敌人。** 同一个输入对应多种合理输出时，各位置独立预测会把不同模式「混搭」，产生「你囉」「哈好」这类错误组合。图像上的对应现象是 L2 回归得到模糊的平均图。根源有两个：**输出之间没有依赖**、**模型内部没有决定生成方向的随机/潜在机制**。

3. **文字上 GAN 不成熟，所以 NAT 的改良都围绕「让目标更确定」或「让输出之间重新产生依赖」。**
   - 让目标更确定：**序列级知识蒸馏**，用 AT 教师的输出替换训练目标，去掉多种翻译可能；
   - 提供生成方向的潜变量：**fertility**，事先规划每个源词对应几个目标词；
   - 重新引入依赖：**迭代精炼**（把上一轮输出喂回去）、**插入/删除**（根据已有的部分句子决定下一步）、**Imputer**（把部分输出和输入一起再编码）。

4. **长度预测是 NAT 的隐藏难点。** Vanilla NAT 用 fertility 之和决定长度；Mask-Predict 用 encoder 预测长度并固定；Insertion Transformer 和 LevT 不需要预先定长度，可以自由增长，这也是插入类方法的优势。

5. **fertility 的监督来自外部对齐，但外部对齐的目标和最终翻译品质不一致**，所以要在模型收敛后用 REINFORCE 微调 fertility 分类器。消融实验显示：什么都不加时 BLEU 约 2，加 fertility 到 18.87，加蒸馏后到 25.20，再微调到 26.52。

6. **自回归模型给已生成句子打分只需一次前向。** 用 teacher forcing + causal mask，一次就能得到每个位置的条件概率，乘起来就是整句概率。这让 NPD「生成多个候选 + AT 重打分」在速度上仍然划算，但候选越多越慢（$s=10$ 为 7.68×，$s=100$ 为 2.36×）。

7. **迭代精炼是速度与品质的折中。** iNAT 效果一般；Mask-Predict/CMLM 借助 BERT 式双向建模，10 次迭代就接近自回归 Transformer。Mask-Predict 的关键技巧是**每轮只重新 mask 置信度最低的若干 token**，并且 mask 数量**线性递减**。

8. **插入顺序决定并行效率。** Insertion Transformer 的 Balanced Binary Tree Policy 给 slot 中间的词更大的损失权重，鼓励模型先生成中间词，使并行解码步数接近 $\lfloor\log_2 n\rfloor+1$；Uniform Policy 的生成顺序更乱，需要更多步。

9. **插入类模型无法修改已插入的错字**，所以 LevT 加入删除操作，并用 Levenshtein 距离算法作为「专家」，通过模仿学习构造删除、插入数量、填词三类监督；replace 被拆成 delete + insert。LevT 平均只需约 2 步解码，延迟约 100 ms，蒸馏后品质可超过自回归 Transformer。

10. **多任务预训练 + 单任务微调可以超过单任务训练。** KERMIT 同时学 $P(y\mid x)$、$P(x\mid y)$、$P(x,y)$、$P(x)$、$P(y)$，中间阶段分数下降，但最后做单向 fine-tune 后达到 28.7/31.4，超过只训练单向的 27.8/30.7。KERMIT 还能像 BERT 一样做 GLUE（79.8 vs 80.5），并在不知道答案长度的 zero-shot Cloze QA 上优于 GPT-2 和 BERT。

11. **CTC 本身就是语音上的 NAT，但只能解码一次。** 语音的多模态问题不严重，所以 CTC 够用；缺点是落后 LAS、无法精炼。Imputer 把 CTC 与 Mask-Predict 结合，让部分输出可以反复输入；Block Decoding 通过限制每块每步至少确定一个位置，把最大迭代次数限制为 block size。

12. **把文本序列上采样变长，就能把 CTC/Imputer 迁移到翻译。** 单步时 CTC 和 Imputer 已经超过之前所有单步 NAT；Imputer 迭代 4~8 次后超过自回归 Base Transformer 和之前的插入/精炼模型。

13. **蒸馏有效的原因可以用「语言混合」实验直观看到。** 多语混合资料中，AT 输出整句保持同一语言，NAT 输出常常混语言；随机删掉多余翻译只能部分缓解，蒸馏缓解得更多。

14. **教师模型不是越大越好。** 任何蒸馏都优于用真实资料训练，但最佳教师大小因学生而异：Vanilla NAT 适合 small，FlowSeq/iNAT/InsT 适合 base，Mask-Predict/LevT 适合 big。能力较弱的 NAT 可能学不动太强教师的输出。

15. **评估 NAT 时要同时看品质和速度。** 论文表格通常同时报告 BLEU、延迟、加速比或迭代次数；NPD、迭代精炼都会用速度换品质，比较时必须在相近的解码预算下进行。

---

## 16. 公式与数字核对 / 口播勘误

1. **自回归与非自回归的概率分解**：自回归 $p(Y\mid X)=\prod_t p(y_t\mid y_{<t},X)$；非自回归 $p(Y\mid X)=\prod_t p(y_t\mid X)$。投影片第 5、6 页公式与此一致。
2. **图像例子比例**：投影片标注 70% 与 30%；口播「70%」「30%」一致。文字例子「哈囉 / 你好」各 50%，与投影片一致。
3. **fertility 例子**：投影片为 2, 1, 2, 1，对应 “Hello Hello , world world !”；NPD 页采样的 fertility 为 (3, 0, 2, 1)、(1, 2, 2, 1)、(2, 1, 2, 1)。fertility 分类范围 0~50。
4. **Vanilla NAT 结果表**：NAT 在 IWSLT16 En→De 上 25.20、39 ms、15.6×；NAT (+FT + NPD $s=100$) 在 WMT16 Ro→En 上 31.44；AT $b=4$ 的加速比为 1.00×。口播「加速到 15.6 倍」与表格一致。
5. **消融表**：无蒸馏、无 fertility 的第一行 BLEU 为「≈ 2」；uniform 16.51；fertility 18.87；蒸馏 + fertility + PosAtt 为 25.20；全部加上为 26.52。口播「25.2」「26 点多」与表格一致。口播在讲 uniform 加蒸馏时提到进步到 25.2，但表格中 uniform + 蒸馏为 20.72/21.12，25.20 对应的是**蒸馏 + fertility + PosAtt**，此处以表格为准。
6. **iNAT 损失**按投影片第 27 页抄录：混合系数 $\alpha_l$ 与 $1-\alpha_l$ 分别对应上一轮输出与加噪目标两种输入。
7. **Mask-Predict 结果**：Base CMLM 10 次迭代 WMT'14 EN-DE 为 27.03，Base Transformer 原文 27.30、作者实现 27.74。口播「快要接近自回归的 Transformer」与此一致。
8. **Insertion Transformer 策略公式**：均匀策略分母为 $j_l-i_l+1$；二叉树策略权重为对 $-d_l(i)/\tau$ 做 softmax。并行步数为 $\lfloor\log_2 n\rfloor+1$。
9. **Insertion Transformer 比较表**：Parallel + Binary Tree 为 27.41，AT Transformer 为 27.3。口播「这边是 27.4，然后这边是 27.3」与表格一致。
10. **KERMIT 结果**：单向 27.8 / 30.7；双向 27.2 / 27.6；联合 25.6 / 27.4；加边缘 25.8 / 28.6；单向 fine-tune 28.7 / 31.4。GLUE 总分 KERMIT 79.8、BERT 80.5、GPT 72.8。Zero-shot ClozeQA：KERMIT EM 20.9 / F1 30.3。
11. **Levenshtein 例子**：distance("ABCEFGHJJ", "ABCDEFGHI") = 3；编辑操作为 insert(3,3)、delete(7,8)、replace(8,8)。删除样本标签 0 0 1 0 0 0 0 0，插入样本标签 0 2 0 0。
12. **LevT 速度**：口播「自回归约 300 毫秒」「LevT 100 毫秒附近」「2 点多个 step」。表格中 Transformer greedy 延迟 326/343/261 ms，LevT 为 97/126/112/98 ms（teacher 列 92/106/84 ms），平均解码迭代 1.73~2.88，与口播一致。
13. **Imputer 语音结果**：Imputer (DP) CER 4.9 / WER 12.7，CTC (Our Work) 5.6 / 15.2。
14. **文本生成结果**：单步 CTC† 25.7 / 28.1 / 32.2 / 31.6，Imputer 25.8 / 28.4 / 32.3 / 31.7；Imputer 8 次迭代 28.2 / 31.3 / 34.4 / 34.1，Base Transformer 27.8 / 31.2 / 34.3 / 34.0。
15. **教师大小分析**：图中标注 Vanilla NAT small 20.28、FlowSeq base 24.13、iNAT base 25.69、InsT base 25.69、MaskT big 26.42、LevT big 27.43、LevT-big 27.82。口播说 iterative refinement 跟中等大小的 teacher 学比较好、MaskT 跟大 teacher 学比较好，与图中 base、big 的标注一致。
16. **文献年份**：演进图中 “E2E NAT w/ CTC, Jindrich Libovick et al., EMNLP'20” 的年份与参考文献页的 EMNLP 2018 不一致，按参考文献页应为 **EMNLP 2018**。作者名投影片写作 “Libovick”，规范拼写为 **Libovický**。
17. **Latent Alignments 作者**：投影片第 69 页把 “Non-Autoregressive Machine Translation with Latent Alignments” 标为 Chan et al., arXiv 2020，而参考文献页标为 Saharia et al., 2020；两者是投影片内部的标注差异，笔记保留各自原样。
18. **参考文献页第 3 条**写作 “Knowledge Distillation in NAT (Zhou et al., 2019)”，但论文标题为 *Understanding Knowledge Distillation in Non-autoregressive Machine Translation*，正文分析部分引用的是 Gu et al., ICLR 2020（arXiv:1911.02727），作者标注以正文引用页为准。
