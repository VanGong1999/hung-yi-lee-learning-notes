# 李宏毅《DLHLP 2020》第 04 讲：Speech Recognition (3/7) - CTC, RNN-T and more

- 视频：https://www.youtube.com/watch?v=CGuLuBaLIeI
- 时长：41:22
- 讲者：李宏毅（Hung-yi Lee）
- 课程投影片：ASR (v12).pdf（视频简介中给出）
- 本讲主题：**在线（online / streaming）语音识别模型**。上一讲的 LAS（Listen, Attend, Spell）必须听完整句话才能输出第一个 token，而用户期待的是边说边出字。这一讲依次介绍：**CTC**（只有 Encoder + 线性分类器）、**RNA**（Recurrent Neural Aligner，CTC 与 RNN-T 之间的过渡）、**RNN-T**（RNN Transducer，一个输入可以输出多个 token）、**Neural Transducer**（一次输入一个 window 的 RNN-T）和 **MoChA**（Monotonic Chunkwise Attention，window 可以自由移动的 Neural Transducer）。

![本讲要介绍的模型列表，红框标出 CTC](slides/01_models_ctc.webp)

老师开场说：接下来要讲 **CTC** 这个模型。CTC 起源很早，是 **Graves 等人在 2006 年的 ICML** 提出的；那篇论文已经把 CTC 用在一个比较小的语音识别任务上，但**很长一段时间大家并没有经常把 CTC 拿出来用**。CTC 确实有一些比较大的问题，后面会看到问题在哪里。

本讲模型列表（投影片 “Models to be introduced”）：

- Listen, Attend, and Spell (LAS) [Chorowski et al., NIPS’15]
- **Connectionist Temporal Classification (CTC)** [Graves et al., ICML’06]
- **RNN Transducer (RNN-T)** [Graves, ICML workshop’12]
- **Neural Transducer** [Jaitly et al., NIPS’16]
- **Monotonic Chunkwise Attention (MoChA)** [Chiu et al., ICLR’18]

---

## 1. CTC：只有 Encoder 的在线识别模型

### 1.1 CTC 可以说是“只有 Encoder”

![CTC 的 Encoder：在线识别要选单向 RNN](slides/02_ctc_encoder.webp)

**CTC 可以说是只有 Encoder。** 输入是声学特征 $x^1, x^2, x^3, x^4, \dots$，Encoder 输出高层表示 $h^1, h^2, h^3, h^4$。

在选 Encoder 的时候，要选**可以做 online 语音识别的 Encoder**，例如 **unidirectional RNN（单方向的 RNN）**。

- 如果选**双方向的 RNN** 作为 Encoder 的架构，就必须**把整个句子都看完**，才能够计算出 $h^1$ 到 $h^T$，这样就做不到 online。
- 如果只选**单方向的 RNN**，就可以看到 $x^1$ 产生 $h^1$，看到 $x^2$ 产生 $h^2$，看到 $x^3$ 产生 $h^3$，以此类推，**这样就有机会做 online 的语音识别**。

投影片左下角写着：

> For on-line streaming speech recognition, use uni-directional RNN

### 1.2 每个 $h$ 接一个线性分类器

![CTC：把 h 丢进线性分类器，得到 token 分布](slides/03_ctc_classifier.webp)

CTC 只需要 Encoder。把这些 $h$ 算出来以后，接下来把每个 $h$ 丢到一个 **linear classifier（线性分类器）** 里面，决定现在这个 $h$ **属于哪一个 token**。

这个分类器就是大家熟悉的线性分类器：把 $h^i$ 乘上一个变换矩阵 $W$，再做 softmax，得到**在所有 token 上的分布（distribution over all tokens）**：

$$
p(\cdot \mid h^i) = \mathrm{Softmax}(W h^i)
$$

投影片左侧画出了这个分布：一条竖着的概率条，长度标注为 **vocabulary size $V$**。

**CTC 可以做 online**：输入 $x^1$ 产生 $h^1$，就可以通过这个分类器产生第一个输出结果；接下来 $x^2$ 进来产生 $h^2$，就可以产生第二个输出结果；$x^3$ 进来产生 $h^3$，产生第三个输出结果，以此类推。

![CTC 的每个时间步都有一个分类器输出](slides/04_ctc_outputs.webp)

### 1.3 为什么需要 Blank token $\phi$

老师说，这里你可能会觉得有点怪怪的。之前讲过，输入 $x^1$ 到 $x^T$ 中的每个 $x$ 都是一个 **acoustic feature（声学特征）**，它所代表的声音信号**非常非常短，只代表 10 ms 那么短的声音信号**。所以这一小段声学特征里面**通常没什么信息**，很难判断它是哪一个 token。

怎么办呢？**CTC 的设计加入了一个特别的 token**，投影片上用符号 **$\phi$** 表示，叫做 **blank（空白）**，代表“没有东西”。

![CTC 加入 blank token，输出维度变成 V+1](slides/05_ctc_blank.webp)

- 于是输出的 token 数目**不再是 $V$，而是 $V+1$**：原来的 token 之外，再多加一个 $\phi$ 作为额外的 token。
- $\phi$ 在这里可以想成：**“我不知道该输出什么”**。看到一个 feature，一下子没办法决定它是什么，没关系，先输出“我不知道它是什么”；接下来也许看到下一个声学特征的时候能够决定了，再把 token 输出出来。
- 所以做 CTC 时，输入若干声学特征，会输出同样多个 token，**但里面包含 $\phi$**。

**关于 down sampling（下采样）**：老师补充，有时候 Encoder 会做下采样。输入有 $x^1$ 到 $x^4$，可能只得到 $h^1, h^2$；如果有 1000 个声学特征，输出个数就是 1000 除以下采样倍率，下采样 8 倍就是 $1000/8$。**这里先无视这个问题，假设没有做下采样**：输入 $T$ 个声学特征，也就输出 $T$ 个 token，这些 token 里面有一些是 $\phi$。

### 1.4 CTC 的后处理：合并重复 token，删除 $\phi$

语音识别最终的结果里不应该有 $\phi$，所以怎么办呢？**CTC 会对输出的这 $T$ 个 token 做一下后处理**：

1. **把重复（duplicate）的 token 合并（merge）起来**；
2. **看到 $\phi$ 就把它丢掉**。

![CTC 折叠规则的四个例子](slides/06_ctc_collapse_rules.webp)

投影片上的规则原文：

> Input T acoustic features, output T tokens (ignoring down sampling)
>
> Output tokens including $\phi$, merging duplicate tokens, removing $\phi$

老师解释：CTC 的输出是这样的——**每个声学特征都要硬是输出一个 token**，不管机器觉得那个声学特征听不听得到东西，反正都要输出一个东西。所以输出来的结果可能有一大堆 $\phi$、一大堆重复的字母。

投影片上的四个例子：

| CTC 原始输出 | 折叠后的结果 | 说明 |
|---|---|---|
| $\phi\ \phi\ d\ d\ \phi\ e\ \phi\ e\ \phi\ p\ p$ | **d e e p** | $d d$ 合并成一个 $d$，$p p$ 合并成一个 $p$；两个 $e$ 中间隔着 $\phi$，所以**不会**合并，保留两个 $e$ |
| $\phi\ \phi\ d\ d\ \phi\ e\ e\ e\ \phi\ p\ p$ | **d e p** | 三个连续的 $e$ 合并成一个 $e$ |
| 好 好 棒 棒 棒 棒 棒 | **好 棒** | 中文识别时，输出集合是所有中文字再加上 $\phi$ |
| 好 $\phi$ 棒 $\phi$ 棒 $\phi\ \phi$ 棒 | **好 棒 棒** | 去掉 $\phi$ 后，后面两个“棒”中间原本隔着 $\phi$，所以是两个“棒” |

**关键点：只有相邻且中间没有 $\phi$ 隔开的重复 token 才会被合并。** 如果两个相同的字母中间隔了 $\phi$，就代表要产生两个字。这一点是后面理解 CTC “结巴”问题的关键。

---

## 2. CTC 的训练：对齐（Alignment）问题

### 2.1 训练时不知道每个时间步的正确答案

![CTC 训练：标注只有“好棒”，不知道每个分类器的正确输出](slides/07_ctc_training_targets.webp)

知道了 CTC 输出以后怎么把它变成人可以读懂的文字，那么**训练的时候要怎么训练呢？**

- CTC 的每一个输出都等于是一个 **classification（分类）** 的结果。
- 做分类器时，每一个输入都要给一个正确的输出，也就是一个目标（投影片上每个分类器上方画了目标分布，并用 **cross-entropy** 标注）。
- 所以 CTC 也需要：输入四个东西，要吐出四个东西，**吐出来的这四个东西分别应该是什么，必须告诉模型**。必须告诉机器每一个时间步正确的输出是什么，才能像一般的分类一样去最小化 cross-entropy。

**但训练时会遇到问题**：训练时我们**并不知道每一个输入的声学特征对应的输出是什么**。

假设知道这句声音信号，标注人员帮你标注说这句声音信号是 **“好棒”**，但你还是不知道这四个线性分类器的输出分别应该是什么：

- 不知道应该把“好”放在第一个位置、“棒”放在第二个位置，还是“棒”应该放在第三个位置、第四个位置；
- 输出有时候会是 $\phi$，$\phi$ 要放在哪里？第二个是 $\phi$ 还是第四个是 $\phi$？不知道。

所以**标注人员给你的标注是不够的**：我们需要每一个输入声学特征都有一个对应的正确输出，但标注只告诉你有哪几个 token，**它的数目远小于输入声学特征的数目**。投影片左下角写着：

> much less than T, no $\phi$

### 2.2 自己制造合适的 label：对齐

怎么办呢？**自己制造合适的 label。**

现在需要 4 个 label，但本来只有两个 token（好、棒），也许就在“好”和“棒”中间插两个 $\phi$，变成 **“好 $\phi\ \phi$ 棒”**，这样就有四个 token 了。机器学到“看到这段声音信号输出 好 $\phi\ \phi$ 棒”，按照 CTC 的处理规则把 $\phi$ 拿掉，就变成“好棒”。听起来没有什么问题。

这种事情——**本来输出的正确 label 比较短、输入的声音信号比较长，把比较长的输入和比较短的 token 硬是对在一起**——叫做 **alignment（对齐）**。

### 2.3 对齐方式有很多种，CTC 全部都拿来训练

![CTC 训练：穷举所有对齐方式](slides/08_ctc_alignments.webp)

你会问：为什么要这样对齐？为什么是“好 $\phi\ \phi$ 棒”？其实**有很多种不同的对齐方式**。例如：

- $\phi$ 好 棒 $\phi$，按 CTC 规则去掉 $\phi$ 也是“好棒”；
- $\phi$ 好 $\phi$ 棒，按 CTC 规则去掉 $\phi$ 也是“好棒”。

投影片左侧是标注数据 $(x^1 x^2 x^3 x^4,\ \text{好棒})$，右侧列出了多种长度为 4 的对齐：

| 位置 | 对齐序列 | 折叠后 |
|---|---|---|
| 右列 | 好 棒 $\phi\ \phi$ | 好棒 |
| 右列 | 好 $\phi$ 棒 $\phi$ | 好棒 |
| 右列 | 好 $\phi\ \phi$ 棒 | 好棒 |
| 右列 | $\phi$ 好 棒 $\phi$ | 好棒 |
| 右列 | $\phi$ 好 $\phi$ 棒 | 好棒 |
| 右列 | $\phi\ \phi$ 好 棒 | 好棒 |
| 右列 | 好 棒 $\phi$ 棒 | 好棒 |
| 左列 | 好 好 棒 $\phi$ | 好棒 |
| 左列 | $\phi$ 好 棒 棒 | 好棒 |
| 左列 | 好 棒 棒 棒 | 好棒 |

每一种对齐方式通过 CTC 的规则以后都是“好棒”，**它们都是可能的对齐**。到底要选哪一个来训练呢？

**CTC 的想法就是：全部都拿来当作训练目标。** 投影片上用红字写着：

> All of them are used in training! (How?!)

老师说，听到这里你可能会觉得匪夷所思：穷举所有的 alignment，穷举所有重复以及插入 $\phi$ 的方式，把每一个 alignment 都当作正确的答案去训练，**实际上到底是怎么办到的？** 老师说这部分**下一次会讲**，今天先接受“实际上可以做这件事”；反正作业里面助教已经把程序写好了，你也可以自己实现 CTC。

> 补充理解（本讲未展开推导）：把一句话的概率写成所有合法对齐的概率之和
>
> $$
> P(\mathbf{y}\mid \mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{y})} P(\pi \mid \mathbf{x}), \qquad
> P(\pi \mid \mathbf{x}) = \prod_{t=1}^{T} p(\pi_t \mid h^t)
> $$
>
> 其中 $\mathbf{y}$ 是标注的 token 序列，$\pi$ 是长度为 $T$ 的对齐路径，$\mathcal{B}$ 是“合并重复并删除 $\phi$”的折叠操作，$\mathcal{B}^{-1}(\mathbf{y})$ 是所有折叠后等于 $\mathbf{y}$ 的路径。训练目标是最大化 $P(\mathbf{y}\mid\mathbf{x})$，即最小化 $-\log P(\mathbf{y}\mid\mathbf{x})$。由于路径数目随 $T$ 指数增长，CTC 用**前向—后向（forward-backward）动态规划**高效地把所有路径的概率加起来。注意第二个式子正是“每个时间步独立输出”的独立性假设。

---

## 3. CTC 效果如何？（Does CTC work?）

### 3.1 字母级别的 CTC 输出

![CTC 字母级输出示例：多数时间步输出 blank](slides/09_ctc_example_letters.webp)

CTC 看起来还可以。Graves 等人在 ICML’14 的论文里展示了 CTC 的输出大概长什么样。

- 图上有一条**浅灰色的虚线**，代表 **$\phi$（blank）的概率**；有颜色的线代表**字母的概率**。
- 输出里还包括**标点符号**，以及一个**撇号**的概率。
- 这段声音输入以后，因为每一个声学特征都要产生一个东西，所以会产生一大排输出，**但多数都是 $\phi$**。
- 识别结果依次是：H，一堆 $\phi$，I，中间还插了一个 $\phi$，S，然后是代表**空白（新的词要出现）的底线 “_”**，再一堆 $\phi$，F，$\phi$，R，I，一直下去。
- 把 $\phi$ 都拿掉，就知道它是 **“HI FRIENDS”**。

所以 CTC 用这个方法**还真的可以做语音识别**。

### 3.2 词级别的 CTC：词典外词的问题

![词级 CTC，V=7K，出现 diet/terry 拼出 dietary](slides/10_ctc_word_level.webp)

在 **INTERSPEECH’15**（Sak 等人）的论文里，有人尝试**用 word 当作单位**，让 CTC 直接产生 word。看起来也可以。

- 这里可选择的 word 不多，**vocabulary 有点小，只用了 7000 个 word（$V = 7K$）**。
- 图上每一个尖峰（peak）代表某一个 word 的概率，**灰色曲线代表 $\phi$ 的概率**。这张图上用 **“\<b\>”** 代表 $\phi$，和刚才讲的 $\phi$ 意思一样。

这句话的识别过程：

- 第一个尖峰是 **to**，旁边有个小小的蓝色代表 **due**。to 和 due 的声音有点像，机器有点分不开，不过 **to 的概率还是比较高**。
- 第二个字是 **become**。
- 然后出现 **diet**（黄色）和灰色的 **terry**。terry 是“毛圈织物、毛巾”的意思；“饮食毛巾”，不知道是什么。
- 其实这句话原本是 **dietary**，但**词典里没有这个词汇**。这就是直接拿 word 当作语音识别单位（token）的问题：**没有 dietary 这个词，就不用指望它识别出正确的词**。但它识别出来的结果居然是对的——**它用 diet 和 terry 凑出了 dietary**，这还蛮厉害的。
- 接下来识别出 **nutritional**，但其实想输出的是 **nutritionist**，因为词典里没有 nutritionist，所以输出了一个 nutritional。
- 再往后居然完全读得懂：**what classes should I take for two year program in community college**，识别出一个完全读得懂的句子，这还挺厉害的。
- 有趣的地方是：**community 这个浅蓝色的尖峰居然出现了两次**，等于是有点**结巴**：community community college。后面会讲为什么 CTC 会发生这种现象。

投影片底部写着：

> One can increase V to obtain better performance

老师说，同一篇论文里有 vocabulary 更大的情况，**vocabulary 更大就不会有这种错误了**。

### 3.3 80 小时 Wall Street Journal 上的比较

![CTC 与 Encoder-Decoder 在 80 小时 WSJ 上的 CER/WER](slides/11_ctc_results_table.webp)

CTC 到底 work 不 work？结果来自 **Bahdanau et al., ICASSP’16**，在 **80 小时**的数据上。投影片表格如下（CER：字符错误率；WER：词错误率）：

| Model | CER | WER |
|---|---|---|
| Encoder-Decoder | 6.4 | 18.6 |
| Encoder-Decoder + bigram LM | 5.3 | 11.7 |
| Encoder-Decoder + trigram LM | 4.8 | 10.8 |
| Encoder-Decoder + extended trigram LM | 3.9 | 9.3 |
| Graves and Jaitly (2014)：CTC | 9.2 | 30.1 |
| Graves and Jaitly (2014)：CTC, expected transcription loss | 8.4 | 27.3 |
| Hannun et al. (2014)：CTC | 10.0 | 35.8 |
| Hannun et al. (2014)：CTC + bigram LM | 5.7 | 14.1 |
| Miao et al. (2015)：CTC for phonemes + lexicon | - | 26.9 |
| Miao et al. (2015)：CTC for phonemes + trigram LM | - | 7.3 |
| Miao et al. (2015)：CTC + trigram LM | - | 9.0 |

老师的解读：

- 单用刚才讲的 **LAS**，也就是表中的 **Encoder-Decoder**，错误率是十几 percent（WER **18.6**）。
- 后面加 **language model（语言模型）**。如果不知道语言模型是什么，可以想成是一个类似 **post-processing（后处理）** 的步骤：语音识别出来的结果觉得有点差，再想办法把它修一下。Encoder-Decoder 加上 extended trigram LM 后 WER 降到 **9.3**。
- **CTC 没有修就会比较惨**：Graves and Jaitly 的 CTC WER 为 **30.1**，Hannun et al. 的 CTC WER 为 **35.8**。**CTC 必须要有后处理再修一下，结果才会好**（例如 Hannun et al. 加 bigram LM 后 WER 降到 14.1）。
- 作业里也可以体验这件事：CTC 的输出**有点容易结巴**，所以要自己再想个办法把输出结果修一下，结果才会好。
- 所以**有些人甚至觉得 CTC 不该被归类为 end-to-end 模型**，因为它后面往往要加 post-processing，再处理一下输出结果才会好。不过这看你怎么想。
- 总之，**CTC 的结果有点不够强，但也不是完全不行**。

---

## 4. CTC 的问题：输出之间相互独立

![CTC 的问题：各时间步独立决定，可能输出 c φ c](slides/12_ctc_independence_issue.webp)

CTC 会有什么样的问题呢？

CTC 的这些分类器可以想成是 “Decoder”。这些 Decoder：

- **Only attend on one vector**：每次只看一个向量；
- **Each output is decided independently**：每一次输出的决定都是**各自独立**的。

老师举了一个状况。假设**前三个声学特征都属于 “c”**（投影片：Assume the first three frames belong to “c”）：

1. 第一个 $h^1$ 读进来，觉得“这是 c”，输出 **c**；
2. 第二个 $h^2$ 进来，有点听不懂，于是输出 **$\phi$**；
3. 其实后面就不可以再输出 c 了。投影片上的对话气泡写着：**“後面不可以再輸出 c 了”**。因为如果后面再输出 c，就会变成两个 c，**就结巴了**。按照 CTC 规则，看到 $\phi$ 要去掉，看到重复的要合并；**如果两个字母中间隔了 $\phi$，那就是要产生两个字**。所以接下来再产生 c，就结巴了，产生两个 c。
4. 但是对第三个分类器来说，**它根本不知道前面发生了什么事**（气泡：**“我不知道前面發生甚麼事?”**）。它听起来就是 c，所以它也觉得应该产生 **c**，却不知道这样产生出来的结果可能是错的。

所以 CTC 识别的结果没有那么好，可以在作业里自己体会一下。

老师补充：**CTC 也没有这里讲的这么差。** 这里说每个分类器完全独立、各自独立决定，所以感觉好像非常弱；但其实下面还有 Encoder，**Encoder 可能是一个很深的 LSTM**，所以 Encoder 可能会知道“在第二个时间步已经出现过 $\phi$ 了”，从而**压制下一个时间步产生 c 的概率**。不过就要看模型能不能学到这件事。

### 4.1 LAS 与 CTC 的联合训练

老师提到，**助教的程序里还实现了同时做 CTC 和 sequence-to-sequence**，投影片上没有解释，概念很简单：

- 拿一个 **LAS**，从它的 **Encoder 部分同时接出来做 CTC**；
- 这样就有**两个 loss**，两个 loss **一起训练**。

这样会比较好吗？可以自己在作业里试试看，看这样会带来什么样的帮助。所以我们有 LAS、有 CTC，**LAS 和 CTC 其实可以放在同一个模型里面一起训练**。

---

## 5. RNA：Recurrent Neural Aligner

![本讲模型列表，红框标出 RNN-T](slides/13_models_rnnt.webp)

接下来介绍下一个模型 **RNN-T（RNN Transducer）**。在讲 RNN Transducer 之前，老师先介绍一个叫做 **RNA** 的模型。老师开玩笑说 RNA 就是核糖核酸，DNA 就是脱氧核糖核酸，**Google 的人都是模型命名大师，每个模型都要有梗才行**。

RNA 是 **Recurrent Neural Aligner** [Sak et al., INTERSPEECH’17]。它其实是在 RNN-T **之后**才被提出来的，但就整个演化历程而言，**先讲 RNA 比较合适**：RNA 像是介于 RNN-T 与 CTC 之间的过渡。

![RNA：在 CTC 分类器之间加入循环依赖](slides/14_rna.webp)

刚才说 CTC 的 “Decoder” 有什么问题：它是分类器，每次从 Encoder 那边拿一个 $h$ 进来，通过分类器就要输出结果，**每一次决定要输出什么都是各自独立的**。

**能不能不要让它独立决定？能不能让分类器每次输出的时候，看一下前面已经输出了什么？**

可以：**把这里的分类器换成 RNN（换成 LSTM）就结束了，这就是 RNA 做的事情。**

- 投影片：**CTC Decoder: take one vector as input, output one token**；**RNA adds dependency**。
- 图中输出依次为 **c、$\phi$、a、$\phi$**，每个输出都会回送到下一步，RNN 的 hidden state 把前一个时间步输出的信息传递下去。

RNA 还可以引出下一个问题：**到目前为止，CTC 或 RNA 都是吃一个输入就输出一个 token。但是有没有可能，有时候我们需要吃一个输入、输出多个 token？**（投影片：Can one vector map to multiple tokens? for example, “th”）

---

## 6. RNN-T：一个输入可以输出多个 token

### 6.1 为什么需要“一个输入对应多个 token”

举例来说，“th” 只是一个音。对 CTC 来说，听到这个音只能先输出 T，然后再记得“我这个输出 T 还没有输出完，等一下要记得输出 H”，这样好像有点麻烦。能不能做得更好呢？

实作上有一个比较简单的方法：**直接把 TH 当作一个单位**。因为 **token 是你自己定的**，不一定要拿所有字母当作 token，可以自己加新的 token。如果觉得 TH 是一个发音单位，就把 TH 当作 token 加进去；如果觉得某个字母重复两次（例如常常出现）应该算一个单位，也可以把它加进去。**token 要加什么是你自己决定的。**

但是从 learning 的观点来看，我们当然希望模型**越 flexible 越好**，给它什么样的数据都可以训练下去。所以如果遇到的状况是：**同一个发音其实要对应到一串 token，而不是一个 token**，有没有办法解决呢？**RNN-T 可以解决这个问题。**

### 6.2 RNN-T 的基本运作

![RNN-T：看到一个输入后一直输出，直到输出 φ 表示要下一帧](slides/15_rnnt_multi_output.webp)

RNN-T 的做法是：之前都是看到一个输入就看到一个输出；**RNN-T 是看到一个输入以后，就一直输出，输出到它觉得满意为止。**

- 看到一个 $h^t$ 进来，RNN-T 可以先输出 **t**，然后再输出 **h**；
- 如果它觉得满意了，看到这个输入没有更多东西可以输出了，就输出 **$\phi$**；
- $\phi$ 在这里可以解释成：**“我看完了，给我看下一个东西，给我看下一个 input”**（投影片右上角：**Give me the next frame**）。

图中左边是 CTC/RNA 式的“一个 $h$ 对应一个输出”，右边是 RNN-T：同一个 $h^t$ 被 **copy** 给多个输出步，依次输出 t、h、$\phi$。

### 6.3 完整的流式解码过程

![RNN-T 解码：输出中共有 T 个 φ](slides/16_rnnt_decoding.webp)

RNN-T 也可以做 **online recognition**。整个运作过程：

1. $h^t$ 先进来，Decoder 先输出 **t**，再输出 **h**，然后说“够了，给我下一个 input 吧”，输出 $\phi$（next frame）；
2. 把 $h^{t+1}$ 拿进来，Decoder 输出 **e**，输出 e 以后觉得够了，“再给我下一个 input 吧”，输出 $\phi$；
3. 很多时候，因为输入的一个声学特征信息量很少，一个 $h$ 丢进来，Decoder 就觉得没什么好输出的，**马上说“再给我下一个看看”**，直接输出 $\phi$。所以 $h^{t+2}$ 对应一个 $\phi$；
4. 再给 $h^{t+3}$，输出 **“_”**（空白，代表要产生新的词汇），然后再输出一个 $\phi$，代表“再给我下一个声学特征”，再继续产生东西。

图中的输出序列是：

$$
t\ \ h\ \ \phi\ \ e\ \ \phi\ \ \phi\ \ \_\ \ \phi
$$

其中每个 $\phi$ 都代表“给我下一个声学特征”。**真正的识别结果要把所有的 $\phi$ 拿掉**，就知道输出是 **“the”** 加上空白。

**输出中 $\phi$ 的个数**：给 RNN-T 一个句子，它会输出 **$T$ 个 $\phi$**，也就是在原来的句子里插入 $T$ 个 $\phi$。投影片红字：**There are T “$\phi$” in the output.**

- 输入有 $T$ 个声学特征；
- **每次要读下一个声学特征的时候，都需要输出一个 $\phi$**，才能够读下一个声学特征；
- 所以如果语音长度有 $T$ 个声学特征，就需要输出 $T$ 个 $\phi$，才有办法把这段语音读完。

注意：RNN-T 的输出**不需要合并重复 token**，重复的字母可以直接连续输出，因为 RNN-T 的输出步数不受输入帧数限制。

### 6.4 RNN-T 同样有对齐问题

![RNN-T 的对齐：在“好棒”中插入 T 个 φ](slides/17_rnnt_alignment.webp)

**RNN-T 有跟 CTC 一样的问题：alignment 问题。**

- RNN-T 输出时需要输出 $\phi$，它需要知道**什么时候应该输出一个 $\phi$**，告诉前面“我要读下一个，把下一个声学特征送给我”；
- 但训练时这种信息是不存在的，**训练时没有这样的 label**，这种 label 也要自己产生。

举例：输入是 4 个声学特征 $x^1 x^2 x^3 x^4$，标注是“好棒”。必须在“好棒”里面**自己找位置插入 4 个 $\phi$**，才能够把输入的 4 个声学特征读完。

这 4 个 $\phi$ 应该插在哪里呢？投影片给出两种：

- $\phi_1$ 好 $\phi_2\ \phi_3$ 棒 $\phi_4$：先放第一个 $\phi$，再放“好”，接下来再放两个 $\phi$，再放“棒”，再放最后一个 $\phi$。这样可以把 4 个 feature 读完并输出“好棒”。
- $\phi_1\ \phi_2\ \phi_3$ 好 棒 $\phi_4$：一开始先输出三个 $\phi$——读第一个 feature 觉得没什么好输出，输出 $\phi$；读第二个 feature 输出 $\phi$；读第三个 feature 输出 $\phi$；读第四个 feature 进来，一次输出“好”“棒”，然后再输出 $\phi$ 代表全部都读完了。这样也可以。

我们不知道哪一种放 $\phi$ 的方法才是正确的。**RNN-T 跟 CTC 一样，会穷举所有可能的 alignment，所有可能的 alignment 都在训练时进行考虑。** 投影片红字：**All of them are used in training! (How?!)**

---

## 7. RNN-T 的真实结构：额外的循环网络（Prediction Network）

![RNN-T 实际结构：额外的 RNN 忽略 φ](slides/18_rnnt_prediction_network.webp)

实际上，**RNN-T 会另外训练一个 recurrent neural network**，这个 recurrent neural network 的作用**有点像是一个 language model（语言模型）**。老师说不知道语言模型是什么也没有关系。

要记住的是：**在 RNN-T 里面，考虑每个输出决定之间的依赖关系时，并不是直接把这些线性分类器改成一个 RNN**（不像 RNA 那样），**而是另外用一个 RNN 来考虑每个时间步决定要输出哪一个 token 的依赖关系**。

具体例子（输出序列 t h $\phi$ e $\phi\ \phi$ _ $\phi$）：

1. 丢入一个 $h^t$，RNN-T 决定产生 **t**。这个 t 会被放到那个 recurrent network 里面，recurrent network 的输出会成为 RNN-T 决定下一个 token 的输入。
2. 虽然输入还是 $h^t$，但这个 recurrent network 已经“插一脚”进来，带来了不同的东西，所以这一步不会再输出 t，而是输出 **h**。h 再被丢进 recurrent network，产生新的输出。
3. 虽然都在 $h^t$ 上，但 recurrent network 输出的那条线前后**不是同样的东西**。recurrent network 已经看过 h，受到影响，所以产生新的东西，例如 **$\phi$**，代表要看下一个声学特征。
4. **一个有趣的设计**：这个额外的 RNN **会无视 $\phi$**，当作没看到产生的这个 $\phi$。图中每个 $\phi$ 上方都标着 **ignore**，红色连线跨过 $\phi$ 直接连到下一步。
5. 产生 $\phi$ 以后，下一个声学特征 $h^{t+1}$ 被拿进来，产生 **e**，同样受到 recurrent network 的影响。上一步在 $h^t$ 和那条线上产生 $\phi$；下一步那条线一模一样，但输入从 $h^t$ 变成 $h^{t+1}$，所以输出可能就从 $\phi$ 变成 e。
6. e 再丢进 recurrent network，产生新的东西，影响下一步输出 **$\phi$**；$\phi$ 被这个 RNN 忽略；RNN 再影响下一步输出，仍然是 **$\phi$**；再有新的声学特征进来，RNN 影响输出产生 **“_”**，这个 token 又会影响 RNN 产生新的东西。

对应到文献中的常用名称：Encoder 产生 $h^t$；这个额外的、只看已输出 token 的 RNN 就是 **Prediction Network（预测网络）**；把 Encoder 的声学表示与 Prediction Network 的输出合起来、再经分类器得到 token（含 $\phi$）分布的部分（图中黄色方块）就是 **Joint Network（联合网络）**。因为 Encoder 可以是单向的，且解码只依赖已经看到的帧和已经输出的 token，所以 **RNN-T 可以流式解码**。

### 7.1 为什么额外的 RNN 要忽略 $\phi$？

![为什么 Prediction Network 忽略语音、只考虑 token](slides/19_rnnt_lm_why.webp)

老师说，你可能会觉得一头雾水：前一页（RNA）那个 recurrent network 感觉很容易了解，**为什么这里要用一个额外的 RNN？为什么要把原来存在的循环连接拿掉，换成额外的 RNN，而且还要特别把 $\phi$ 过滤掉、无视 $\phi$？**

投影片上的标注：**Language Model: ignore speech, only consider tokens**。原因有两个：

1. **第一个理由（现阶段最直觉、最容易听懂的）**：这个东西的角色是一个 **language model**，它**只看 token 当作输入**。好处是可以**直接先用大量的文字去训练这个 RNN**：爬大量文字，把文字转成 token，然后训练这个 RNN。一般的文字里面**没有 $\phi$ 这种东西**，所以不要给它看 $\phi$，否则它会坏掉。先用大量文字把这个 RNN 训练好，接下来再跟整个模型一起训练，但不要给它看 $\phi$，因为它预训练时没有看过 $\phi$。这是一个不错的理由。投影片：**Language Model can train from text (easy to collect), no $\phi$ in text**。
2. **更本质的理由：这一步是必要的。** RNN-T 训练时要穷举所有的 alignment，把所有 alignment 都当作对的来训练。这件事需要一个好的算法才能做到，而**那个算法能够 work 的前提，是这个语言模型必须不受 $\phi$ 影响（对 $\phi$ 是确定不变的）**。如果这个 RNN 把 $\phi$ 当作输入，就没有办法用后面要讲的算法去穷举所有可能的 alignment、把所有 alignment 的分数加起来，然后拿去训练。投影片：**It is critical for training algorithm.**

老师说，这个设计乍看之下很奇怪：用原来的循环结构当作依赖不是感觉更直觉吗？为什么要把时间上的依赖关系另外拉出来，用另外一个 network 来控制？**但要这么做，之后做 alignment 的时候才有办法穷举所有的对齐。** 等看到后面 RNN-T 的训练，就会发现这是很巧妙的设计。

---

## 8. Neural Transducer：一次输入一个 window 的 RNN-T

老师说还剩一点时间，接下来讲两个比较新的模型，第一个叫做 **Neural Transducer** [Jaitly et al., NIPS’16]。

![CTC、RNA、RNN-T 逐帧复制 vs Neural Transducer 在 window 内做 attention](slides/20_neural_transducer_compare.webp)

- 刚才讲的 RNN-T、RNA 或 CTC，**每次只读一个声学特征进来**，感觉没有特别有效率。
- Neural Transducer 做了一个改变：**不要一次只读一个声学特征，而是读一把声学特征进来。**
- 读一把进来，要看哪些声学特征呢？**做 attention**：在这一个小范围内，在这个 window 内做 attention。
- 原来 CTC、RNA、RNN-T 每次只读一个声学特征，没什么好做 attention 的，就把那个声学特征 **copy** 进来当作输入就好。
- 现在一次读 $W$ 个声学特征（投影片写 $h^t, h^{t+1}, \dots, h^{t+w}$），**到底要看哪些声学特征，由 attention 来决定**。

![Neural Transducer 的两个 window 与 next chunk](slides/21_neural_transducer_windows.webp)

Neural Transducer 的运作方式：

1. 先读一些声学特征进来，累积够多、可以放到一个 window 里面了，就开始 decode、产生输出。
2. 输出时**只在这个小范围之内做 attention**，产生 **c**，再做一次 attention，产生 **a**。
3. **跟 RNN-T 一样**：如果觉得这个 window 里面的东西读得差不多了、没什么好再输出的，就输出 **$\phi$**，代表“我想看下一个 window”（投影片：**next chunk**）。
4. Encoder 再输出一些东西，等输出的东西足够一个 window，再丢给 Decoder。在 window 2 中做 attention，决定看 window 里的哪些 feature，产生 **t**，然后如果觉得这个 window 读得差不多了，就产生 $\phi$，再读下一个 window 的资料。

图中 window 1 为 $h^1$ 到 $h^4$，window 2 为 $h^5$ 到 $h^8$。

### 8.1 window 应该开多大？

![Neural Transducer：不同 window size 下的 PER](slides/22_neural_transducer_window_size.webp)

在 Neural Transducer 的原始文献 [Jaitly et al., NIPS’16] 中，试了 **window 从 5 开到 30**。图的横轴是 window size (W)，纵轴是 Phone Error Rate (PER)，四条曲线：

- **no-attention**（蓝色）
- **DOT-ATTENTION**（绿色）
- **MLP-ATTENTION**（红色）
- **LSTM-ATTENTION**（青色）

老师的解读：

- **没有 attention**，就是只吃 window 里面的**最后一个**声学特征。**window 一长，结果就烂掉**，这可以预期，因为是拿最后一个声学特征来代表整个 window。图上 no-attention 在 $W=10$ 附近最低（约 19.8%），之后一路上升，到 $W=30$ 超过 25%。
- **有 attention 就不错了**：**window size 的大小没那么重要，反正有 attention 都做得好**。
- 它设了**三种 attention，performance 都差不多**：dot-product attention、MLP attention，以及 **LSTM attention**。
- LSTM attention 也是一种 **location-aware attention**。之前讲 attention 时讲过 location-aware attention：要把前一个时间步的 attention 分数（那些 $\alpha$）在下一个时间步再考虑进来。老师说 location attention 的原始论文有点看不太懂，里面讲了一些 CNN 之类的东西，但它的意思就是刚才说的那样。
- 这里的 LSTM attention 很神奇：它**把 attention 的 weight 读进 LSTM 里面**，透过 LSTM 来考虑前一个时间步的 attention weight，这叫做 LSTM attention。

---

## 9. MoChA：Monotonic Chunkwise Attention

下一个模型叫做 **Monotonic Chunkwise Attention**，缩写 **MoChA**，听起来像一种咖啡。老师再次说 Google 的人都是模型命名大师，很会给模型取名字 [Chiu et al., ICLR’18]。

MoChA 想要在 attention 上面做一些改变。为了和其他模型做比较好的连接，老师**用自己的讲法**来说明它做的事情；原始 paper 还有很多今天没有讲的东西，有兴趣可以去看。

![MoChA：判断是否把 window 放在这里](slides/23_mocha_module.webp)

**MoChA 可以想成是动态地移动 window（dynamically shift the window）。**

- 在 Neural Transducer 里，**每次 window 移动的距离都是固定的**。例如刚才的例子，先看前四个，然后再移动四步，看接下来四个。
- MoChA 的想法是：**能不能自由决定要把 window 移动多少？**

MoChA 里有一个 operation，它的运作原理和 attention 有点像：**一样是吃两个 vector，然后输出 yes 或 no**。attention 是给两个 vector、输出一个数值；这里的新模块是判断 **“要不要把 window 放在这里”**：

- 它吃一个 $h$ 和一个 $z$，产生 yes 或 no；
- **yes：put window at here**（把 window 放在这里）；
- **no：shift window to the right**（把 window 向右移）。

投影片标注：**similar to attention**。

### 9.1 MoChA 的解码过程

![MoChA：在 window 内做 attention，输出 c](slides/24_mocha_first_token.webp)

运作过程：

1. 一开始 $h^1$ 进来，和 $z^0$ 一起判断“要不要放在这里”，决定**不要**（no）；
2. 再把 $h^2$ 读进来，判断，**不要**；
3. $h^3$ 读进来，**不要**放在这里；
4. $h^4$ 读进来，说**好，要放在这里**（yes），就把 window 放在这边，然后开始用 attention decode token，输出 **c**。

**MoChA 设定每次只 decode 一个 token**，所以它**不需要输出 $\phi$** 来表示“我现在输出完了，给我下一个 window”，它没有这个设计。投影片：**output one token for each window, does not output $\phi$**。

老师推测，可能是它觉得 window 移动的这个 operation 已经够好了，会移动到一个合适的位置，在真正合适的位置只需要输出一个 token 就好。

老师进一步提问：**把 MoChA 加上前面 RNN-T 的概念——看一个 window，然后 decode 很多东西，一直 decode 到 $\phi$，然后再看下一个 window——可不可以呢？** 老师说觉得应该可以，但**没有看过有人做过这件事情**。

![MoChA：输出一个 token 后 window 右移，再输出 a](slides/25_mocha_second_token.webp)

MoChA 只会 decode 一个 token，decode 一个 token 就结束，window 就往右移。接下来再看 window 放在这里好不好；$h^6$ 再进来，判断 window 放在这边好不好，好，就再做一次 attention，产生下一个 token **a**。图中 Decoder 状态由 $z^1$ 走到 $z^2$。

### 9.2 yes/no 的判断怎么训练？

你可能会问：刚才那个“要不要放在这里”的 operator 会输出 yes 或 no，**这是 binary 的，不能微分**，到底实际上怎么训练呢？老师说**详见论文**，这其实颇有学问。投影片：**Please refer to the original paper for model training [Chiu, et al., ICLR’18]**。

---

## 10. 总结（Summary）

![本讲模型总结](slides/26_summary.webp)

老师最后摘要今天讲的模型：

| 模型 | 投影片总结 |
|---|---|
| **LAS** | 就是 seq2seq |
| **CTC** | decoder 是 linear classifier 的 seq2seq |
| **RNA** | 输入一个东西就要输出一个东西的 seq2seq |
| **RNN-T** | 输入一个东西可以输出多个东西的 seq2seq |
| **Neural Transducer** | 每次输入一个 window 的 RNN-T |
| **MoChA** | window 移动伸缩自如的 Neural Transducer |

后面投影片是一大堆 reference。

### 10.1 本讲相关参考文献

- [Graves, et al., ICML’06] Alex Graves, Santiago Fernández, Faustino Gomez, Jürgen Schmidhuber. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. ICML 2006.
- [Graves, et al., ICML’14] Alex Graves, Navdeep Jaitly. Towards End-to-End Speech Recognition with Recurrent Neural Networks. ICML 2014.
- [Sak, et al., INTERSPEECH’15] Haşim Sak, Andrew Senior, Kanishka Rao, Françoise Beaufays. Fast and Accurate Recurrent Neural Network Acoustic Models for Speech Recognition. INTERSPEECH 2015.
- [Bahdanau, et al., ICASSP’16] Dzmitry Bahdanau, Jan Chorowski, Dmitriy Serdyuk, Philemon Brakel, Yoshua Bengio. End-to-End Attention-based Large Vocabulary Speech Recognition. ICASSP 2016.
- [Graves, ICML workshop’12] Alex Graves. Sequence Transduction with Recurrent Neural Networks. ICML workshop 2012.
- [Sak, et al., INTERSPEECH’17] Haşim Sak, Matt Shannon, Kanishka Rao, Françoise Beaufays. Recurrent Neural Aligner: An Encoder-Decoder Neural Network Model for Sequence to Sequence Mapping. INTERSPEECH 2017.
- [Jaitly, et al., NIPS’16] Navdeep Jaitly, Quoc V. Le, Oriol Vinyals, Ilya Sutskever, David Sussillo, Samy Bengio. An Online Sequence-to-Sequence Model Using Partial Conditioning. NIPS 2016.
- [Chiu, et al., ICLR’18] Chung-Cheng Chiu, Colin Raffel. Monotonic Chunkwise Attention. ICLR 2018.
- [Rao, et al., ASRU’17] Kanishka Rao, Haşim Sak, Rohit Prabhavalkar. Exploring Architectures, Data and Units For Streaming End-to-End Speech Recognition with RNN-Transducer. ASRU 2017.
- [Yeh, et al., arXiv’19] Ching-Feng Yeh 等. Transformer-Transducer: End-to-End Speech Recognition with Self-Attention. arXiv 2019.

---

## 核心直觉与工程经验

- **在线识别的前提是 Encoder 不能看未来。** 要做 streaming，Encoder 选单向 RNN（或受限视野的结构）；双向 RNN 必须看完整句才能算 $h$，天然不适合 online。
- **Blank 是“这一帧还决定不了输出什么”的占位符。** 一个声学特征只对应约 10 ms，信息很少，所以 CTC 允许输出“不知道”。
- **CTC 折叠规则的顺序和细节很重要：先合并相邻重复，再删除 $\phi$。** 相同 token 中间隔着 $\phi$ 时代表两个字（如 e $\phi$ e → ee），这正是 CTC 能表示重复字符的方式，也是“结巴”错误的来源。
- **CTC 和 RNN-T 的训练都面对 alignment 缺失：标注只有文字，没有逐帧对齐。** 解决办法是穷举所有合法对齐并把它们都当作正确目标；真正高效求和依赖动态规划，本讲只提出问题，细节留到后续课程。
- **CTC 各时间步的输出在公式上条件独立**，所以可能出现 c $\phi$ c 这种结巴；深层 Encoder 可以间接传递上下文来缓解，但 CTC 原始输出往往需要语言模型或后处理才能得到好结果。工程上可以观察 CTC 输出是否结巴，再决定后处理。
- **LAS + CTC 联合训练**：共享 Encoder，Encoder 上额外接 CTC 分支，两个 loss 一起训练，可以在作业中验证是否带来帮助。
- **词级 token 会遇到词典外词**：vocabulary 只有 7K 时没有 dietary、nutritionist，模型只能用 diet + terry 等方式拼凑；增大 vocabulary 或改用更小的 token 单位可以缓解。
- **token 单位是人为设计的**：可以把 “th” 这类常见组合加成一个 token，但这不够 flexible；RNN-T 允许一个输入帧输出多个 token，更通用。
- **RNN-T 中 $\phi$ 的含义与 CTC 不同**：它表示“当前帧输出完了，给我下一帧”。输入 $T$ 帧，输出序列中恰好有 $T$ 个 $\phi$。
- **RNN-T 的 Prediction Network 忽略 $\phi$**：一方面它扮演语言模型，可以用大量纯文本预训练，而文本中没有 $\phi$；另一方面，训练时穷举对齐的算法要求它对 $\phi$ 保持不变，这是更本质的原因。
- **一次看一个 window 比一次看一帧更有效率**：Neural Transducer 在 window 内用 attention 决定看哪里；没有 attention 时 window 变大性能会明显变差，有 attention 时 window size 影响不大。
- **MoChA 让 window 的位置由模型自己决定**，通过一个类似 attention、输出 yes/no 的模块决定“放在这里”还是“向右移”；每个 window 只输出一个 token，不输出 $\phi$。yes/no 的离散决策不可微，训练方法需要看原论文。

---

## 公式与数字核对 / 口播勘误

- **CTC 提出时间与出处**：投影片为 [Graves, et al., ICML’06]；口播“2006 年的 ICML”一致。
- **声学特征时长**：口播“每个声学特征只代表 10 ms”，与课程前面声学特征页“10ms，1s → 100 frames”一致。
- **输出维度**：加入 $\phi$ 后为 **$V+1$**，投影片标注 “size V + 1”。
- **折叠例子核对**：
  - $\phi\ \phi\ d\ d\ \phi\ e\ \phi\ e\ \phi\ p\ p$ → deep；
  - $\phi\ \phi\ d\ d\ \phi\ e\ e\ e\ \phi\ p\ p$ → dep；
  - 好好棒棒棒棒棒 → 好棒；
  - 好 $\phi$ 棒 $\phi$ 棒 $\phi\ \phi$ 棒 → 好棒棒。均与投影片一致。
- **CTC 对齐列表**：投影片列出 10 个长度为 4 的候选对齐，逐一按 CTC 规则折叠后都得到“好棒”，与“All of them are used in training”一致。
- **词级 CTC**：$V = 7K$；口播中 “diary” 实为投影片上的 **dietary**，口播 “nutrition” 对应投影片上的 **nutritionist**（目标词）与 **nutritional**（实际输出）。以投影片为准。
- **结果表**：数据为 80 hours；Encoder-Decoder WER 18.6，+ extended trigram LM 后 9.3；Graves and Jaitly (2014) CTC WER 30.1；Hannun et al. (2014) CTC WER 35.8，+ bigram LM 后 14.1。口播说 Encoder-Decoder “十几 percent”、CTC “30 percent”“35 percent”，与表格一致。
- **RNA 出处**：[Sak, et al., INTERSPEECH’17]；RNA 晚于 RNN-T（2012）提出，但作为过渡先讲。
- **RNN-T 的 $\phi$ 个数**：输出中有 **$T$** 个 $\phi$，$T$ 为输入声学特征数。对齐例子中输入 4 帧，“好棒”中插入 4 个 $\phi$。
- **Neural Transducer**：window size 从 **5 到 30**；no-attention 随 window 增大而变差；三种 attention（dot、MLP、LSTM）表现接近。
- **MoChA**：每个 window 只输出一个 token，不输出 $\phi$；训练细节见 [Chiu, et al., ICLR’18]。
- **口播识别误差说明**：自动转写中 “CDC”“TC” 均指 CTC，“RNAN”“RNAA” 指 RNA，“RNT”“RNANT” 指 RNN-T，“摩卡” 指 MoChA，“诺”“no”“懦” 指 blank $\phi$，“当 sampling” 指 down sampling。
- **联合训练权重**：口播在讲 LAS 与 CTC 联合训练时有一句听起来像“LAS 的 90”，语义不清，投影片未给出权重，笔记不记录具体数值。
