# [DLHLP 2020] Speech Recognition (2/7) - Listen, Attend, Spell

- 课程：李宏毅《Deep Learning for Human Language Processing（DLHLP）2020》
- 讲次：第 03 讲，Speech Recognition (2/7) - Listen, Attend, Spell
- 视频：https://www.youtube.com/watch?v=BdUeBa6NbXA
- 时长：57:22
- 配套讲义：DLHLP 2020《ASR (v12)》中 Listen, Attend, Spell 部分

本讲接着上一讲的语音识别总览，完整拆开第一个端到端模型 **Listen, Attend, Spell（LAS）**。内容按课堂顺序展开：为什么不直接叫它 seq2seq、Listener 的几种编码器与下采样、Attention 的匹配函数与上下文向量、Speller 的自回归解码与 Beam Search、训练时的交叉熵与 Teacher Forcing、attention 结果的两种用法、Location-aware attention、LAS 从失败到超过传统系统的实验结果、课堂问答、台语语音翻译成中文的例子，以及 LAS 无法做在线识别的局限。

---

## 1. 为什么叫 Listen, Attend, Spell，而不直接叫 seq2seq

![本讲要介绍的模型：LAS 是典型的带 attention 的 seq2seq](slides/01_models_to_be_introduced.webp)

今天要讲的第一个语音识别模型叫做 **Listen, Attend, Spell**，缩写 **LAS**。

有人会问：这种模型不就是 sequence-to-sequence 吗，为什么不直接叫 seq2seq，还要起一个三个动词开头的名字？老师解释：

- 这是当时的一种命名风气：用**三个动词**当作模型名字的开头。现在再这样做会显得有点老派，但那一阵子很流行。
- 更实质的原因是：**后面要介绍的其他模型也都是“输入一个序列、输出一个序列”**。CTC、RNN Transducer、Neural Transducer、MoChA 在这个意义上也都是 seq2seq。如果只说“我用了一个 seq2seq model”，别人不知道你指的是哪一个。
- 所以在语音领域，要让别人听懂，通常会直接说“我用的是 LAS”，而不是笼统地说 seq2seq。

讲义把本系列要介绍的模型列成：

| 模型 | 出处 | 讲义备注 |
|---|---|---|
| **Listen, Attend, and Spell (LAS)** | Chorowski et al., NIPS'15 | **It is the typical seq2seq with attention.** 图上标成 Encoder + Decoder |
| Connectionist Temporal Classification (CTC) | Graves et al., ICML'06 | 后续课程 |
| RNN Transducer (RNN-T) | Graves, ICML workshop'12 | 后续课程 |
| Neural Transducer | Jaitly et al., NIPS'16；Chiu et al., ICLR'18 | 后续课程 |
| Monotonic Chunkwise Attention (MoChA) | 讲义列出，本讲未展开 | 后续课程 |

**LAS 由三部分组成，名字本身就是流程：**

1. **Listen**：听。把声学特征编码成高层表示。
2. **Attend**：注意。每一步决定该看编码结果的哪一段。
3. **Spell**：拼写。根据听到、注意到的内容，一个 token 一个 token 地写出文字。

---

## 2. Listen：编码器在做什么

![Listen：编码器抽取内容信息，去掉说话人差异和噪声](slides/02_listen_encoder.webp)

**Listen** 做的事情，就是一个 **Encoder（编码器）**：

- 输入一串向量 $\{x^1, x^2, \cdots, x^T\}$，它们是 **acoustic features（声学特征）**，例如上一讲介绍的 MFCC 或频谱特征。
- 输出另外一串向量 $\{h^1, h^2, \cdots, h^T\}$，称为 **high-level representations（高层表示）**。
- 输入和输出的长度一样：有几个输入向量，就有几个输出向量。

讲义在这一页写出编码器的两个目标：

- **Extract content information**：抽出与语音内容有关的信息。
- **Remove speaker variance, remove noises**：去掉说话人之间的差异，去掉噪声。

也就是说，我们期待从 $x^1,\ldots,x^T$ 到 $h^1,\ldots,h^T$ 的变换，能把语音里的杂讯、不同说话人造成的差异抹掉，**只留下和语音内容本身比较相关的资讯**。后面的 Attention 和 Speller 都建立在这串 $h$ 上。

### 2.1 用 RNN 做 Listener

![Listener 可以用 RNN，也可以是双向 RNN](slides/03_listen_rnn.webp)

编码器有很多做法。第一种是 **RNN**：

- 每个时间点读入一个声学特征 $x^t$，结合前面（若是双向，还包括后面）的隐藏状态，输出 $h^t$。
- **RNN 不只可以是单向的，也可以是双向的（bidirectional RNN）**。双向时，每个 $h^t$ 同时看到左边和右边的声学特征。
- 图上画出两层循环结构：底层读 $x^1,\ldots,x^4$，上层给出 $h^1,\ldots,h^4$。

RNN 的好处是天然按时间传递信息；代价是序列很长时，后面要讲的计算量会成为问题，所以实践中常常配合下采样。

### 2.2 用 1-D CNN 做 Listener

![一层 1-D CNN：每个 filter 沿时间方向看一小段声学特征](slides/04_listen_cnn_one_layer.webp)

第二种做法是 **CNN**。语音是一维的时间序列，所以这里用的是 **1-D convolution（一维卷积）**：

- 把一个 **filter** 沿着**时间方向**扫过这些声学特征。
- 一个 filter 一次吃进**一个范围之内**的声学特征，得到一个数值。图中红色三角形代表一个 filter，它一次吃连续三个声学特征，得到一个数值；往右移一点，再吃三个，再得到一个数值。
- filter 不止一个。红色 filter 给出一排数值，黄色 filter 给出另外一排数值。把同一时间位置上各个 filter 的输出叠在一起，就得到一个向量。
- 因此，每一个输入位置都会被转成一个向量。但产生这个向量时，**不只看中间那个声学特征，还会考虑它的邻居**。例如产生 $b^2$ 时，会同时考虑 $x^1, x^2, x^3$ 的资讯。

![多层 1-D CNN：高层 filter 能看到更长的序列；CNN 加 RNN 很常见](slides/05_listen_cnn_stacked.webp)

卷积可以**层层叠上去**。讲义强调两点：

- **Filters in higher layer can consider longer sequence**：高层的 filter 虽然仍然只直接看下一层的一小段，但间接覆盖的原始时间范围会变长。
- **CNN + RNN is common**：文献里常见的用法是把 CNN 和 RNN 合在一起，前面几层用 CNN，后面再接 RNN。

老师用叠两层来说明感受野：上层某个位置看的是 $b^1, b^2, b^3$；而产生 $b^1$ 时看的是 $x^1, x^2$，产生 $b^2$ 时看的是 $x^1, x^2, x^3$，产生 $b^3$ 时看的是 $x^2, x^3, x^4$。所以当你用上层去看某一个位置时，等于已经看到了从 $x^1$ 到 $x^4$ 这一段声音讯号。**层数越深，一个输出能综合的时间范围越长。**

CNN 和 RNN 哪个比较好？老师的回答是：文献上常见的是**两者合用**，而不是二选一。

### 2.3 用 Self-attention 做 Listener

![Listener 也可以用 Self-attention Layers](slides/06_listen_self_attention.webp)

还有一种趋势是用 **Self-attention** 做编码器。讲义给出两篇比较：

- Zeyer et al., ASRU'19
- Karita et al., ASRU'19

老师说这里不会细讲 self-attention 的内部计算。不知道 self-attention 是什么的同学，可以参考之前机器学习课程的上课录像，讲义上给出的链接是：

https://www.youtube.com/watch?v=ugWDIIOHtPA

Self-attention 能做到的事情和 RNN 很像：输入一排向量，输出一排向量。**每一个输出向量在产生时，都可以考虑整段输入**，而不只是局部邻居。细节本讲不展开，重点是：Listener 并不绑定某一种网络，RNN、CNN、Self-attention 都可以把声学特征变成高层表示。

---

## 3. Listener 的下采样：为什么语音编码器几乎一定要缩短序列

做语音识别时，有一件很重要的事情：**通常要对输入做 down sampling（下采样）**。

原因是：一段声音如果表示成一串声学特征，**往往太长了**。老师说，一秒钟的声音讯号大约就有 **100 个向量**。序列太长，而且**相邻向量之间带有的资讯差异并不大**，很多相邻帧是冗余的。

所以为了**节省计算量、让训练更有效率**，会做下采样。下采样有很多种实现。

### 3.1 Pyramid RNN 与 Pooling over time

![下采样：Pyramid RNN 把相邻向量合起来；Pooling over time 从相邻向量里选一个](slides/07_downsampling_pyramid_pooling.webp)

最早的、也就是 LAS 原始论文里用的一招，叫做 **Pyramid RNN**（Chan et al., ICASSP'16）。老师提到这篇论文发表在 16 年。

做法：

- 本来输入是 4 个向量，第一层 RNN 照理说也会输出 4 个向量。
- 在进入**第二层 RNN** 之前，把这些向量**两个两个合起来**，变成一个向量，再丢给上一层。
- 于是第一层 RNN 的输入是 4 个向量，第二层 RNN 的输入变成 2 个向量，输出也就更短。
- 这样可以节省运算量。虽然输出比输入短，但输入长度和输出长度之间仍然是**倍数关系**：每往上一层，长度大约减半。

老师特别强调，这类下采样对实现语音识别系统**不可或缺**。他印象很深的是：Google 发表 LAS 那篇论文时，作者说一开始不知道要用下采样这一招，用正常的 RNN 训练了好几个月都训练不起来。老师说，第一次听到 Google 的人说他们也有训练不起来的东西，觉得很惊奇。后来改用 Pyramid RNN，才做起来。这说明**下采样这一招非常重要**，不是可有可无的加速技巧。

同一年、同样用类似 LAS 架构的另一篇论文（Bahdanau et al., ICASSP'16；它不一定叫 LAS，但架构非常类似）用了另一种下采样，叫做 **Pooling over time**：

- 左边的 Pyramid RNN：把两个向量**结合起来**，送到下一层。
- 右边的 Pooling over time：从两个向量里**只选一个**，送到下一层。

两者都让上一层看到的序列变短，差别在于“合并”还是“挑选”。

### 3.2 TDNN 与 Truncated Self-attention

![下采样的另外两种思路：TDNN 跳过中间位置；Truncated Self-attention 只在一个范围内做 attention](slides/08_downsampling_tdnn_truncated_attention.webp)

刚才讲的是减少 RNN 的运算量。CNN 和 Self-attention 也会想办法减少运算量。

**Time-delay DNN（TDNN）**（Peddinti et al., INTERSPEECH'15）：

- 语音里 CNN 常用的一种形式叫 TDNN。名字虽然叫 DNN，其实就是一种 CNN。
- 为什么叫这个名字：当初先用这个方法的人，想和一般的 DNN 区分开。
- 它和 CNN 非常类似：一个 filter 看一个范围之内的声音讯号，然后产生输出。
- 一般做 CNN 时，这个范围里**所有**的资讯都会考虑。TDNN 则认为：范围里每个向量看起来都差不多，**只考虑第一个和最后一个就好**。图上中间两条连线被打了红叉。
- 这样可以大幅节省运算量和参数量。
- 有人会说：这不就是 **dilated CNN（空洞卷积）** 吗？老师说，对，名字不同而已。讲义也写着 **Dilated CNN has the same concept**。不同的人讲类似模型时，会使用不同的名字，不必太计较。

**Truncated Self-attention（截断的 self-attention）**（Yeh et al., arXiv'19）：

- 一般做 self-attention 时，每一个时间点、每一个 feature 都会去 attend 整个输入序列里的所有位置。要把 $x^3$ 变成 $h^3$，就要考虑整段输入。
- 这在翻译上问题不大，因为输入可能只有十几个词。
- **语音的输入向量非常长**，一秒钟就有约 100 个向量，对整句做 attention 在运算上可能承受不了。
- 简单的办法：做 attention 时**只准注意一个范围之内**，超过这个范围就不看。讲义写作 **Attention in a range**。
- 比较常见的设定例如：当前位置往未来看约 4 个位置，往过去看约 30 个位置。**往未来看多少、往过去看多少，是需要调的超参数**，就像网络架构一样。
- 如果看整句声音讯号，运算量可能无法承受。

---

## 4. Attend：Attention 怎么从 Listener 的输出里取出信息

![Attention 像用关键字查询资料库：z0 是关键字，encoder 输出是资料库](slides/09_attention_query_database.webp)

LAS 里的 Attention，和用在其他应用上的 seq2seq attention **并没有什么不同**。

首先要有一个向量，叫做 $z^0$。用 $z^0$ 和 encoder 的输出去计算 attention。这个过程很像搜寻：

- 就像用 Google 搜寻整个 web，或用关键字查询资料库。
- **$z^0$ 就是关键字**。
- **encoder 的输出 $h^1, h^2, h^3, h^4$ 就是资料库的内容**。

做 attention 时有一个函数，叫做 **match**。它吃两个向量：一个是 $z$，一个是来自 encoder 的某个 $h$，然后**输出一个数值**，这里用 $\alpha$ 表示。

$$
\alpha = \mathrm{match}(h, z)
$$

match 怎么运作，其实可以自己设计，只要能吃进两个向量、吐出一个数值就可以。文献上常用的有两种。

### 4.1 Dot-product Attention

![Dot-product Attention：h 和 z 各自经过线性变换后做点积](slides/10_dot_product_attention.webp)

第一种常用方式是 **Dot-product Attention**（Chan et al., ICASSP'16）。

$h$ 和 $z$ 是 match 的输入。它们分别乘上一个矩阵，也就是各自做一个线性变换：

- 把 $h$ 乘上一个变换，得到新的向量 $W^h h$。
- 把 $z$ 乘上一个变换，得到新的向量 $W^z z$。
- 再把这两个新向量做**点积（dot product）**，得到一个数值 $\alpha$。

$$
\alpha = (W^h h)^{\top} (W^z z)
$$

所以在 dot-product attention 里，match 做的事情很明显就是**计算相似度**：把 $h$ 和 $z$ 各自变换之后，计算它们的相似度，得到 $\alpha$。$\alpha$ 可以说是 $h$ 和 $z$ 的相似度。

$z^0$ 会和 encoder 的**每一个** $h$ 都计算一次 attention，因此会得到一串 $\alpha$。

### 4.2 Additive Attention

![Additive Attention：两个变换后的向量相加，经过 tanh，再与向量做内积得到标量](slides/11_additive_attention.webp)

第二种常用方式是 **Additive Attention**（Chorowski et al., NIPS'15）。

- 同样把 $h$ 和 $z$ 当作输入，分别做一个线性变换。
- 但现在**不是做点积**，而是把这两个变换后的向量**加起来**。
- 加起来以后，再通过一个 **tanh**。
- 得到的向量再和一个向量 $W$ 做内积，得到一个数值 $\alpha$。

$$
\alpha = W^{\top} \tanh(W^h h + W^z z)
$$

所以 additive attention 的输入是两个向量，输出是一个数值。这是另外一种常用的 attention 计算方式。

两种方式的共同点：都先对 $h$ 和 $z$ 做线性变换，最后都得到一个表示匹配程度的标量。差别在于合并方式是点积，还是相加后再经过非线性。

### 4.3 从匹配分数到 attention 权重

![softmax 把匹配分数变成总和为 1 的 attention 权重](slides/12_attention_weights.webp)

$z^0$ 会和每一个 $h$ 计算 attention：

- $z^0$ 和 $h^1$ 得到一个 $\alpha_0^1$；
- 和 $h^2$ 得到一个 $\alpha_0^2$；
- 和 $h^3$ 得到一个 $\alpha_0^3$；
- 和 $h^4$ 得到一个 $\alpha_0^4$。

下标 0 表示这是第 0 个 query $z^0$，上标表示对应哪一个 encoder 位置。

接下来做 **softmax**，让这些 $\alpha$ 的**总和为 1**。归一化之后的权重记作 $\hat{\alpha}$：

$$
\hat{\alpha}_0^i = \frac{\exp(\alpha_0^i)}{\sum_{t=1}^{T} \exp(\alpha_0^t)}, \qquad \sum_{i=1}^{T} \hat{\alpha}_0^i = 1
$$

softmax 之后，每个位置都有一个介于 0 和 1 之间、并且加总为 1 的权重。权重越大，表示这一步越“注意”那个位置的高层表示。

### 4.4 上下文向量 Context Vector

![上下文向量是 encoder 输出的加权和；例子中 c0 = 0.5 h1 + 0.5 h2](slides/13_context_vector.webp)

把 softmax 之后的权重，去乘上对应的 encoder 输出 $h$，再加总，得到一个向量 $c^0$：

$$
c^0 = \sum_{i} \hat{\alpha}_0^i h^i
$$

也就是：每一个 $h^i$ 乘上它对应的权重 $\hat{\alpha}_0^i$，再全部加起来。

课堂的具体例子：

- 假设 $\hat{\alpha}_0^1 = 0.5$，$\hat{\alpha}_0^2 = 0.5$，$\hat{\alpha}_0^3 = 0.0$，$\hat{\alpha}_0^4 = 0.0$。
- 那么

$$
c^0 = 0.5\, h^1 + 0.5\, h^2
$$

后面两项权重为 0，不进入这个加权和。

$c^0$ 会被当作 **decoder 的输入**。decoder 是一个 recurrent 网络，$c^0$ 是它的输入。文献上，$c$ 常常被称为 **context vector（上下文向量）**。

---

## 5. Spell：自回归地一个 token 一个 token 写出文字

![Spell 的第一步：c0 进入 RNN，输出在所有 token 上的分布，概率最大的是 c](slides/14_spell_first_token.webp)

有了 $c^0$ 以后，进入 LAS 的第三个步骤 **Spell**。

- Listen 就是刚才的 encoder。
- Attend 就是 attention。
- **Spell 是拼字的意思**：模型开始根据它听到的东西，写出它听到的文字。

$c^0$ 是 decoder 的输入。老师补充：**把 $c$ 当作 decoder 的输入，只是比较常见的一种用法**，后面会讲 $c$ 还有别的用法。

decoder 是一个 RNN。$z^0$ 是它的初始 hidden state，读入 $c^0$ 之后得到新的 hidden state $z^1$。再把 $z^1$ 经过一个变换和 softmax，得到一个 **distribution over all tokens**，也就是在所有 token 上的概率分布。

做语音识别时，要先决定输出 token 用什么单位。上一讲说过，可以选择 grapheme、phoneme、word、morpheme 等。**这里的 token 是什么，取决于你选择了什么样的单位。**

decoder 会给每一个 token 一个概率。假设选择英文字母作为 token，那么 a 有一个概率，b 有一个概率，c 有一个概率，d 有一个概率。输出分布的维度，等于 token 的数目，用大写 $V$ 表示。图上标着 **Size V**。这个向量经过 softmax，所以是一个概率分布，**所有 token 的概率之和为 1**。

课堂例子：输入的这段声音是 **cat**。如果要正确识别，应该先输出 c，再输出 a，再输出 t。

图上第一步的分布是：

| token | 概率 |
|---|---|
| a | 0.0 |
| b | 0.1 |
| **c** | **0.6** |
| d | 0.1 |
| …… | …… |

模型到底拼出哪个字母，简单来说，就看这个分布里**哪一个 token 的概率最大**。现在 c 的概率最大，所以输出 **c**。

做到这里，只输出了第一个字母。

### 5.1 第二个字母：用新的 hidden state 再做一次 attention

![产生第二个 token 之前，用 z1 再和 encoder 输出做 match](slides/15_spell_second_attention.webp)

要输出第二个字母，就把 **$z^1$** 再拿去做 attention。

- 刚才是拿 $z^0$ 做 attention，得到 $c^0$，再输出 c。
- 现在改拿当前的 hidden state $z^1$ 去做 attention，算出新的 $\alpha_1^1, \alpha_1^2, \alpha_1^3, \alpha_1^4$。
- 再做一次 softmax，得到 $\hat{\alpha}_1^t$。
- 再根据这些权重，对各个 $h$ 做加权和，得到 $c^1$。

![第二个 context：权重为 0.0、0.3、0.6、0.1，并以上一步输出的 c 作为下一步输入](slides/16_spell_second_token.webp)

这一步的例子是：

$$
\hat{\alpha}_1^1 = 0.0,\quad \hat{\alpha}_1^2 = 0.3,\quad \hat{\alpha}_1^3 = 0.6,\quad \hat{\alpha}_1^4 = 0.1
$$

$$
c^1 = \sum_{t} \hat{\alpha}_1^t h^t = 0.3\, h^2 + 0.6\, h^3 + 0.1\, h^4
$$

$c^1$ 成为 decoder 这一步的输入。

还有一件关键的事：**前一个时间步输出的字母，会变成下一个时间步的输入。** 图上，上一步输出的 **c** 被送进产生 $z^2$ 的那一步。所以这一步不只看 $c^1$，也看前一个时间步输出的 c，得到 $z^2$。再把 $z^2$ 变成一个分布，从中选出概率最大的 token，得到 **a**。

这就是**自回归（autoregressive）解码**：每一步的输出依赖此前已经写出的 token，以及当前 attention 取出的上下文。

### 5.2 继续拼出 cat，直到 EOS

![完整的 Spell：依次输出 c、a、t，最后输出 EOS](slides/17_spell_eos.webp)

这个过程反复继续：

1. 根据 $z^2$ 再做一次 attention，得到 $c^2$。图上后面几步不再把 attention 的内部过程画出来。
2. $c^2$ 和上一步输出的 **a** 一起得到 $z^3$，再产生一个新的分布，希望概率最大的是 **t**。这样就拼出了 **cat**。
3. 根据 $z^3$ 再产生新的 attention 结果 $c^3$。这个 attention 的结果就是 context vector，上下文向量。
4. 把 $c^3$ 再丢进 decoder。这时有一个特殊符号 **\<EOS\>**，代表识别结束（end of sentence）。
5. 如果这一步得到 **\<EOS\>**，就代表识别结束。decoder 已经把它想输出的东西都输出完了，得到语音识别的最终结果。

图上 decoder 的状态依次是 $z^0 \to z^1 \to z^2 \to z^3 \to z^4$，输入依次是 $c^0, c^1, c^2, c^3$，输出依次是 **c、a、t、\<EOS\>**。

以上都是在**假设模型参数已经知道**的前提下，讲如何使用模型做识别，也就是 decode。

![Spell 这一页注明：实际解码通常使用 Beam Search](slides/18_spell_beam_search_note.webp)

讲义在 Spell 的总图上写了一句：**Beam Search is usually used.** 每一步都取概率最大的 token，并不一定得到整句概率最大的结果。下一节专门讲 Beam Search。

---

## 6. Beam Search：不要只做贪心解码

解码时通常会做一件事情，叫做 **Beam Search**。老师说，作业里也会教大家做 Beam Search。程序已经帮你写好了，你主要是改一个参数，看看 beam size 不同会有什么结果。

### 6.1 贪心路径不一定是最好的路径

![Beam Search：红线是贪心解码，绿线才是最好的路径](slides/19_beam_search_greedy_vs_best.webp)

假设世界上只有两个 token，**A 和 B**，也就是 $V = 2$。实际上做语音识别时绝对不会只有两个 token。就算用英文字母做单位，也不止 26 个，至少还要加上空白和标点符号。这里只是为了把搜索树画清楚。

decoder 产生第一个 token 时，假设：

- A 的概率是 **0.6**
- B 的概率是 **0.4**

前面说过，解码时选概率最大的那一个。这叫做 **Greedy Decoding（贪心解码）**。

- 第一次 attention 之后，A 是 0.6，B 是 0.4，A 比较大，于是往左边走，输出 A。
- 输出的结果会成为下一次产生输出时的输入。第一个时间步 decode 出来的字母如果是 A，会影响到接下来 decode 的结果。
- 选择 A 和选择 B，后面看到的分布不一样。

如果选择了 A，假设下一个分布是 A 的概率 0.4、B 的概率 0.6，就选比较大的 B。再下一步，A 的概率 0.4、B 的概率 0.6，又选 B。于是贪心路径是：

$$
A \rightarrow B \rightarrow B
$$

讲义写明：**The red path is Greedy Decoding.** 每一次都选当前分布里概率最大的 token。贪心有时也会给出不错的结果，但可以做得更好。

**贪心的问题：它不一定能找到概率最大的那一个输出结果。**

假设第一个时间步选的不是 A，而是概率较低的 B（0.4）。选了 B 以后，第二次看到的分布就不一样了。

- 选了 A 以后，人生是一种发展，分布长成一个样子。
- 选了 B 以后，分布是另一个样子。假设接下来 B 的概率变成 **0.9**，再下一步 B 的概率也是 **0.9**。

如果走这一条路径，第一步先做一个牺牲，选一个概率比较小的 token，但接下来可以看到概率很大的 token。

把两条路径的概率乘起来比较（图上的条件概率）：

- 红色贪心路径：$0.6 \times 0.6 \times 0.6 = 0.216$
- 绿色路径：$0.4 \times 0.9 \times 0.9 = 0.324$

绿色路径的概率比较高。讲义写着：**The green path is the best one.**

老师用念博士班作比喻：左边那条路像没有去念，短时间内比较快乐，但后来也许没有那么快乐；右边那条路像决定去念，短时间内比较辛苦，但未来可能更好。整体来说，先做一个牺牲，可能得到比较好的结果。对应到解码：第一步不选当前最大的 token，后面反而可能走上概率更高的整条路径。

但是，实际上**没有办法真的搜寻过所有可能性**，找出概率最大的路径。token 种类一多、句子一长，路径数目是指数级的。讲义也写：**Not possible to check all the paths …**

解决这个问题的方法就叫 **Beam Search**。

### 6.2 每一步只保留最好的 B 条路径

![Beam Search：每一步保留 B 条最好的路径，例子中 beam size 等于 2](slides/20_beam_search_keep_best.webp)

Beam Search 的做法：

> **每一次都保留 $B$ 个最好的路径。**

讲义写作：**Keep B best pathes at each step**（原文拼写如此），并标明 **B (Beam size) = 2**。

以 beam size 等于 2 为例：

1. 一开始有两个可能：选 A，或选 B。现在只有两个可能，所以 A 和 B 都保留下来。
2. 选了 A 以后，接下来可以选 A 或 B；选了 B 以后，接下来也可以选 A 或 B。于是一共有 **4** 个可能：AA、AB、BA、BB。
3. 在这 4 个可能里，只保留**分数最高的两个**。假设 AB 和 BB 是这四个里面分数最高的两个，就把 AB 和 BB 保留下来，继续走。
4. AB 后面有两个选择，BB 后面也有两个选择，所以又是 4 个选择。再从这 4 个里保留分数最高的两条路径，继续走下去。

保留几条路径，就是 **beam size**。作业里会让大家调 beam size，老师举例可以设 **5、10、15、20**。

- 保留的路径越多，越有可能找出分数比较大的解码结果。
- 但保留的路径越多，**计算量也越大**。
- 所以 beam size 设多少，需要自己权衡、自己尝试。

路径的分数，就是这条路径上各步条件概率的乘积；实际实现里通常改用对数概率相加，避免连乘下溢。本讲没有展开这个实现细节，但后面展示 beam 结果的表格用的正是 **Log Probability**。

### 6.3 课堂问答：beam size 一定要固定吗

讲完 Teacher Forcing 之后，有同学提问，大意是：

> 前面的概率都很差、很偏的时候，最大概率的路径可能不在当前保留的候选里。能不能根据一些条件去调整？例如第一个时间步分布比较分散时把 beam 开大，分布差很多、很集中时把 beam 开小？

老师回答：**其实可以，有人这样做。** 刚才的 $B$ 指的是 beam 的大小，但也可以用别的条件来决定保留哪些路径。举例来说：看第一名的分数是多少，**比第一名分数低到只剩 90% 以下的，就把它丢掉**。完全可以这么做。

也就是说，固定保留 $B$ 条只是最常见的做法；也可以按“和当前最优分数的相对差距”来裁剪候选。

---

## 7. Training：交叉熵与 Teacher Forcing

![训练第一步：让正确字母 c 的概率越大越好，用 one-hot 与输出分布计算交叉熵](slides/21_training_first_token.webp)

接下来讲训练。

训练时，需要告诉机器：给这段声音，应该输出什么样的文字。训练资料要先准备好。假设输入一段声音，正确输出是 **cat** 这三个字母。

如果已经知道要输出 cat，就知道：在产生第一个分布时，希望 **c 的概率越大越好**。

实际做法是：

1. 把 c 表示成一个 **one-hot vector**。这个向量的长度和 token 的数量一样，只有对应到 c 的那一维是 1，其他维度都是 0。
2. 计算模型输出的分布和这个 one-hot 向量之间的 **cross entropy（交叉熵）**。
3. 训练目标是让这个交叉熵**越小越好**。

如果忘记交叉熵是什么，就记住：让输出分布和这个 one-hot 向量**越接近越好**。再直白一点：正确答案的第一个字母是 c，训练目标就是让第一个分布里 **c 的概率越大越好**。

对正确 token $y_t$，这一步的损失可以写成：

$$
\mathcal{L}_t = -\log p(y_t \mid y_{<t},\, x)
$$

整句的损失是各步交叉熵之和。最小化交叉熵，等价于最大化正确 token 的概率。

### 7.1 第二个字母，以及训练和测试的差别

![训练第二步：目标是让 a 的概率变大，并且使用正确答案 c，而不是模型自己上一步的输出](slides/22_training_teacher_forcing.webp)

接下来重复同样的步骤。这段声音已经被标注为 cat，所以第二个字母是 **a**。于是要让第二个分布产生 a 的概率越大越好。换句话说，把 a 表示成 one-hot，希望输出分布和 a 的 one-hot 之间的交叉熵越小越好。图上用向上的箭头标出 $p(a)$ 要变大。

训练时有一件事，和刚才讲的使用模型、做 decode 时不一样。

- decode 时，输出第二个分布之前，要参考第一个分布的输出结果：先产生第一个分布，选出概率最大的字母，把它变成第二个时间步的输入，再产生第二个分布。
- **训练时通常不这么做。**

训练时，会告诉机器：**在看到 a 之前，正确答案是什么。**

- 第一个时间步输出的结果是什么，并不重要。是错的还是对的，都不重要。
- 看正确答案里，在输出 a 之前已经有什么样的字母。如果是 c，就直接把这个 **c** 给 decoder，告诉它：现在看到 c，接下来应该产生 a。

图上明确标着 **Use ground truth**，并且写出 **Teacher Forcing**。

> 把正确的答案放进训练过程里，这件事叫做 **Teacher Forcing**。

老师说，这些在助教的程序里都已经实现好了。

### 7.2 为什么需要 Teacher Forcing

![如果用上一步自己的输出：训练初期输出错误的 x，后期改输出正确的 c，后面的网络会觉得之前的训练白费了](slides/23_why_teacher_forcing_previous_output.webp)

为什么 Teacher Forcing 是重要的步骤？

如果训练时拿**前一个时间步的输出**当作下一个时间步的输入，会发生什么？

- 训练一开始，模型参数是随机的。
- 所以一开始 decode 得非常烂，输出的东西乱七八糟。
- 第一个时间步本来应该输出 c，但它还不知道要输出 c，于是输出一个 **x**。
- 这个 x 变成第二个时间步的输入。
- 后面的 RNN 就会学到：**看到 x，接下来应该输出 a。** 实际上应该是看到 c，接下来输出 a。但一开始模型不知道要输出 c，所以它学到的是“看到 x 要输出 a”。

经过一连串训练以后，模型变厉害了。它知道第一个时间步的正确答案是 c，于是输出正确的 c，并告诉后面的 RNN：现在看到输入 c，你应该输出 a。

后面的 RNN 就会崩溃。它发现**之前的训练都白费了**：之前学到的都是“看到 x 要输出 a”，现在突然改成“看到 c 要输出 a”。它会抱怨：**你要输出 c，你要先讲，好吗？**

图上左侧标着 **incorrect x** 和 **Use previous output**，右侧在训练之后第一个输出变成 **correct c**，旁边的气泡写着“之前的訓練都白費了 ……”以及“你要輸出 c 你要先講，好嗎?”。

![改用 ground truth：不管前面自己输出什么，都把正确的 c 告诉下一步](slides/24_why_teacher_forcing_ground_truth.webp)

前面这个时间步会觉得很委屈。解决办法就是**先讲**：

- 不要管自己真正的输出。自己的输出可能是错的。
- 把**正确答案**拿进来，这就是“先讲”。
- 等于告诉第二个时间步：不管前面输出什么，它有可能是错的，不要理它。看正确答案是什么。正确答案是 c，那就专注学习**看到 c 产生 a** 这件事。

图上左右两边都从下面送入 **correct c**，并标注 **Use ground truth**。

这招叫做 **Teacher Forcing**。在训练这种有 encoder-decoder 架构的 sequence-to-sequence model 时，这是**关键的一步**。

补充一个工程上的名字：训练时一直喂正确答案，测试时却只能喂模型自己上一步的输出，两者看到的历史分布不一致。这种现象通常称为 **Exposure Bias（曝光偏差）**。本讲用“之前的训练都白费了”把这个矛盾讲清楚了，但课堂上没有使用 Exposure Bias 这个词。Teacher Forcing 解决的是训练不稳定、前后步骤互相配合不上的问题；它并不自动消除训练与测试时输入来源不同这件事。

---

## 8. 回到 Attention：context 有两种用法

![Back to Attention：左边的 context 留给下一个时间步，右边的 context 在当前时间步立刻使用](slides/25_back_to_attention_two_usages.webp)

回到 attention。刚才介绍 LAS 时，attention 是这样放进 decoder 的：

- 把 decoder 的 hidden state 拿出来做 attention。
- 产生出来的 context vector，是**下一个时间步**的输入。

其实还有另外一种使用 attention 结果的方式：

- 先把 $z^t$ 拿出来做 attention，得到 context vector $c^t$。
- 这个 context **不是留到下一个时间步才用**，而是在**这个时间步立刻使用**。
- 把 $c^t$ 和 $z^t$ 合起来，用来产生当前的输出分布。
- 下一个时间步产生 $z^{t+1}$ 之后，$z^{t+1}$ 再给出 $c^{t+1}$，并立刻影响这个时间步的结果。

图上左边引用 **Bahdanau et al., ICLR'15**，右边引用 **Luong et al., EMNLP'15**。

两种方式的差异就是：

> attention 得到的结果，是**下一个时间步再使用**，还是**这个时间步立刻使用**。

到底哪一个比较好，老师说不好说。

![第一篇相关工作两种都用：我全都要](slides/26_back_to_attention_both.webp)

但他可以告诉大家，比较早的那篇把 seq2seq 用到语音识别上的论文用的是哪一种。答案是：**我全都要**，两种都用。出处标为 **Chan et al., ICASSP'16**。

做法是：有了 $z^t$ 之后做 attention，得到 context vector $c^t$。

- $c^t$ 一方面影响**现在的输出**；
- 另一方面也影响**下一个时间步**的计算。

所以这个 context vector $c$ 有两个作用：这个时间步会被用一次，下一个时间步还会再被用一次。比较早的语音 seq2seq 论文，就是把两种 attention 用法都放上去。

---

## 9. 语音里的 attention 应该从左往右走

![语音识别中，期待 attention 的峰值随输出 token 从左向右移动](slides/27_attention_left_to_right.webp)

把带 attention 的 seq2seq 用在语音识别上好不好？老师说，他第一次看到有人这么用时，觉得**会不会太过头了，有点像杀鸡用牛刀**。

原因是：这种带 attention 的 seq2seq 最早用在**机器翻译**上。翻译时，输入和输出**没有一致的对应关系**：

- 翻译结果的第一个词，可能来自输入句子的最后一个词；
- 输出的最后一个词，也可能来自输入的第一个词。

所以需要 attention，让 decoder 自己从 encoder 那边寻找现在要 decode 哪一个词。

但对语音来说，这样做好像太多了。因为：

- 要 decode 第一个词、第一个字母，看的就是声音讯号的**最前面**；
- 接下来往右移一点，产生第二个字母；
- 再往右移一点，产生第三个字母。

语音的输入和输出大体上是**单调、从左到右**对齐的。attention 这种弹性很大的机制，在语音上好像不太需要。

我们会期待 attention 的权重 $\alpha$ **由左到右移动**：

- 产生第 1 个 token 时，分布可能在 $h^1, h^2$ 最大；
- 产生第 2 个 token 时，可能在 $h^2, h^3$ 最大；
- 产生第 3 个 token 时，可能在 $h^3, h^4$ 最大。

当然，训练时不见得会把这个约束告诉模型，所以 $\alpha$ **可以自由乱跳**。老师觉得，这好像给了模型过分强大、而且并不必要的能力。

如果 $\alpha$ 乱跳，例如：

- 一开始觉得该看 $h^3, h^4$；
- 接下来又觉得该看 $h^1, h^2$；
- 再接下来又觉得 $h^1$ 到 $h^4$ 都该看；

那就显然有问题，不应该是这个样子。做语音识别时，attention 应该由左向右改变。如果乱跳，就是怪怪的。

### 9.1 Location-aware attention

![Location-aware attention：当前匹配还要看上一步 attention 在附近位置的历史](slides/28_location_aware_attention.webp)

第一篇用 seq2seq 加 attention、也就是用这类方法做语音识别的论文，作者也这么觉得，于是加了一个机制。讲义标题是 **Location-aware attention**，出处 **Chorowski et al., NIPS'15**。页角还写着：原始论文难以理解，感谢刘浩然同学指点。

这个机制的想法是：做语音识别时，attention **不能随便乱跳**。当前的 attention，要考虑**前一个时间步得到的 attention**。

一般熟悉的 attention 里，有一个函数，输入 $h$ 和 $z$，输出 $\alpha$。Location-aware attention 不是只看这两个。

假设现在要用 $z^1$ 和 $h^2$ 计算 attention，得到 $\alpha_1^2$：

1. 把**前一个时间步**得到的那些 attention 权重拿出来，也就是产生第 1 个 token 时的 $\hat{\alpha}_0^1, \hat{\alpha}_0^2, \hat{\alpha}_0^3, \hat{\alpha}_0^4$。
2. 现在考虑的是 $h^2$，就以上一步在位置 2 附近的权重为中心，**前面取一些、后面取一些**，取出一个 window 里的权重。这里“相关”指的是 location 很接近。
3. 这个 window 变成一个向量，图上称为 **process history**。
4. 把这个向量通过一个变换，得到一个新的向量。
5. 再把这个向量当作 match 函数的输入。

于是现在的 match **不只看 $z$ 和 $h$**，还会看前一个时间步在附近位置得到了什么样的 attention 权重，合起来才得到当前的 $\alpha$。

这样，模型就可能学到：因为考虑了过去的 attention，**每次 attention 都应该往右移一点**。

这就是 Location-aware attention。它把“语音对齐应当单调向右”这个先验，放进了 attention 的计算里。

---

## 10. LAS 到底 work 不 work

![早期结果：TIMIT 上接近但没有超过传统深度模型；300 小时语料上的错误率仍然很高](slides/29_las_does_it_work.webp)

LAS 到底 work 不 work？老师说，现在很多人都用 LAS，作业也是用 LAS。但在五六年前，听起来好像不太会 work。

### 10.1 TIMIT：接近传统方法，但任务还不是真正的文字识别

最早的一篇论文做在 **TIMIT** 上，得到的结果老师觉得还蛮惊人的。下面是论文里的表格，数字是错误率，**越小越好**。

| Model | Dev | Test |
|---|---:|---:|
| Baseline Model | 15.9% | 18.7% |
| Baseline + Conv. Features | 16.1% | 18.0% |
| Baseline + Conv. Features + Smooth Focus | 15.8% | **17.6%** |
| RNN Transducer [16] | N/A | 17.7% |
| HMM over Time and Frequency Convolutional Net [25] | 13.9% | **16.7%** |

出处：Chorowski et al., NIPS'15。

怎么读这张表：

- 上面几个数字是这类 attention 模型跑出来的结果。最好的一项是 Baseline + Conv. Features + Smooth Focus，Test 为 **17.6%**。
- 最下面的 **16.7%** 是传统方法：不是用 LAS，但也用了深度学习的语音识别。
- 所以当时 LAS **打不赢传统方法，但是已经颇接近**。

还有一个限制：TIMIT 上的任务**并不是真正的语音识别**。它要求系统产生的是 **phoneme（音素）**，不是人可以直接阅读的文字。所以在 TIMIT 上可以 work 的东西，不一定能用到真正要输出文字的语音识别上。

### 10.2 300 小时：错误率很高，系统其实没有识别起来

后来有人在真正的语音识别上，让机器产生文字。训练资料是 **300 小时**。下面这些都是用 LAS 跑出来的结果。

| Step | Splicing | Space | CHM | SWB | Avg |
|---|---|---|---:|---:|---:|
| 1 | ±5 | feature | 62.7 | 47.6 | 55.2 |
| 2 | ±5 | feature | 61.3 | 40.8 | 51.1 |
| 3 | ±5 | feature | 59.9 | **38.8** | **49.4** |
| 4 | ±5 | feature | 60.2 | 41.7 | 51.0 |
| 1 | ±7 | feature | 65.5 | 47.6 | 56.6 |
| 2 | ±7 | feature | 59.9 | 41.7 | 50.9 |
| 3 | ±7 | feature | 59.8 | 40.3 | 50.1 |
| 4 | ±7 | feature | 60.0 | 43.0 | 51.6 |
| 2 | ±5 | hidden | 60.7 | 42.3 | 51.5 |
| 3 | ±5 | hidden | 58.9 | 41.7 | 50.3 |

出处：Lu et al., INTERSPEECH'15。

在 **Switchboard（SWB）** 上，比较好的错误率是 **38.8%**。38.8% 是好还是不好？这篇论文并没有把 LAS 和传统方法放在一起比较，外行人不知道它好不好。

老师告诉大家：一年前，在同一个 corpus 上，已经看到 **10.4%** 的错误率。讲义左侧写着 **10.4% on SWB …**，出处 Soltau et al., ICASSP'14。

所以可见，当时这套系统**整个是坏掉的，没有识别起来**。38.8% 远差于已经达到的 10.4%。

### 10.3 2000 小时与 12500 小时：后来起飞了

![后来的结果：2000 小时上 LAS 已经能做，12500 小时上 LAS 超过传统系统，而且模型更小](slides/30_las_yes_it_works.webp)

过了一年之后，结果就起飞了。

**2000 小时**，Google，Chan et al., ICASSP'16：

| Model | Clean WER | Noisy WER |
|---|---:|---:|
| CLDNN-HMM [22] | 8.0 | 8.9 |
| LAS | 14.1 | 16.5 |
| LAS + LM Rescoring | **10.3** | **12.0** |

- LAS 加上语言模型重打分之后，最好可以做到 **10.3%** 和 **12.0%** 的错误率。
- 他们内部更好的、不是 LAS 的传统深度学习系统，可以得到 **8.0%** 和 **8.9%**。
- 所以 LAS 和传统系统**还有一段差距**。
- 但 16 年大家看到这个结果时的反应是：这样居然也做得起来。

**12500 小时**，Google，Chiu et al., ICASSP 2018：

| Exp-ID | Model | VS/D | 1st pass Model Size |
|---|---|---|---|
| E8 | Proposed | **5.6/4.1** | **0.4 GB** |
| E9 | Conventional LFR system | 6.7/5.0 | 0.1 GB (AM) + 2.2 GB (PM) + 4.9 GB (LM) = **7.2 GB** |

- 用 12500 小时训练的 LAS，可以得到 **5.6%** 和 **4.1%** 的错误率。这是两个不同的测试条件，错误率已经很低。
- 他们内部最好的、不是端到端的传统语音识别系统，是 **6.7%** 和 **5.0%**。
- 经过很长时间的努力，加上各种训练模型的技巧，**LAS 有机会赢过传统方法**。

这篇 Google 论文还强调了端到端模型的一个优势：**模型可以缩得很小**。

- 传统系统有 acoustic model、pronunciation model 和 language model。这些模型当时也都可以是深度学习的，但合起来非常大，论文写的是 **7.2 GB**：0.1 GB（AM）+ 2.2 GB（PM）+ 4.9 GB（LM）。
- 如果用 LAS，把这些模型原本分开承担的事情都放进一个 neural network，达到一种压缩效果。
- LAS 的模型是 **0.4 GB**。

老师特别说：大家都以为神经网络模型比较大，**不是的，它的模型比较小**。

---

## 11. LAS 学到的 attention，以及 beam 里的 AAA 与 triple A

![Google 论文中的 attention 从左到右对齐；beam 的前几名分别是 aaa 和 triple a](slides/31_attention_alignment_and_beam.webp)

再看 LAS 的 attention。这是 Google 论文里的图。

LAS 的 attention 看起来通常都蛮合理的：

- 给 LAS 听一段声音，它开始输出文字，每次只输出一个字符。
- 它先在对应的位置输出 **h**，然后输出 **o**，再输出 **w**，产生单词 **how**。
- 接下来它会**自动产生空白** \<space\>，再产生 n、o、t，以及后面的字符。
- 这段话是一个绕口令。老师说听不懂没关系，不重要。

这张图想显示的是：**attention 由左往右好好地跑出来**，和我们想象中语音识别该有的 attention 一样。

有趣的是，图上写着：**Location-aware attention is not used here.** 没有使用 location-aware attention，机器自己学得到 attention 应该长什么样子。虽然好像是杀鸡用牛刀，但就算用了牛刀也没有关系，**机器自己学得到正确的 attention**。

同一篇论文还报告了一个有趣的结果。有一句话是 **call aaa roadside assistance**。AAA 不是什么叫声，而是一家道路救援公司的名字。有人不确定原始句子到底是说 AAA，还是 triple A。

Google 说，这句话的识别结果里，用 beam search 找出来的分数最高的几条路径，前面两条分别是 **call aaa roadside assistance** 和 **call triple a roadside assistance**。

| Beam | Text | Log Probability | WER |
|---|---|---:|---:|
| Truth | call aaa roadside assistance | - | - |
| 1 | call aaa roadside assistance | -0.5740 | 0.00 |
| 2 | call triple a roadside assistance | -1.5399 | 50.00 |
| 3 | call trip way roadside assistance | -3.5012 | 50.00 |
| 4 | call xxx roadside assistance | -4.4375 | 25.00 |

很神奇的地方在于：**AAA 和 triple A 的写法完全不同，读音却对应同一段声音。** 机器知道 AAA 和 triple A 可以对应到一样的声音讯号，而且是自己学到的。所以 LAS 可以学到很复杂的、输入声音和输出文字之间的关系。

### 11.1 课堂问答：听到一个 A，会不会输出 AAA

有同学问：如果他说的是一个 A，模型有没有可能输出 AAA？

老师说不知道，这是模型自己学的。到时候可以在作业里自己试试看，它会跑出什么样的 attention。老师也说，他自己也不知道这里应该跑出什么样的 attention，但模型学得到。

### 11.2 课堂问答：还要不要另外加 language model

另一位同学问：课上还没有讲到 language model，是不是要把 language model 加到语音识别里面？

老师回答：

- 如果用 LAS，**decoder 本身就承担了 language model 的角色**。
- 所以做 LAS **不见得需要再加 language model**。
- 但在作业里，再加上 language model，performance 会再稍微好一点。
- **没加 language model，其实也不会坏掉。** 这是 LAS 神奇的地方。

这和前面 2000 小时那张表一致：LAS 单独是 14.1 / 16.5，加上 LM Rescoring 之后变成 10.3 / 12.0。语言模型有帮助，但不是 LAS 能工作的前提。

---

## 12. 台语语音辨识加中文翻译：直接用 LAS 硬 train 一发

![台语语音辨识若输出台语文字，多数人看不懂；改成辨识加中文翻译，把“母湯”变成“不行”](slides/32_hokkien_translation.webp)

刚才说到，LAS 可以学到很复杂的声音和输出文字之间的关系。用这样的技术，可以做什么事？可以做**台语（闽南语、Hokkien）的语音识别**。实验结果由李仲翊同学提供。

台语虽然有文字，但**多数人其实不见得看得懂台语文字**。如果直接把台语声音对应到台语文字，例如有人说“母湯”，系统输出“母湯”，看的人不知道在说什么。图上这个结果旁边写着“看不懂 …”。

所以期待的是：机器听到台语语音之后，**稍微做一些像翻译的事情**。它不是直接把台语声音对到台语文字，而是翻译成一般人比较容易阅读的中文。

- 说“母湯”，能不能输出“不行”？
- 说“红胎”，如果输出成台语写法就很奇怪；能不能在听到“红胎”时，自动输出“台风”？

这件事怎么做？**用 LAS 硬 train 一发就好了。**

同学去爬了 YouTube 上的乡土剧，大约 **1500 小时**。乡土剧里是**台语语音配中文字幕**，然后直接用 LAS 训练下去。

![背景音乐、字幕不对齐都不管，也不使用台罗拼音，只用深度学习硬 train 一发](slides/33_hokkien_hard_train.webp)

可能会有这些担心，老师的态度是：

| 问题 | 课堂上的处理 |
|---|---|
| YouTube 乡土剧有很多背景音乐和音效 | **不管** |
| 字幕有时和声音没有对齐 | **不管** |
| 台语有拼音，例如台罗拼音。也许先把声音转成台罗拼音，再转成中文，会比较好做 | 老师说自己也不熟台罗拼音，所以没有用。讲义写着 **不會 QQ …** |

结论写在图上：**只有用深度學習 “硬train一發”**。

![台语转中文的结果，正确率 62.1%，并列出成功和失败的例子](slides/34_hokkien_results.webp)

这样硬 train 一发，结果怎么样？

- 在一批连续剧上训练，再拿**新的连续剧**来做。
- 正确率大约 **62%**。讲义写的是 **Accuracy = 62.1%**。
- 老师说，它还是有学到一些东西的。

课堂播放了几句台语，并给出机器输出：

1. 第一句声音比较小声，老师帮大家念了一次。如果直接把声音转成台语文字，大意是“你的身体不堪”。机器的输出是 **你的身體撐不住**。它不是把“不堪”逐字翻成某个对应字，而是知道“不堪”在这里要表达成“撑不住”。
2. 第二句，机器听到的台语如果逐字转写，并不会变成通顺的中文。它输出的是 **沒事你為什麼要請假**。老师说，机器知道那几个台语音节，不应该逐字对应，而应该输出“没事”。
3. 第三句，老师本来听起来觉得应该是“要生了嗎”。机器输出 **要生了嗎**，但正解是 **不會膩嗎**。听起来有点像“要生了嗎”，所以这是一个错误例子。老师说，demo 时会特别放犯错的例子，说明离真正做好还有距离。
4. 第四句需要做倒装。正确的中文应该是 **我拜託廠長了**。机器输出的是 **我有幫廠長拜託**，语意不对。机器不太能够处理这么难的倒装，它没有学会。

这些结果说明：**硬 train 一发，还是有学到一些东西**，包括把台语说法转成意思相当、但字面并不逐字对应的中文。同时也说明，遇到听起来相近的句子、或者需要调整语序的句子，它仍然会错。

---

## 13. LAS 的局限：不能一边听一边输出

![LAS 的局限：要听完整段输入才输出第一个 token，而用户期待在线识别](slides/35_limitation_of_las.webp)

LAS 虽然很强，但它有没有解决语音识别的全部问题？**其实还没有。**

讲义列出两点：

- **LAS outputs the first token after listening the whole input.** LAS 要听完整段输入之后，才输出第一个 token。
- **Users expect on-line speech recognition.** 用户期待的是在线语音识别。

什么叫 online 语音识别？就是**一边听，一边做识别**。

例如一句话是“今天的天氣非常好”：

- 说完“今天”，就输出一点结果；
- 再说下去，再输出一点结果；
- 听到“天氣”，再输出一点；
- 听到“非常”，再输出一点；
- 听到“好”，再输出一点。

用户期待机器**不是听完整句话、再等一下，才输出结果**。看手机上的语音识别，往往是一边说，一边已经输出一点东西，至少让人觉得它有在听。如果一定要讲完一整句话才输出，使用体验会很差。

原来的 LAS 能不能做到一边听一边输出？**不能。**

回想原来的 LAS 怎么运作：

- decoder 要先等 encoder **把整个句子听完**；
- 然后 decoder 再去做 attention。
- **整个句子没听完之前，没有办法做 attention**，因为 attention 要在整段 encoder 输出上计算权重。

如果这句话要讲 10 秒，机器就得先把 10 秒的声音都听完，才能开始做识别。它没办法一边听一边识别。

讲义的结论是：**LAS is not the final solution of ASR!**

接下来要讲的模型，就是想解决 LAS 的这个问题，看看能不能让机器一边听、一边做语音识别。老师在这里宣布休息 10 分钟。

---

## 14. 核心直觉与工程经验

1. **LAS 就是带 attention 的 encoder-decoder。** Listen 负责把声学特征变成高层表示，Attend 负责每一步从这串表示里取出当前需要的上下文，Spell 负责自回归地写出 token，直到 EOS。不要只说 seq2seq，因为 CTC、RNN-T 等也都是序列到序列。

2. **编码器的目标是留下内容、去掉干扰。** 期待 $h$ 去掉说话人差异和噪声。RNN、双向 RNN、1-D CNN、CNN+RNN、Self-attention 都可以当 Listener。CNN 叠得越深，高层看到的时间范围越长。

3. **语音序列太长，下采样几乎是必需的。** 一秒大约 100 个声学向量，相邻帧又很冗余。Pyramid RNN 把相邻向量合并，Pooling over time 从相邻向量里挑一个，TDNN / dilated CNN 跳过窗口中间的位置，Truncated Self-attention 只在局部范围内注意。Google 的经验是：不知道下采样时，正常 RNN 训练好几个月都起不来。

4. **Attention 是用 query 去资料库里做匹配。** $z$ 是关键字，$h$ 是资料库。match 可以是 dot-product，也可以是 additive。分数经过 softmax 变成总和为 1 的权重，再对 $h$ 加权求和得到 context vector。

5. **Spell 是自回归的。** 当前步既看当前的 context，也看上一步输出的 token。第一个 token 由 $c^0$ 决定；之后每一步用新的 hidden state 重新 attention。输出 EOS 才结束。token 单位可以是字母、音素、字或词，输出分布的维度等于词表大小 $V$。

6. **每一步取最大，不等于整句概率最大。** 贪心可能因为第一步选了局部最优，错过后面概率更高的路径。课堂例子里，贪心路径概率是 $0.6^3=0.216$，先选较小概率的路径是 $0.4\times 0.9\times 0.9=0.324$。Beam Search 每一步保留 $B$ 条最好路径。$B$ 越大越可能找到高分路径，但计算量越大。也可以不固定 $B$，而丢掉比第一名差太多的候选。

7. **训练用交叉熵，并且用 Teacher Forcing。** 每一步让正确 token 的概率越大越好。训练时下一步的输入用正确答案，而不是模型自己上一步可能错误的输出。否则初期学到的是“看到错误输入该输出什么”，后期模型开始输出正确 token 之后，后面的步骤会对不上。这是 encoder-decoder 训练的关键步骤。训练喂标准答案、测试喂自己的输出，这种不一致就是常说的 Exposure Bias。

8. **context 可以在当前步用，也可以留给下一步用，也可以两种都用。** 早期语音 seq2seq 论文选择两种都用。

9. **语音 attention 应当大致从左到右。** 翻译需要任意对齐，语音则大体单调。Location-aware attention 把上一步 attention 的局部历史加入当前 match，帮助模型学会逐步右移。但后来的实验表明，即使不用 location-aware attention，模型也可以自己学出从左到右的对齐。

10. **LAS 不是一开始就赢。** TIMIT 上接近但没有超过传统深度模型，而且 TIMIT 评的是音素。300 小时上 SWB 错误率 38.8%，远差于当时已有的 10.4%。2000 小时上 LAS + LM rescoring 做到 10.3 / 12.0，仍差于传统系统的 8.0 / 8.9。12500 小时上做到 5.6 / 4.1，超过传统系统的 6.7 / 5.0，而且模型只有 0.4 GB，传统系统合计 7.2 GB。数据量和训练技巧足够时，端到端模型可以又准又小。

11. **decoder 自己就能充当语言模型。** LAS 可以学到 AAA 和 triple A 对应同一段声音这种复杂关系。额外加 language model 往往还能再好一点，但不加也不会让系统坏掉。

12. **输入输出不必是同一种文字。** 台语语音配中文字幕，约 1500 小时，不管背景音乐、不管字幕是否对齐、不用台罗拼音，直接用 LAS 训练，正确率仍有 62.1%。它能把意思转成通顺中文，但相近发音和倒装仍然会错。

13. **LAS 的根本局限是非在线。** attention 要看完整段 encoder 输出，所以必须听完整句才能输出第一个 token。用户期待一边说一边出字。后续模型要解决的就是这个在线识别问题。

---

## 15. 公式与数字核对 / 口播勘误

### 15.1 公式

| 内容 | 正文写法 | 依据 |
|---|---|---|
| Dot-product attention | $\alpha = (W^h h)^{\top} (W^z z)$ | 讲义画出 $h$、$z$ 分别经过 $W^h$、$W^z$，再做点积得到 $\alpha$ |
| Additive attention | $\alpha = W^{\top}\tanh(W^h h + W^z z)$ | 讲义画出两路线性变换相加、经过 tanh、再得到 $\alpha$ |
| 注意力权重 | softmax 后总和为 1 | 口播与讲义 |
| 第一个 context | $c^0 = \sum_i \hat{\alpha}_0^i h^i = 0.5 h^1 + 0.5 h^2$ | 讲义数字 0.5、0.5、0.0、0.0 |
| 第二个 context | $c^1 = \sum_t \hat{\alpha}_1^t h^t = 0.3 h^2 + 0.6 h^3 + 0.1 h^4$ | 讲义数字 0.0、0.3、0.6、0.1 |
| 训练目标 | 最小化输出分布与正确 token 的 one-hot 之间的交叉熵 | 口播与 Training 页 |

### 15.2 数字

| 项目 | 核对结果 |
|---|---|
| 声学特征速率 | 口播：一秒钟大约 100 个向量 |
| 第一步输出分布 | a 0.0，b 0.1，c 0.6，d 0.1，输出 c |
| Beam 例子 | $V=2$；第一步 A 0.6、B 0.4；贪心后续两步都是 B 0.6；另一条路第一步 B 0.4，后两步 B 0.9 |
| 路径概率 | 按图上条件概率计算：贪心 $0.216$，另一条 $0.324$。这是根据图上数字算出的，不是口播直接给出的乘积 |
| beam size 作业例子 | 转写为“501520”，按口语理解为 5、10、15、20 |
| TIMIT Test | LAS 一类最好 17.6%；传统 HMM over Time and Frequency Convolutional Net 16.7% |
| 300 小时 SWB | 表中较好值 38.8%；对照一年前 Soltau et al. 的 10.4% |
| 2000 小时 | CLDNN-HMM 8.0 / 8.9；LAS 14.1 / 16.5；LAS + LM Rescoring 10.3 / 12.0 |
| 12500 小时 | Proposed 5.6/4.1，0.4 GB；Conventional 表格为 6.7/5.0，合计 7.2 GB |
| 台语实验 | 约 1500 小时；Accuracy = 62.1% |
| AAA 例子 | beam 1：call aaa roadside assistance，log prob -0.5740，WER 0.00；beam 2：call triple a roadside assistance，log prob -1.5399，WER 50.00 |

### 15.3 口播与讲义不一致之处

1. **12500 小时传统系统的第二个错误率。** 口播说传统系统是 **6.7 跟 5.6**。讲义表格写的是 **6.7/5.0**。笔记正文采用讲义数字 6.7/5.0，并在此记录口播差异。无论用哪一个，结论不变：Proposed 的 5.6/4.1 低于传统系统。

2. **LAS 原始论文的年份。** 口播在讲 Pyramid RNN 时说，LAS 原始论文发表在 **16 年**。讲义把 Listen, Attend, and Spell 标为 **Chorowski et al., NIPS'15**；Pyramid RNN 和 2000 小时结果则标为 **Chan et al., ICASSP'16**。课堂上把这几篇都放在 LAS 这条线上讲。阅读时以各页标注的出处为准：下采样 Pyramid RNN 对应 Chan et al., ICASSP'16。

3. **“LAS 原始论文”与 Chorowski 论文。** 名称 Listen, Attend and Spell 通常对应 Chan et al., ICASSP 2016；Chorowski et al., NIPS 2015 的题目是 attention-based models。讲义仍把 LAS 这一条列在 Chorowski et al., NIPS'15 后面，并注明它是 typical seq2seq with attention。笔记保留讲义的标注，不把两者强行改成同一篇。

4. **台语正确率。** 口播说大约 62%，讲义写 Accuracy = 62.1%。两者一致，精确值以讲义 62.1% 为准。

5. **转写中的专有名词。** 本地转写经常把 LAS 识别成“LOS”、把 encoder 识别成“co”、把 greedy 识别成“ready”、把 beam 识别成“冰”。这些是转写错误，不是老师的说法。笔记按讲义和上下文恢复为 LAS、encoder、greedy、beam。

6. **Exposure Bias。** 这个术语不是本讲口播内容，是对 Teacher Forcing 所处理的训练/测试不一致现象的通行称呼，已在正文标明。
