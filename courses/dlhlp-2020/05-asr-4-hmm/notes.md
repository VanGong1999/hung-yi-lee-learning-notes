# 李宏毅《DLHLP 2020》第 05 讲：Speech Recognition (4/7) - HMM (optional)

- 视频：https://www.youtube.com/watch?v=XWTGY_PNABo
- 时长：39:02
- 讲者：李宏毅（Hung-yi Lee）
- 课程投影片：视频简介给出的 ASR2 (v6).pdf
- 本讲主题：**从 Hidden Markov Model（HMM，隐马尔可夫模型）的观点看语音识别**。前几讲从 seq2seq 的观点介绍了 LAS、CTC、RNN-T 等端到端模型。这一讲回到深度学习普及之前的传统做法，讲清楚 **HMM 如何把 $P(X\mid Y)$ 建模成声学模型**，以及后来人们怎样把深度学习塞进这套系统：**Tandem** 和 **DNN-HMM Hybrid**。最后用微软、IBM 在 Switchboard 上达到 human parity 的结果，说明当时这些突破用的正是 hybrid 系统。

![课程标题页：Speech Recognition，李宏毅](slides/01_title.webp)

老师开场说：今天继续讲语音识别。上周是从 **sequence-to-sequence** 的观点，看今天做语音识别时那些 **end-to-end、全部都用 neural network** 的模型。其中比较常用、比较知名的几个是 **LAS、CTC 和 RNN-T**。

今天要从 **HMM** 开始，看看今天这些技术和 HMM 有什么样的关系。老师说，会发现这些**“远古的血脉”还在今天的技术中流淌**。接下来坐时光机，**回到至少 10 年之前**，看看在还没有 deep learning 的时候，人们是怎么看待语音识别这个问题的。

---

## 1. 回顾：上周的 seq2seq 观点

![上周回顾：LAS、CTC、RNA、RNN-T、Neural Transducer、MoChA](slides/02_last_time.webp)

投影片 “Last Time” 把上一阶段的模型排在一起：

| 模型 | 投影片上的一句话 |
|---|---|
| **LAS** | 就是 seq2seq |
| **CTC** | decoder 是 linear classifier 的 seq2seq |
| **RNA** | 输入一个东西就要输出一个东西的 seq2seq |
| **RNN-T** | 输入一个东西可以输出多个东西的 seq2seq |
| **Neural Transducer** | 每次输入一个 window 的 RNN-T |
| **MoChA** | window 移动伸缩自如的 Neural Transducer |

这些模型的共同点是：**直接用神经网络去建模“给定声音，输出文字”这件事**。本讲换一个更早的统计观点。

---

## 2. 两种观点：Seq-to-seq 与 HMM

![两种观点：左边 Seq-to-seq，右边 HMM 的状态格子图](slides/03_two_points_of_views.webp)

投影片 “Two Points of Views” 左右对照：

- 左边是 **Seq-to-seq**：machine、learning 进入一串绿色模块，模块之间有循环箭头，上方依次输出“機、器、學、習、!!!”。
- 右边是 **HMM**：纵轴是状态 $1, 2, 3, \dots, N$，横轴是时间 $1, 2, 3, \dots, t, \dots, T$，格子上画出从左到右、允许停留或前进的路径；下方是观测 $o_1, o_2, o_3, \dots, o_t, \dots, o_T$ 以及对应的声音波形。图的来源标注为**李琳山老师《數位語音處理概論》**。红框圈出的就是今天要讲的 HMM。

**两种观点看的是同一个问题**：输入一串声学特征，输出一串文字。差别在于中间怎么拆。seq2seq 直接学 $P(Y\mid X)$；HMM 这条路线先用贝叶斯公式把问题拆成声学模型和语言模型，再把文字序列换成更细的 **state sequence**。

---

## 3. 用统计模型做语音识别

### 3.1 目标：找出概率最大的 token sequence

![HMM：贝叶斯公式把 P(Y|X) 拆成声学模型与语言模型](slides/04_hmm_bayes_acoustic_language_model.webp)

语音识别就是：**输入一串 vector $X$，产生一串 token $Y$**。

过去把这个问题想成可以用统计模型来解。如果能够统计出

$$
P(Y\mid X)
$$

也就是：**给定一段 feature sequence，产生某一个 token sequence 的概率**，那么做识别时唯一要做的事情就是：

1. **穷举所有可能的 $Y$**，也就是所有可能的 token sequence；
2. 看哪一个 $Y$ 代进这个概率模型后算出来的概率最大；
3. 这个 $Y$ 就是语音识别的结果。

写成公式就是：

$$
Y^{*} = \arg\max_{Y} P(Y\mid X)
$$

老师指出：**今天这些 end-to-end 模型，LAS、CTC、RNN-T 等等，其实都可以看作是在试图 model 这个 $P(Y\mid X)$**。这件事后面还会再提到。

### 3.2 为什么不能真的穷举所有 $Y$：Decode

看到这个式子，自然会问：**怎么可能穷举所有可能的 $Y$？** 如果 $Y$ 是所有可能的 token sequence，数量太多了，不可能把每一个都拿去算概率。

这件事需要**比较好的算法，透过一些 approximation（近似）才能做到**。老师说这不是今天会讲的内容。过去如果要做这个题目，往往没有那么容易，**可能是一本硕士论文，甚至博士论文等级的问题**。

**找概率最大的 $Y$ 这件事，往往叫做 decode，也就是解码。** 这个词应该是从通讯那边来的专有名词：看到 $X$ 之后，找出哪一个 $Y$ 的概率最大，就叫做解码。

### 3.3 贝叶斯公式：声学模型与语言模型

$P(Y\mid X)$ 可以根据**贝叶斯定理**拆开：

$$
P(Y\mid X) = \frac{P(X\mid Y)\,P(Y)}{P(X)}
$$

于是

$$
\begin{aligned}
Y^{*}
&= \arg\max_{Y} P(Y\mid X) \\
&= \arg\max_{Y} \frac{P(X\mid Y)\,P(Y)}{P(X)} \\
&= \arg\max_{Y} P(X\mid Y)\,P(Y)
\end{aligned}
$$

**$P(X)$ 和求解这个 $\arg\max$ 问题没有关系**，因为对所有候选 $Y$ 来说它都一样，所以可以把 $P(X)$ 拿掉。剩下要做的事情，就是找一个 $Y$，让

$$
P(X\mid Y)\,P(Y)
$$

最大。

- 前面这一项 **$P(X\mid Y)$ 叫做 Acoustic Model（声学模型）**。
- 后面这一项 **$P(Y)$ 叫做 Language Model（语言模型）**。

老师说，这样的式子大家一定在很多地方反复看过。**过去声学模型常用的就是 HMM，也就是 Hidden Markov Model。** 语言模型之后的课会讲到。

关于语言模型，老师补充了一个容易误会的地方：

- 表面上看，如果用 Hidden Markov Model，**必须搭配 language model**，才符合这里讲的式子。
- 一般的 end-to-end model 直接在建模 $P(Y\mid X)$，所以**也许不需要** language model。
- **但事实上，对一般的 end-to-end model 而言，虽然已经直接在 model $P(Y\mid X)$，加上 language model 往往还是有用的。** 这一点之后会讲。

接下来看 HMM 是怎么回事。老师说不会花太多时间，大概 10 分钟，很快看过去 HMM 是怎么回事，以及它和现在这些技术有什么样的关联。

---

## 4. HMM 的建模单位：从 token 到 Phoneme、Tri-phone、State

![从 token 序列到 phoneme、tri-phone，再切成 state](slides/05_phoneme_triphone_state.webp)

之前课程讲了很多种 token：可以拿 **character** 当 token，也可以拿 **word** 当 token。**这些单位对 Hidden Markov Model 来说都太大了。**

所以 HMM 真正考虑的不是 token sequence。它要把 token sequence 转成一个 **state sequence**，也就是把

$$
P(X\mid Y)
$$

转成

$$
P(X\mid S)
$$

这里 **$Y$ 代表 token sequence，$S$ 代表 state sequence**。投影片上写着：

> A token sequence Y corresponds to a sequence of states S

**State 是人定义的，它是一个比 phoneme（音素）还要小的单位。** Phoneme 是发音的基本单位，但 HMM 里用的 state，是比发音的基本单位还要更小的东西。

### 4.1 从句子到 phoneme

投影片的例子是句子：

> what do you think

这就是 $Y$。可以把它拆成 phoneme sequence。**要有一个词典才办得到**：查表就知道每一个词汇对应的 phoneme sequence。投影片上的 phoneme 是：

$$
\text{hh w aa t} \quad \text{d uw} \quad \text{y uw} \quad \text{th ih ng k}
$$

分别对应 what、do、you、think。

### 4.2 Tri-phone 不是“三个 phoneme 连在一起”

每一个 phoneme 都会受到**前后 context** 的影响。例如 “do” 有一个 **uw** 的音，“you” 也有一个 **uw** 的音，但这两个 uw 的发音有点不一样，它们会受到前后出现的 phoneme 的影响。

所以会用一个东西叫做 **tri-phone**。

老师特别纠正一个望文生义的理解：**一般人听到 tri-phone，会以为 tri-phone 就是三个 phoneme 连在一起。不是。Tri-phone 不是三个 phoneme 连在一起。Tri-phone 其实是比原来的 phoneme 更细致的一个单位。**

做法是：**把每一个 phoneme 都加上它前面的 phoneme 和后面的 phoneme。** 投影片上的 tri-phone 写成：

$$
\ldots \quad \text{t-d+uw} \quad \text{d-uw+y} \quad \text{uw-y+uw} \quad \text{y-uw+th} \quad \ldots
$$

读法是 **左上下文 - 中心 phoneme + 右上下文**：

- **t-d+uw**：中心是 “do” 的 **d**，左边是 “what” 结尾的 **t**，右边是 “do” 的 **uw**。
- **d-uw+y**：中心是 “do” 里的 **uw**，左边是 **d**，右边是 “you” 的 **y**。
- **uw-y+uw**：中心是 “you” 的 **y**，左右都是 **uw**。
- **y-uw+th**：中心是 “you” 里的 **uw**，左边是 **y**，右边是 “think” 开头的 **th**。

所以 “do” 里的 uw 前面加上 d、后面加上 y；“you” 里的 uw 前面加上 y、后面加上 th。**这并不是把三个 phoneme 连在一起**，而是把原来的一个 phoneme 切得更细。

语言学家告诉我们，这两个 uw 都是发音的基本单位，声音是一样的。但事实上它们受到前后 phoneme 的影响，声音还是有点不同。所以把它们**当做不同的单位**。在 tri-phone 里面，这两个 uw 不会被当成同样的发音，而是假设它们的发音不一样。在它们前面、后面各加上其他符号，就是在告诉你：虽然语言学家说它们是同一个 phoneme，但实际上发音不一样。

### 4.3 State：比 tri-phone 更小

还有一个比 tri-phone 更小的单位，就是 HMM 里面用的 **state**。

通常会假设**每一个 tri-phone 由 3 个 state 或 5 个 state 构成**。用几个是自己决定的，看运算资源有多少，以及要把语音识别系统做到多好。**最常见的是假设每一个 tri-phone 由 3 个 state 组成。**

意思是：要发出这个 tri-phone 的声音时，会先发第 1 个 state 对应的声音，再发第 2 个 state 对应的声音，再发第 3 个 state 对应的声音。**这三个 state 发出来的声音合起来，才是一个 tri-phone。**

投影片把前面两个 tri-phone 再拆成：

$$
\text{t-d+uw1}\quad \text{t-d+uw2}\quad \text{t-d+uw3}\quad \text{d-uw+y1}\quad \text{d-uw+y2}\quad \text{d-uw+y3}
$$

所以 state 是一个非常小的单位。Phoneme 已经是人的听觉可以感知的最小发音单位；HMM 先把 phoneme 转成 tri-phone，切得更细一点，再把 tri-phone 切成 state，切得非常非常细。老师说，后面会知道为什么需要切得这么细。

---

## 5. State 怎样产生声学特征

![状态序列 a、b、c 从 Start 走到 End，每个状态产生若干声学特征](slides/06_state_generates_features.webp)

接下来要回答：**state sequence 怎样产生一串 acoustic feature sequence。** 因为现在要算的是

$$
P(X\mid S)
$$

也就是：**给定一个 state sequence，产生一串 acoustic feature sequence 的概率。** 所以必须先假设 state 是怎样产生 acoustic feature 的。

假设有一段声音信号 $X$，里面有 **6 个 vector**。State sequence 记为 $S = a\,b\,c$。产生过程是：

1. 先进入**第一个 state**，在这个 state 里面产生一些 vector；
2. 产生够了，就**跳到下一个 state**；
3. 第二个 state 再产生一些 vector，产生够了，再跳到下一个 state；
4. 第三个 state 再产生一些 vector；
5. **把这三个 state 依次走完，整个产生过程就结束了。**

投影片上，黄色、蓝色、绿色三个圆分别是 state $a$、$b$、$c$，从 **Start** 走到 **End**。每个 state 向上分出箭头，指向它产生的声学特征：黄色 state 产生前两个特征，蓝色 state 产生中间两个，绿色 state 产生最后两个。

在这个产生过程里，需要两个概率：

1. **从一个 state 跳到另外一个 state 的概率。** 黄色 state 到底可以在这里待多久？它有多少概率会跳到下一个 state？
2. **给定一个 state，它产生出某个样子的 acoustic feature 的概率有多大。**

---

## 6. Transition Probability 与 Emission Probability

![转移概率 p(b|a)，以及两个 state 各自的 GMM 发射概率](slides/07_transition_emission_gmm.webp)

这两个概率分别叫做：

- **Transition Probability（转移概率）**
- **Emission Probability（发射概率）**

### 6.1 Transition Probability

**Transition probability 表示从一个 state 跳到另外一个 state 的概率。** 它也包括**从自己跳到自己**的概率。

也就是：

- 前一个 vector 是由某个 state $A$ 产生的时候，下一个 vector **还是由 state $A$** 产生的概率有多少；
- 前一个 vector 是由 state $A$ 产生的时候，下一个 vector **是由 state $B$** 产生的概率有多少。

投影片写成：

$$
a \rightarrow b \qquad p(b\mid a)
$$

自转移 $p(a\mid a)$ 决定一个 state 会停留多久，也就是这个 state 会连续产生多少个声学特征。

### 6.2 Emission Probability 与 GMM

**Emission probability 想要统计的是：给定一个 state，这个 state 产生某个样子的 acoustic feature 的概率有多大。**

之所以可以有 emission probability，是因为做了一个假设：

> **每一个 state 产生出来的声音信号，有一个固定的 distribution。**

人想发这个 state 的声音时，发出来的声音如果都用 vector 表示，这些 vector 有一个固定的概率分布。

过去会用 **Gaussian Mixture Model（GMM，高斯混合模型）** 来表示这个概率分布。投影片上有两个例子：

- state **t-d+uw1** 对应一组声学特征，以及一团蓝色的高斯混合，记为 $P(x \mid \text{“t-d+uw1”})$；
- state **d-uw+y3** 对应另一组声学特征，以及一团红色的高斯混合，记为 $P(x \mid \text{“d-uw+y3”})$。

每个混合里有若干个高斯，用不同大小的椭圆和中心点表示。**不同 state 有自己的 GMM**，所以同一个声学特征 $x$，在不同 state 下的发射概率不同。

### 6.3 为什么 state 必须比 phoneme 更小

讲到这里，就可以知道**为什么要用比 phoneme 还要小的单位来当做 state**。

因为必须假设：**人在发每一个 state 的声音时，发出来的声音有一个固定的概率分布。** 如果这个分布会变来变去，就和假设不一样，这样不行。

今天做 end-to-end 模型，例如 LAS，语音识别的单位可以用 grapheme，也可以用 character。**但过去用 HMM 时，很少有人会用 character 当做 state。**

为什么不会用 character 当做 state？因为**同一个 character 的发音不一定一样**。老师举英文的字母 **C**：很多时候它发一种音，后面加上 H 变成 CH 时，又发另一种音。所以 **C 这个字母的发音不是固定的**，就不适合拿来当做 HMM 的 state。HMM 假设每一个 state 发出来的声音有一个固定的 distribution，因此必须用非常小的单位来表示 state，把声音信号切得非常碎。

这就是 Hidden Markov Model 在声学建模上的基本设定。

---

## 7. State 太多：Tied-state 与 Subspace GMM

![Tied-state：两个不同名字的 state 指向同一个 GMM；终极形态是 Subspace GMM](slides/08_tied_state_subspace_gmm.webp)

Emission probability 会遇到一个问题：**state 实在太多了。**

老师给了一个数量级估算：

- phoneme 大约有 **30 到 40 个**；
- 每一个 phoneme 要转成 tri-phone。左右上下文各自大约有 30 种可能，所以**每一个 phoneme 会变成大约 $30^{2}$ 个 tri-phone**；
- 因此总共大约有 **$30^{3}$ 个 tri-phone**；
- 每一个 tri-phone 又有 **3 个 state**。

所以照理来说，需要的模型数量是：

$$
30^{3} \times 3
$$

这么多个 **Gaussian mixture model**。

这样会遇到的问题是：**很多 state 可能在训练资料里只出现一两次，根本估不准它的 Gaussian mixture model 长什么样子。**

### 7.1 Tied-state

过去有一个非常关键的技术，叫做 **tied-state**。很多人研究过这件事，甚至有人一整本博士论文就是在研究怎么做 tied-state。

Tied-state 做的事情是：**假设某一些 state 的发音就是一样的，所以让它们共用同样的 Gaussian distribution。**

实际写成程序时，可能是这样：虽然这边有两个 state，名字不一样，但 **state 的名字只是 pointer，它们会 access 到同样的 address**，那个 address 里存着一个 Gaussian mixture model。

投影片上：

- 左边 $P(x \mid \text{“d-uw+y3”})$ 是一个 pointer；
- 右边 $P(x \mid \text{“t-d+uw3”})$ 是另一个 pointer；
- 两个 pointer 都指向中间同一组高斯混合，标注 **Same Address**。

所以这两个 state 虽然表面上名字不一样，却**共用同一个 Gaussian mixture model**。这样就可以减少需要使用的 Gaussian mixture model 的数量。

有一些 state 如果在整个训练资料里出现非常非常少，它的 Gaussian mixture model 估不准。没关系，**让它跟别人共用 Gaussian mixture model 就可以了。**

### 7.2 终极形态：Subspace GMM

这样的技术经过很多年研究以后，最后产生了一个终极形态，叫做 **Subspace GMM**。

过去通常讨论的是：**哪些 state 应该被共用。** 有些人会定很多规则，有些人会用统计的方法，来决定哪些 state 应该共用。

**Subspace GMM 不再讨论共不共用的问题：所有的 state 都共用同一个高斯的池。**

老师用了一个比喻：

- 有一个高斯的池，就像一个池子，里面有很多很多高斯；
- 每一个 state 手上拿着一个网子，去那个池里捞几个高斯出来，当做自己的高斯；
- 每个 state 都可以捞出不同的高斯。

所以每一个 state **既有相同的高斯，又有不同的高斯**。这就是 Subspace GMM。老师说不详细讲它的细节，因为今天这个已经没有那么常用了。

它发表在 **ICASSP 2010**。老师说距今正好 10 年前。这个技术刚被发表的时候，在 ICASSP 非常轰动：**同一个 conference 里发表了三篇 Subspace GMM 的论文**，分别说明它可以这样用、那样用。听的人满坑满谷。

投影片引用：

> 終極型態: Subspace GMM [Povey, et al., ICASSP’10]

### 7.3 同一年的 deep learning for ASR

一个有趣的小知识：同一个 conference，**ICASSP 2010**，Hinton 也发表了 deep learning 用在 ASR 上的结果。

老师说，他不会说这是第一篇 deep learning 用在语音识别的结果。过去已经有一些其他方法把 neural network 引入语音识别。如果觉得 neural network 就是 deep learning，那这可能不是第一篇。不过这是 Hinton 讲怎么把 deep learning 用在语音识别上，并且和 Subspace GMM 发表在同一个 conference。

如果问这篇论文有没有受到欢迎，老师说他完全没有印象有这篇论文，显示它没有受到太多重视。那时候跟人家说 deep learning，大家会问那是谁。当时大家还不太清楚 deep learning 是什么，所以这篇论文并没有受到特别重视。**当时大家觉得最令人惊艳的新技术是 Subspace GMM。** 这篇论文虽然是 deep learning 用在语音识别上的一个开端，但当时并没有引起太多重视。

老师也理解为什么：今天再回去读那篇论文，会发现现在的论文往往要从 state-of-the-art 出发；如果没有做到 state-of-the-art，人家会觉得 performance 比较差，这个技术就不好，就不会被接受。**Hinton 在那篇论文里用 deep learning 做语音识别，并没有做到 state-of-the-art。** 当时有很多方法都可以比那篇论文的结果更好。

可能的原因是：**Hinton 用 deep network 时，其实没有用到 tri-phone。** 老师说，不知道是没有用，还是不知道 tri-phone，反正就是没有用 tri-phone，所以结果没有办法做到 state-of-the-art。很多其他论文都可以比那篇 deep learning 论文的结果更好。

投影片上的对应引用是：

> (Geoffrey Hinton also published deep learning for ASR in the same conference) [Mohamed, et al., ICASSP’10]

论文题目是 *Phone recognition using Restricted Boltzmann Machines*。

---

## 8. Alignment：HMM 里真正 hidden 的东西

![给定 state 序列后，对所有合法 alignment 的概率求和](slides/09_alignment_sum.webp)

假设已经算好了 emission probability 和 transition probability。怎么算？老师说可以详见李琳山老师的《數位語音處理》。这里先假设：透过训练资料，已经可以算出 transition probability，也可以算出 GMM 的 emission probability。

**但是有了这两个 probability 以后，还是算不出“给定一个 state sequence，产生一串声音信号”的概率。** 还少了一个关键的东西。这个东西等一下讲 CTC 和 RNN-T 时也都会用到，叫做 **alignment（对齐）**。

### 8.1 Alignment 是什么

必须知道：**每一个 acoustic feature 是由哪一个 state 产生的。** 知道这个信息，才有办法套用 emission probability 和 transition probability，算出某一个 state sequence 产生 $X$ 的概率。

Alignment 的意思是：通常输入的 state sequence 比较短，而 acoustic feature sequence 比较长。**这个短的东西和长的东西怎么对应在一起，就是 alignment。**

在 HMM 里面，需要知道这些 acoustic feature 分别是由哪一个 state 产生的，才有办法用 emission probability 和 transition probability 计算出概率。

更具体一点，alignment 像这样：有三个 state $A$、$B$、$C$。把 $A$ 重复几次，$B$ 重复几次，$C$ 重复几次，让它和 acoustic feature 的数目一样。例如有 6 个特征，前两个由 $A$ 产生，中间两个由 $B$ 产生，最后两个由 $C$ 产生。这个 alignment 就是：

$$
h^{1} = aabbc c
$$

投影片写作 $h^{1} = aabbcc$。

### 8.2 给定一个 alignment，概率就是把各项乘起来

知道 alignment 以后，就知道：

- 第 1 个特征由 $A$ 产生；
- 第 2 个也由 $A$ 产生；
- 第 3 个由 $B$ 产生；
- 第 4 个由 $B$ 产生；
- 第 5 个由 $C$ 产生；
- 第 6 个由 $C$ 产生。

接下来就可以计算这件事出现的概率。因为所有 transition probability 都知道：$A$ 到 $A$、$A$ 到 $B$、$B$ 到 $B$、$B$ 到 $C$、$C$ 到 $C$。也知道 $A$ 产生 $x^{1}$ 的概率、$A$ 产生 $x^{2}$ 的概率、$B$ 产生 $x^{3}$ 的概率、$B$ 产生 $x^{4}$ 的概率，以此类推。

**把这些概率全部都乘起来，就得到：给定一个 alignment，产生这一串 feature sequence 的概率。**

投影片把 $h^{1} = aabbcc$ 画成：

$$
\begin{aligned}
P(X\mid h^{1})
&= P(x^{1}\mid a)\,
P(a\mid a)\,
P(x^{2}\mid a)\,
P(b\mid a)\,
P(x^{3}\mid b) \\
&\quad \cdot P(b\mid b)\,
P(x^{4}\mid b)\,
P(c\mid b)\,
P(x^{5}\mid c)\,
P(c\mid c)\,
P(x^{6}\mid c)
\end{aligned}
$$

图上，竖直箭头是 **emission（GMM）**，例如 $P(x^{1}\mid a)$；水平箭头是 **transition**，例如 $P(a\mid a)$、$P(b\mid a)$、$P(b\mid b)$、$P(c\mid b)$、$P(c\mid c)$。投影片没有单独画出进入第一个 state 的初始概率，口播也是说把图上这些概率全部乘起来。

### 8.3 不同 alignment，概率不同

Alignment 不一样，算出来的概率就不同。给定这个例子，有很多种可能的 alignment。

也可以是：第一个 state 只产生第一个 feature，接下来就换第二个 state；第二个 state 连续产生 4 个 feature，再由 $C$ 收尾，产生最后一个 feature。这就是

$$
h^{2} = abbbbc
$$

**只给我们声音信号，只给我们 state，其实不知道中间正确的 alignment 应该长什么样子。** 给不同的 alignment，算出来产生这串 acoustic feature 的概率就不一样。

### 8.4 Hidden 指的就是 alignment

怎么办？在 Hidden Markov Model 里面，我们不知道 alignment 是什么。

老师解释名字：**Hidden Markov Model 所谓的 hidden，到底是什么东西？什么东西是藏起来的、隐藏的？其实就是这个 alignment。这个 alignment 是隐藏的，我们不知道。**

不知道 alignment，怎么计算给定一个 state sequence、产生这串 acoustic feature 的概率？

> **穷举所有可能的 alignment，把每一个 alignment 产生 acoustic feature 的概率通通算出来，再加起来。**

这就是 HMM 在计算 state sequence 产生 acoustic feature sequence 时所用的方式。

投影片写成：

$$
P_{\theta}(X\mid S)
=
\sum_{h \in \mathrm{align}(S)}
P(X\mid h)
$$

这里 $h \in \mathrm{align}(S)$ 表示：$h$ 是这个 state sequence $S$ 的一个合法 alignment。

### 8.5 哪些 alignment 不合法

不是每一种字符串都是合法 alignment。要把 $A$、$B$、$C$ 和这 6 个 acoustic feature 对应起来：

- **$h = abccbc$ 不对。** 从 $A$ 跳到 $B$，再跳到 $C$ 以后，不能再跳回去。投影片上打了红叉。
- **$h = abbbb$ 不对。** 它没有产生 $C$。投影片上也打了红叉。

**正确的 alignment 必须让每一个 acoustic feature 都分配到某个 state，并且 $A$、$B$、$C$ 都要出现，而且必须按照顺序。** 把所有可能的合法 alignment 通通加起来，就是 Hidden Markov Model 算出来的概率。

这也是后面 CTC、RNN-T 会反复遇到的同一件事：标注里没有对齐，所以要对所有合法对齐求和。

### 8.6 和 Viterbi 的关系

本讲在这里讲的是**求和**：把所有合法 alignment 的概率加起来，得到 $P_{\theta}(X\mid S)$。老师没有在这一段说出 Viterbi 这个名字。

同一套图还有一个常用的“取最大”版本，也就是 **Viterbi 解码的思想**：不把所有 alignment 加起来，而是找出概率最大的那一条 alignment，

$$
h^{*} = \arg\max_{h \in \mathrm{align}(S)} P(X\mid h)
$$

再把这条路径上每个特征对应的 state 读出来。后面训练 state classifier 时，老师说的正是这件事：**计算怎样把这些 state 分配给这些 acoustic feature，找出概率最大的 alignment。** 那一步就是在合法路径里找最优对齐，思想上就是 Viterbi。至于怎样在不穷举的情况下高效求和或找最大路径，要靠动态规划；老师前面已经说，穷举所有 $Y$ 需要比较好的算法和近似，不是今天的内容。

---

## 9. 怎样把 Deep Learning 用进 HMM

HMM 里面本来没有 deep learning。Deep learning 开始崛起的时候，人们开始思考怎么把它用到语音识别里。

**最早的想法都是基于 Hidden Markov Model 来改的。** HMM 就在那边，对它稍微做一下改造，程序不用动太多，就可以把 deep learning 塞进去。

---

## 10. 方法一：Tandem

![Tandem：DNN 做 state classifier，输出当作 HMM 的新声学特征](slides/10_tandem.webp)

第一个最常见的方法叫做 **Tandem**。

这种方法流行得非常早。在 2010 年 Hinton 那篇 deep learning for ASR 的论文之前，**2009 年的 ICASSP 上，Tandem 的论文就已经满坑满谷，大概有五六十篇**。那时候就已经到处都是用 Tandem 的论文。

Tandem 的想法是：

> **不要去动 Hidden Markov Model 那一块。原来语音识别系统的训练程序完全不去动它。唯一动的，是用 deep learning 给出比较好的 acoustic feature。**

之前的 acoustic feature 是 **MFCC**。现在用 deep learning 给出比较好的 acoustic feature。

怎么做？训练一个 **state classifier**：训练一个 DNN，给它 MFCC，让它预测这个 MFCC 属于每一个 state 的概率。所以这个 DNN 是一个 state classifier。把一个 MFCC 丢进去，它会计算这个 MFCC 属于 $a$ 的概率、属于 $b$ 的概率、属于 $c$ 的概率，等等。投影片写成：

$$
p(a\mid x^{i}),\quad p(b\mid x^{i}),\quad p(c\mid x^{i}),\quad \ldots
$$

并且注明：

> Size of output layer = No. of states

然后把 **DNN 的输出**，也就是这个 distribution，当做**新的 feature，取代掉 MFCC**。投影片上写着 **New acoustic feature for HMM**。接下来没有任何不一样，HMM 该怎么跑还怎么跑。

**MFCC 本来是 39 维**，只是换成一个别的维度，然后照样跑下去。

也不一定要取 DNN 最终的输出。**也可以取它最后一个 hidden layer，或者 bottleneck layer。** 投影片最后一行：

> Last hidden layer or bottleneck layer are also possible.

老师说，至少在那之前，这样的方法就已经到处都是。所以 deep learning 其实很早就已经被引入语音识别这个领域。这就是 Tandem。

---

## 11. 方法二：DNN-HMM Hybrid

![DNN-HMM Hybrid：用 DNN 的后验除以先验，替换 GMM 的发射概率](slides/11_dnn_hmm_hybrid.webp)

第二个方法叫做 **DNN-HMM Hybrid**。

HMM 里面有一个 Gaussian mixture model。现在想**把那个 Gaussian mixture model 用 DNN 取代掉**。

- 原来的 Gaussian mixture model 计算的是：**给定一个 state，产生一个 acoustic feature vector 的概率**，也就是 $P(x\mid a)$。
- DNN 可以训练成一个 state classifier：**给定一个 $x$，计算在这个 $x$ 的情况下，它是某个 state 的概率**，也就是 $P(a\mid x)$。

看起来这两件事好像搭不在一起。一个是 given $a$ 产生 $x$ 的概率，一个是 given $x$ 产生 $a$ 的概率，方向不一样。

但是前人做了一个转换。$P(x\mid a)$ 可以写成联合概率除以先验：

$$
P(x\mid a) = \frac{P(x, a)}{P(a)}
$$

再把上面的 $P(x, a)$ 写成 $P(a\mid x)\,P(x)$：

$$
P(x\mid a)
=
\frac{P(x, a)}{P(a)}
=
\frac{P(a\mid x)\,P(x)}{P(a)}
$$

其中：

- **$P(a\mid x)$ 就是 DNN 的输出**；
- **$P(a)$ 直接从训练资料里统计**，统计每一个 state 出现的概率，就是 $P(a)$。投影片标注 **Count from training data**；
- **$P(x)$ 不要管它。** 投影片上 $P(x)$ 被划掉了。它不依赖候选 state，在比较不同 state 时是同一个因子。

这样凑起来，就可以把原来要用 Gaussian mixture model 算的东西，改成用 DNN 来算。

投影片右侧还注明，这里的网络不一定是普通 DNN，也可以是 **CNN、LSTM** 等。

### 11.1 为什么这样改很省事：只换 emission 函数内部

用这样的方法，最大的好处是**程序要改动的很少**。

原来的语音识别系统，不管训练还是测试，里面可能都有一个函数，用来 **compute emission probability**。那个函数吃一个 acoustic feature，再吃一个 state，然后吐一个数值出来。老师补充：严格说，GMM 算出来的不是概率，而是 **likelihood**；不过大家就把它当作概率。总之，有一个函数，给 $x$ 和 $a$，吐出一个数值。

现在只要改这个函数的内部，外面的东西都不用动。这就是模组化。对在外面做 training 的人来说，完全没有任何改变。只把 function 内部换成一个 DNN。对外仍然是：给 $x$ 和 $a$，算出一个数值。但现在那个数值是由 DNN 算出来的。

### 11.2 DNN 强，是因为 discriminative training 吗？

用 DNN 来算这个数值有什么好处？

早年很多人还没有那么了解 deep learning 的时候，有人说 deep learning 厉害，是因为它做了 **discriminative training**。Discriminative 的意思是：给定 $X$，产生 $A$，也就是建模 $P(a\mid x)$。给定 $A$ 产生 $X$，也就是建模 $P(x\mid a)$，叫做 **generative**。有人觉得 discriminative training 比较厉害。老师说，机器学习那门课讲过 discriminative 和 generative 的差别。

**但老师并不认为这个解释是正确的。** 因为 Hidden Markov Model 也可以做 discriminative training。它是一个 generative model，但是可以用 discriminative 的方法来训练它。所以 DNN 真正 powerful 的地方，不会是 discriminative 这件事。**早在有 DNN 之前，这件事就已经被研究得非常多了。** 怎么把 Hidden Markov Model 做 discriminative training，已经有非常非常多的研究。

### 11.3 DNN 强，是因为参数很多吗？

又有人认为，DNN 强的地方就是参数很多，参数多所以比较厉害。

**但是这样其实小看了 Gaussian mixture model。** 在有 DNN 之前，Google 做语音识别时，他们的 Gaussian mixture model 里，**一个 state 里面就有 500 个 mixture**。老师说，如果自己做过 HMM-based 的语音识别，一个 state 可能是 32 个或 64 个 mixture；Google 用得比这多，就是 500 个之类的。它的参数量也已经非常非常大。

事实上，如果比较过去 HMM 用的参数量和 DNN 用的参数量，**其实可能甚至差不多。**

### 11.4 DNN 是终极的 tied-state

那 DNN 强在哪里？

老师认为，**DNN 其实就是一个终极的 tied-state 做法。**

- 在 GMM 里，**每一个 state 都要有一个自己的 Gaussian mixture model**。每个 Gaussian mixture model 里面有 mean 和 variance。
- 对 DNN 来说，**所有的 state 都共用同一个 DNN**。

每个 state 要一个自己的 Gaussian mixture model，但是所有 state 都共用同一个 DNN。所以它是一个非常厉害的 tied 的方法，而且是**纯 data-driven** 的 tied 方法。老师认为，这是 DNN 相较于过去的 GMM 强那么多的一个很关键的理由。

这样的做法非常强。这里的 DNN 不见得要是一般简单的 fully connected network。**可以换成任何 state-of-the-art 的 neural network，例如 CNN、LSTM。**

---

## 12. 怎样训练 state classifier

Tandem 和 Hybrid 都需要一个 state classifier。问题是：**这个 state classifier 的训练标签从哪里来？**

训练这种 classifier，需要 acoustic feature 和 state 之间的对应关系。大家都知道，训练 classifier 就是要有 input 和对应的标签，不然怎么训练。

**但是其实没有这种训练资料。** 给你的 labeled data 是：有 acoustic feature，然后顺便给一段文字。这就是听打人员帮你标的文字。可以把文字转成 state sequence，**但是不知道每一个 state 对应到哪一个 acoustic feature。**

### 12.1 先训练 HMM-GMM，再做 forced alignment

![没有对齐的 utterance 和文字，经 HMM-GMM 得到逐帧 state 序列](slides/12_train_hmm_gmm_alignment.webp)

过去的做法是：

1. 先训练一个 **HMM-GMM**。HMM-GMM 可以直接从这种“有声音、有文字、但没有对齐”的资料训练出来。细节这堂课不讲，反正有办法。
2. 有了 HMM-GMM 以后，就可以做 alignment。
3. 用这个模型计算：**怎样把这些 state 分配给这些 acoustic feature，算出来的概率最大。**
4. 找出概率最大的 alignment 以后，就有了 acoustic feature 和 state 的对应关系，就可以训练 classifier，也就可以训练 DNN。

投影片左边是流程：

- 黄色圆柱：**Utterance + Label (without alignment)**
- 蓝色方块：**Train HMM-GMM model**
- 黄色圆柱：**Utterance + Label (aligned)**

右边对照：

- 未对齐时，acoustic features 是一串彩色竖条，state sequence 只写成集合 **{a, b, c}**；
- 对齐以后，同一串 acoustic features 下方标成 **a a a b b c c**。

也就是说，对齐把“这句话里有哪些 state”变成了“每一帧是哪一个 state”。

![用对齐后的资料训练第一代 DNN1](slides/13_train_dnn1.webp)

有了对齐资料，就可以拿去训练 **DNN1**。投影片上，对齐后的资料用箭头指向右边的 DNN1。

### 12.2 如果担心 HMM-GMM 的对齐不准：realignment

![用 DNN1 重新对齐，再训练 DNN2](slides/14_realignment_dnn2.webp)

有人会觉得：大家都觉得 HMM-GMM 的 performance 不好，那用它来算 alignment，会不会算得不够准？

如果有这个担心，就把负责对齐的模型换成 DNN。现在已经有第一代 DNN 了，**用这个 DNN 再做一次 alignment**，然后重新训练一个新的 DNN。这就是 **realignment**。

投影片上，DNN1 放在对齐步骤旁边，标注 **realignment**，对齐后的资料再拿去训练 **DNN2**。

可以反复做：有了新的 DNN，就拿它来做 alignment，产生训练资料，再训练下一个 DNN。**反复做到满意为止。**

---

## 13. Human Parity：hybrid 系统做到接近人类

![Human Parity：微软 2016 年机器与人都是 5.9%；IBM 2017 年机器 5.5%、人 5.1%](slides/15_human_parity.webp)

有人会觉得这样的方法很强吗？老师说：**它其实很强，它达到了 human parity。**

大家可能听过，微软在 **2016 年年底**说，他们的语音识别技术得到了重大突破，语音识别能力已经可以和人类相提并论。投影片上的新闻标题是：

> 微軟語音辨識技術突破重大里程碑：對話辨識能力達人類水準！(2016.10)

链接：https://www.bnext.com.tw/article/41414/bn-2016-10-19-020437-216

微软报告的结果是：

> **Machine 5.9% v.s. Human 5.9%**
>
> [Yu, et al., INTERSPEECH’16]

老师强调：**这里用的，其实就是刚才讲的 DNN-HMM hybrid。** 这些大公司所说的已经达到 human parity 的成果，其实是用 hybrid system 做出来的。

老师还说：**今天多数的 commercial system，可能还是以 hybrid system 为主力。** 线上用到的语音识别系统当然是 deep learning based，不过通常都是 hybrid system。End-to-end system 其实还没有那么多。老师听到宣称完全 end-to-end 的，可能只有 **Google 的 Pixel 4**，宣称是完全用 end-to-end RNN-T 训练出来的结果。不过他相信，用 end-to-end 系统的会越来越多。

这个结果做在一个叫做 **Switchboard** 的 corpus 上。

微软当时还在国际会议摆了一个摊位。摊位会播放一段声音，然后给出两个语音识别结果，叫你猜哪一个是人识别出来的，哪一个是机器识别出来的。显然他们觉得，机器识别的结果和人识别的结果已经真假难辨，因为两者几乎有一样的识别错误率。

这里要强调：**微软找来的人，并不是路边随便拉来的人。微软找来的是专业的听写员**，是专门做语音听写的人，工作就是有人在台上演讲、在下面做记录的那种人。结果他们的语音识别错误率，居然和机器差不多。

几个月以后，**IBM 也发表了类似的结果**。老师说，如果看 IBM 这篇论文，它处处都针对微软这篇论文。投影片新闻标题：

> IBM vs Microsoft: 'Human parity' speech recognition record changes hands again (2017.03)

链接：http://www.zdnet.com/article/ibm-vs-microsoft-human-parity-speech-recognition-record-changes-hands-again/

结果是：

> **Machine 5.5% v.s. Human 5.1%**
>
> [Saon, et al., INTERSPEECH’17]

机器的错误率从 5.9% 降到 5.5%。IBM 找来的人又更厉害一点，人类错误率从 5.9% 到了 5.1%。**机器还是没有人类那么强。**

### 13.1 为什么 5% 左右可能已经接近标注极限

今天如果在 Switchboard 这个 corpus 上，识别错误率能够压到 **5% 左右**，其实就差不多了，再低可能就有点难讨论。

为什么再低不太有讨论的价值？因为人在这个语音识别 corpus 上，也有 **5% 左右的错误率**。这些人的 5% 错误率，是相对于正确答案来说的。**正确答案也是人标的**，所以那个正确答案其实也有大约 5% 的错误率。

因此，如果 performance 可以压到 5% 左右的错误率，可能就是极限了，很难再压得更低。如果再压得更低，只是说你的错误要去拟合当初标注这个 corpus 时的错误。所以比 5% 更低的错误率，可能不是非常有意义。

总之，这显示在这个 corpus 上，benchmark 已经被做到接近人类。**但这只是这个 benchmark 上的结果。** 如果说日常生活中，语音识别系统和人的识别能力一样强，老师说绝对不会有人相信这件事。这只是在这个 corpus 上，因为做得够久了、overfit 够了，把这个 benchmark 做到机器和人的错误率差不多。**并不代表语音识别问题真的已经被解决了**，但确实达到了非常大程度的进展。

---

## 14. 达到 human parity 的网络非常深

![Very Deep：VGG Net、Residual-Net、LACE 的层数、输入尺寸与 9000 类输出](slides/16_very_deep.webp)

那个时候要达到非常高的正确率，要怎么做？**他们都是 DNN-HMM 的 hybrid system。** 要改的，就是给一个非常深的网络。

举例来说，在微软的论文里面，他们用了一个 **49 层**的 network。今天说一个 49 层的 network 没有什么，但在四五年前，会觉得好深、49 层好厉害。反正用这 49 层，就可以得到和人类差不多的语音识别正确率。

**这边的 output 有 9000 个。这 9000 个其实就是 9000 个 state。**

投影片 “Very Deep” 比较了三个网络，出处是 [Yu, et al., INTERSPEECH’16]：

| | VGG Net (85M Parameters) | Residual-Net (38M Parameters) | LACE (65M Parameters) |
|---|---|---|---|
| 层数 | 14 weight layers | **49 weight layers** | 22 weight layers |
| 输入 | 40×41 input | 40×41 input | 40×61 input |
| 前段卷积 | 3 – conv 3×3, 96 | 3 – [conv 1×1, 64; conv 3×3, 64; conv 1×1, 256] | 5 – conv 3×3, 128 |
| 随后 | Max pool | 4 – [conv 1×1, 128; conv 3×3, 128; conv 1×1, 512] | 5 – conv 3×3, 256 |
| 中段 | 4 – conv 3×3, 192 | 6 – [conv 1×1, 256; conv 3×3, 256; conv 1×1, 1024] | 5 – conv 3×3, 512 |
| 随后 | Max pool | 3 – [conv 1×1, 512; conv 3×3, 512; conv 1×1, 2048] | 5 – conv 3×3, 1024 |
| 后段 | 4 – conv 3×3, 384 | Average pool | 1 – conv 3×4, 1 |
| 随后 | Max pool | **Softmax (9000)** | **Softmax (9000)** |
| 全连接 | 2 – FC – 4096 | | |
| 输出 | **Softmax (9000)** | | |

可以看到：

- **Residual-Net 有 49 个 weight layers，参数量 38M**，比 14 层、85M 参数的 VGG Net 更深，但参数更少；
- LACE 是 22 个 weight layers，65M 参数，输入是 40×61；
- 三个网络最后都是 **Softmax (9000)**，对应 9000 个 state。

老师最后说：这是历史的回顾。接下来要回到今日的 end-to-end 技术。本讲到这里结束。投影片后面的 “Back to End-to-end” 以及 HMM 与 CTC、RNN-T 的 alignment 对照，不在这支 39 分钟的视频里展开。

---

## 15. 本讲相关参考文献

- [Yu, et al., INTERSPEECH’16] Dong Yu, Wayne Xiong, Jasha Droppo, Andreas Stolcke, Guoli Ye, Jinyu Li, Geoffrey Zweig. Deep Convolutional Neural Networks with Layer-wise Context Expansion and Attention. INTERSPEECH, 2016.
- [Saon, et al., INTERSPEECH’17] George Saon, Gakuto Kurata, Tom Sercu, Kartik Audhkhasi, Samuel Thomas, Dimitrios Dimitriadis, Xiaodong Cui, Bhuvana Ramabhadran, Michael Picheny, Lynn-Li Lim, Bergul Roomi, Phil Hall. English Conversational Telephone Speech Recognition by Humans and Machines. INTERSPEECH, 2017.
- [Povey, et al., ICASSP’10] Daniel Povey, Lukas Burget, Mohit Agarwal, Pinar Akyazi, Kai Feng, Arnab Ghoshal, Ondrej Glembek, Nagendra Kumar Goel, Martin Karafiat, Ariya Rastrow, Richard C. Rose, Petr Schwarz, Samuel Thomas. Subspace Gaussian Mixture Models for speech recognition. ICASSP, 2010.
- [Mohamed, et al., ICASSP’10] Abdel-rahman Mohamed and Geoffrey Hinton. Phone recognition using Restricted Boltzmann Machines. ICASSP, 2010.

---

## 核心直觉与工程经验

- **HMM 路线不是直接学 $P(Y\mid X)$，而是拆成声学模型 $P(X\mid Y)$ 和语言模型 $P(Y)$。** 因为 $P(X)$ 不随候选 $Y$ 改变，解码时可以丢掉。End-to-end 模型虽然直接建模 $P(Y\mid X)$，外加语言模型往往仍然有用。
- **Decode 就是在所有可能的文字序列里找概率最大的那个。** 真正穷举不可行，需要更好的算法和近似；这不是本讲展开的内容。
- **HMM 的 state 必须足够小，才能满足“每个 state 的声学分布固定”。** Character 的发音会随上下文改变，例如 C 和 CH，所以不适合当 state。Phoneme 再按左右上下文变成 tri-phone，tri-phone 再切成通常 3 个 state。
- **Tri-phone 不是三个音素串在一起，而是“带左右上下文的一个音素”。** 记号是左上下文-中心+右上下文，例如 d-uw+y 和 y-uw+th 是两个不同的 uw。
- **Transition 管停留和前进，emission 管这个 state 会发出什么样的声学特征。** 传统 emission 用 GMM。一个 state 可以自转移，所以同一个 state 能连续产生多个特征。
- **Tri-phone 加 state 会让模型数量爆炸。** 按课上的估算，大约需要 $30^{3}\times 3$ 个 GMM，很多 state 在训练资料里只出现一两次，分布估不准。Tied-state 让发音相近的 state 共用同一个 GMM；实现上 state 名字只是 pointer，指向同一个 address。
- **Subspace GMM 是 tied-state 的终极形态之一：** 所有 state 共享一个高斯池，再各自取出一部分高斯，因此既共享又不同。2010 年它比同一会议里的 deep learning for ASR 更受重视。
- **HMM 的 hidden 就是 alignment。** 只有声音和 state 序列时，不知道每一帧属于哪个 state。合法 alignment 必须覆盖全部特征、按 state 顺序前进、不能跳回去，也不能漏掉某个 state。$P(X\mid S)$ 等于所有合法 alignment 的概率之和。
- **训练 state classifier 时，最大概率 alignment 就是 forced alignment，思想上对应 Viterbi。** 先用 HMM-GMM 找到概率最大的逐帧 state，再训练 DNN；若担心 GMM 对齐不准，就用 DNN 重新对齐，再训练下一代 DNN。
- **Tandem 不改 HMM，只换特征。** DNN 输出各 state 的后验，或最后一层 hidden / bottleneck，作为新的 acoustic feature，替换原来的 39 维 MFCC。
- **Hybrid 改的是 emission 函数内部。** 用 $P(x\mid a)=P(a\mid x)P(x)/P(a)$，DNN 给出后验 $P(a\mid x)$，先验 $P(a)$ 从训练资料统计，$P(x)$ 在比较 state 时可以忽略。外面的训练和测试流程几乎不用改。
- **DNN 相对 GMM 的关键优势，老师认为不是 discriminative training，也不是参数更多。** HMM 也可以做 discriminative training；Google 的 GMM 一个 state 可以有 500 个 mixture，参数量未必比 DNN 少。更关键的是：所有 state 共用同一个 DNN，这是终极的、data-driven 的 tied-state。
- **2016–2017 年 Switchboard 上的 human parity 来自 DNN-HMM hybrid，而且网络很深。** 微软 Residual-Net 是 49 层，输出 9000 维，对应 9000 个 state。课上说当时多数商用系统仍以 hybrid 为主，宣称完全 end-to-end 的例子是 Google Pixel 4 的 RNN-T。
- **错误率接近 5% 时，要想到参考答案本身也是人标的。** 在这个 benchmark 上再往下压，不一定代表真实场景已经解决。

---

## 公式与数字核对 / 口播勘误

- **解码公式**：投影片为
  $$
  Y^{*}=\arg\max_{Y}P(Y\mid X)=\arg\max_{Y}\frac{P(X\mid Y)P(Y)}{P(X)}=\arg\max_{Y}P(X\mid Y)P(Y)
  $$
  与口播一致。$P(X\mid Y)$ 是 acoustic model，$P(Y)$ 是 language model。
- **记号转换**：投影片把 $P(X\mid Y)$ 指向 $P(X\mid S)$，并写 “A token sequence Y corresponds to a sequence of states S”。后面一页同一位置写成 “A sentence Y corresponds to a sequence of states S”，意思相同。
- **例句与音素**：投影片句子是 **what do you think**。Phoneme 为 hh w aa t / d uw / y uw / th ih ng k。Tri-phone 为 t-d+uw、d-uw+y、uw-y+uw、y-uw+th。State 为 t-d+uw1、t-d+uw2、t-d+uw3、d-uw+y1、d-uw+y2、d-uw+y3。口播里的 “what do you” 与投影片一致。
- **每个 tri-phone 的 state 数**：口播说通常是 3 个，也可以是 5 个，最常见是 3 个。
- **State 数量估算**：phoneme **30 到 40** 个；每个 phoneme 变成约 **$30^{2}$** 个 tri-phone；tri-phone 总数约 **$30^{3}$**；再乘每个 tri-phone 的 **3** 个 state，所以 GMM 数量约为 **$30^{3}\times 3$**。口播后半把 tri-phone 也说成 phoneme，按上下文应理解为 tri-phone。
- **Alignment 求和**：投影片为
  $$
  P_{\theta}(X\mid S)=\sum_{h\in\mathrm{align}(S)}P(X\mid h)
  $$
  合法例子 $h^{1}=aabbcc$、$h^{2}=abbbbc$；不合法例子 $h=abccbc$（跳回）和 $h=abbbb$（没有 C）。
- **$h^{1}$ 的乘积**：投影片标出 $P(x^{1}\mid a)$、$P(x^{2}\mid a)$、$P(x^{3}\mid b)$、$P(x^{4}\mid b)$、$P(x^{5}\mid c)$、$P(x^{6}\mid c)$，以及转移 $P(a\mid a)$、$P(b\mid a)$、$P(b\mid b)$、$P(c\mid b)$、$P(c\mid c)$。口播说把这些概率全部乘起来。
- **Tandem 特征维度**：口播明确说 **MFCC 本来是 39 维**。输出层大小等于 state 数目。也可以取 last hidden layer 或 bottleneck layer。
- **Hybrid 公式**：投影片为
  $$
  P(x\mid a)=\frac{P(x,a)}{P(a)}=\frac{P(a\mid x)P(x)}{P(a)}
  $$
  其中 $P(x)$ 被划掉，$P(a)$ 标注 Count from training data，$P(a\mid x)$ 标注 DNN output。
- **GMM mixture 数**：口播说 Google 一个 state 用 **500** 个 mixture；自己做 HMM 语音识别时，一个 state 可能是 **32** 或 **64** 个。
- **Human parity 数字**：
  - 2016.10 微软：**Machine 5.9% v.s. Human 5.9%**，[Yu, et al., INTERSPEECH’16]；
  - 2017.03 IBM：**Machine 5.5% v.s. Human 5.1%**，[Saon, et al., INTERSPEECH’17]。
  口播与投影片一致。Corpus 是 **Switchboard**。
- **深层网络**：口播说微软论文用了 **49 层**，输出 **9000** 个，也就是 9000 个 state。投影片表格中 Residual-Net 为 **49 weight layers、38M parameters**，三个网络的输出都是 **Softmax (9000)**。口播后半有一句把 9000 说成“900 个”，紧接着又说“其实就是 9000 个 state”，以投影片的 9000 为准。
- **“45 年前”**：口播在说 49 层很深时，听起来像“45 年前”。结合 2016 年论文和 2020 年课程，这里应是**“四五年前”**。
- **“距今正好 10 年前”**：ICASSP 2010 的 Subspace GMM，相对 2020 年课程正好约 10 年。转写里的“经1年1年前”是识别误差。
- **Tandem 的时间**：口播说 2010 年 Hinton 那篇 deep learning for ASR 之前，**2009 年的 ICASSP** 上 Tandem 论文已经很多，大概 **五六十篇**。后面一句“至少 1 年前”按上下文应是“至少 10 年前”。
- **Subspace GMM 论文数量**：口播说同一个 ICASSP 2010 发表了 **三篇** Subspace GMM 论文。
- **Viterbi**：本讲口播没有出现 Viterbi 这个名称。笔记在 alignment 一节把它作为“找概率最大的对齐”的通行叫法补充说明，并标明这是对老师所述 forced alignment 步骤的解释，不是课堂上的原词。
- **字母 C 的具体读音**：口播举例 C 的发音不固定，后面加 H 时发音又不同，但自动转写没有留下两个具体音标。笔记只保留“发音不固定”这一结论，不补写具体音标。
- **视频范围**：本视频在讲完 Very Deep 后结束，并说接下来回到今日的 end-to-end 技术。投影片第 18 页以后的 “Back to End-to-end”、HMM 与 CTC / RNN-T 的 alignment 对照，没有在这支视频中讲授，因此没有截那些页。
- **口播识别误差**：转写中的 HNN、heden mark model 指 HMM；accusive / acive 指 acoustic；inmission / mission 指 emission；高悬 / 高选 / GNN 在 emission 语境中指 GMM；trion / try / phone 指 tri-phone；封ing / 风铃 指 phoneme；tenon / tendon 指 Tandem；NFCCC 指 MFCC；hbri 指 hybrid；sboard 指 Switchboard；ixel four 指 Pixel 4；human parentent 指 human parity。
