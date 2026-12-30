# 第 25 讲：Text Style Transfer and Unsupervised Summarization/Translation/Speech Recognition

- **课程**：李宏毅《[DLHLP 2020] Deep Learning for Human Language Processing》
- **讲者**：Hung-yi Lee 李宏毅
- **视频**：https://www.youtube.com/watch?v=WROBoprE0js
- **时长**：1:34:25
- **本讲主题**：文本风格迁移，以及它如何被推广到**无监督摘要、无监督机器翻译、无监督语音识别**

![课程标题页 Text Style Transfer](slides/slide_01.webp)

## 本讲路线

1. **文本风格迁移**：两堆不成对的文本，如何在没有平行语料的情况下互相转换。
2. **CycleGAN 用在文字上的特殊困难**：生成器与判别器之间的**采样不可微**，以及三类解法（Gumbel-softmax、给判别器连续输入、强化学习）。
3. **强化学习训练文本 GAN 的技巧**：reward 稀疏、每一步都给 reward、Monte Carlo search、step-wise evaluation。
4. **多风格与特征解耦**：StarGAN / Style Transformer，以及 content encoder 与 style encoder。
5. **把“风格”推广成更广义的差异**：文章与摘要、两种语言、语音与文字。
6. **无监督摘要、无监督翻译（词向量对齐到句子翻译）、无监督语音识别**，以及少量标注时的半监督语音识别。

---

## 1. 什么是文本风格迁移

![两堆不同风格的文本，以及负面句转正面句](slides/slide_02.webp)

影像风格转换大家已经很熟悉；这门课前面也讲过语音的风格转换，也就是 **voice conversion**。本讲要讲的是**文字的风格转换**。

所谓“书写风格”可以指非常广泛的面向：

- 一堆是**负面、悲观**的句子，另一堆是**正面**的句子。
- 也可以是**八卦版**的书写风格与**靠北版**的书写风格。
- 后面还会看到：放松与烦躁、男性与女性的发文、年轻人与老年人的发文。

目标是训练一个模型，把左边这一堆文字转成右边这一堆，或者反过来。若两种风格分别是负面与正面，模型就要吃进一句负面句子，输出一句正面句子。

![没有成对资料时，不知道负面句应对应哪一句正面句](slides/slide_03.webp)

**如果有成对资料（paired data）**，也就是知道一句负面句子对应哪一句正面句子，问题就结束了：直接训练一个 **sequence-to-sequence** 模型，把负面句转成正面句即可。

**但文本风格迁移通常没有成对资料。** 我们根本不知道一句负面句子应该对应哪一句正面句子，因此很难用监督学习直接训练。必须用**无监督学习**，从两堆**没有成对关系**的文字里学会风格转换。

影像风格转换、语音风格转换也是这样做的。**文字风格迁移用的技术，与 voice conversion 几乎大同小异**；本讲后面的技术，大多能在 voice conversion 那一讲找到对应。

### 1.1 问答：无监督学习和自监督学习是不是一回事

有同学问：现在听到 unsupervised，都会想到 self-supervised，两者是不是一样。

老师的回答是：**这首先是定义问题**，但有些无监督技术并不算自监督。例如本讲要讲的 **CycleGAN** 也是无监督的，没有用标注资料，但**它并没有做“自己预测自己”这件事**。**要有自己预测自己，才叫自监督学习；没有的话，它属于更广义的无监督学习。**

---

## 2. 用 CycleGAN 做文本风格迁移

![判别器判断生成句是否具有目标风格](slides/slide_04.webp)

做法可以这样想：

1. 训练一个 **discriminator**。它看过很多正面句子，知道正面句子长什么样，于是判断一个句子是正面还是负面。
2. **generator** 把负面句子转成正面句子。
3. 转出来的句子交给 discriminator，希望 discriminator 觉得它是正面的。

![加上重构器，把正面句转回原来的负面句](slides/slide_05.webp)

讲 CycleGAN 时已经强调过很多次：**光有一个 generator 和一个 discriminator 不够。** 还需要另一个网络，这里叫 **reconstructor**（重构器），负责把正面句子**转回原来的负面句子**。

对第一个 sequence-to-sequence 模型，也就是 generator，有两个目标：

- **风格要对**：它把负面句转成正面句，discriminator 认为这个输出是正面的。
- **内容不能跑掉**：这个正面句再交给另一个 sequence-to-sequence 模型后，要能转回**原来那一句**负面句。

**能转回去，才能保证改变的只是风格，句子的内容与架构仍然非常类似。** 这就是 CycleGAN。它与影像的 CycleGAN、voice conversion 的 CycleGAN 没有太大不同。

但把 CycleGAN 直接用在文字上，有一点和语音不一样，值得单独拿出来讲。

---

## 3. 文字生成里的采样不可微

![生成器是 sequence-to-sequence，橙色向量来自 attention](slides/slide_06.webp)

训练 GAN 时，会把 generator 和 discriminator 接起来，当成一个比较大的网络。generator 的目标是骗过 discriminator：调整自己的输出，使输出丢进 discriminator 之后得到想要的结果。然后用梯度下降、反向传播训练 generator。

**在影像和语音上，这件事没有问题。** 做 voice conversion 时，往往只是接一个 CNN，把一段声音转成另一段**长度一样**的声音。

**文字不一样。** 文字风格迁移是输入一个句子、输出另一个句子，而且**输出长度可以和输入不同**，所以 generator 通常是 **sequence-to-sequence** 模型。

![解码器逐步采样 token](slides/slide_07.webp)

sequence-to-sequence 的运作过程：

1. 橙色向量是从 **attention** 得到的 context vector。
2. 它进入 RNN，产生一个 **token distribution**。
3. 根据这个分布**采样**出一个 token。
4. 采样结果在下一个时间步再送进 RNN，得到下一个分布，再采样，如此反复。

![采样出的 token 序列送进判别器，判别器输出一个标量](slides/slide_08.webp)

采样出来的结果交给 discriminator。discriminator 读入这个句子，输出一个分数，判断它是否具有某种风格，例如是不是正面的。

一般做 GAN 时，接下来就是调整 generator 的参数，希望 discriminator 的输出越大越好：把两者合成一个网络，用反向传播把误差信号从输出一路传回输入。

![问题：能不能用梯度上升](slides/slide_09.webp)

![答案是不能，因为中间有不可微的采样](slides/slide_10.webp)

**文字上不能直接这样做。** 原因是 generator 和 discriminator 中间有一个**随机采样**。采样是**不可微**的，所以把两者看成一个网络时，整个网络不可微，不能单纯用熟悉的梯度方法去训练 generator，让 discriminator 的输出变大。

这是一个很大的主题，本讲不细讲，只列出文献，并说明这些研究大致分成三类。

### 3.1 三类解法

![三类解法及其文献](slides/slide_11.webp)

| 类别 | 核心想法 | 课件列出的文献 |
|---|---|---|
| **Gumbel-softmax** | 用重参数化技巧，把采样变成可微 | Matt J. Kusner et al., arXiv 2016；Weili Nie et al., ICLR 2019 |
| **Continuous Input for Discriminator** | 不把采样后的离散 token 给判别器，而给连续分布 | Sai Rajeswar et al., arXiv 2017；Ofir Press et al., ICML workshop 2017；Zhen Xu et al., EMNLP 2017；Alex Lamb et al., NIPS 2016；Yizhe Zhang et al., ICML 2017 |
| **Reinforcement Learning** | 不可微就改用强化学习 | Yu et al., AAAI 2017；Li et al., EMNLP 2017；Tong Che et al., arXiv 2017；Jiaxian Guo et al., AAAI 2018；Kevin Lin et al., NIPS 2017；William Fedus et al., ICLR 2018 |

**哪一招比较强，不好说。** 老师认为第二类（连续输入）和第三类（强化学习）比较流行，但两者谁更强没有定论：

- 有人说强化学习训练不稳定，所以改用连续输入。
- 也有人说连续输入的结果不好，所以改用强化学习。
- 强化学习又很吃技巧：参数要调好，还要一大堆小秘诀，结果才会好。

**如何处理采样不可微，当时仍是未解问题。**

### 3.2 Gumbel-softmax

![Gumbel-softmax 借用 VAE 的重参数化技巧](slides/slide_12.webp)

Gumbel-softmax 本讲不细讲，只留下关键字。它的想法和训练 **VAE** 时用的 **reparameterization trick（重参数化技巧）** 很像。

课件把三种计算图画在一起：

- **(a)** 普通的确定性、可微节点：梯度可以一路反传。
- **(b)** 中间有随机节点：随机采样挡住了反向传播。
- **(c)** 用重参数化：把随机性挪到外部噪声 $g$，再由 $\log P_\theta(Y)$ 与 $g$ 组合成可微的 $y$，梯度就能传回参数 $\theta$。

**结论：本来采样不可微；用了这个技巧之后，采样这件事变成可微的。**

### 3.3 给判别器连续输入

![把 token 分布直接交给判别器，避开采样](slides/slide_13.webp)

既然采样不可微，那就**避开采样**。不要让 discriminator 看采样结果，而是直接把 **token distribution** 交给它。

token distribution 是连续的，可以看成一个向量。这样从 generator 到 discriminator 中间就没有采样，两者可以合成一个网络，直接训练 generator 去最大化 discriminator 的输出。**想法非常单纯，却能避开采样问题。**

![真实句子是 one-hot，生成分布永远不是 one-hot](slides/slide_14.webp)

为什么这个办法没有被全面采用？因为它有一个很严重的问题。

discriminator 要判断看到的东西是真是假。真实的、人写的句子，对机器来说是一串向量；每个 token 通常表示成 **one-hot vector**：只有一维是 1，其余都是 0。

generator 若直接输出一串 distribution，这些向量是连续的，不会刚好是全 0 或全 1。即使某一维特别高，其他维仍会有一点值。

于是 discriminator **太容易分辨两者**：看这串向量是不是 one-hot 就够了。是 one-hot 就说是真的，不是 one-hot 就说是假的。generator 为了骗过它，第一件想做的事就是让分布越来越 **sharp**、越来越接近 one-hot。**结果是什么都学不到。**

课件上的对照：

- 真实句子：每一列都是标准 one-hot，例如某一维为 1、其余为 0。
- 生成结果：例如 $0.9, 0.1, 0.1, \ldots$，**永远不可能是 one-hot**。
- 因此 discriminator 可以立刻找出差别。

**补救：给 discriminator 更强的约束，把它变弱。** 例如使用 **WGAN**。WGAN 要求 discriminator 近似一个 **1-Lipschitz** 函数，也就是要足够平滑。约束变强、判别能力被削弱之后，它也许就不能那么轻易地区分真实句子和生成句子，连续输入这一招仍然可以用。

**课件上没有写、但老师口头补充的一招：改用词向量。** 真实句子不必用 one-hot，可以把每个 token 换成它的连续表示，也就是 **word embedding**。但若真实侧是 embedding，生成侧仍是 token distribution，两边还是太不像。

正确做法是：真实句子用 embedding 表示；生成侧则按 token distribution 对 embedding 做**加权和**，也就是用分布对 embedding 做插值：

$$
\tilde{e}_t = \sum_{v \in V} p_t(v)\, e_v
$$

这样得到的两组向量序列，本质上就不那么容易被表面形状区分开。discriminator 不能只看向量是不是 one-hot，而必须看更深层、和语义有关的东西。**连续输入加上 word embedding，往往会带来不错的结果，仍然大有可为。**

![三类解法中的强化学习一类被框出](slides/slide_15.webp)

### 3.4 强化学习

![生成器是智能体，采样 token 是动作，判别器是环境，分数是奖励](slides/slide_16.webp)

机器学习课里讲过一个口诀：**什么东西不能微分，就用强化学习，用 policy gradient。** 放到文字 GAN 里也一样。

对应关系：

| 强化学习 | 文字 GAN |
|---|---|
| agent | generator |
| action | 采样出来的 token。打电玩时动作是上下左右、开火；这里每个 token 都是一个动作，动作数可能上万 |
| environment | discriminator |
| reward | discriminator 输出的分数 |

然后用 RL 算法，例如 **policy gradient**，也可以用更进阶的方法，训练 agent，让 reward 越高越好，也就是让 discriminator 的输出越高越好。

![奖励函数会随判别器一起改变](slides/slide_17.webp)

和一般 RL 有一个关键不同。**一般 RL 的环境是固定的**：下围棋时怎样算输赢是固定的，打电玩时打死一只怪得多少分也是固定的。

这里的环境是 discriminator。discriminator 也是一个网络，参数会随着训练改变。于是**整个训练过程中，reward function 和环境都在不断改变**。就像下围棋时规则一直在变，或者打死一只怪有时 5 分、有时 1000 分。

规则不变时 RL 已经很难训练；规则还会变，就更难。

![RL 难训练加上 GAN 难训练，合在一起是灾难](slides/slide_18.webp)

**RL 以难训练、训练不稳定闻名，GAN 也以训练不稳定闻名。两个加起来就像灾难。** 表面上可行，实际做起来千难万难，所以若要用 RL 训练 generator 去骗过 discriminator，**需要一些技巧（tips）**。

### 3.5 ScratchGAN：哪些技巧有用

![ScratchGAN 对各技巧的消融，指标是 FED，越小越好](slides/slide_19.webp)

Cyprien de Masson d'Autume 等人的论文 **ScratchGAN**（arXiv 2019）把各种用 RL 训练 generator 的技巧试了一轮。

评量指标是 **FED**。本讲不细讲 FED 的定义，只要记住：**FED 越小越好**。FED 越小，代表 generator 产生的文字越好，训练越成功。

课件上的瀑布图从 baseline 往下走到 ScratchGAN：

- **SeqGAN-step**：非常重要。**不用这个技巧，根本训练不起来。** baseline 本身已经用了它。
- **large batch**：大的 batch size 非常有效，FED 明显下降。但老师提醒“只能听听就好”，因为那么大的 batch 自己往往开不起来。
- **discriminator regularization**：给 discriminator 加一些正则化，有用。
- **pretrained embeddings**：预训练词向量，帮助较小。
- **REINFORCE value baseline**：一些强化学习技巧也有用。
- 最后得到 **ScratchGAN**，FED 最低。

### 3.6 每一步都给 reward

![You、You is、You is good 分别得到不同分数](slides/slide_20.webp)

为什么 RL 放进 GAN 会这么难？因为 **discriminator 要等 generator 产生完整的一段文字之后，才给整段文字一个分数**。

例如 generator 产生 “you is good”。这是很烂的句子，discriminator 知道它不像人写的，于是给很低的分数。但从 generator 的角度看，它只知道产生这一串 token 之后得到了低分，**不知道到底是哪一个 token 导致分数这么低**。

所以这里的 **reward 非常稀疏（sparse）**。它比较像下围棋：一整盘下完才知道输赢。打电玩则不同，很多时刻都能得到 reward，例如打死一只怪就有分数。

因此需要前面说的技巧：**Reward for Every Generation Step**。不只给整个句子分数，还要让系统给句子的**每一个子序列**一个分数。

课件例子：

| 子序列 | 分数 |
|---|---|
| You | 0.9 |
| You is | 0.1 |
| You is good | 0.1 |

discriminator 告诉 generator：“You” 其实是好的，到了 “You is” 才变差。于是 generator 比较快发现 **“is” 这个 token 生成错了**，比较快修正参数，比较容易训练起来。

怎么做到给每个子序列打分？文献上大致有三种方法：

1. **Monte Carlo (MC) Search**（Yu et al., AAAI 2017）。和 AlphaGo 的做法很像：从当前子序列（例如 “You”）出发，继续采样出更多完整句子，全部交给 discriminator 打分，再把分数平均，就知道这个子序列有多好。**目前看来有效，但运算量太大。**
2. **Discriminator For Partially Decoded Sequences**（Li et al., EMNLP 2017）。另外训练一个特别的 discriminator，专门判断一个子序列好不好。**这个方法往往比较差。**
3. **Step-wise evaluation**（Tual, Lee, TASLP 2019；Xu et al., EMNLP 2018；William Fedus et al., ICLR 2018）。训练一个特殊的 discriminator：它读完整句时，**每看一个 token 就给一个分数**，判断看到这个 token 为止，这个序列好不好。

老师的经验：**step-wise evaluation 往往可以得到和 Monte Carlo search 差不多的效果，而且运算量小很多**，是值得尝试的做法。第二种方法往往较差。

---

## 4. CycleGAN 做文本风格迁移的实际结果

![负面句转正面句的课堂结果](slides/slide_21.webp)

来源：Lee et al., ICASSP 2018。实验结果由张琼之同学提供。任务是把负面句子转成正面句子，也是下一个作业要做的事情。

| 负面输入 | 模型输出 |
|---|---|
| 胃疼，没睡醒，各种不舒服 | 生日快乐，睡醒，超级舒服 |
| 我都想去上班了，真够贱的！ | 我都想去睡了，真帅的！ |
| 晕死了，吃烧烤、竟然遇到个变态狂 | 哈哈哈～，吃烧烤～竟然遇到帅狂 |
| 我肚子痛的厉害 | 我生日快乐厉害 |

观察：

- 机器知道“上班”的相反是“去睡”。
- “变态狂”被改成“帅狂”，机器自己发明了奇怪的词，它觉得变态狂的相反是帅狂。
- “胃疼”和“肚子痛”的相反都被换成“生日快乐”。机器似乎学到：肚子有毛病，相反就是生日快乐。
- 有些输出并不通顺，例如“我生日快乐厉害”，说明转换规则被学到了一部分，但句子质量仍不稳定。

![放松与烦躁、男性与女性、年轻人与老年人的风格转换](slides/slide_22.webp)

除了正负面，还可以做更广泛的转换。Lample 等人（ICLR 2018）的例子：

**Relaxed 与 Annoyed**

- Relaxed：Sitting by the Christmas tree and watching Star Wars after cooking dinner. What a nice night
- Annoyed：Sitting by the computer and watching The Voice for the second time tonight. What a horrible way to start the weekend
- Annoyed：Getting a speeding ticket 50 feet in front of work is not how I wanted to start this month
- Relaxed：Getting a haircut followed by a cold foot massage in the morning is how I wanted to start this month

机器自动觉得看 *The Voice* 会让人烦躁。老师说自己看不太懂为什么连看两次 *The Voice* 会烦躁，但模型就是这样转的。它知道什么样的句子人会觉得放松，什么样的句子人会觉得烦躁。

**Male 与 Female**

作者在 Twitter 等社交媒体上收集男性发文和女性发文，再让它们互转。

- Male：Gotta say that beard makes you look like a Viking.
- Female：Gotta say that hair makes you look like a Mermaid...
- Female：Awww he's so gorgeous, can't wait for a cuddle. Well done
- Male：Bro he's so f\*\*\*ing dope, can't wait for a cuddle. Well done bro

机器自动觉得男生会讲 Viking，女生会讲 Mermaid；男生版本更容易出现 bro。

这类两性话题很敏感。作者特别加了一段很长的注释，说明使用 gender 或其他属性作为区分时，数据里可能有性别刻板印象，并表示他们不认同这些刻板印象，希望模型能帮助研究公平与偏见，而不是强化偏见。

**Age 18–24 与 65+**

- 18–24：You cheated on me but now I know nothing about loyalty
- 65+：You cheated on America but now I know nothing about patriotism. So ok.
- 65+：Ah! Sweet photo of the sisters. So happy to see them together today.
- 18–24：Ah 😊 Thankyou 💕 #sisters 💕 happy to see them together today.

老师说自己看不太出来为什么上面那句算年轻人、下面那句算老年人，但有一个很明显的差异：**年轻人的句子里比较多表情符号，老年人的句子比较少表情符号。**

---

## 5. 多种风格：StarGAN 与 Style Transformer

![两两风格都要一个生成器，对比 StarGAN](slides/slide_23.webp)

前面讲的是 CycleGAN。在影像风格转换里，如果有很多种风格，通常不会选 CycleGAN，因为**每两种风格之间都要训练一个 generator，太麻烦**。这时会采用 **StarGAN**。

voice conversion 里也讲过：若要让多个人的声音互换，也可能选择 StarGAN。课件写明：

> For CycleGAN: If there are N speakers, you need N × (N − 1) generators.

也就是 $N$ 个说话人需要 $N(N-1)$ 个生成器。StarGAN 则用一个模型处理多个域之间的转换。

![Style Transformer 是文字版的 StarGAN](slides/slide_24.webp)

文字上也有对应做法，叫 **Style Transformer**（Ning Dai et al., ACL 2019），也就是**文字版的 StarGAN**。老师说作业讲解时助教会给更详细的说明，这里只放论文截图，说明 StarGAN 的想法也可以用在文字上。

课件结构：

- 上方是自重构：输入 $x$ 与风格 $s$，经过 $f_\theta(x, s)$ 得到 $y$，并用 $\mathcal{L}_{self}$ 要求还原自己。
- 中间把风格换成 $\hat{s}$，得到 $\hat{y} = f_\theta(x, \hat{s})$。
- 再把 $\hat{y}$ 和原风格 $s$ 送回同一个模型，用 $\mathcal{L}_{cycle}$ 要求转回 $x$。
- 判别器 $d_\phi(\hat{y})$ 提供 $\mathcal{L}_{style}$，判断转换后的句子是否具有目标风格。

---

## 6. 另一大类：特征解耦

![语音转换与文本风格迁移的内容编码器和风格编码器](slides/slide_25.webp)

讲 voice conversion 时说过，语音风格转换有两大类：

1. **CycleGAN**
2. **特征解耦（feature disentanglement）**

文字风格迁移也可以做特征解耦。

在 voice conversion 里，一个 encoder 抽出 **content**，另一个 encoder 抽出 **speaker** 信息。只要把 speaker 那一部分换掉，就能做声音转换。训练时要求重构结果和输入尽可能接近，也就是当成 **autoencoder** 来训练。

文字上也一样：

- 一个 **Content Encoder** 抽出文字内容。
- 一个 **Style Encoder** 抽出文字风格。
- **Decoder** 同时读入内容和风格，还原原来的句子。

要做风格转换时，**只要把 style encoder 的输出换掉**，decoder 就应产生不同风格的文字。原理与 voice conversion 一模一样。

![用 GAN 做解耦的几篇较早论文](slides/slide_26.webp)

文献上确实有这一系列方法。课件列出：

- Fu et al., AAAI 2017：Encoder GRU 得到 content $c$ 与 style $s$，Decoder GRU 重构；另有一个 classifier 看 style，用来约束风格信息。
- Hu et al., ICML 2017：encoder 把 $x$ 分成 $z$ 与 $c$，generator 再生成 $\hat{x}$，discriminators 约束生成结果。
- Shen et al., NIPS 2017：两种风格的句子分别编码，并用判别器区分。

最早的一系列方法采用类似 GAN 的技术：加一个 discriminator，要求 **content 的输出让 discriminator 没办法看出它是什么 style**。

这些用 GAN 做解耦的论文大多是 **2017 年**的，对当时来说已经偏早。近年来这一招比较少被采用。做文本风格迁移时，**往往是 CycleGAN 那一系列表现比较好**。

可能的原因：**把一个句子压缩成 embedding，实际上并不容易。**

2016、2017 年很流行用 **VAE** 训练文字的 sequence-to-sequence。VAE 很早就用在影像上：把影像压到 latent space，在 latent space 里移动，就能产生不同影像。于是有人想把句子也投影到 embedding space，再在里面移动，产生不同风格的句子。**结果发现这相当困难。** 很难把句子压到 latent space 之后，再移动并产生出正确、合乎文法的句子。

原因之一是**文字本身是离散的**。把离散的句子硬压到连续的 latent space 之后，空间里可能有非常多**空洞**。句子只占 latent space 里很小的一块；很多位置采样出来，根本产生不了合理的句子。因此这个想法在文本风格迁移里逐渐显得没那么有效，CycleGAN 系列往往更好。

### 6.1 用另一段离散文字来表示内容

![删掉风格相关词，再按目标风格补回去](slides/slide_27.webp)

文本风格迁移里有一个值得分享的想法。既然把句子压成连续向量有困难，能不能**把内容也用离散的东西来表示**？离散的东西，就可以是**另一段文字**。

例子：content encoder 读入 “The food is delicious.”。若风格是正面或负面，**delicious** 和情感、风格比较有关系。content encoder 就把 delicious 抹掉，只留下 “The food is ???”。

它输出的不是人无法直接判断的连续向量，而是一个句子。再把这段被删过的句子和目标 style 一起交给 decoder，要求还原原来的句子。若 style 是 positive，decoder 可能知道丢掉的词应补回 delicious。

文献：

- **Li et al., NAACL 2018**：删掉与 attribute marker 有关、也就是与 style 有关的词。例如 “great food but horrible staff and very very rude workers!” 删成 “great food staff and very workers!”，再指定 target = positive，系统生成 “great food, awesome staff, very personable and very efficient atmosphere!”。这篇用的是 **rule-based** 方法：哪些词该删，由规则决定，不是端到端训练出来的。
- **Xu et al., ACL 2018**：设法做到端到端。两个模块：
  - **Neutralization Module**：相当于这里的 content encoder。输入 “The food is very delicious”，自动把 delicious 盖掉，得到 “The food is very _”。
  - **Emotionalization Module**：相当于 decoder。告诉它要产生负面句，它输出 “The food is terrible”；告诉它要产生正面句，它输出 “The food is very delicious”。

盖掉哪些词本身也是离散操作，**不可微**。这篇用 **强化学习** 训练 neutralization module 学会该盖哪些词。它还用了一个比较好的初始化：先训练一个 **classifier**，判断句子里哪些词和 sentiment、风格比较有关，再从“这些词比较应该被盖掉”的状态开始学。

---

## 7. 风格可以比“文风”更广：无监督摘要

![影像风格、语音风格、文本风格，以及文章与摘要](slides/slide_28.webp)

前面把正面句和负面句分别当成两种书写风格。**也可以把长文章当成一种书写风格，把简短摘要当成另一种书写风格。** 这样就能直接训练一个模型，把文章转成摘要，而不需要标注的成对资料。这就是 **unsupervised abstractive summarization**。

![无监督摘要：只有文章，没有对应摘要](slides/slide_29.webp)

过去做摘要，是训练 sequence-to-sequence 模型读一篇文章、输出摘要。只要收集到大量文章及其对应摘要，就可以用监督学习。但产生这种资料非常耗费人力。

无监督摘要只需要：

- 给机器读一大堆文章；
- 给机器看一大堆摘要。

**这些文章和摘要不需要来自同样的来源，也不需要有对应关系。** 它们可以来自不同来源。我们只是告诉机器：人类写的文章长什么样，人类写的摘要长什么样，然后让机器在这两种“风格”之间转换。

![判别器判断是不是人写的摘要，重构器把摘要还原成文章](slides/slide_30.webp)

想法和刚才的 CycleGAN 文本风格迁移一模一样，把同样的技术套过来即可。

- 把文章变成摘要的 sequence-to-sequence 模型是 generator。
- discriminator 判断一段文字是**人写的摘要**，还是 generator 产生的文字。
- 还需要另一个 sequence-to-sequence 模型，也就是 reconstructor，**把摘要还原回原来的文章**。

![最小化文章与还原文章之间的重构误差](slides/slide_31.webp)

**一篇文章被缩写之后，仍然要能被扩写回原来的文章。** 这样缩写后的摘要才包含文章中最重要的信息。discriminator 则确保这段文字是人读得懂的摘要。用这样的方法，确实有机会让机器在无监督条件下学会做摘要。

### 7.1 摘要实验结果与 ROUGE

![English Gigaword 上的 ROUGE 结果](slides/slide_32.webp)

来源：Wang, Lee, EMNLP 2018。数据是 **English Gigaword**，用**文章标题作为摘要**。

评估摘要系统常用 **ROUGE**。本讲不细讲公式，精神是：**机器产生的摘要和人写的摘要越像、相同的词越多，ROUGE 越大。**

每篇文章都有人写的摘要作为标准答案。模型读文章后产生自己的摘要，再和人写的摘要比对共用了多少词。

有人会问：ROUGE 不是只看字面上有没有共同词汇，没有考虑句子的意思吗？**是的。ROUGE 没有考虑更深的语义，只看字面上有没有共同词汇。** 但它是摘要领域当时最常用的做法，多数人可以接受。

| 方法 | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Supervised | 33.2 | 14.2 | 30.5 |
| Trivial | 21.9 | 7.7 | 20.5 |
| Unsupervised (matched data) | 28.1 | 10.0 | 25.4 |
| Unsupervised (no matched data) | 27.2 | 9.1 | 24.1 |

- **Supervised**：用了 300 万篇以上的新闻及其对应摘要。
- **Trivial**：直接把文章的前几句拿出来当摘要。新闻往往前几句就是不错的摘要，所以这个 baseline 不是随机乱猜，ROUGE 仍有一定分数。监督学习仍然比它好一些。
- **Matched data**：用 English Gigaword 自己的标题训练 discriminator。文章和摘要来自同一个语料，有点“作弊”，但仍然不是把配对关系告诉模型。结果比 trivial 好，但赢不过监督学习。**比 trivial 好，代表无监督方法学到了比“抽前几句”更复杂的行为。**
- **No matched data**：文章来自 English Gigaword，摘要来自别的语料（CNN / Daily Mail 的标题），和这些文章没有对应关系，只是让机器看到人写的摘要大概长什么样。结果和 matched 差不了太多，而且仍然比 trivial 好得多。

### 7.2 课间问答：ROUGE 的 1、2、L

课间有同学打出 “LCS?”。老师知道他是在问 ROUGE-L 的 L 是不是 LCS。

- **ROUGE-1** 的 1 是 **unigram**：机器摘要和答案里有多少 unigram 相同。
- **ROUGE-2** 的 2 是 **bigram**：有多少 bigram 相同。bigram 相同的比例通常低于 unigram，所以 **ROUGE-2 通常低于 ROUGE-1**。
- **ROUGE-L** 的 L 就是 **LCS（longest common subsequence，最长公共子序列）**。

大家对 ROUGE 有很多意见，觉得只看 unigram overlap 太简单。**但当时还没有更好的方法可以取代 ROUGE。** 有一篇文献研究 ROUGE 和人类评分的相关性。直觉上也许 ROUGE-2、ROUGE-3、ROUGE-4 更高阶，会更接近人的感知；**结果反而是 ROUGE-1 和人类感知最像。** 原因并不清楚，但它仍是大家可以接受的评估指标。

### 7.3 更多无监督摘要

![带语言先验的无监督摘要，以及无监督多文档摘要](slides/slide_33.webp)

课件另外列出：

- **Unsupervised summarization with language prior**（Baziotis et al., NAACL 2019）：compressor 把 $x_1,\ldots,x_N$ 压成较短的 $y_1,\ldots,y_M$，reconstructor 再还原；损失包括 reconstruction loss、topic loss 和 **LM prior loss**。
- **Unsupervised multi-document summarization**（Chu et al., ICML 2019）：多篇 review 经 encoder 后取 mean，得到 combined review representation，再由 decoder 生成 summary；同时有 autoencoder reconstruction loss，以及 average summary similarity。

---

## 8. 无监督机器翻译

![把两种语言也看成两种风格](slides/slide_34.webp)

到目前为止，两种风格的文字只是书写风格不同，**仍然是同一种语言**。如果一边是英文、一边是中文，机器能不能自动学会在两种语言之间转换？如果可以，就能做 **unsupervised translation**。

一般做翻译需要大量成对资料，例如知道 “How are you?” 对应“你好吗”，“goodbye” 对应“再见”。用文本风格迁移的思路，有机会只给机器读一堆英文、一堆中文，它就自动学会翻译。

### 8.1 先从词向量对齐做起

最早这一系列研究从 **word embedding mapping** 开始。直接学句子对句子太难，也许可以先学 **word-by-word translation**：知道“狗”对应 dog，“猫”对应 cat。

### 8.2 问答：为什么中文语音和英文语音不能直接当成 voice conversion 来做语音翻译

同学问：如果收集一大堆中文声音和一大堆英文声音，套用风格转换，是不是就能自动做语音翻译？

老师说，他没有看过有人真正成功这样做。若在 voice conversion 里给一堆中文声音和一堆英文声音，**目前看起来恐怕很难学会翻译**。它可能只学到比较接近信号层面的东西，例如在中文声音里加点英文口音，在英文声音里加点中文口音。

原因在于 discriminator 判断一段声音像不像那一堆英文声音时，凭借的是什么。若直接给 discriminator 声音信号，它未必读得懂句子里有哪些英文词汇，更可能只看到信号层面、和发音相关的 pattern。因此直接用 CycleGAN 做语音上的翻译，往往只能做到信号层面的转换。

这仍是尚待研究的问题。也许让 discriminator 看到更 long-term、整句的信息，或者资料量足够多，它才比较有机会看到语义。**若 discriminator 在判断时真的能看到语义，也许仍有机会做到翻译，并不是完全不可能。** 后面课程结尾也提到，确实有人尝试过无监督语音翻译，而且机器确实学到了一点东西。

### 8.3 词向量为什么可以对齐

![两种语言的词向量云尚未对齐](slides/slide_35.webp)

![对齐之后两团词向量重合](slides/slide_36.webp)

每个语言都可以用该语言的一大堆文字训练出 word embedding。目标是把不同语言的 word embedding 对在一起，让**意思相同的词，向量也相同或彼此对应**。

![英文 rabbit、jump、fish、swim 与中文兔子、跳、鱼、游](slides/slide_37.webp)

英文 embedding 和中文 embedding 是分开训练的，所以不能期待 rabbit 的向量正好等于“兔子”的向量。即使意思相同，向量通常也不一样。

但这两堆 embedding 之间，可能**只差一个转换，而且这个转换很可能只是线性转换**。把左边每个向量都乘上同一个矩阵 $W$，也许就变成右边那堆向量。这个例子里，只要把 jump、rabbit、fish、swim 稍微做逆时针旋转，就能对上“跳”“兔子”“鱼”“游”。

为什么会这样？**word embedding 表示的是词汇和词汇之间的关系。** 英文里 rabbit 与 jump、fish 与 swim 的关系，和中文里兔子与跳、鱼与游的关系其实一样。若 embedding 真的抓到了词与词的关系，不同语言里意思相同的词，彼此之间的相对位置就会相似。两堆点之间可能只差一个线性变换，例如一个旋转。

若能找到这个线性变换 $W$，把英文 embedding 乘上 $W$ 之后得到对应的中文 embedding，就能做**词对词的翻译**。

![用数字作为天然的成对锚点，并列出对齐方法](slides/slide_38.webp)

怎么找到 $W$？

**比较简单的是监督想法。** 已经知道某些英文词对应某些中文词，例如 jump 就是跳、rabbit 就是兔子。也可以少用人工标注：不同语言往往都有**阿拉伯数字**，而且同一个数字意思相同。1 对应 1，2 对应 2，0 对应 0。于是有一堆天然的标注资料，可以训练出 $W$，再把 $W$ 用到其他不知道对应关系的词上。

**更进一步，希望完全不用标注，连数字都不用。** 有一系列做法试图在完全 unlabeled 的情况下，把两组 embedding 对齐，把其中一组旋转成另一组，从而做词对词翻译。Hartmann et al. 的整理把这些方法分成无监督步骤和监督步骤：

| 作者 | 无监督步骤 | 监督步骤 | 额外技巧 |
|---|---|---|---|
| Barone (2016) | GAN | None | |
| Zhang et al. (2017) | Wasserstein GAN | Procrustes | |
| Conneau et al. (2018) | GAN | Procrustes | |
| Hoshen and Wolf (2018) | ICP | Procrustes | Restarts |
| Alvarez-Melis and Jaakkola (2018) | Gromov-Wasserstein | Procrustes | |
| Artetxe et al. (2018) | Gromov-Wasserstein | Stochastic | |
| Yang et al. (2018) | Gromov-Wasserstein | MMD | |
| Xu et al. (2018) | GAN | Sinkhorn | Back-translation |
| Grave et al. (2018) | Gold-Rangarajan | Sinkhorn | |

一个直观想法是用 GAN：把 $W$ 当成 generator，embedding 乘上 $W$ 就等于通过 generator 得到输出；再训练 discriminator，希望这些输出和另一语言的 embedding 越接近越好。

还有比较出人意料的发现：**两堆资料直接做 PCA，有时就会被对齐。** 这不太好解释，但文献里确实有这类现象。

词对词翻译**没有考虑词序**，所以不会得到非常好的句子翻译。但这一系列方法后来有很大突破。

### 8.4 VecMap：无监督词翻译可以超过用 5K 词典的监督方法

![VecMap 在多种语言对上的词翻译准确率](slides/slide_39.webp)

**VecMap**（Artetxe et al., ACL 2018）的结果很惊人。表中比较 EN-IT、EN-DE、EN-FI、EN-ES。

- 过去的监督方法用了 **5K** 的成对词典，也就是 5000 个英文词知道对应到另外 5000 个目标语言词。
- 经过多年研究和许多技巧之后，**无监督方法居然可以比这些监督方法还好一些**。
- 在 None（完全无监督）一组里，Proposed method 达到 **EN-IT 48.13、EN-DE 48.19、EN-FI 32.63**。
- 同一组里，Zhang et al. (2017a) 在 $\lambda = 1$ 或 $\lambda = 10$ 时几乎是 0，说明无监督对齐并不是随便就能成功，方法本身很关键。

### 8.5 句子级无监督翻译：两个自编码器

![语言 A 与语言 B 各自的编码器和解码器](slides/slide_40.webp)

接下来才是真正的句子对句子翻译。来源：Lample et al., ICLR 2018。

假设有 language A 和 language B。只有一堆 A 的资料、一堆 B 的资料，**没有 A 与 B 的对应关系**。

先训练：

- language A 的 encoder $EN_A$ 和 decoder $DE_A$；
- language B 的 encoder $EN_B$ 和 decoder $DE_B$。

$EN_A$ 和 $DE_A$ 串起来是一个 **autoencoder**：Sentence A 进入 encoder，decoder 还原原来的句子。B 也一样。

![输入要加噪声，否则 attention 可以直接复制](slides/slide_41.webp)

训练时，要给 Sentence A 和 Sentence B **加噪声**。噪声包括随机丢掉一些词，或者改变一些词的顺序。这有点像 BERT：把输入句子做各种干扰之后，让模型没办法那么容易还原原句。

为什么要加噪声？因为 encoder 和 decoder 中间通常会接 **attention**。如果中间没有 attention，结果通常很差；处理输入句子和输出句子，用的就是 sequence-to-sequence。**如果输入和输出一模一样，模型什么都不用学，直接用 attention 把词一个一个复制过去就好了。** 加噪声之后，输入和目标输出不再相同，decoder 就不能单纯靠 attention 复制出一模一样的句子。

### 8.6 交叉解码不够：两个 encoder 的空间没有对齐

训练完两个 autoencoder 之后，期待可以把 $EN_A$ 的输出接给 $DE_B$：输入 A 语言的句子，经过 $EN_A$，再经过 $DE_B$，得到 B 语言的句子。

**事实上没有这么容易。** 两个 encoder 是分开训练的，没有理由用同样的方式编码信息。$DE_A$ 看得懂 $EN_A$ 的表示，$DE_B$ 看得懂 $EN_B$ 的表示，但**不代表 $DE_B$ 看得懂 $EN_A$ 的表示**。对 $DE_B$ 来说，那些东西可能只是乱码，因此得不到正确翻译。

解决办法之一是加一个 discriminator，判断当前的表示来自 $EN_A$ 还是 $EN_B$。两个 encoder 除了要编码正确信息、让各自的 decoder 能还原之外，还要让输出的分布**越接近越好**，使 discriminator 分不出差别。

期待是：当两者输出分布很接近、discriminator 分不出来时，$DE_B$ 不只看得懂 $EN_B$，也看得懂 $EN_A$，从而帮助翻译。

**光有这一招仍然不够。**

### 8.7 回译：A 到 B 再回到 A

![A 经 EN_A 和 DE_B 变成 B](slides/slide_42.webp)

![再经 EN_B 和 DE_A 转回 A，并要求与原句接近](slides/slide_43.webp)

另一招是 **back-translation（回译）**：

1. 把 language A 的句子送进 $EN_A$，再送进 $DE_B$，产生一个 language B 的句子。
2. 把这个 B 句子当作 $EN_B$ 的输入，再经过 $DE_A$，得到 language A 的句子。
3. 要求**最后转回来的 A 句子和原来的 A 句子越接近越好**。

这和 CycleGAN 的循环一致性是同一个思想。

![回译可能被错误对应骗过：How are you 被译成再见](slides/slide_44.webp)

光有回译也不够。encoder 和 decoder 可以作弊：

- 输入 “How are you?”，经过 $EN_A$ 和 $DE_B$，输出“再见”。
- “再见”再进入 $EN_B$ 和 $DE_A$，只要它们学会把“再见”对回 “How are you?”，输入和输出仍然可以很接近。

因为完全没有标注资料，模型并不知道 “How are you?” 不应该对应“再见”。**只要它学到一个错误但可逆的对应，回译损失也可以很小，机器仍然没有学会翻译。**

### 8.8 借用另一个无监督翻译模型

![回译作弊的具体例子：How are you 被对应到再见](slides/slide_45.webp)

![从另一个无监督翻译模型出发](slides/slide_46.webp)

还有一招：借用**另外一个**无监督翻译模型。它的表现当然可能不好；如果已经有一个很好的无监督翻译模型，翻译问题就已经解决了。

这个较弱的模型输入 “How are you?” 时，也许不能正确翻译，而会翻成“好吗你”之类顺序不对的结果。但至少有点接近，不会差太多。

于是 $EN_B$ 和 $DE_A$ 就不能乱学。它们至少要学到把“好吗你”对回 “How are you?”。训练 autoencoder 时，encoder 的输入本来就会加噪声，所以它也许会把“好吗你”这种词序当成一种噪声。之后若输入的是“你好吗”，它也可以翻译成 “How are you?”。

这个比较弱的模型从哪里来？**可以用前面的 word embedding mapping 得到的词对词翻译。** 词对词翻译往往做得还可以，只是词序不太对。先把它当成这里的 another model，**固定不动**，只训练 $EN_B$ 和 $DE_A$。

这个过程可以反复进行：

1. 一开始，另一个无监督翻译模型是词对词模型。
2. 把 $EN_B$ 和 $DE_A$ 训练好之后，再把它们当成新的、固定的另一个模型。
3. 重新训练另一条路径。

**初始模型是词向量的词对词模型；有了比较好的句子翻译模型之后，就替换掉旧模型，迭代地 bootstrap，一步一步改进。**

### 8.9 无监督翻译的实验结果

![监督翻译随平行句数增加而上升，无监督结果是水平线](slides/slide_47.webp)

较早的一篇是 Lample et al., ICLR 2018。老师第一次看到这个结果时觉得非常惊人。

实验做了英法、英德翻译。横轴是监督学习所用的平行训练句数，从 $10^4$ 到 $10^7$。平行资料越多，监督方法的 BLEU 越高。

无监督方法不给任何平行资料，只给一堆英文和一堆法文，或一堆英文和一堆德文，结果是图上的水平线。

![无监督用 1000 万句，约等于监督用 10 万句对](slides/slide_48.webp)

课件结论：

$$
\text{Unsupervised learning with 10M sentences}
\;\approx\;
\text{Supervised learning with 100K sentence pairs}
$$

也就是说，**无监督方法用 1000 万句单语资料训练，和监督学习用 10 万句对得到的结果差不多。** 如果手里的平行资料少于约 10 万句对，甚至可以直接做无监督学习。

![后续加入短语模型与 BERT 类预训练后的 BLEU](slides/slide_49.webp)

同一个团队后来持续改进：

- 原来用 sequence-to-sequence 翻译模型。
- 后来再加上 **phrase-based** 翻译模型，用比较传统的模型补强 sequence-to-sequence 的不足，无监督结果又进步一些。
- 更大的进步来自 **BERT** 这一系列模型。过去那些方法还没有 BERT。有了 BERT 之后，encoder 和 decoder 可以用 BERT 类模型初始化，表现又上升一个层级。

翻译的指标是 **BLEU**。它和 ROUGE 的精神很像：**机器翻译和人工翻译之间重叠的词越多，分数越高。** 有了 BERT 之后，BLEU 明显上升。监督学习仍然更好，但这里展示的是完全无监督得到的结果。

课件上的部分数字：

Lample et al., EMNLP 2018，无监督 PBSMT 的 back-translation 迭代：

| 方法 | en→fr | fr→en | en→de | de→en | en→ro | ro→en | en→ru | ru→en |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsupervised phrase table | – | 17.50 | – | 15.63 | – | 14.10 | – | 8.08 |
| Back-translation Iter. 1 | 24.79 | 26.16 | 15.92 | 22.43 | 18.21 | 11.49 | 11.04 | 15.16 |
| Back-translation Iter. 2 | 27.32 | 26.80 | 17.65 | 22.85 | 20.61 | 22.52 | 12.87 | 16.42 |
| Back-translation Iter. 3 | 27.77 | 26.93 | 17.94 | 22.87 | 21.18 | 22.99 | 13.13 | 16.52 |
| Back-translation Iter. 4 | 27.84 | 27.20 | 17.77 | 22.68 | 21.33 | 23.01 | 13.37 | 16.62 |
| Back-translation Iter. 5 | 28.11 | 27.16 | – | – | – | – | – | – |

同一张表里，无监督 NMT 的 LSTM 为 en→fr 24.48、fr→en 23.74；Transformer 为 25.14、24.18。短语模型与神经网络结合后，NMT + PBSMT 为 27.12、26.29，PBSMT + NMT 为 27.60、27.68。

Lample et al., NeurIPS 2019 比较不同 encoder / decoder 初始化。列顺序为 en→fr、fr→en、en→de、de→en、en→ro、ro→en：

| Encoder 初始化 | Decoder 初始化 | en→fr | fr→en | en→de | de→en | en→ro | ro→en |
|---|---|---:|---:|---:|---:|---:|---:|
| EMB | EMB | 29.4 | 29.4 | 21.3 | 27.3 | 27.5 | 26.6 |
| – | – | 13.0 | 15.8 | 6.7 | 15.3 | 18.9 | 18.3 |
| – | CLM | 25.3 | 26.4 | 19.2 | 26.0 | 25.7 | 24.6 |
| – | MLM | 29.2 | 29.1 | 21.6 | 28.6 | 28.2 | 27.3 |
| CLM | – | 28.7 | 28.2 | 24.4 | 30.3 | 29.2 | 28.0 |
| CLM | CLM | 30.4 | 30.0 | 22.7 | 30.5 | 29.0 | 27.8 |
| CLM | MLM | 32.3 | 31.6 | 24.3 | 32.5 | 31.6 | 29.8 |
| MLM | – | 31.6 | 32.1 | 27.0 | 33.2 | 31.8 | 30.5 |
| MLM | CLM | 33.4 | 32.3 | 24.9 | 32.9 | 31.7 | 30.4 |
| MLM | MLM | 33.4 | 33.3 | 26.4 | 34.3 | 33.3 | 31.0 |

其中 CLM 是 causal language modeling，MLM 是 masked language modeling。**两边都用 MLM 初始化时最好。** 完全不初始化的 “– / –” 明显最差，说明预训练对无监督翻译非常关键。

---

## 9. 无监督语音识别

![不成对的文字与音频](slides/slide_50.webp)

接下来是更疯狂的设定：**无监督语音识别**。

到目前为止，两堆资料都还是文字、都是 token。如果一边放声音信号，另一边放文字，有没有可能让机器直接学会语音识别？

一般做语音识别，需要成对的声音和文字。用风格迁移的方法，能不能给机器一堆声音、再给一堆文字，它就自动学会把声音对应到文字？

课件上的文字例子带着音标：

- How are you. / hh aw aa r y uw
- He think it's... / hh ih hh ih ng kcl ...
- Thanks for... / th ae ng k s f ao r ...

![语音识别系统把音频变成音素序列](slides/slide_51.webp)

generator 其实就是一个 **ASR** 系统：输入一段声音，输出识别结果。这里的输出是 **phoneme sequences**。

![判别器判断输出像不像人写文字对应的音素序列](slides/slide_52.webp)

再训练一个 discriminator，看输出像不像人写的文字。discriminator 看过很多人类文字，知道人写的句子长什么样，于是判断眼前的是人写的内容，还是语音识别系统产生的结果。

这个套路和 CycleGAN 差不多。老师说这已经是本讲第四次讲同一套技术。

不一样的地方在于 ASR 本身。语音识别可以用 **CTC**，也可以用 sequence-to-sequence。但刚开始做这套技术时，老师觉得无监督语音识别应该非常困难，所以一开始比较保守：**generator 不是 sequence-to-sequence 模型。**

### 9.1 先把声音变成声学 token

![从无标注音频中发现声学 token](slides/slide_53.webp)

先用 **acoustic token discovery**，把连续的声音信号变成离散 token。这类技术在语音领域已经发展了 10 年以上。

它听一大堆声音，找出经常出现的 pattern：

- 几段声音很像，就给同一个编号，例如 Token 1；
- 另外几段很像，就是 Token 2；
- 还有 Token 3、Token 4、Token 5。

**声学 token 是声学上相似的音频片段，并被赋予 token ID。它们可以在没有文字标注的情况下，从音频集合中被发现。**

每个 token 通常可能对应某一个音素。但因为是无监督的，只收集声音、完全没有对应文字，所以**不知道哪个 token 对应哪个音素**。对系统来说，每个 token 只是一个编号。

老师实验室在 2018 年提出过一个方法。把声音变成 token sequence 之后，问题就变得和翻译一样：可以把 token sequence 当成一种全新的语言，再套用无监督翻译。

### 9.2 Generator v1：查找表

![Segmental Audio Word2Vec、K-means 与查找表](slides/slide_54.webp)

实际做得更简单：**只训练一个 mapping table**，把 token ID 对应到某一个音素，没有用复杂的 sequence-to-sequence。

流程：

1. 声学特征先按边界切段。
2. **Segmental Audio Word2Vec**（Wang et al., ICASSP 2018）把每一段变成 audio embedding，得到 $z_1, z_2, z_3, \ldots, z_M$。
3. 对这些 embedding 做 **K-means**，得到 cluster index，例如 2、16、25。
4. ID sequence 例如 $2, 16, 25, \ldots, 2$ 进入 **Generator Lookup Table**。
5. 输出音素序列，例如 sil hh ih ... sil。

之后的做法仍和 CycleGAN 差不多：discriminator 判断输出的音素序列像不像正常句子的音素序列。

### 9.3 实验设定：Matched 与 Nonmatched

![Matched 是 oracle，Nonmatched 的音频和文字没有对应](slides/slide_55.webp)

实验做在 **TIMIT** 上，分成两个 case：

| 设定 | 音频 | 文字 | 含义 |
|---|---|---|---|
| **Matched Case (Oracle)** | 4620（TIMIT） | 4620（TIMIT） | 文字和声音来自同一个数据集。它们其实有对应关系，只是不告诉机器哪段声音对应哪段文字 |
| **Nonmatched Case** | 3620（TIMIT） | 1000（TIMIT） | 声音和文字分开，没有对应关系。这些声音在文字里找不到对应，这些文字在声音里也找不到对应 |

### 9.4 v1 的结果

![监督基线与 Generator v1 的音素错误率](slides/slide_56.webp)

来源：Liu et al., INTERSPEECH 2018。指标是 **PER（phone error rate，音素错误率）**，**越低越好**。

| 方法 | Matched PER | Nonmatched PER |
|---|---:|---:|
| 监督 RNN Transducer | 17.7 | – |
| 监督 Standard HMMs | 21.5 | – |
| 完全无监督 Generator (v1) | 76.0 | – |

76% 的音素错误率看起来很烂，监督方法只有 17.7 或 21.5。但老师看到这个结果时，认为**这个方向是可行的**：机器确实学到了东西，结果不是随机的。虽然 76% 很差，但不是完全乱猜，所以有信心继续做下去。

### 9.5 Generator v2：按音素边界分段，再从每段采样一个输出

![每个声学特征经过 DNN 得到音素，边界由 GAS 得到](slides/slide_57.webp)

下一个版本的 generator 取自 ICLR 2019 的一篇文章，并受到 Yeh et al., ICLR 2019 启发。

语音输入是一串 acoustic feature。每个特征丢进一个 **DNN**，DNN 的输出是一个音素。没有使用任何标注资料，所以一开始机器并不知道每个特征应该产生什么音素。**这个 DNN 是通过 CycleGAN 里的 discriminator 被训练出来的。**

但真正的语音识别里，**好几个 acoustic feature 才对应一个音素**。因此先做无监督的音素分段。音素边界由 **Gate Activation Signals (GAS)** 得到（Wang et al., INTERSPEECH 2017）。找到边界之后，就知道哪一串特征对应同一个音素。

![每一段只采样一个输出，作为生成器的音素序列](slides/slide_58.webp)

然后从同一段特征得到的输出里**采样一个结果**，作为这一段的最终输出。例如一段输出 s，下一段输出 hh，再下一段输出 ih。这些结果组成整个 generator 的输出，交给 discriminator。generator 的目标是骗过 discriminator，让它觉得这串音素序列像真正句子所对应的音素序列。

### 9.6 为什么不用普通的 sequence-to-sequence 或 RNN

有人会问：为什么要设计这么奇怪的 generator？为什么不直接用 sequence-to-sequence 读 acoustic feature、输出音素序列？

**老师说他们试过，结果很烂。**

也有人会问：为什么只用 DNN，不用 RNN？

**只要 generator 里有 RNN，结果就会烂掉。** 原因是：我们不希望 generator 随便产生音素序列。对 generator 来说，有一个很简单的办法可以骗过 discriminator：**产生非常像真正句子的音素序列，但完全无视输入的 acoustic feature。**

如果 generator 里有 RNN，RNN 很容易做到无视输入，自己产生一段看起来很好的音素序列去骗 discriminator。

**因此设计 generator 时，要给它比较强的约束，才可能得到比较好的结果。** 整套无监督想法，包括无监督 ASR 和无监督机器翻译，都有类似问题：**方法里需要很多技巧，给 generator 加上约束，才可能得到比较好的结果。**

### 9.7 v2 与迭代改进

![Generator v2 第一轮迭代的结果](slides/slide_59.webp)

来源：Chen et al., INTERSPEECH 2019。

第二个版本的 generator 里至少有 DNN；第一个版本没有 DNN，只是 lookup table。改成 v2 之后：

| 方法 | Matched PER | Nonmatched PER |
|---|---:|---:|
| Generator (v1) | 76.0 | – |
| Generator (v2), Iteration 1, GAN | 48.6 | 50.0 |

**Matched 从 76.0 降到 48.6。Nonmatched 也有 50.0，没有掉太多。** 机器在无监督情况下确实学到了一些东西，至少可以对一半左右的音素。

还可以继续改进。**音素边界的好坏对性能影响非常关键。** 因此希望一边训练无监督语音识别，一边找到更好的音素边界。

![用 GAN 与 HMM 迭代修正音素边界](slides/slide_60.webp)

迭代过程：

1. 从**初始音素边界**开始。
2. 用这些边界，**无监督地训练 GAN**，得到第一代语音识别系统。
3. 用这一代系统识别那些没有标注的声音，得到 **transcriptions**。这些是 **pseudo label**，不是人工标注，而是初代无监督识别系统产生的转写。
4. 用这些 transcription **训练 HMM**。
5. 用 HMM **得到新的音素边界**。
6. 再用新边界重新训练无监督语音识别系统，反复循环。

**边界更好，识别系统就更好；识别系统更好，又能得到更好的边界。** 老师也提到，未来可以考虑把“找音素边界”和“无监督语音识别”两个模型接在一起做端到端训练，但当时还没有做出这部分成果。

![三轮迭代中 GAN 与 HMM 的 PER](slides/slide_61.webp)

| 迭代 | 系统 | Matched PER | Nonmatched PER |
|---|---|---:|---:|
| Iteration 1 | GAN | 48.6 | 50.0 |
| Iteration 1 | HMM | 30.7 | 39.5 |
| Iteration 2 | GAN | 41.0 | 44.3 |
| Iteration 2 | HMM | 27.0 | 35.5 |
| Iteration 3 | GAN | 38.4 | 44.2 |
| Iteration 3 | HMM | 26.1 | 33.1 |

迭代地寻找更好的音素边界之后，**Nonmatched 的 PER 从 50 降到 33.1**。Matched 的 HMM 则从 30.7 降到 26.1。

33% 左右的音素错误率，和监督方法的十几、二十几相比仍有很大差距。但如果看过去的文献，在同一个语料上，**1990 年代刚把 HMM 用在语音识别上时，错误率也差不多是 33% 左右。**

![TIMIT 上监督音素识别准确率的历史进展](slides/slide_62.webp)

课件这张图来自 Lopes and Perdigão, 2011，展示 TIMIT 上监督音素识别准确率的里程碑。1990 年前后，HMM 的准确率大约在 66% 到 70% 附近，也就是错误率大约 30% 出头，和无监督迭代后的 33.1% 接近。之后 RNN/HMM、RNN、SUMMIT、MLP、TRAP、Tandem、深层网络等逐步把准确率推到接近 80%。

老师用比较夸张、带玩笑的说法：今天的无监督方法，已经追上了大约 30 年前的监督方法。也许可以期待，再过 30 年，到 2050 年，无监督方法能和今天的监督方法一样好。

### 9.8 半监督语音识别

![少量人工转写与机器转写一起约束识别结果](slides/slide_63.webp)

前面是完全无监督。做语音识别时，也许仍能找到人标注少量资料，所以不一定要完全无监督，可以做 **semi-supervised learning**。

这时 generator 产生语音识别结果之后，不只是要骗过 discriminator。另外，有少量音频已经知道正确的 transcription。希望这些有标注的音频，产生出来的文字和人类标注越接近越好。

来源：Liu et al., ICASSP 2019。老师说，如果有 **100 小时**有标注资料，再加上一些没有标注的资料，可以把错误率从 **21.7%** 降到 **18.7%**。这里口播说的是 word 层面的错误率。

### 9.9 共享潜在空间与无监督语音翻译

![音频编码器和文本编码器进入共享潜在空间，由判别器区分来源](slides/slide_64.webp)

前面的方法属于 CycleGAN 系列。风格迁移还有 feature disentanglement 这一系列，语音识别也可以这样做。

做法是让音频 encoder 和文本 encoder 把输入映射到**共享潜在空间**，再由 discriminator 判断这个表示来自文本还是音频。若两者在空间中混在一起、判别器分不出来，就有机会把声音和文字对应起来。

课件列出的结果：

- 最初的尝试：Chen et al., SLT 2018。
- LibriSpeech 上 **76.3% WER**（Chung et al., NIPS 2018）。这是词错误率。70% 多看起来很高，但代表机器一定学到了东西，不是随机猜的。
- WSJ 上若有 **2.5 小时**成对资料：**64.6% WER**（Jennifer Drexler et al., SLT 2018）。
- LJ speech 上若有 **20 分钟**成对资料：**11.7% PER**（Ren et al., ICML 2019）。
- 甚至有人尝试 **unsupervised speech translation**（Chung et al.）：一堆英文声音、一堆德文文字，用风格迁移的方法硬做，居然可以稍微做到一点语音翻译。表现当然不可能太好，有监督一定远好于无监督。惊人的地方不是性能很好，而是**机器在无监督情况下确实学到了东西**。

---

## 10. 本讲总结

![四类转换：文本风格、无监督摘要、无监督翻译、无监督语音识别](slides/slide_65.webp)

文本风格迁移不只是改文字风格。把“风格”理解成两堆资料之间的系统性差异之后，同一套 CycleGAN / 回译 / 判别器框架可以推广到：

- **Text Style Transfer**：正面句与负面句。
- **Unsupervised Abstractive Summarization**：文章与摘要。
- **Unsupervised Translation**：语言 1 与语言 2。
- **Unsupervised ASR**：音频与文字。

这也是下一个作业的主题。老师在下课前把作业需要的知识先讲完。

---

## 11. 核心直觉与工程经验

1. **没有成对资料时，判别器负责“像不像目标域”，循环重构负责“内容有没有被改掉”。** 只有判别器，生成器可以把任何负面句变成同一句漂亮的正面句，内容就丢了。
2. **文字 GAN 的关键障碍是采样不可微。** 影像和长度对齐的语音特征可以直接反传；sequence-to-sequence 每一步都要从分布里采样一个离散 token，梯度过不去。
3. **连续输入很简单，但判别器会作弊。** 真实句子是 one-hot，生成分布不是 one-hot，判别器只要检查向量形状就能赢。要么用 WGAN 这类约束削弱判别器，要么让真实侧也变成 embedding，并让生成侧用分布对 embedding 做加权和。
4. **强化学习能绕开不可微，但环境会变。** 判别器一边训练一边改，reward function 不稳定。RL 和 GAN 各自都不稳，叠在一起更难，必须依赖技巧。
5. **句子级 reward 太稀疏。** 整句结束才知道分数，无法判断是哪一个 token 出错。要给每个生成步骤、每个子序列 reward。Monte Carlo search 有效但太贵；step-wise evaluation 效果接近，计算量小很多。
6. **大 batch 有帮助，但不一定做得到。** ScratchGAN 的消融显示 large batch 很有效，但实际显存往往开不到那么大。
7. **多风格不要为每一对风格各训一个 CycleGAN。** $N$ 个域需要 $N(N-1)$ 个生成器。StarGAN 以及文字版的 Style Transformer 用一个模型加风格标签来处理多域转换。
8. **把句子压进连续 latent space 并不容易。** 文字是离散的，latent space 里有很多空洞，移动之后不一定还能解码出合法句子。这是解耦方法后来不如 CycleGAN 系列常见的一个原因。
9. **内容也可以用离散文字表示。** 删掉风格词，留下内容骨架，再按目标风格把词补回去。删除是离散操作，可以用强化学习学；先用分类器指出哪些词和风格有关，能给更好的初始化。
10. **文章和摘要、两种语言、声音和文字，都可以看成两种“风格”。** 前提是判别器真的能看到任务需要的那一层信息。若判别器只看到音色、口音这类信号特征，就学不会翻译。
11. **自编码器如果不加噪声，会退化成复制。** 有 attention 时，输入输出相同就可以直接抄过去。随机删词、打乱词序，才能迫使模型学会语言本身的结构。
12. **两个语言各自做自编码，不代表它们的编码空间能互通。** 交叉解码之前，要用判别器把两个 encoder 的分布拉近，并用回译约束循环一致。
13. **回译可以被“错误但可逆”的对应骗过。** How are you 被译成“再见”，再从“再见”转回 How are you，循环损失仍然很小。需要一个外部的、哪怕很弱的翻译模型来打破这种作弊，例如词对词翻译。
14. **弱模型可以当初始化，然后迭代替换。** 先用词向量对齐得到的词对词翻译提供伪对应，训练出更好的句子模型后，再把它固定成新的教师，反复 bootstrap。
15. **无监督系统的生成器往往需要被限制能力。** 无监督 ASR 里，generator 若能无视输入、自己编出通顺的音素序列，就能骗过判别器。RNN 特别容易这样做，所以 v2 用逐帧 DNN，再按音素段采样一个输出。
16. **边界质量会决定无监督识别的上限。** 用当前识别结果当伪标签训练 HMM，再用 HMM 更新音素边界，可以迭代下降 PER。
17. **不要只因为错误率高就否定方向。** v1 的 PER 76% 很差，但它不是随机结果。判断无监督方法有没有前途，要看它是否学到了超出随机或超出 trivial baseline 的结构。
18. **评估指标要知道它量的是什么。** ROUGE 和 BLEU 都主要看词面重叠，不直接衡量语义。ROUGE-1 是 unigram，ROUGE-2 是 bigram，ROUGE-L 是最长公共子序列。PER 是音素错误率，WER 是词错误率，都是越低越好。

---

## 12. 公式与数字核对 / 口播勘误

### 12.1 公式

本讲课件几乎没有写出完整训练公式，推导主要靠结构图。笔记中的加权和

$$
\tilde{e}_t = \sum_{v \in V} p_t(v)\, e_v
$$

是对老师口头说明的形式化：真实句子改用 word embedding，生成侧用 token distribution 对 embedding 做加权平均，使两边都落在连续的 embedding 空间里。

Style Transformer 图中的三个损失按图面记号保留：

- $\mathcal{L}_{self}$：用原风格重构输入。
- $\mathcal{L}_{cycle}$：转换后再转回原句。
- $\mathcal{L}_{style}$：判别器约束目标风格。

多说话人 CycleGAN 的生成器数量按课件原文：

$$
N \times (N-1)
$$

### 12.2 数字核对

| 项目 | 数值 | 依据 |
|---|---|---|
| 摘要 Supervised | ROUGE-1 33.2，ROUGE-2 14.2，ROUGE-L 30.5 | slide 32 |
| 摘要 Trivial | 21.9，7.7，20.5 | slide 32 |
| 摘要 Unsupervised matched | 28.1，10.0，25.4 | slide 32 |
| 摘要 Unsupervised no matched | 27.2，9.1，24.1 | slide 32 |
| 监督摘要数据量 | 300 万篇以上新闻及对应摘要 | 口播 |
| 无监督翻译对照 | 10M 单语句 ≈ 监督 100K 句对 | slide 48 |
| VecMap 提出方法，完全无监督 | EN-IT 48.13，EN-DE 48.19，EN-FI 32.63 | slide 39 |
| 监督词翻译词典规模 | 5K | 口播 |
| TIMIT 监督 RNN Transducer | PER 17.7 | slide 56 |
| TIMIT 监督 Standard HMMs | PER 21.5 | slide 56 |
| Generator v1 | PER 76.0 | slide 56 |
| v2 Iteration 1 GAN | Matched 48.6，Nonmatched 50.0 | slide 60 |
| v2 Iteration 1 HMM | 30.7，39.5 | slide 60 |
| v2 Iteration 2 GAN | 41.0，44.3 | slide 60 |
| v2 Iteration 2 HMM | 27.0，35.5 | slide 60 |
| v2 Iteration 3 GAN | 38.4，44.2 | slide 60 |
| v2 Iteration 3 HMM | 26.1，33.1 | slide 60 |
| Matched 数据量 | 音频 4620，文字 4620 | slide 55 |
| Nonmatched 数据量 | 音频 3620，文字 1000 | slide 55 |
| 半监督 | 100 小时标注，错误率 21.7 降到 18.7 | 口播 |
| 共享潜在空间 | LibriSpeech 76.3% WER；WSJ 加 2.5 小时成对资料 64.6% WER；LJ speech 加 20 分钟成对资料 11.7% PER | slide 64 |

Iteration 3 的 HMM、Nonmatched 一格在录影画面底部被截到一部分，但仍可读出 **33.1**，与口播“从 50 降到 33”一致。

### 12.3 口播勘误与用词说明

- 转写里多次把 text style transfer 识别成 textile transfer，把 CycleGAN 识别成 cycle get / scle，把 discriminator 识别成 diriminator，把 sample 识别成 simle，把 differentiable 识别成“违分”。笔记一律按课程术语写成文本风格迁移、CycleGAN、判别器、采样、可微。
- 老师讲无监督翻译时，有几处口误说成“做摘要”。结合上下文和课件，这里指的是**翻译**：how are you 对应你好吗，goodbye 对应再见。
- 口播把 FED 说成 FID / FED。课件写的是 **FED**，并且说明越小越好。
- 口播把 ScratchGAN 说成 watch get / stch game。课件标题是 **ScratchGAN**，作者为 Cyprien de Masson d'Autume et al., arXiv 2019。
- 口播把 ROUGE 说成 roach。课件写的是 **ROUGE-1、ROUGE-2、ROUGE-L**。
- 口播把 BLEU 说成 blue。课件纵轴是 **BLEU**。
- 口播把 TIMIT 说成 id。实验设定页写的是 **TIMIT**。
- 口播把 HMM 说成 HAN / heat mark model。结果表写的是 **HMM**，Standard HMMs 的 PER 为 21.5。
- 口播把 phoneme 说成风ny / 封ny，把 PER 说成封 error。笔记写成音素、音素错误率。
- 半监督部分口播说“100 个小时”以及“从 21.7 压到 18.7 的 world”。按上下文，这里是 word error rate，不是本讲前面表格里的 PER。
- 口播说“1990 年代 HMM 的错误率差不多是 33%”。课件历史曲线的纵轴是 **Accuracy**，1990 年附近大约在 66% 到 70%，对应错误率大约 30% 出头，与 33.1% 的对照一致。
- 性别转换例子里，课件原文含有被星号遮住的脏话。笔记按课件保留遮罩，不补全。
- 翻译结果表右下角有一格被画面水印挡住一部分。MLM / MLM 一行其余可见数字为 33.4、33.3、26.4、34.3、33.3，最后一列按可见数字记为 31.0；若只看被挡前的局部，不宜另行猜测。
