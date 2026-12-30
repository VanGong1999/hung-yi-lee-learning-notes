# 李宏毅 DLHLP 2020 第 29 讲：Deep Learning for Question Answering (1/2)（问答系统 上）

- 课程：台大《Deep Learning for Human Language Processing》（DLHLP 2020）
- 讲者：李宏毅（Hung-yi Lee）
- 视频：https://www.youtube.com/watch?v=gRfTfXCe3LA
- 时长：42:12
- 本讲主题：**Question Answering（问答系统）的上半部分**。这一讲先把问答系统拆成「两个输入、一个输出」，再沿着 **答案（answer）的形态** 和 **知识来源（knowledge source）的形态** 两条线，把各种问答任务、代表数据集和对应的建模方式讲清楚。问题本身的类型（简单匹配、复杂推理、对话式问答）以及 BERT 之前各种注意力架构，留到下一讲。

![课程标题页：Question Answering，Hung-yi Lee 李宏毅](slides/slide_01.webp)

---

## 目录

1. 问答系统的整体框架：两个输入，一个输出
2. 为什么这一讲不讲各种神奇的模型架构
3. 答案是一个词：bAbI
4. 把「答案是一个词」做成分类问题
5. 选择题：Multiple Choices
6. 答案是来源中的一个片段：Extraction-based QA
7. Answer Module 在 BERT 之前与之后
8. 自由形式的答案：Free Answer Generation
9. S-net：从抽取答案走向生成答案
10. 把自由答案生成「偷吃步」做成抽取式 QA
11. 并不是所有问题都有答案：《猎人》的试验
12. SQuAD 2.0：Know what you don’t know
13. 用 Null 让机器学会不回答
14. Answerable 模块与 Answer Verifier
15. 知识来源：从一篇文章到整个网络
16. 多篇文章中的答案验证：V-Net
17. 知识来源是图片或视频：Visual QA
18. 知识来源是语音：TOEFL 听力测验
19. 语音版的 SQuAD：从 SOD QA 到 ODSQA
20. 应对语音识别错误的两项技术
21. 走向端到端的语音问答：SpeechBERT
22. 多个来源一起回答：Movie QA
23. 本讲收束与下一讲预告
24. 核心直觉与工程经验
25. 参考文献
26. 公式与数字核对 / 口播勘误

---

## 1. 问答系统的整体框架：两个输入，一个输出

老师开场进入 **Question Answering（问答）** 这个主题。他先说明封面是会动的，那是 Office 365 自动配的图，他自己也不知道为什么配了这张麦田。随后进入正题。

**问答系统有两个输入、一个输出。**

![问答系统总览：知识来源与问题经过各自的模块和注意力，由答案模块输出 word、span、choice 或 paragraph](slides/slide_02.webp)

### 1.1 第一个输入：问题（question）

问题可以有很多种不同的类型，从最简单到最难：

- **最简单的是事实型问题（factoid question）**。这类问题**有标准答案**，答案往往就是一个词汇，而且**没有什么争议**。例如「谁现在是美国总统？」大家都知道是川普，没有特别争议。你只要找到有提到川普的文章，可能就可以告诉你这个问题的答案。
- **稍微难一点的问题**，需要从好几个不同的来源多方找寻资讯，再进行比对，才有办法得到正确答案。例如「川普跟奥巴马，谁年纪比较大？」你可能分别找到川普的年纪和奥巴马的年纪，但**要把两个人的年纪都找出来以后再进行比对**，才能够得到正确答案。
- **也有一些问题没有标准答案**。例如「约会的时候谁应该付钱？」老师开玩笑说，这种问题在八卦版是有标准答案的：所有关于感情的问题，一律建议分手。

幻灯片上列出的三个例句是：

- Who is the U.S. president?
- Is Trump older than than Obama?
- Who should pay for the date, and why?

### 1.2 第二个输入：知识来源（knowledge source）

问题的答案从哪里来，这个来源叫做 **knowledge source（知识来源）**。它可以有很多种：

- 一篇文章；
- 整个网络；
- 多媒体资讯，例如**语音**、**影像**或**图片**。

### 1.3 处理流程

把 knowledge source 丢进一个模块里做处理。如果来源是文字，完全可以想象成：**丢进 BERT，把每个 token 的 embedding 抽出来**。问题也一样，丢进 BERT，把每一个 token 的 embedding 抽出来。两边在处理过程中可能互相做一些 **attention**。

然后，把 source 处理后的结果和 question 处理后的结果，一起丢进一个负责找答案的模块，也就是 **Module for Answer**，由它把 answer 吐出来。

### 1.4 输出：答案的几种形态

答案有几种不同的形态：

| 答案形态 | 含义 |
|---|---|
| **word** | 回答就是单一一个词汇 |
| **span in source** | 回答是 source 里面的一个片段 |
| **correct choice** | 做选择题，从数个选项里面选出正确的那一个 |
| **paragraph** | 答案没有任何限制，是一段话，甚至是一个段落 |

本讲的前半部分就**从答案的形态开始讲**，后半部分再讲知识来源的形态。

---

## 2. 为什么这一讲不讲各种神奇的模型架构

讲到这里，老师预判听众可能会想：等一下是不是会讲各式各样神奇的 QA 模型、各式各样的网络架构？

他的回答是：**如果是在一两年前讲 QA，确实可能会聚焦在各式各样神奇的模型架构上。但是今天，BERT 基本上可以打趴过去所有各式各样奇妙的架构。** 所以今天 QA 的研究，有点像是**谁先找到一个比较大的 BERT，谁就赢了**。这和课程作业的发表感觉差不多。

老师用《封神演义》打比方：两个人物出来打架，通常会先用冷兵器对打几个回合，然后其中一个人会想要放法宝，比如翻天印，**通常谁放法宝谁就赢了**。BERT 在问答上的地位，就像这种一出手就决定胜负的法宝。

因此，本讲先介绍 **question answering 各种不同的形态**，而不是逐一展开 BERT 之前那些复杂架构。那些架构会在后续讲问题类型时再回头看。

---

## 3. 答案是一个词：bAbI

最简单的形式，是**输出的答案就是一个词汇**。

![bAbI：被称为 QA 的 MNIST，20 种合成问题，并给出 Task 5、Task 10、Task 15 的例子](slides/slide_03.webp)

### 3.1 bAbI 是什么

QA 里最早的一个 benchmark 叫做 **bAbI**。它甚至可以说是 **QA 的 MNIST**：做影像的时候，大家会用 MNIST 来测试各种东西；过去做 QA 的时候，往往会用 bAbI 来测试各种东西。

bAbI 的特点：

- **MNIST of QA**
- **20 types of questions**（20 种不同的任务 / 类型）
- **Synthesized**（合成出来的）：文章和问题是由某一个 template 产生出来的

幻灯片上的说明是：Whether a system can answer questions via **chaining facts, simple induction, deduction**, etc. 出处是 [Weston, et al., arXiv’15]。

### 3.2 三个任务例子

老师举了 Task 5、Task 10 和 Task 15，让大家看看 bAbI 的感觉。

**Task 5: Three Argument Relations**

> Mary gave the cake to Fred.  
> Fred gave the cake to Bill.  
> Jeff was given the milk by Bill.  
> Who gave the cake to Fred? **A: Mary**  
> Who did Fred give the cake to? **A: Bill**

口播对应的是：Mary 把蛋糕给了 Fred，Fred 再把蛋糕给了 Bill，Bill 把牛奶给了 Jeff。问「谁把蛋糕给了 Fred？」答案是 Mary；问「Fred 把蛋糕给了谁？」答案是 Bill。**答案都是一个词。**

**Task 10: Indefinite Knowledge**

> John is either in the classroom or the playground.  
> Sandra is in the garden.  
> Is John in the classroom? **A: maybe**  
> Is John in the office? **A: no**

这里的答案是 **maybe** 或 **no**，同样是一个词。文章只说 John 在教室或操场二者之一，所以「John 在教室吗？」不能确定，答案是 maybe；「John 在办公室吗？」则可以确定为 no。

**Task 15: Basic Deduction**

> Sheep are afraid of wolves.  
> Cats are afraid of dogs.  
> Mice are afraid of cats.  
> Gertrude is a sheep.  
> What is Gertrude afraid of? **A: wolves**

这是基本演绎：羊怕狼，Gertrude 是羊，所以 Gertrude 怕的是 wolves。

### 3.3 今天为什么较少用 bAbI，以及它当年的野心

bAbI 在今天看起来已经有点太过简单。所以今天很多 QA 论文往往**不是用 bAbI 当作 testing set**，现在比较多用 SQuAD，比较不会用 bAbI 当作 benchmark。

但当年创造 bAbI 的时候，其实有很大的野心。文章的标题是 *Towards AI-complete Question Answering*。他们希望制定出 **20 个任务**，用来比较全面地测试机器的能力：

- 把不同的资讯**连接**起来；
- 做**归纳**（induction）；
- 做**推理**（deduction / reasoning）。

期待有这 20 个任务，就可以从 20 个不同的面向，检验机器 20 种不同的 AI 能力。

bAbI 是比较早的工作，是 **2015 年**提出的。刚刚提出来的时候，人们并不觉得这种简单的、用 template 产生的文章和问题，可以轻易地让机器抓到 pattern、轻易地回答出来。

**不过今天，这 20 个不同的问题基本上都已经被深度学习解决了。** 老师所说的「解决」，是指**正确率都达到 95% 以上**。

但老师特别强调：**用深度学习解掉，并不代表机器真的学到了推理、归纳，也不代表它真的可以读懂一篇文章。这是另外一回事。** 课程之后会再回来看这个问题。也就是说，benchmark 上的高正确率，不等于获得了当初设计这些任务时所期待的能力。

---

## 4. 把「答案是一个词」做成分类问题

有了 bAbI 这个 benchmark，要做的事情就是回答一个答案，而这个答案就是一个词汇。怎么做？

![答案是一个词时，Answer Module 对 John、Mary、Kitchen、No、Maybe 等候选给出分数，Mary 被框出](slides/slide_04.webp)

**简单来讲，就是把它看作是一个分类问题（Classification problem!）。**

对 Answer Module 来说，它要解的就是一个分类问题。**所有可能的答案，每一个都是一个类别**：John 是一个类别，Mary 是一个类别，Kitchen 是一个类别，No 是一个类别，Maybe 是一个类别。

Answer Module 会给每一个类别一个 **confidence score（信心分数）**。幻灯片上用高低不同的柱子表示各类别的分数，其中 **Mary** 的柱子最高，并被红框标出。

接下来看哪一个类别的分数最高。**分数最高的那个类别，也就是分数最高的那个词汇，就是答案。** bAbI 通常就是这么解的。

可以把这个过程写成：

$$
\hat{a} = \arg\max_{a \in \mathcal{A}} \; s(a \mid \text{source}, \text{question})
$$

其中 $\mathcal{A}$ 是所有可能答案词汇构成的类别集合，$s(a \mid \cdot)$ 是 Answer Module 给类别 $a$ 的分数。

---

## 5. 选择题：Multiple Choices

另外一种类型是 **multiple choice（选择题）**。选择题里通常有文章、有问题，还有数个选项，希望机器从数个选项里面选出正确的答案。

![选择题：知识来源、问题和一个选项分别进入三个模块，Answer Module 输出 Yes / No](slides/slide_05.webp)

### 5.1 一次看一个选项：做成二元分类

除了要处理 source 和 question 以外，还可能要有一个模块去处理选项，也就是 **Module for Choice**。例如把某一个选项 Choice A 丢进这个模块，得到选项里面各个 token 的 embedding。

这三个模块之间可能互相做一些 attention。幻灯片右上角注明 **(Ignoring attention here for simplicity)**，所以图上没有把这些 attention 画出来。

然后 Answer Module 把这个问题当作一个**二元分类**问题，决定：输入的这个选项，到底是对的还是错的，输出 **Yes / No**。

假设有四个选项，就把四个选项通通拿来跑一遍，每个选项得到一个信心分数。

### 5.2 一次丢进全部选项：做成多类分类

另外一个解法是：把四个选项 A、B、C、D 通通丢进模型。这时对 Answer Module 来说，就变成一个分类问题，有 4 个类别，需要决定 A、B、C、D 里面哪一个才是对的，希望它吐出正确的类别。

### 5.3 为什么二元分类更有弹性

老师认为，**把它表述成 binary classification 可能比较有弹性**。原因是：**不同的选择题，选项数目根本就不一样多。** 如果把它当成一个固定类别数的分类问题，类别数就会不断改变，不太好处理。

如果当作二元分类，每次只丢一个选项进来，得到 Yes / No，或者得到一个信心分数，再看几个选项里面**哪一个选项的信心分数最高，就选那个选项**。这样，模型可以用在**选项数量不固定**的状况下。

工程上可以记成：

$$
\hat{c} = \arg\max_{c \in \{c_1,\ldots,c_M\}} \; s(\text{Yes} \mid \text{source}, \text{question}, c)
$$

其中 $M$ 是这一题的选项数，可以随题目变化。

---

## 6. 答案是来源中的一个片段：Extraction-based QA

接下来进入大家最常见的 **SQuAD** 和 **DRCD**。老师提到，课程作业里用的就是 DRCD。

![抽取式问答：每个 token 有起始分数和结束分数，起始最大在 w3、结束最大在 w5，答案是 w3 w4 w5](slides/slide_06.webp)

- **SQuAD** [Rajpurkar, et al., EMNLP’16] 是英文里最具代表性的抽取式问答数据集。
- **DRCD** [Shao, et al., arXiv’18] 是中文里比较具有代表性的数据集，由台达电做的。当初做 DRCD，就是仿造 SQuAD，做一个中文版的 SQuAD。

SQuAD 要做的事情，是**从输入的文章里面找出答案**。输出的答案，一定是输入文章里面的其中一段。这样的 QA 类型又叫做 **extraction-based QA（抽取式问答）**，也就是幻灯片标题 **Span in Source / Extraction-based**。

### 6.1 起始分数与结束分数

输入的文章是一堆 token：$w_1, w_2, \ldots, w_7$。模型要给**每一个 token 一个作为起始的分数（Start Score）**，也要给**每一个 token 一个作为结尾的分数（End Score）**。

幻灯片上的数值是：

| | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $w_5$ | $w_6$ | $w_7$ |
|---|---|---|---|---|---|---|---|
| End Score | 0.0 | 0.0 | 0.0 | 0.2 | **0.6** | 0.2 | 0.0 |
| Start Score | 0.1 | 0.1 | **0.7** | 0.1 | 0.0 | 0.0 | 0.0 |

- 第三个 token $w_3$ 作为起始的分数最大，是 0.7；
- 第五个 token $w_5$ 作为结尾的分数最大，是 0.6。

于是答案就是把第三个 token 当作开头、把第五个 token 当作结尾：

> The answer is $w_3$ $w_4$ $w_5$

这就是今天常见的解这种 QA 的方法。老师说，他第一次看到这样的解法时，心里想过：这样圈得起来吗？当然现在大家都知道这个方法是做得起来的。

形式化地写，若第 $i$ 个 token 的起始分数为 $s_i^{\text{start}}$、结束分数为 $s_i^{\text{end}}$，则

$$
i^\star = \arg\max_i s_i^{\text{start}}, \qquad j^\star = \arg\max_j s_j^{\text{end}}
$$

答案片段就是 $w_{i^\star}, \ldots, w_{j^\star}$。实际实现时还会限制 $j^\star \ge i^\star$，并在多个候选 span 之间比较起始分数与结束分数之和；课堂上用的是「分别取最大」这个最直观的版本。

---

## 7. Answer Module 在 BERT 之前与之后

![抽取式问答的模块结构：BERT 之前 Answer Module 是 LSTM，BERT 之后只剩 start 与 end 两个向量](slides/slide_07.webp)

过去文献里最常见的做法是这样的：

1. 有一个 knowledge source，有一个 question。两者在处理过程中互相会有 attention。
2. knowledge source 被处理以后，变成一个 **vector sequence**。通常每一个 vector、每一个 embedding，就代表输入的一个 token。
3. 接下来有一个 **Answer Module**，把这一排 embedding 吃进去。
4. Answer Module 给每一个 embedding **两个数字**：一个代表这个 embedding 是答案**起始**的几率（或分数），另一个代表它是答案**结束**的几率（或分数）。

所以 Answer Module 会把 knowledge source 的每一个 token 的 embedding 读进去，根据每一个 token 的 embedding 给出两个数值。

### 7.1 BERT 之前：多层 LSTM

Answer Module 里面是什么？**在还没有 BERT 的年代，通常这个 Answer Module 就是好几层的 LSTM。** 用好几层 LSTM 把输入的 vector sequence 读进去，然后给每一个 vector 两个数字。

这其实是一个很典型的 **sequence labeling（序列标注）** 问题：对序列中的每个位置标注它作为 start 和作为 end 的分数。

### 7.2 BERT 之后：两个向量做点积

**在有了 BERT 的年代，因为 source 的模块已经很复杂了，所以 Answer Module 往往不需要做太多事，就可以正确找出答案。**

这时 Answer Module 里面往往**只有两个向量**：一个是代表 **start** 的向量，一个是代表 **end** 的向量。

- 把代表 start 的向量和每一个 embedding 做 **dot product（点积）**，就得到代表起始的分数；
- 把代表 end 的向量和每一个 embedding 做点积，就得到代表结束的分数。

若 token $i$ 的表示为 $h_i$，start 向量为 $v_{\text{start}}$，end 向量为 $v_{\text{end}}$，则

$$
s_i^{\text{start}} = v_{\text{start}}^{\top} h_i, \qquad s_i^{\text{end}} = v_{\text{end}}^{\top} h_i
$$

幻灯片右侧把这两种情况并排写出来：**Before BERT: LSTM**；**After BERT: start / end** 两个向量。上方画出的分数是结束分数 0.0、0.0、0.2、0.6、0.2，以及起始分数 0.0、0.7、0.1、0.1、0.1，用来示意每个位置仍然得到两个分数。

**核心变化是：BERT 把「读懂文章和问题、并让两者互相看见」这件事做得很强，输出头就可以变得非常简单。**

---

## 8. 自由形式的答案：Free Answer Generation

还有一种比 extraction-based QA 更 general 的情况，就是 **Free Answer Generation（自由答案生成）**。产生出来的答案**没有任何限制**：它可能在文章里面，也可能不在文章里面。

代表数据集：

- 英文：**MS MARCO** [Bajaj, et al., NIPS’16]，微软做的；
- 中文：**DuReader** [He, et al., ACL workshop’18]，百度做的。

![自由答案生成的四种情况：答案词来自多个片段、来自文章和问题、部分不在文章或问题中、全部不在文章或问题中](slides/slide_08.webp)

MS MARCO 里，答案有几种类型。

### 8.1 答案里的词都在文章中，但来自多个片段

幻灯片原文：

> **All words in the answer are in the passage but from multiple text spans.**  
> Q: who did odysseus see in the underworld  
> P1: The souls that Odysseus saw in the Underworld On seeing Achilles’ soul, said Odysseus: Achilles, the most fortunate man that ever was or will be honored as though you were a god and now you are a mighty prince among the dead.  
> P2: Odysseus talked to his mother Anticlea, who died of grief when he did not return home after the Trojan War. Odysseus was also surprised to see **Elphenor**, the youngest member of his crew, in the Underworld.  
> A: Elphenor and Achilles.

答案里的词汇在文章里都找得到，但**这些词汇没有连在一起**，而是出现在文章的不同位置。刚才那种 span-based、extraction-based 的方法，**没办法解这种问题**。抽取式方法要求答案一定是文章里面**连续**的几个词汇。如果答案的词分布在文章里不同的位置，抽取一段连续文字就得不到完整答案。

### 8.2 答案里的词都在文章和问题中

> **All words in the answer are in the passage and question.**  
> Q: what do producers need to make food  
> P: Plants are producers. Producers are living things that can make their own food using air, light, soil, and water. Plants use a process called photosynthesis to make food.  
> A: Producers need air, light, soil, and water to make food.

答案的文字一部分出现在文章里面，一部分出现在问题里面。这里 “Producers need” 来自问题的说法，后面的 air, light, soil, and water 来自文章。

### 8.3 答案里有一部分词不在文章或问题中

> **Part of words in the answer are not found in the passage or question.**  
> Q: why conversion observed in body  
> P: Conversion disorder **symptoms** may appear suddenly after a stressful event or trauma, whether physical or psychological. Signs and symptoms that affect movement function may include: 1 Weakness or paralysis. 2 Abnormal movement, such as tremors or difficulty walking. 3 Loss of balance.  
> A: Due to symptoms in the body

答案里有一些关键词汇出现在文章里面，但也有一些词汇没有出现在文章里面。

### 8.4 答案里的词完全不在文章或问题中

> **All Words in the answer are not found in the passages or question.**  
> Q: is there an age limit for learning speech  
> P: Age is not a detriment to language learning, and by all accounts, learning a second (or third etc) language actually keeps the older language learners mind active. People of all ages can benefit from learning languages.  
> A: No

答案没有出现在文章的任何地方。**特别容易出现这种状况的，是 yes/no question。** 答案是 Yes 或 No，但 Yes 或 No 这两个字眼可能根本没有出现在文章里面。

### 8.5 yes/no 问题的两种特殊解法

**第一种：把 yes 和 no 加进文章。** 有人会在每一篇文章的结尾都放一个 yes、放一个 no。这样就可以把 yes/no 问题 **reduce 成 extraction-based** 问题：答案如果是 Yes，就抽取那个补上的 yes；答案如果是 No，就抽取那个补上的 no。可以这么做，也确实有人这么做。

**第二种：先做问题分类。** 事先对问题做一些分类。yes/no question 很特别：它的答案一定不在文章里面，但它其实又是一个简单的二元分类问题。于是先训练一个分类器，决定一个问题是不是 yes/no question，也就是决定这个问题的答案是不是应该输出 Yes/No。

如果只是要把答案为 Yes/No 的问题找出来，这个分类器的正确率可以做到很高，**做到 99% 什么的都是很有可能的**。先用问题分类器找出那些 yes/no 问题，再把它们特别拿出来，当作 binary classification 直接做下去就结束了。

---

## 9. S-net：从抽取答案走向生成答案

事实上，像 MS MARCO 这种数据集，直觉上会想到用 **sequence-to-sequence model** 来产生答案。一个特别具有代表性的模型叫做 **S-net** [Tan, et al., AAAI’18]。论文全名是 *S-Net: From Answer Extraction to Answer Generation for Machine Reading Comprehension*。

![S-net 结构：问题编码器和文章编码器，解码器用 GRU、attention、maxout 与 softmax 生成答案](slides/slide_09.webp)

S-net 的结构可以分成几块看。

### 9.1 上方流程

Question 和 Passage 进入 **Evidence Extraction**，得到 **Evidence Snippets**，再经过 **Synthesis & Generation**，得到 Answer。也就是先从文章中抽出和问题相关的证据片段，再把证据综合起来生成答案。

### 9.2 Question Encoder 与 Passage Encoder

- **Question Encoder** 是双向结构，输入问题的词 $w_1^Q, \ldots, w_6^Q$，得到 $h_1^Q, \ldots, h_6^Q$。
- **Passage Encoder** 同样是双向结构，输入文章的词 $w_1^P, \ldots, w_6^P$，并且文章一侧除了 Word 以外还有 **Features**，得到 $h_1^P, \ldots, h_6^P$。

两个编码器的输出都会送到解码器。

### 9.3 Decoder 与初始化

**Decoder** 要把答案输出来。图中解码器包含：

- 上一步的上下文 $c_{t-1}$、状态 $s_{t-1}$ 和上一步输出 $y_{t-1}$；
- **GRU** 更新当前状态 $s_t$；
- **Attention** 根据 $s_t$ 得到当前上下文 $c_t$；
- **maxout** 综合这些信息；
- **softmax** 输出当前答案词 $y_t$。

**Decoder Initialization** 把问题编码器的表示和文章编码器的表示，例如图中的 $h_1^Q$ 与 $h_1^P$，送进 **MLP**，用来初始化解码器。

所以 S-net 就是一个 sequence-to-sequence 模型：有 question encoder，有 passage encoder（passage 就是文章），把文章和问题读过之后，由 decoder 把答案输出来，从而产生各种不同的答案。

---

## 10. 把自由答案生成「偷吃步」做成抽取式 QA

老师接着说：当然可以这样用 seq2seq 来解。不过他看 MS MARCO 的解法时，发现**很多人用的是一种「偷吃步」的做法**。

### 10.1 为什么硬做成抽取式也能得分

做法是：**把整个 MS MARCO 当作一个 extraction-based 问题来做。** 因为 extraction-based QA 绝对比用 sequence-to-sequence 模型容易。

有人会问：如果把它当作 extraction-based 问题，那些答案不在文章里面的情况，不是会很惨吗？

但是，答案里的那些文字，往往在文章里面还是有出现一些。用 extraction-based 方法，仍然可以抽出一段。那一段虽然和正确答案不是一模一样，但和正确答案有好几个相似的词汇。

而在 **MS MARCO 的 evaluation 里面，只要你和正确答案相同的词汇越多，分数就越高。** 所以这样做至少可以「蒙」到一堆分。很多人在解 MS MARCO 的时候，都当作 extraction-based QA 来做。

### 10.2 训练时正确答案不在文章里，标签从哪来

还有一个问题：如果把 MS MARCO 当作 extraction-based QA，可是正确答案在哪里并不知道。如果答案根本不在文章里面，训练一个从文章里抽段落的模型时，根本不知道该抽哪里。

这个问题早就有人解了。做法是：

**在文章里面找一段文字，看看哪一段文字和标准答案的 overlap（重叠）最大，就把那一段文字当作 extraction-based QA 的标准答案，拿去训练。**

这样就可以把整个 MS MARCO 都当作 extraction-based QA 来解。

可以把它理解成：对文章中每一个候选片段 $u$，计算它和参考答案 $a$ 的重叠，选取

$$
u^\star = \arg\max_{u \subseteq \text{passage}} \; \operatorname{overlap}(u, a)
$$

再用 $u^\star$ 作为抽取模型的监督信号。课堂上强调的是「重叠最大」这个原则。

---

## 11. 并不是所有问题都有答案：《猎人》的试验

到目前为止，已经讲了好几种 QA 的形态。但是有一种例外状况需要考虑：**并不是所有问题都有答案。**

![猎人漫画上半：拦路的老婆婆提问，雷欧利发怒](slides/slide_10.webp)

老师用《猎人》试验里的一个关卡来说明。有一个拦路的老婆婆，会问你一个问题，回答了才能够通过。

例如她问：你的母亲和女友被坏人抓住了，你只能救一个人出来，你会救母亲还是救女友？有一个人想顺着老婆婆的意思，回答了「母亲」。老婆婆就说「过去吧」。他就通过了这个关卡，往前走了。

接下来轮到主角群。老婆婆问：你的儿子和女儿被绑架了，你只能救回其中一个人，你会救女儿还是儿子？主角群里有一个人叫**雷欧利**，他生气了，说「死老太婆，你还玩」，抽出木棒，准备打那个老人。

![猎人漫画下半：库拉皮卡指出沉默才是正确答案，先前通过的人已被魔兽吃掉](slides/slide_11.webp)

这时被另一个人**库拉皮卡**阻止。库拉皮卡说，我们其实已经答对了。为什么？**因为没有正确答案。** 评审说我们只能回答一或二，也就是**不回答、沉默才是正确答案**。

那刚才那个回答「母亲」的人是怎么回事呢？评审并没有说他答对，评审只是叫他过去而已。刚才听到一声惨叫：**刚才通过的人已经被魔兽吃掉了。** 所以那一条路不是正确的路。

老师总结：**看看这个多可怕。一个问题如果没有答案，你硬是回答的话，你就会被魔兽吃掉。** 但是今天的 QA 系统没有这种能力。你问它什么问题，它都一定会给你一个答案，所以它很容易被魔兽吃掉。

**因此，我们需要机器具备「不回答没有答案的问题」的能力，这样可以避免机器被魔兽吃掉。**

---

## 12. SQuAD 2.0：Know what you don’t know

怎么让机器看到一个问题、而这个问题没有答案的时候，保持沉默、选择不回答呢？

有一个 benchmark 叫做 **SQuAD 2.0** [Rajpurkar, et al., ACL’18]，就是想要测验机器不回答的能力。幻灯片标题是 **Know what you don’t know**。

![SQuAD 2.0 例子：关于 Endangered Species Act 的两个没有答案的问题，以及看似合理的错误答案](slides/slide_12.webp)

SQuAD 2.0 里面有很多**假的问题**，那些问题是没有答案的。如果你回答了，就是错了，就会被魔兽吃掉。这些问题正确的处理方式，是**没有答案、选择不回答，或者拒答**。

幻灯片上的例子：

> **Article:** Endangered Species Act  
> **Paragraph:** “…Other legislation followed, including the Migratory Bird Conservation Act of 1929, a *1937 treaty prohibiting the hunting of right and gray whales*, and the *Bald Eagle Protection Act of 1940*. These later laws had a low cost to society—the species were relatively rare—and little *opposition* was raised.”
>
> **Question 1:** “Which laws faced significant opposition?”  
> **Plausible Answer:** later laws
>
> **Question 2:** “What was the name of the 1937 treaty?”  
> **Plausible Answer:** Bald Eagle Protection Act

**Question 1** 问有哪些法案遭到了巨大的反对。但这篇文章里面**没有任何法案被反对**。它虽然提到了 opposition 这个字眼，但意思是这些法案**很少**被反对（little opposition was raised）。对一般的机器来说，它可能很愚蠢地随便拿一些法案的名字当作答案，例如看似合理的 **later laws**。那就错了。机器要知道这个问题是没有答案的。

**Question 2** 问 1937 年的那个 treaty 叫什么名字。文章提到了 1937 treaty，但**根本没有提到这个 1937 treaty 的名字**。一般的模型可能随便找一个条约或法案的名字出来当作答案，例如看似合理的 **Bald Eagle Protection Act**，那其实是 1940 年的法案。聪明的机器要像库拉皮卡一样，知道这题的答案是「没有答案」。

---

## 13. 用 Null 让机器学会不回答

怎么让机器做到这件事？**在最原始的 BERT 论文里面，就已经试图处理这个问题了。**

![在来源末尾加入 Null：Null 的起始分数 0.7、结束分数 0.6 都最大，原始 BERT 把 CLS 当作 Null](slides/slide_13.webp)

原版 BERT 让机器选择不回答的做法是：

1. 在文章里面加入一个特别的 token，这里叫做 **Null**。
2. 接下来和一般的 extraction-based QA 一样，**每一个 token，包括 Null 这个 token，都会得到一个作为起始的分数和一个作为结束的分数**。
3. 如果最后发现 **Null 的起始分数最大，结束分数也最大**，就代表模型觉得 Null 才是答案。模型就会保持沉默：**没有答案才是正确的答案。**

幻灯片上的数值：

| | $w_1$ | $w_2$ | $w_3$ | $w_4$ | $w_5$ | $w_6$ | $w_7$ | Null |
|---|---|---|---|---|---|---|---|---|
| End Score | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.2 | 0.0 | **0.6** |
| Start Score | 0.1 | 0.1 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | **0.7** |

Null 的 Start Score 是 0.7，End Score 是 0.6，都是各自那一行里最大的，所以判定为无答案。

幻灯片注明：**This is used in the original BERT paper by considering [CLS] as Null.** [Devlin, et al., NAACL’19]

也就是说，原始 BERT 把 **[CLS]** 当作 Null。如果模型给 [CLS] 最大的起始分数和最大的结束分数，BERT 就会回答：这个问题是没有答案的。

### 13.1 实作细节：阈值

老师特别提醒，**实作的时候还有很多小细节要调**。例如，很难遇到 Null **同时**得到最高起始分数和最高结束分数的状况。

所以很多时候，只要这两个分数**超过某一个 threshold（阈值）**，就算是 Null。它**不需要是全部位置里最大的**。超过某一个阈值，就当作没有答案。

但这个阈值就变成需要自己手动调的超参数。

可以写成：当 Null 的起始分数与结束分数都足够高，或者 Null 的分数相对最佳答案片段足够高时，输出「无答案」。课堂上给出的原则是：**用阈值代替「必须同时是全局最大」。**

---

## 14. Answerable 模块与 Answer Verifier

还有很多其他做法。

![下方是只看文章和问题的 Answerable 模块，上方是同时看文章、问题和答案的 Answer Verifier](slides/slide_14.webp)

### 14.1 另外训练一个判断能否回答的模块

一个直觉的做法是：另外再训练一个决定「问题能不能被回答」的模块。幻灯片上这个模块叫 **Answerable?**，出处标为 [Liu, et al., arXiv’18]。

它会看问题和文章的 embedding，然后回答 **Yes / No**：这个问题可以回答，还是不能回答。这是一个**二元分类**问题。

它的输入来自 Module for Source 和 Module for Question 的结果，和产生答案的 Module for Answer 是分开的。Module for Answer 仍然输出一个 answer；Answerable? 则判断这个问题是否 answerable。

### 14.2 把模型给出的答案也考虑进来

另外一种做法的出发点是：像这种 Answerable 模块，**只看了文章，只看了问题，还没有看机器给出的答案**。也许机器的答案可以告诉我们，这个问题能不能被回答。

例如，也许机器的答案非常荒谬。它根本找不出一个好的答案，所以硬是答了一个非常荒谬的答案。如果这个答案和这个问题不匹配、答非所问，那么这个问题可能就是不能回答的。

所以另外一个做法是再训练一个 **Answer Verifier** [Hu, et al., AAAI’19]。它把三样东西都当作输入：

- knowledge source（文章）
- question（问题）
- answer（模型得到的答案）

然后回答 **Yes / No**。

和 Answerable 模块不一样的地方是：

| 模块 | 看什么 | 输出 |
|---|---|---|
| **Answerable?** | 只看问题和文章，还没有看答案 | Yes / No，问题能否被回答 |
| **Answer Verifier** | 文章、问题，以及模型得到的答案 | Yes / No，这个答案是否可接受 / 问题是否可回答 |

Answer Verifier 可以把答案也考虑进来，再决定 Yes 或 No。

讲到这里，老师停下来问大家有没有问题，然后进入 knowledge source 的部分。

---

## 15. 知识来源：从一篇文章到整个网络

![总览图中 Knowledge source 被红框标出，接下来讨论答案的来源可以是文章、网络、语音或影像](slides/slide_15.webp)

有哪些可能的 knowledge source？**最常见的就是给你一篇文章**当作 knowledge source。课程作业里做的，就是给你一篇文章，叫你找出答案。

但是老师认为，这个设定其实有点不切实际。你可能会觉得：看一篇文章找答案的实际应用是什么？一篇文章给我，我自己不会看吗？一眼就看完了，就得到答案了，干嘛还要问机器？

**真正使用 question answering 的状况，可能更像是：人提出一个问题，但我们不是只要从某一篇文章找答案。我们根本不知道那篇文章在哪里，整个 internet 就是我们的 knowledge source。**

![DrQA：问题先经 Document Retriever 从 Wikipedia 找出文章，再由 Document Reader 读出答案 833,500](slides/slide_16.webp)

这张图来自 **DrQA** 这篇论文 [Chen, et al., ACL’17]，论文是 *Reading Wikipedia to Answer Open-Domain Questions*。

图中的问题是：

> Q: How many of Warsaw’s inhabitants spoke Polish in 1933?

流程是：

1. 从 **Wikipedia, The Free Encyclopedia** 出发；
2. **Document Retriever** 根据问题找出相关文章；
3. **Document Reader** 阅读这些文章，输出答案 **833,500**。

在 DrQA 这篇论文里，它没有用整个 internet，而是**把整个 Wikipedia 当作 knowledge source**。

因此需要先有一个搜寻系统，根据这个问题，找出一些有可能包含答案、和问题比较相关的文章。例如抽出十篇。然后 QA 模型再去阅读那十篇文章，决定最终的答案是什么。

**所以实际上做 QA 的时候，可能会把从问题到答案的过程拆成两个步骤：**

1. **第一个步骤**：从一个很大的资料库里面找出相关的文章；
2. **第二个步骤**：根据这些相关的文章去找出问题的答案。

老师提到的 **MS MARCO** 和 **DuReader**，都是这样的设计。幻灯片底部也写着：**MS MARCO and DuReader also have several documents for each question.**

在 MS MARCO 和 DuReader 里面，每一个问题其实都提供了数篇文章，要从那数篇文章里面找出正确答案。那些文章是哪来的？例如在 MS MARCO 里面，那些文章就是 **Bing** 这个搜寻引擎的搜寻结果：输入一个问题，搜寻引擎回传一大堆文章，把**前十名**拿出来，要求 QA 模型在那前十名的文档里面找出正确答案。

### 15.1 不是所有检索到的文章都相关

这样会遇到的问题是：**不是所有搜寻引擎找出来的文章都是有关系的，不是所有文章都有正确答案。** 幻灯片标题旁边就写着 **Not all the documents are relevant**。

所以 QA 模型需要做一个额外的判断：现在读的这一篇文章到底可不可信。它应该只相信那个可信的文章，把无关的、可能会得到错误答案的文章滤掉。

**怎么把这些比较无关、比较没有包含正确答案的文章滤掉，是一个还值得研究的问题。**

---

## 16. 多篇文章中的答案验证：V-Net

老师举的例子叫做 **V-Net** [Wang, et al., ACL’18]，论文是 *Multi-Passage Machine Reading Comprehension with Cross-Passage Answer Verification*。

![V-Net：对多个 passage 分别做编码、问答匹配、答案边界预测和答案内容建模，再通过跨文章注意力做答案验证](slides/slide_17.webp)

看这张图，就可以大概知道它在做什么。输入一个问题，旁边有很多 passage，也就是很多篇文章。每一篇文章都给出一个答案。有 $n$ 篇文章，就有 $A_1$ 到 $A_n$ 这 $n$ 个答案。到底哪一个答案才是正确的？需要想办法评估每一个答案的可信度，选出正确的答案。

图中的层次是：

| 层次 | 作用 |
|---|---|
| **Encoding** | 问题编码为 $U^Q$，各篇文章编码为 $U^{P_1}, U^{P_2}, \ldots, U^{P_n}$ |
| **Q-P Matching** | 问题和每一篇文章做匹配，得到 $V^{P_1}, V^{P_2}, \ldots, V^{P_n}$ |
| **Answer Boundary Prediction** | 对每篇文章预测 $P(\text{start})$ 和 $P(\text{end})$，得到答案 $A_1, A_2, \ldots, A_n$ |
| **Answer Content Modeling** | 对答案内容建模，得到 $P(\text{content})$，并用 weighted sum 汇总 |
| **Answer Verification** | 各篇文章的答案表示 $A_1, A_2, \ldots$ 之间做 Attention，分别得到 Score 1、Score 2、Score 3，最后选出 Final Answer |

### 16.1 类似投票的想法

V-Net 比较有趣的想法是：它认为**多数文章其实都有正确答案**。所以可以用一个类似**投票**的概念。

假设有十篇文章，如果有八篇都得到一样的答案，那这个答案可能就是正确的。假设有某一篇文章得出来的答案和别人都不一样，那这篇文章的答案很有可能就是错误的。

![V-Net 在 MS MARCO 上的例子：问题询问 mixed culture 与 pure culture 的差异，第一篇文章的答案谈的是社会文化](slides/slide_18.webp)

### 16.2 例子：mixed culture 和 pure culture

问题是：

> **Question:** What is the difference between a mixed and pure culture?

老师说，他本来以为这里的 culture 指的是文化，也就是单纯的文化和混杂的文化之间的差异。后来发现这个 culture **不是指文化**，而是和生物比较有关系，和培养细菌比较有关系。总之它不是指文化。

现在有 6 篇文章，根据这 6 篇文章会得到 6 个答案。粗体字是每一篇文章预测出的答案候选。

> **[1]** A **culture is a society’s total way of living and a society is a group that live in a defined territory and participate in common culture.** While the answer given is in essence true, societies originally form for the express purpose to enhance …  
> **[2]** … There has been resurgence in the economic system known as capitalism during the past two decades. 4. **The mixed economy is a balance between socialism and capitalism.** As a result, some institutions are owned and maintained by …  
> **[3]** A **pure culture is one in which only one kind of microbial species is found whereas in mixed culture two or more microbial species formed colonies.** Culture on the other hand, is the lifestyle that the people in the country …  
> **[4] Best Answer:** **A pure culture comprises a single species or strains. A mixed culture is taken from a source and may contain multiple strains or species.** A contaminated culture contains organisms that derived from some place …  
> **[5]** … It will be at that time when we can truly obtain a pure culture. **A pure culture is a culture consisting of only one strain.** You can obtain a pure culture by picking out a small portion of the mixed culture …  
> **[6]** A **pure culture is one in which only one kind of microbial species is found whereas in mixed culture two or more microbial species formed colonies.** A pure culture is a culture consisting of only one strain. …  
>
> **Reference Answer:** A pure culture is one in which only one kind of microbial species is found whereas in mixed culture two or more microbial species formed colonies.

图下说明：

> Table 1: An example from MS-MARCO. The text in bold is the predicted answer candidate from each passage according to the boundary model. The candidate from [1] is chosen as the final answer by this model, while the correct answer is from [6] and can be verified by the answers from [3], [4], [5].

老师的讲解是：

- **第一篇文章给出的答案和其他文章特别不一样。** 它解释的是和社会、文化有关的东西，所以是错的。这里的 culture 不是社会文化。
- **正确答案是第六篇文章提供的内容**：pure culture 是只找到一种微生物的培养，而 mixed culture 是两种或更多微生物形成的菌落。
- 第三、第四、第五篇文章得到的答案，也和第六篇差不多。
- 第一篇就算信心分数再高，因为其他 passage 得到的答案和它不一样，依旧会被看作是错的。
- 第六篇的答案和第三、四、五篇都像，所以第六篇的答案比较可能是正确答案。

图注还指出一个现象：只根据 boundary model，这个例子里最终被选中的是 **[1]** 的候选，而正确答案来自 **[6]**，并且可以由 [3]、[4]、[5] 的答案来验证。这正说明**只看单篇文章的边界分数不够，还要看不同文章的答案是否互相支持**。

这就是 V-Net 的基本想法。

---

## 17. 知识来源是图片或视频：Visual QA

刚才讲的都是拿文字当作输入。有没有可能有其他类型的输入？有可能。可以拿图片当作输入，也可以拿影片当作输入。

![视觉问答：图片经模型后每个区域得到一个向量，并列出关于足球比赛图片的问题](slides/slide_19.webp)

例如给机器看一张图片，然后问一些和这张图片有关的问题。幻灯片上的问题包括：

- What is in the image?
- Are there any humans?
- What sport is being played?
- Who has the ball?
- How many players are in the image?
- Who are the teams?
- Is it raining?

图片来源标注为 http://visualqa.org/ 。图中是一场足球比赛。

### 17.1 图片也可以表示成一堆向量

怎么处理这样的图片？一个常见的做法是：**把图片丢进 CNN，CNN 会给图片的每一小块一个向量。** 幻灯片上写着 **A vector for each region**，并画出图片被分成区域、每个区域对应一根柱状向量。

所以一张图片也被表示成一堆向量。这就好像对 BERT 而言，一篇文章输进去就是一堆 embedding。现在有一个预先训练好的 CNN，把一张图片丢进去，它也会产生一堆向量。

**接下来用的 QA 方法，就和文字上没有什么差别。** 因为 source 都是一堆 embedding：不管 source 是文字还是影像，通通都会变成一堆 embedding。所以接下来回答问题的方法，在文字上和在影像上其实没有那么大的差异。

来源可以是 **picture/video**。

---

## 18. 知识来源是语音：TOEFL 听力测验

老师的实验室尝试做了很多以 **audio** 当作输入的 QA。网络上不是只有文字、不是只有影像，还有很多声音。这些声音里往往包含很重要的资讯，例如新闻、线上课程。也许可以从线上课程或者新闻里面，截取出重要的资讯来当作问题的答案。

怎么做语音的 QA？**最简单的想法，就是先做语音识别，把声音讯号识别成文字，然后根据这些语音识别的结果来回答问题。**

![语音问答：TOEFL Listening Comprehension Test by Machine，听力故事配一道四选一问题](slides/slide_20.webp)

实验室最早尝试让机器去做**托福的听力测验**。这篇文章其实蛮早的，是 **2016 年**的文章 [Tseng, et al., INTERSPEECH’16]，题目是 *Towards Machine Comprehension of Spoken Content: Initial TOEFL Listening Comprehension Test by Machine*。资料链接：https://github.com/iamyuanchung/TOEFL-QA

做这个研究的时候，**连 SQuAD 都还没有，那个时候只有 bAbI**。老师想：能不能让机器听一段声音，例如线上的课程，然后回答问题？怎么开始做呢？他就想到托福的听力测验。

当时有一个很强的同学**曾柏翔**，去网络上搜集了很多托福听力测验的问题。他去补习班相关网站查了好几百题。好几百题今天听起来好像很少，但当年会觉得不错：有快 1000 题，应该可以训练一个模型。他查了**近千题**托福听力测验的考古题，然后用这些考古题训练模型，看看能不能让机器回答托福听力测验的问题。

托福听力测验大概是这个样子：给机器听一段声音，问机器一个问题，然后给四个选项，希望机器选出正确的答案。幻灯片注明原始故事有 5 分钟长：**The original story is 5 min long.**

> **Question:** “What is a possible origin of Venus’ clouds?”  
> **Choices:**  
> (A) gases released as a result of volcanic activity  
> (B) chemical reactions caused by high surface temperatures  
> (C) bursts of radio energy from the plane's surface  
> (D) strong winds that blow dust into the atmosphere

当年没有 BERT，不过没有关系。做法是训练一个 **recurrent** 模型，把语音识别的结果读过，把问题和识别结果读过，再把四个选项读过，从 4 个选项里面选一个正确的答案。今天看起来，这就是一个一般的 QA 问题。但在连 SQuAD 都还没有的年代，可以让机器回答托福听力测验的问题，是非常让人兴奋的。

---

## 19. 语音版的 SQuAD：从 SOD QA 到 ODSQA

后来有了 SQuAD 以后，实验室就想：来做一个**语音版的 SQuAD** 吧。SQuAD 是有文章、有问题、有答案。那就找人来念一些文章，找人来念一些问题，这样就有语音版的 SQuAD，可以做 audio QA 相关的研究。

![语音版 SQuAD 数据集：ODSQA 与 DRCD-TTS 的统计，以及从 SOD QA 改名为 ODS QA](slides/slide_21.webp)

在把这个语音版数据集发表之前，名字取作 **Spoken Open-Domain Question Answering**，缩写就是 **SOD QA**。老师开玩笑说，他不知道 SOD 是什么，但觉得这个名字太棒了，就想用这个名字发表。如果发表时有人露出奇怪的笑容，他就要斥责对方。

但是学生后来觉得心里过不去，还是把 SOD 改了：把本来的 Spoken Open-Domain 改成 **Open-Domain Spoken Question Answering**。做这个的同学是**佳轩**。佳轩后来把 SOD QA 改成了 **ODS QA**，也就是 **ODSQA**。

- 链接：https://github.com/chiahsuan156/ODSQA
- 出处：[Lee, et al., SLT’18]，*ODSQA: Open-domain Spoken Question Answering Dataset*

幻灯片上的统计表：

| Dataset | QA-pairs | Hours | M-spkrs | F-spkrs | WER-D(%) | WER-Q(%) | Avg D Len | AvgQ Len |
|---|---|---|---|---|---|---|---|---|
| ODSQA | 3654 | 25.28 | 7 | 13 | 19.11 | 18.57 | 428 | 22 |
| DRCD-TTS | 16746 | -- | -- | -- | 33.63 | -- | 332 | 20 |

可以这样读这张表：

- **ODSQA** 有 3654 个问答对，共 25.28 小时；男性说话人 7 位，女性说话人 13 位；文章的词错误率 WER-D 为 19.11%，问题的词错误率 WER-Q 为 18.57%；平均文章长度 428，平均问题长度 22。
- **DRCD-TTS** 有 16746 个问答对，是用语音合成得到的对照数据；文章词错误率 33.63%；平均文章长度 332，平均问题长度 20。说话人数量和问题词错误率没有给出。

---

## 20. 应对语音识别错误的两项技术

刚才说，做这种 audio question answering，很简单的做法就是先做语音识别。但是语音识别有一个问题：**语音识别会有错误。** 所以需要想办法，让 QA 模型能够处理语音识别的错误。

![音频问答的两项技术：用子词或音素单位表示语音识别结果，以及用对抗学习做领域适配](slides/slide_22.webp)

老师列了两项文献给大家参考。

### 20.1 Subword Units：改用更小的单位

一个思考方向是：语音 QA **不一定要读文字，也许可以读 subword units（子词单位）**。出处是 [Lee, et al., INTERSPEECH’18]。

以中文为例：如果单纯看中文的字，语音识别可能把某个词识别成另一个同音或近音的字，**字的层级会有比较大的辨识错误**。但是如果再降一级，看注音符号这一级，也许就不会错了。机器虽然不知道是哪一个字，但发音是对的，就可以正确辨识出这段声音的注音符号。

所以也许可以让机器在**注音符号的 level** 去做 question answering。这样可能得到不一样的答案，得到和用文字做 question answering **互补**的结果。

幻灯片左侧画出这条路径：

1. 语音识别得到的文字，例如 “Spoken”；
2. 经过 **Phoneme Dictionary**，变成音素序列；
3. 音素序列查 **Phoneme embedding matrix**；
4. 经过 **Filter F** 做卷积一类的处理，得到中间的 **Intermediate Phoneme Embedding**；
5. 再得到表示 $z$，经过 **Max Pool**；
6. 和其他 filter 的结果合在一起，并与 **Word Embedding** 结合，成为 **Input of model**。

重点是：**把识别结果从字降到音素或子词，减轻「字错了但音还对」造成的损失，并和词向量一起作为模型输入。**

### 20.2 Adversarial Learning：用文字 QA 帮助语音 QA

另外一项技术是使用 **adversarial learning（对抗学习）** 来做 **domain adaptation（领域适配）**。出处是 [Lee, et al., ICASSP’19]。

为什么语音 QA 会需要 domain adaptation？因为做语音 QA 的时候，**语音的训练资料很少**。所以期待文字的资料可以帮一些忙：**文字 QA 的 data 很多，语音 QA 的 data 只有一点点。**

但是文字 QA 的那些文章**没有语音识别错误**，而语音 QA 的识别结果**有语音识别错误**。两者中间有一个 **mismatch（不匹配）**。于是期待用 domain adaptation 的方法来解这个问题。

幻灯片右侧把文字领域当作 **Source**，把语音领域当作 **Target**：

- 两边都有 Question 和 Document：Source 是 Question $q$、Doc $d$；Target 是 Question $q$、Doc $d$。
- 经过各自的 **Embedding Encoder**。
- 再经过 **Source / Target Context Query Attention Layer**。
- 再经过 **Source / Target Model Encoder Layer**。
- 再经过 **Source / Target Output Layer**，分别得到 Answer，以及 Answer 加上 Tied / Untied。
- 旁边有一个 **Domain Discriminator**，判断表示是 From Source 还是 From Target。

对抗学习的作用，是让领域判别器难以分辨表示来自文字还是来自语音，从而把大量文字 QA 的知识迁移到资料较少、又带有识别错误的语音 QA 上。图中的红色双向箭头表示两个领域的对应层之间存在对抗或对齐关系。

---

## 21. 走向端到端的语音问答：SpeechBERT

更进一步：真的一定要做语音识别吗？有没有可能**跳过语音识别**，做一个真正 **end-to-end** 的语音 QA？

![SpeechBERT：文字问题经词向量查找，语音内容经 Audio Encoder，直接预测答案在声音中的 Start 和 End](slides/slide_23.webp)

这是张同学做的 **SpeechBERT** [Chuang, et al., arXiv’19]，论文是 *SpeechBERT: An Audio-and-text Jointly Learned Language Model for End-to-end Spoken Question Answering*。

SpeechBERT **吃问题、吃声音，没有做语音识别**，直接告诉你答案落在声音讯号的哪里到哪里，端到端地训练下去，就可以让机器回答问题。

图中：

- 下方左边是 **Text Question**，形式为 [CLS] Which NFL ... 50? [SEP]，经过 **Word Embedding Lookup**，得到问题一侧的表示；
- 下方右边是 **Audio Context**，是一段波形，经过 **Audio Encoder**，得到声音一侧的表示 $A_1, A_2, \ldots, A_n$；
- 中间是 **SpeechBERT**；
- 上方输出序列上标出 **Start** 和 **End**，表示答案在声音讯号中的起止位置。

### 21.1 效果：略差，但互补，而且在高错误率时可能更好

老师说，直接这样做，得到的正确率**不可能和有做语音识别的一样高**，还是比有做语音识别**稍微差一点**。

但是有两个发现：

1. **直接端到端的 SpeechBERT，和有做语音识别的状况是互补的。** 把有做语音识别的模型和没有做语音识别的模型的结果 **ensemble** 起来，还是有进步的。
2. **在语音识别错误率特别大的那些语音档里，SpeechBERT 的表现甚至可以比有做语音识别的表现稍微好一点。**

也就是说，语音识别一旦错得很严重，后面的文字 QA 就很难挽回；跳过识别、直接在声音上找答案，反而可能避开这种错误传递。

---

## 22. 多个来源一起回答：Movie QA

刚才讲的都是从**单一的来源**来回答问题。有没有可能从**多个不同的来源**来回答问题？是有可能的。

![Movie QA：电影片段同时提供剧情文字、视频和字幕，下方是选择题；右上是 QACNN 结构](slides/slide_24.webp)

有一个比赛叫做 **Movie QA** [Tapaswi, et al., CVPR’16]。它期望机器看一个电影的片段，然后回答问题。一部电影其实包含不同的资讯：

- **影像**资讯；
- **文字**资讯，例如**字幕**；
- 还有一些对于**剧情**的文字资讯。

所以在 Movie QA 这个比赛里，回答一个问题，其实提供了各种不同来源的资讯，有影像的，也有文字的。

幻灯片把这些来源标成：

- **Plot**：剧情文字；
- **Video**：视频画面；
- **Subtitle Scripts / DVS**：字幕。

时间轴上依次出现电影片段和对应文字，下方 **Quiz** 给出问题，例如：

- What is the Matrix?
- Who kills Neo in the Matrix?
- Why does Cypher betray Morpheus?
- How does the movie end?

每个问题下面有若干选项。

### 22.1 比赛结果：文字太强，影像几乎帮不上忙

后来实际比赛发现：**文字的资讯有点太强了。** 只用影像几乎没办法回答问题，而且**影像对文字几乎没有帮助**。如果要做出最好的结果，用文字就够了，**用文字的结果其实是最好的**。

### 22.2 实验室的参赛结果：QACNN

实验室的吴侑学、刘子健同学，大学的时候有去参加这个比赛，而且在比赛结束的时候**排名第二**。那个时候他们其实**只用了文字的资讯**。他们设计了一个很复杂的模型，叫 **QACNN** [Liu, et al., ICCV workshop’18]，论文是 *Query-based Attention CNN for Text Similarity Map*。

老师没有细讲这个模型，只把结构图放在这里，表示它很复杂。**那个还没有 BERT 的年代，流行叠这种很复杂的模型，去处理文章和问题，然后得到正确的答案。**

---

## 23. 本讲收束与下一讲预告

![回到总览图，问题部分被红框标出，表示下一讲开始讲问题的类型](slides/slide_25.webp)

老师最后说：**接下来是有关问题的部分。** 讲到这里正好告一个段落，所以停在这里，看看大家有没有问题要提出来。

因此，第 29 讲（上）的范围是：

1. **答案的形态**：一个词、选择题、来源中的片段、自由生成的段落，以及「没有答案」；
2. **知识来源的形态**：一篇文章、整个网络或多篇文章、图片或视频、语音，以及电影中的多种来源。

问题的类型——简单的 Match & Extract、需要推理的 Complex Question、Dialogue QA——以及 BERT 之前的注意力架构，属于后续内容。

---

## 24. 核心直觉与工程经验

1. **先分清两个输入和一个输出。** 问答不是只有「文章加问题」。输入是 question 和 knowledge source，输出是 answer。任务差异主要来自答案长什么样、知识从哪里来。

2. **答案是一个词时，把它当成分类。** 每个可能的答案词是一个类别，取分数最高的词。bAbI 就是这种设定。它简单，但 20 个任务正确率超过 95%，也不等于机器真的会推理。

3. **选择题优先做成「逐个选项的二元分类」。** 选项数目不固定时，固定类别数的多类分类不好处理。对每个选项打一个是否正确的分数，再选分数最高的选项，模型才能用于选项数变化的题目。

4. **抽取式问答的标准做法是预测起点和终点。** 每个 token 两个分数：Start Score 和 End Score。起点取起始分数最大的位置，终点取结束分数最大的位置，中间的连续片段就是答案。答案必须是来源中的连续片段，这是 extraction-based 的限制。

5. **BERT 之后，输出头可以非常薄。** BERT 之前，Answer Module 常常是多层 LSTM，把找起终点当成 sequence labeling。BERT 已经把来源和问题编码、并对齐得很好，所以后面往往只需要 start、end 两个向量，分别和每个 token 的表示做点积。

6. **自由答案生成不能只用连续片段。** 答案词可能散落在多个片段，可能一部分来自问题，可能有文章里没有的词，也可能完全是 Yes/No。seq2seq 可以生成不受原文片段限制的答案，S-net 就是代表。

7. **评测指标会决定「偷吃步」是否划算。** MS MARCO 按和参考答案重叠的词来给分，所以把任务硬做成抽取式，抽出一段和答案有较多共同词的文字，也能拿到分数。训练时若标准答案不是原文片段，就选和标准答案 overlap 最大的片段当标签。

8. **Yes/No 问题可以先分流。** 一种办法是在文章末尾补上 yes 和 no，把问题还原成抽取。另一种办法是先用问题分类器找出 Yes/No 问题，再单独做二元分类。老师认为，只判断一个问题是不是 Yes/No，正确率做到 99% 是很有可能的。

9. **没有答案时，硬答就是错。** 普通 QA 系统总会吐出一个答案。SQuAD 2.0 专门放入无法回答的问题，正确答案是不回答。表面词重叠很危险：文章出现 opposition，不代表有法案遭到反对；出现 1937 treaty，不代表写出了这个条约的名字。

10. **Null / [CLS] 是让抽取模型学会拒答的办法。** 在序列中加入 Null，原始 BERT 用 [CLS] 充当 Null。若 Null 的起始分数和结束分数都最大，就输出无答案。实作中两者很少同时是全局最大，所以改成超过阈值就判为无答案，阈值需要手动调。

11. **拒答还可以另训分类器。** Answerable 模块只看文章和问题。Answer Verifier 再看模型给出的答案：如果答案荒谬、答非所问，这个问题可能本来就不能回答。

12. **真实的开放域问答通常是「先检索，再阅读」。** 只给一篇文章并不符合真实使用。DrQA 用 Wikipedia，先由 Document Retriever 找相关文章，再由 Document Reader 作答。MS MARCO 的文章来自 Bing 的前十名结果。检索结果里会混入无关文章，模型必须判断哪一篇可信。

13. **多篇文章可以用答案之间的一致性来验证。** V-Net 的想法接近投票：多数文章给出相近答案，这个答案更可信；某一篇即使自身信心很高，只要和其他文章的答案不一致，就可能是错的。mixed / pure culture 的例子里，错误答案把 culture 理解成社会文化，正确的是微生物学意义上的培养。

14. **换一种知识来源，关键是先把它变成一串向量。** 图片经过 CNN 后，每个区域一个向量，后面的问答方法和文字类似。语音最简单的路线是先识别成文字再问答，但识别错误会传下去。

15. **语音识别错误可以从表示和领域两方面缓解。** 子词或音素单位可以保留「字错了但发音还在」的信息，和文字表示互补。文字 QA 资料多、语音 QA 资料少，但文字没有识别错误，所以用对抗领域适配，把文字领域的能力迁到语音领域。

16. **端到端不一定全面超过流水线，但可能互补。** SpeechBERT 不做语音识别，直接预测答案在声音中的起止位置。整体正确率略低于先识别再问答，但两者 ensemble 会更好；在识别错误率特别高的音频上，端到端甚至可能更好。

17. **多模态不等于每个模态都有用。** Movie QA 同时提供剧情、视频和字幕，但比赛中文字资讯太强，只用影像几乎答不出来，影像对文字几乎没有帮助。实验室排名第二的系统只用了文字。做多来源问答时，要检查每个来源是否真的提供了额外信息。

18. **复杂架构的价值要放在时代里看。** BERT 出现之前，QA 流行堆叠复杂的注意力和 CNN，例如 QACNN。BERT 之后，很多任务变成预训练模型加上很简单的输出头。模型变简单，不代表任务本身的歧义、拒答、检索噪声和识别错误消失了。

---

## 25. 参考文献

本讲幻灯片中出现、或课程参考文献页列出的相关文献如下。

- Jason Weston, Antoine Bordes, Sumit Chopra, Alexander M. Rush, Bart van Merriënboer, Armand Joulin and Tomas Mikolov. *Towards AI Complete Question Answering: A Set of Prerequisite Toy Tasks*, arXiv, 2015
- Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, Percy Liang. *SQuAD: 100,000+ Questions for Machine Comprehension of Text*, EMNLP, 2016
- Payal Bajaj, et al. *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset*, NIPS, 2016
- Chih Chieh Shao, Trois Liu, Yuting Lai, Yiying Tseng, Sam Tsai. *DRCD: a Chinese Machine Reading Comprehension Dataset*, arXiv, 2018
- Wei He, et al. *DuReader: a Chinese Machine Reading Comprehension Dataset from Real-world Applications*, ACL workshop, 2018
- Chuanqi Tan, Furu Wei, Nan Yang, Bowen Du, Weifeng Lv, Ming Zhou. *S-Net: From Answer Extraction to Answer Generation for Machine Reading Comprehension*, AAAI, 2018
- Danqi Chen, Adam Fisch, Jason Weston, Antoine Bordes. *Reading Wikipedia to Answer Open-Domain Questions*, ACL, 2017
- Pranav Rajpurkar, Robin Jia, Percy Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD*, ACL, 2018
- Yizhong Wang, Kai Liu, Jing Liu, Wei He, Yajuan Lyu, Hua Wu, Sujian Li, Haifeng Wang. *Multi-Passage Machine Reading Comprehension with Cross-Passage Answer Verification*, ACL, 2018
- Bo-Hsiang Tseng, Sheng-syun Shen, Hung-Yi Lee, Lin-Shan Lee. *Towards Machine Comprehension of Spoken Content: Initial TOEFL Listening Comprehension Test by Machine*, INTERSPEECH, 2016
- Chia-Hsuan Lee, Szu-Lin Wu, Chi-Liang Liu, Hung-yi Lee. *Spoken SQuAD: A Study of Mitigating the Impact of Speech Recognition Errors on Listening Comprehension*, INTERSPEECH, 2018
- Chia-Hsuan Lee, Yun-Nung Chen, Hung-Yi Lee. *Mitigating the Impact of Speech Recognition Errors on Spoken Question Answering by Adversarial Domain Adaptation*, ICASSP, 2019
- Chia-Hsuan Lee, Shang-Ming Wang, Huan-Cheng Chang, Hung-Yi Lee. *ODSQA: Open-domain Spoken Question Answering Dataset*, SLT, 2018
- Yung-Sung Chuang, Chi-Liang Liu, Hung-Yi Lee, Lin-shan Lee. *SpeechBERT: An Audio-and-text Jointly Learned Language Model for End-to-end Spoken Question Answering*, arXiv, 2019
- Tzu-Chien Liu, Yu-Hsueh Wu, Hung-Yi Lee. *Query-based Attention CNN for Text Similarity Map*, ICCV workshop, 2018
- Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*, NAACL, 2019
- Minghao Hu, Furu Wei, Yuxing Peng, Zhen Huang, Nan Yang, Dongsheng Li. *Read + Verify: Machine Reading Comprehension with Unanswerable Questions*, AAAI, 2019
- Xiaodong Liu, Wei Li, Yuwei Fang, Aerin Kim, Kevin Duh, Jianfeng Gao. *Stochastic Answer Networks for SQuAD 2.0*, arXiv, 2018
- Makarand Tapaswi, Yukun Zhu, Rainer Stiefelhagen, Antonio Torralba, Raquel Urtasun, Sanja Fidler. *MovieQA: Understanding Stories in Movies through Question-Answering*, CVPR, 2016

说明：Answerable 模块在幻灯片上标注为 [Liu, et al., arXiv’18]，与参考文献中的 Stochastic Answer Networks for SQuAD 2.0 相对应。MovieQA 的完整作者信息按该比赛论文补全，幻灯片上只写了 [Tapaswi, et al., CVPR’16]。

---

## 26. 公式与数字核对 / 口播勘误

| 项目 | 幻灯片 / 正确写法 | 说明 |
|---|---|---|
| 答案形态 | word、span in source、correct choice、paragraph | 与总览页一致。口播把 factoid 识别成了近似音，笔记按「事实型问题」理解。 |
| 例句 | Who is the U.S. president? / Is Trump older than than Obama? / Who should pay for the date, and why? | 第二句幻灯片原文重复了 than，笔记照录。当时的美国总统口播为川普。 |
| bAbI | MNIST of QA；20 types；Synthesized；2015 年 | 口播「baby」即 bAbI。 |
| bAbI 解决标准 | 正确率 95% 以上 | 老师说 20 个问题基本上都被深度学习解决，指正确率达到 95% 以上；并强调这不等于学会推理。 |
| Task 5 人名 | Mary、Fred、Bill、Jeff | 口播识别有偏差，按幻灯片。 |
| Task 10 答案 | maybe；no | 与幻灯片一致。 |
| Task 15 答案 | wolves | 与幻灯片一致。 |
| 单词答案分类 | John、Mary、Kitchen、No、Maybe，Mary 最高 | 按分类页。 |
| 抽取式分数 | Start：0.1, 0.1, **0.7**, 0.1, 0.0, 0.0, 0.0；End：0.0, 0.0, 0.0, 0.2, **0.6**, 0.2, 0.0 | 答案为 $w_3$ $w_4$ $w_5$。 |
| BERT 前后 | Before BERT: LSTM；After BERT: start / end 两个向量，与 embedding 做点积 | 口播「大 part」即 dot product。 |
| SQuAD / DRCD | SQuAD [Rajpurkar, et al., EMNLP’16]；DRCD [Shao, et al., arXiv’18]，台达电仿 SQuAD 做的中文版 | 口播「挂」「DRCD」按此核对。 |
| 自由答案数据集 | MS MARCO [Bajaj, et al., NIPS’16]；DuReader [He, et al., ACL workshop’18] | 口播「NS marco」「doread」即此二者。 |
| Yes/No 分类器 | 正确率做到 99% 什么的很有可能 | 指判断问题是否为 Yes/No 问题，不是指回答 Yes/No 本身。 |
| S-net | [Tan, et al., AAAI’18] | 从答案抽取走向答案生成。 |
| 猎人人物 | 雷欧利、库拉皮卡 | 口播识别可能偏差，按漫画情节与通行译名。沉默、不回答才是正确答案。 |
| SQuAD 2.0 | [Rajpurkar, et al., ACL’18] | Question 1 的看似合理答案是 later laws；Question 2 的看似合理答案是 Bald Eagle Protection Act。 |
| Null | Start 0.7、End 0.6 均最大；原始 BERT 把 [CLS] 当作 Null [Devlin, et al., NAACL’19] | 口播「诺」「COS token」即 Null、[CLS]。 |
| 阈值 | 不必同时是全局最大，超过 threshold 即可判为无答案 | 口播「fresh hole」即 threshold。 |
| Answerable / Verifier | Answerable? [Liu, et al., arXiv’18]；Answer Verifier [Hu, et al., AAAI’19] | 前者不看答案，后者看文章、问题和答案。 |
| DrQA | [Chen, et al., ACL’17]；答案 833,500 | 知识来源是 Wikipedia，不是整个 internet。 |
| 检索篇数 | 前十名 | MS MARCO 取 Bing 搜寻结果的前十名。 |
| V-Net | [Wang, et al., ACL’18] | 问题是 What is the difference between a mixed and pure culture? 正确内容来自 [6]，可由 [3][4][5] 验证；boundary model 在该例中选了 [1]。 |
| TOEFL | [Tseng, et al., INTERSPEECH’16]；原始故事 5 分钟；近千题 | 当时还没有 SQuAD，只有 bAbI。选项 (D) 幻灯片为 strong winds that blow dust into the atmosphere。 |
| ODSQA | 3654 对，25.28 小时，7 男 13 女，WER-D 19.11%，WER-Q 18.57%，平均长度 428 / 22 | DRCD-TTS：16746 对，WER-D 33.63%，平均长度 332 / 20。 |
| 数据集名称 | Spoken Open-Domain Question Answering → SOD QA；改为 Open-Domain Spoken Question Answering → ODS QA | [Lee, et al., SLT’18]。 |
| 子词与对抗学习 | Subword Units [Lee, et al., INTERSPEECH’18]；Adversarial Learning [Lee, et al., ICASSP’19] | 子词部分以中文注音为例，说明字错而音可能仍对。 |
| SpeechBERT | [Chuang, et al., arXiv’19] | 不做语音识别，预测声音上的 Start / End。整体略差于先识别再问答，但可互补；高识别错误率时可能更好。 |
| Movie QA | [Tapaswi, et al., CVPR’16]；QACNN [Liu, et al., ICCV workshop’18] | 实验室同学比赛结束时排名第二，只用文字。口播人名按实验室常见写法记为吴侑学、刘子健。 |
| 本讲边界 | 停在知识来源讲完，下一讲开始讲问题的类型 | 课件后半的 Types of Questions、BiDAF、QANet 等不属于这一段视频。 |

口播转写中的同音误差不影响上述幻灯片文字与数字。笔记中的专有名词、公式、表格和例子均以课堂幻灯片为准。
