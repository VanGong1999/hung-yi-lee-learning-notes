# 李宏毅 DLHLP 2020 第 26 讲：Deep Learning for Coreference Resolution（指代消解）

- 课程：台大《Deep Learning for Human Language Processing》（DLHLP 2020）
- 讲者：李宏毅（Hung-yi Lee）
- 视频：https://www.youtube.com/watch?v=2BemmceHKOU
- 时长：53:46
- 本讲主题：**指代消解（Coreference Resolution）**。它是 NLP 任务分类表里被单独列为 “Other?” 的例外任务之一。本讲说明：如果要用深度学习、并且希望端到端地训练一个模型，应该怎样解这个问题。

![课程标题页：Coreference Resolution，Hung-yi Lee 李宏毅](slides/slide_01.webp)

---

## 目录

1. 为什么单独讲指代消解：NLP 任务分类中的例外
2. 用一个故事理解指代消解
3. 指代消解对问答的意义
4. Winograd Schema Challenge
5. 正式定义：mention、corefer、singleton、antecedent、anaphor
6. 任务定义：标出 mention，再把 mention 分成 cluster
7. 课堂问答
8. 两阶段框架：Mention Detection 与 Mention Pair Detection
9. 端到端：把两个二分类器合成一个
10. 端到端模型的结构
11. Span Representation（片段表示）
12. 实际实现：如何把 $N^4$ 的计算量降下来
13. 文献结果与案例分析
14. 更端到端的想法：用 Seq2Seq 做句子改写
15. 进阶话题：全局信息与无监督指代消解
16. 核心直觉与工程经验
17. 参考文献
18. 公式与数字核对 / 口播勘误

---

## 1. 为什么单独讲指代消解：NLP 任务分类中的例外

老师开场说明，这一讲要把 **Coreference Resolution（指代消解）** 特别拿出来讲。原因是：在前面介绍 NLP 任务时，课程把 NLP 任务大致分成 **8 类**。对这 8 类中的每一类，只要会一种模型，基本上就能解这一类里的各种任务——**前提是要有数据**。没有数据，什么都做不了。

但老师也说过，有一些任务是例外。本讲就专门看这些例外：如果硬要用深度学习的方法去做，会是什么样子。**第一个例外就是指代消解。**

![NLP 任务分类表，Coreference Resolution 与 Parsing 一起被放在 Other 一行](slides/slide_02.webp)

分类表按两个维度组织：

| 输出类型 | One Sequence（单序列） | Multiple Sequences（多序列） |
|---|---|---|
| One Class | Sentiment Classification、Stance Detection、Veracity Prediction、Intent Classification、Dialogue Policy | NLI、Search Engine、Relation Extraction |
| Class for each Token | POS tagging、Word segmentation、Extractive Summarization、Slot Filling、NER | — |
| Copy from Input | — | Extractive QA |
| General Sequence | Abstractive Summarization、Translation、Grammar Correction、NLG | General QA、Chatbot、State Tracker、Task Oriented Dialogue |
| **Other?** | **Parsing、Coreference Resolution** | — |

**这 8 类任务，通常都能比较容易地想到该怎么搭一个神经网络来解。指代消解不在这 8 类里**，所以本讲要回答的问题是：**如果要用深度学习技术、端到端地训练模型，怎样解指代消解？**

老师补充了一点：每一个 NLP 任务都博大精深，各自积累了大量领域知识。这门课只聚焦深度学习，只讲有趣的、端到端训练出来的模型。如果想了解课程中提到的这些 NLP 任务的历史和背景知识，可以参考 Dan Jurafsky 与 James H. Martin 的教科书 *Speech and Language Processing* 第三版，网上可以直接下载，不用买。老师也笑说，课程内容和这本教科书“没有什么特别的关系”：课程介绍每个 NLP 任务时会用比较简单的方式，只专注讲每个任务的端到端方法是怎么做的。

![推荐参考书 Speech and Language Processing 第三版草稿页面](slides/slide_03.webp)

---

## 2. 用一个故事理解指代消解

老师用一个故事来解释什么是指代消解。故事来源标注在幻灯片右上角：https://youtu.be/X61d7PKHphI 。

![故事开头：鍾佳播与乐咖](slides/slide_04.webp)

故事里有一个人叫 **鍾佳播**，是一个“不向资本主义低头的有为青年”。有一天他遇到朋友 **乐咖**，乐咖骑着机车要去加班。鍾佳播问他要去做什么，乐咖说要去加班。鍾佳播举起拳头说，他从对话中听出了结构性的问题，这是资本主义的毒药，是美好经济自由谎言之下的……“我的手已经不是我的手，我的手是人民的法槌，是人民的正义，我的手不捶倒高墙，它不放下。”乐咖劝他不要这样，把老板打伤了还要陪老板去住院。鍾佳播说，今天你说不要也没有用，我说不要也没有用，他说不要也没有用，这是时代的洪流，是无产阶级起义的第一声号角，已经没有人可以阻止了。

![故事中的指代关系：他指向鍾佳播，两个它指向鍾佳播的拳头](slides/slide_05.webp)

关键句子是：

> 鍾佳播瞪著樂咖舉起**他**的拳頭說：「**它**今天不搥倒高牆，**它**不放下」

![故事文本：鍾佳播瞪著樂咖舉起他的拳頭說，它今天不搥倒高牆，它不放下](slides/slide_06.webp)

- 句子里的 **“他”** 指的是谁？虽然没有明确说，但我们知道举起拳头的人不是乐咖，而是 **鍾佳播**。
- 鍾佳播说“它今天不搥倒高牆，它不放下”，这里的 **“它”** 指的是什么？虽然没有明确说，但我们知道这个没有生命的“它”指的是 **鍾佳播的拳头**，不是鍾佳播本人，也不是乐咖。

**这种能告诉我们每一个代名词实际上指的是什么东西的任务，就叫做指代消解（Coreference Resolution）。**

---

## 3. 指代消解对问答的意义

指代消解为什么重要？老师用问答来说明。

假设有一篇文章讲了这个“人民的法槌”的故事，然后问：**“什么东西会搥倒高墙？”**

![问答问题：什么东西会搥倒高墙](slides/slide_07.webp)

如果是一个很差的、**只会看字面意思的 QA 模型**，它会从字面看到“它今天不搥倒高墙”，于是很笨地回答 **“它”**。这是一个很蠢的答案。

过去的 QA 模型没有那么强，所以在前端往往会先做一次指代消解，告诉模型每一个代名词实际上指的是什么。先做指代消解，就知道：

- 人字旁的“他”指的是 **鍾佳播**；
- 没有生命的“它”指的是 **鍾佳播的拳头**。

![指代消解结果：他指向鍾佳播，两个它指向鍾佳播的拳头](slides/slide_08.webp)

接下来可以把每一个代名词换成它实际指的东西：把人字旁的“他”换成鍾佳播，把没有生命的“它”换成鍾佳播的拳头，得到一篇很啰嗦的文章：

> 鍾佳播瞪著樂咖舉起**鍾佳播**的拳頭說：**鍾佳播的拳頭**今天不搥倒高牆，**鍾佳播的拳頭**不放下。

没有人会这样写文章，但对机器来说，写得这么仔细，QA 模型才“看得到”。再问“什么东西会搥倒高墙”，模型看到“鍾佳播的拳頭今天不搥倒高墙，鍾佳播的拳頭不放下”，就知道答案是 **鍾佳播的拳头**。

![代名词被替换后的文本，问题答案为鍾佳播的拳头](slides/slide_09.webp)

老师也指出：**指代消解在今天的 QA 里也许已经不是那么必要。** 今天 state-of-the-art 的 QA 模型都是端到端训练的，并没有专门做指代消解，直接给它一篇完整的文章再问问题，里面有代名词也不特别处理，反正会得到正确答案。但指代消解本身仍然是一个非常重要的问题。

---

## 4. Winograd Schema Challenge

甚至有一个比赛叫 **Winograd Schema Challenge**，它希望取代图灵测试。

图灵测试是让机器和人讲话，让人觉得它是一个人。已经有不少系统宣称通过了图灵测试，但如果有人说某个机器真的和人的智力一样，大家不会相信。原因是图灵测试里有太多方法可以狡猾地欺骗人类，有太多话术可以让一个不聪明的机器伪装成聪明的机器，让人觉得它是真人、聊起来很开心。

**Winograd Schema Challenge 要求机器直接面对挑战，不要藏起来，不要用各种话术欺骗人类。**

“Winograd” 指的是计算机科学家 **Terry Winograd**。老师顺带讲了一个小故事：他去参访多伦多大学，图书馆里放了一个骷髅。他问为什么图书馆要放骷髅，是不是隐喻生命苦短、要拼命求取知识？对方回答：没有啊，因为那天是万圣节。

![Winograd Schema Challenge：奖杯与行李箱的两个几乎相同的句子](slides/slide_10.webp)

这个挑战本质上是一个 **QA 问题**：

1. **The trophy would not fit in the brown suitcase because it was too big. What was too big?**
   - 答案：**Trophy（奖杯）**。奖杯放不进行李箱，因为它太大了。什么东西太大？是奖杯太大。
2. **The trophy would not fit in the brown suitcase because it was too small. What was too small?**
   - 答案：**Suitcase（行李箱）**。因为它太小了。什么东西太小？是行李箱太小。

对人来说，这两个问题一看就知道答案；**对机器来说并不容易**。这显然是一个指代消解问题：要知道 “it” 指的是奖杯还是行李箱。

**要把指代消解做好并不容易，机器甚至需要对物理世界、对世界知识有一定程度的理解，才可能得到正确答案。** 两个句子只差一个词（big / small），“it” 的指向就完全不同，靠字面匹配无法区分。

---

## 5. 正式定义：mention、corefer、singleton、antecedent、anaphor

更正式地说，当我们说一段话、讲一个故事时，其实是在试图**在对方心里建构一个场景**。句子里会有一些文字片段，指向这个场景里的 **entity（实体）**。

例如听到“鍾佳播瞪著樂咖舉起他的拳頭”，你会知道场景里有一个叫鍾佳播的人、一个叫乐咖的人，以及他们之间发生的事情。

![术语示意：mention、antecedent、anaphor、corefer、singleton](slides/slide_11.webp)

- **Mention（指称 / 提及）**：句子里每一个指向“我想在你心里建构的场景中的某个东西”的文字片段。例如“鍾佳播”是一个 mention，“樂咖”是一个 mention，“他”是一个 mention，“他的拳頭”也是一个 mention。
- **Corefer（共指）**：如果两个 mention 表面文字不一样，但在故事里指向**同一个 entity**，这种现象叫做 corefer。**把有共指关系的 mention 找出来，就叫做 coreference resolution。**
- 老师强调：指代消解**不只是把代名词和其他名词串起来**。把代名词和名词串起来只是比较容易理解的讲法。更正式的讲法是：**先把句子里的 mention 都找出来，再找出哪些 mention 指的是同一个东西、哪些 mention 有共指关系。**
- **Singleton（单例）**：有些 mention 在整个句子里只出现一次，例如“樂咖”只出现一次，这种 mention 叫做 singleton。
- **Antecedent（先行词）**：如果两个 mention 有共指关系，**比较先出现**的那个叫 antecedent，中文通常翻译成“先行词”。
- **Anaphor（照应语）**：**比较后出现**的那个 mention 叫 anaphor。老师说他不知道这个词的中文怎么翻译。

---

## 6. 任务定义：标出 mention，再把 mention 分成 cluster

什么东西算 mention、什么不算，讲起来相当复杂，老师说今天不打算展开，只定义指代消解任务到底要做什么。

**指代消解要做两件事情：**

1. **把所有的 mention 都标注出来。** 很多时候其实不需要标注 singleton。例如要标出“鍾佳播”、“他”、“他的拳頭”，以及引号里两个没有生命的“它”，但不一定要标出“樂咖”。
2. **把 mention 分组（group）成 cluster。同一个 cluster 里的 mention，代表它们指向同一个 entity，彼此有共指关系。**

![任务定义：Cluster 1 为鍾佳播与他，Cluster 2 为他的拳头与两个它](slides/slide_12.webp)

例子中的标注结果：

- **Cluster 1：{ 鍾佳播 , 他 }** —— 都指鍾佳播这个人。
- **Cluster 2：{ 他的拳頭 , 它 , 它 }** —— 都指鍾佳播的拳头，也就是“人民的法槌”。

幻灯片上的两点：

- All the mentions are labeled（sometimes singletons are ignored）. **所有 mention 都被标注（有时会忽略 singleton）。**
- The mentions are grouped into clusters. **mention 被分成若干 cluster。**

关于 mention 定义的模糊性：有人可能会问，“高牆”算不算一个 mention？这不好说。mention 的定义有时比较模糊，“高牆”到底算不算一个 entity，还是只是某种隐喻，并不清楚。不过指代消解通常是**监督学习**任务，会有一个语料库，由标注者决定哪些 mention 应该被标出来，画底线标好。

**mention 之间可以有嵌套（包含）关系。** 例如“他的拳頭”是一个 mention，而其中的“他”又是另一个 mention。这一点后面会直接影响模型设计。

从机器学习的角度看：**输入是一个句子，也就是一串 token；模型要把被标注为 mention 的 token 序列找出来，而且这些序列之间可能有重叠；然后再判断哪些序列属于同一群。** 哪些 token 序列属于同一群，训练数据里也有标注。

这类问题不太好想：它可能不是前面讲的 8 大类 NLP 任务中的任何一类，也不知道该怎么用 Seq2Seq 模型。这正是老师把它单独拿出来讲的原因：看怎样用深度学习、端到端地让模型既输出 mention，又输出哪些 mention 属于同一个 cluster。**即使对指代消解本身没兴趣，以后在其他场合、甚至不是 NLP 的任务里遇到类似问题，也可以知道怎样套一个模型去训练。**

---

## 7. 课堂问答

第一段课在这里告一段落，老师回答了同学的问题。

**问题 1：如果是复数，那该怎么标注？cluster 会不会有重叠？**

老师的回答：**cluster 不会重叠。复数算是一个新的 entity。** 如果再加一个句子“他们就去打了老板”，“他们”指的是鍾佳播和乐咖，那么这算是**第三个 cluster**。**复数指的是一个新的实体，单独成一个 cluster。**

**问题 2：前面说“不只是代名词”，是不是说有时候 anaphor 可以是普通名词，但一样起 anaphor 的作用？另外，把 mention 标出来，和 NER 好像有点像？**

老师的回答：

- **对，anaphor 可以是普通名词。** 假设句子换成“人民的法槌今天不搥倒高墙，它不放下”，那么“人民的法槌”就共指到“鍾佳播的拳頭”。“人民的法槌”可以是 anaphor。
- 和 NER **像，也不像**。像的地方是：也许你会觉得把这些东西标出来，把 NER 标出来就可以了。但不要忘了，**mention 之间可以有嵌套关系**。一般的 NER 没有办法标注这种嵌套：通常是对每个 token 判断它是否在某个命名实体里面。要处理“一个 mention 包含在另一个 mention 里面”的情况，需要别的方法。老师说这个之后再讲（也就是下一节的 span 级二分类）。

---

## 8. 两阶段框架：Mention Detection 与 Mention Pair Detection

回到任务本身。指代消解要解的任务是：

1. 给定一个句子，**把句子里所有的 mention 都标注出来**。例子里，“鍾佳播”、“他”、“他的拳頭”，以及引号里两个“它”，都是 mention。
2. 标出 mention 之后，**自动决定哪些 mention 指的是同一个东西**。有共指关系的 mention，也就是指向现实中同一个 entity 的 mention，放进同一个 cluster。

所以这个任务可以分成两个步骤：

- **第一步：侦测哪里有 mention（Mention Detection）。**
- **第二步：决定哪些 mention 应该放在同一个 cluster 里（Mention Pair Detection）。**

### 8.1 Step 1：Mention Detection

要把句子里的 mention 找出来，需要一个 **binary classifier（二分类器）**：

- **输入**：一个 **span**，也就是一串连续的 token。
- **输出**：这一串 token **是不是一个 mention**。这是一个 yes/no 问题，也就是二分类问题。

![Mention Detection：二分类器判断一个 span 是否为 mention，并对比真正的 mention 与其他 span](slides/slide_13.webp)

**Mention detection 和分词、slot filling 这类任务不太一样，它更复杂。** 不能只训练一个普通的二分类器，每次吃一个 token，判断这个 token 是否在某个 mention 里面。**分类器必须一次吃进整个 span，根据整个 span 决定它是不是一个 mention。**

原因是：**mention 之间可能有嵌套、互相包含的关系。** 例子里“他的拳頭”是一个 mention，而“他的拳頭”里面的“他”也是一个 mention。如果只判断单个 token 是否属于某个 mention，就无法同时表达“他的拳頭是一个 mention”和“他也是一个 mention”。所以分类器要一次看一个 span，决定整个 span 是不是 mention。

有了这样一个二分类器之后，怎么用它做 mention detection？

- 假设 token 序列长度为 $N$。
- 把二分类器跑 $\dfrac{N(N-1)}{2}$ 次，把这个序列里**所有可能的 span** 都跑一遍，判断每个 span 是不是 mention。

为什么是 $\dfrac{N(N-1)}{2}$？老师说这是小学数学：从 $N$ 个 token 里做组合 $C_N^2$，取出两个位置，其中一个当作 span 的开头，另一个当作 span 的结尾（这里把单个 token 也算作 span，所以更准确地说是枚举所有起点和终点的组合，数量级为 $N^2/2$）。

幻灯片对比了：

- 真正的 mention：鍾佳播、樂咖、他、他的拳頭；
- 其他不是 mention 的 span：鍾、鍾佳、……、播瞪著樂、……、咖舉起他的、……

**训练数据怎么来？** 训练数据里通常已经标好了哪些子序列是 mention：

- 被标注为 mention 的 span 是 **positive example**，二分类器要对它们输出“是 mention”；
- 没有被标注为 mention 的 span 是 **negative example**，二分类器要对它们输出“不是 mention”。

有了训练数据，训练下去就结束了。这就是 mention detection。

### 8.2 Step 2：Mention Pair Detection

第二步要知道哪些 mention 应该放在同一个 cluster 里。做法同样是训练一个二分类器，但这个二分类器**吃两个东西**（第一步的二分类器只吃一个 span）：

- **输入**：两个 mention。
- **输出**：这两个 mention 应不应该在同一个 cluster 里，也就是它们有没有共指关系、是不是指向现实中的同一个东西。

![Mention Pair Detection 的正例：鍾佳播与他、他的拳头与它，分类器输出 Yes](slides/slide_14.webp)

正例：

- 把“鍾佳播”和人字旁的“他”丢进去，分类器要输出 **Yes**，因为读完句子后知道二者有共指关系，指的是同一个人。
- 把“他的拳頭”和没有生命的“它”丢进去，分类器也要输出 **Yes**，因为“它”和“他的拳頭”指的是同一个东西，都是正义的法槌。

![Mention Pair Detection 的负例：鍾佳播与樂咖、他与它，分类器输出 No；K 个 mention 需要跑 K(K-1)/2 次](slides/slide_15.webp)

负例：

- “樂咖”和“鍾佳播”不是同一个东西，所以输出 **No**。
- 人字旁的“他”和没有生命的“它”不是同一个东西，所以输出 **No**。

训练数据已经告诉你哪些 mention 属于同一个 cluster、哪些 mention 指向现实中的同一个东西，训练一个二分类器就可以了。

假设总共有 $K$ 个 mention。这 $K$ 个 mention 来自上一个阶段的 mention detection。接下来把这 $K$ 个 mention **两两**取出来，丢进二分类器，由它决定哪两个 mention 算共指。因此要跑

$$
\frac{K(K-1)}{2}
$$

次。做完这两个步骤，指代消解就结束了。

**但是，虽然这两个步骤都用深度学习来做，分成两个步骤还不能算真正的端到端（end-to-end）。**

---

## 9. 端到端：把两个二分类器合成一个

要真正端到端，就要**把两个二分类器的功能绑在一起，只需要一个二分类器**。

![端到端二分类器：只有两个输入都是 mention 且指向同一实体时才输出 yes](slides/slide_16.webp)

这个二分类器：

- **输入**：两个 span（两段 token 序列）。
- **输出**：yes 或 no。

**输出 yes 的条件是同时满足：**

1. **两个输入都是 mention**（Both inputs are mentions）；
2. **它们指向同一个 entity**（They refer to the same entity）。

只要其中一点不成立，就输出 no：

- 两个 span 中有一个不是 mention，输出 no；
- 两个 span 都是 mention，但不是同一个东西、没有共指关系，也输出 no。

也就是说，原来蓝色的分类器看一个 span、判断它是不是 mention；绿色的分类器看两个 mention、判断它们是否共指。现在用一个黄色的分类器取代两者：给它两个 span，它同时判断这两个 span 是不是 mention，以及如果都是 mention，它们是否指向同一个东西。**这就是 end-to-end。**

### 9.1 计算复杂度

用这个二分类器做指代消解，总共要跑几次？

- 序列有 $N$ 个 token，可能的 span 共有 $\dfrac{N(N-1)}{2}$ 个。把这个数量记为 $K$，**这个 $K$ 会很大**。
- 再从这 $K$ 个 span 里每次取两个，丢进二分类器，所以要跑 $\dfrac{K(K-1)}{2}$ 次。

由于 $K \approx N^2/2$，

$$
\frac{K(K-1)}{2} = O(K^2) = O(N^4)
$$

**推理时的复杂度大约是 $N^4$。** 老师评价：这是一个很大、但又不是超级大的数字。$N^4$ 很大，但它不是指数级，所以不是不能算，勉强可以算，只是挺大。后面会讲怎样用一些实际做法让时间复杂度不要那么大。

注意这里端到端框架里的 $K$ 指的是**所有可能的 span 数**，而两阶段框架里的 $K$ 指的是**检测出来的 mention 数**。幻灯片上写的是 “N tokens, N(N-1)/2 spans = K, Run K(K-1)/2 times”。

### 9.2 训练：二分类

![端到端训练示例：鍾佳播与举起他的拳输出 No，他的拳头与它输出 Yes](slides/slide_17.webp)

怎么训练这个二分类器？给它两个 span，告诉它这两个 span 应该输出 yes 还是 no：

- “鍾佳播”是一个 mention，但“舉起他的拳”不是一个 mention。把“鍾佳播”和“舉起他的拳”给端到端二分类器看，告诉它这时要输出 **No**。
- 把“他的拳頭”和没有生命的“它”都丢给端到端二分类器，它要输出 **Yes**。

这就是一个二元分类问题，训练下去就结束了。

老师说明，这里**省略了一个东西：mention ranking model（mention 排序模型）**。如果真的要把指代消解做好，不能单纯把它当成二分类问题，可能需要把它当成**排序（ranking）问题**来看。但本讲的重点不是做出最好的指代消解模型，而是看深度学习怎样解这种乍看不知道怎么解的问题，所以不特别讲 mention ranking model。有兴趣可以自己读 *Speech and Language Processing* 第 22.4 节。幻灯片原文：

> Ignore Mention Ranking Model here. Please refer to chapter 22.4 of “Speech and language processing” (3rd)

---

## 10. 端到端模型的结构

接下来看这个二分类器实际上长什么样。

![端到端模型结构：预训练模型、Span Feature Extraction、Mention 分数、Mention Pair 分数与求和整合](slides/slide_18.webp)

数据流自下而上：

1. **预训练模型（Pre-trained Model：ELMo、BERT …）**
   给定一段 token 序列 $w_1, w_2, \ldots$，起手式是先把它丢给 BERT，或者 ELMo 等模型，让**每个 token 变成一个 embedding**。**每个 embedding 都是看了整个 token 序列之后才产生的**，因此已经包含上下文信息。

2. **Span Feature Extraction（片段特征抽取）**
   分类器要吃两个 span。每个 span 都通过一个 span feature extraction 模块，**把这个 span 里的多个 embedding 汇聚成一个 embedding**。
   不用担心这个 embedding 只看到这一小块范围、不知道整个句子的信息：前面的 ELMo 或 BERT 已经处理过了，产生 span 内 embedding 时已经看过整个句子。

3. **Mention 模块（蓝色）**
   mention detection 模块看**一个**向量，判断这个 span 是不是一个 mention，输出一个分数。左边的 span 得到分数 $s_i$，右边的 span 得到分数 $s_j$。

4. **Mention Pair 模块（绿色）**
   另一个模块看**两个** span 的表示，输出一个分数 $s_{ij}$，表示二者是否共指。

5. **Integration（黄色）**
   把三个分数组合起来，得到最终的 **output score**。所谓组合，**简单来说就是相加（sum）**：

$$
\text{score}(i, j) = s_i + s_j + s_{ij}
$$

   也可以用更复杂的方法，例如再训练一个网络，用几个全连接层读入这三个分数，但文献上通常不常见这样做。**常见做法就是把三个分数直接加起来，作为分类器的最终输出。**

训练目标：

- 如果两个 token 子序列**都是 mention，而且有共指关系**，输出分数**越大越好**（对应 yes）；
- 如果其中有一个不是 mention，或者两个都是 mention 但**没有共指关系**，输出分数**越小越好**（对应 no）。

整个分类器端到端训练。

---

## 11. Span Representation（片段表示）

span feature extraction 在实作上可以有各种不同做法。指代消解里常见的一种做法如下。

![Span Representation：起点向量、终点向量与 attention 加权和拼接成 span 表示](slides/slide_19.webp)

假设一个 span 里有 4 个 embedding $x^1, x^2, x^3, x^4$：

1. **Start（起点）**：取出 span **开头**的 embedding $x^1$。
2. **End（终点）**：取出 span **结尾**的 embedding $x^4$。
3. **Attention（注意力加权和）**：把 span 里所有 embedding 做加权和。
   - 可以把 4 个 embedding 直接做平均，作为额外信息加进来；
   - **更好的方法是做 weighted sum（加权和）**，权重由另外训练的一个模块决定。
   - 这个 **attention 模块**看一个向量，输出一个标量，表示这个 embedding 有多重要。把 $x^1$ 到 $x^4$ 都丢进 attention 模块，得到 $\alpha_1$ 到 $\alpha_4$，再对 $x^1$ 到 $x^4$ 做加权和。这和一般的 attention 机制差不多。

把起点信息、终点信息、整个 span 内所有 embedding 的加权和这三个向量**串起来（concatenate）**，就是 span feature extraction 的输出：

$$
\hat{x}_i = \sum_{t=\text{START}(i)}^{\text{END}(i)} \alpha_t \, x_t
$$

$$
g_i = \left[\, x_{\text{START}(i)} \;;\; x_{\text{END}(i)} \;;\; \hat{x}_i \,\right]
$$

其中 $\alpha_t$ 是 attention 权重，在 span 内归一化后和为 1。

**为什么 attention 可能是重要的？** 因为一个 mention 里往往不是每个 token 都重要。例如一个 mention 叫 **“湖邊小屋”**。我们可能比较不在意这个小屋是不是在湖边，真正在意的是它的性质是一个**小屋**。之后看到其他和房屋有关的 mention，就可以推测它们指的是前面提过的湖邊小屋。用 attention，机器可以比较关注“小屋”的信息，比较不关注“湖邊”的特征。幻灯片上把“小屋”标为 **critical**。

---

## 12. 实际实现：如何把 $N^4$ 的计算量降下来

如果真的用这种端到端方法做指代消解，运算量是一个不大不小的问题：它是句子长度（token 序列长度）$N$ 的 **4 次方**。有没有办法让它变小？实作上通常怎么减少运算量？

### 12.1 先用 mention 分数筛掉大部分 span

![实际实现：先跑 mention detector 给每个 span 打分，只保留分数最高的 K 个 mention，并可用长度限制降低计算量](slides/slide_20.webp)

训练整个端到端模型时是端到端训练的。但在**推理**时，为了减少运算量，可以把 mention detection 的部分先拿出来，先做第一次过滤：

1. 先跑 mention detector $\dfrac{N(N-1)}{2}$ 次，给每个 span 打分（分数 $s_i$）。
2. **只选出分数最高的 $K$ 个 mention。**
3. 再去判断这些 mention 两两之间是否属于同一个 cluster。

**如果 $K \ll N$，就可以大幅减少运算量。** 幻灯片写的是：

> Run mention detector N(N-1)/2 times to score each span. Only select the K mentions with the highest scores. K<<N. Can be reduced by length constraint.

### 12.2 限制 mention 的长度

另一个非常有用、常用的减少运算量的方法是**限制 mention 的长度**。

- 如果 mention 长度没有限制，做 mention detection 要跑 $\dfrac{N(N-1)}{2}$ 次，复杂度是 $O(N^2)$，这也可能很花时间。
- 假设限制 mention 长度**最多不能超过 10 个 token**，复杂度就不再是 $N^2$，而是 $10 \times N$，也就是与 $N$ 成线性。

一般地，若 mention 最大长度为 $L$，mention detection 的次数约为

$$
L \times N
$$

**通过限制 mention 可能的长度，可以把 mention detector 的运算量从 $N^2$ 降到 $N$ 乘以 mention 的最大长度。**

### 12.3 完整模型只在保留下来的 mention 之间运行

![实际实现：完整模型只运行 K(K-1)/2 次](slides/slide_21.webp)

过滤之后，假设已经决定有 $K$ 个 mention 是真正要考虑的。接下来**完整模型只需要跑 $\dfrac{K(K-1)}{2}$ 次**。第一阶段已经把绝对不可能的 span 过滤掉，只保留比较有可能的 span，再跑完整模型，判断这两个 span 是否有共指关系。

幻灯片：**The whole model is run only K(K-1)/2 times. K<<N.**

---

## 13. 文献结果与案例分析

![文献结果：四个指代消解案例，括号表示 mention，颜色深浅表示 attention 权重](slides/slide_22.webp)

幻灯片标题为 Results，列出三代做法：

- **GLoVe+LSTM** [Lee, et al., EMNLP’17]
- **ELMo** [Lee, et al., NAACL’18]
- **BERT** [Joshi, et al., EMNLP’19]

各种抽取 embedding 的方法都有人做过。**最早在还没有 BERT、还没有 ELMo 的时代，指代消解就已经可以端到端地做，用的是 LSTM。** 后来有人用了 ELMo，再后来也有人用了 BERT。图来自 https://arxiv.org/pdf/1707.07045.pdf 。

图中的约定：

- **小括号**代表一个 mention；
- 括号内文字的**颜色深浅**代表做 span representation 时的 **attention 权重**，**颜色越深，attention 权重越大**。

### 13.1 案例 1：火灾（正确）

> (A **fire** in a Bangladeshi garment factory) has left at least 37 people dead and 100 hospitalized. Most of the deceased were killed in the crush as workers tried to flee (**the blaze**) in the four-story building.

机器读完后知道 “a fire in a Bangladeshi garment factory” 是一个 mention，“the blaze” 是一个 mention，而且二者有共指关系，指的是**同一场火灾**。在 “a fire in a Bangladeshi garment factory” 里最重要的词是 **fire**，在 “the blaze” 里最重要的词是 **blaze**。

同一段的另一行：

> A fire in (a Bangladeshi garment **factory**) has left at least 37 people dead and 100 hospitalized. Most of the deceased were killed in the crush as workers tried to flee the blaze in (**the four-story building**).

这个 mention 里还有一个更小的 mention：**factory**。模型知道 **factory** 和 **the four-story building**（四层楼的建筑物）指的是同一个东西。在 “a Bangladeshi garment factory” 里 **factory** 是最关键的词，在 “the four-story building” 里 **building** 是最关键的词。

### 13.2 案例 2：意大利中部地区（正确）

> We are looking for (a **region** of central Italy bordering the Adriatic Sea). (**The area**) is mostly mountainous and includes Mt. Corno, the highest peak of the Apennines. (**It**) also includes a lot of sheep, good clean-living, healthy sheep, and an Italian entrepreneur has an idea about how to make a little money of them.

模型知道 “a region of central Italy bordering the Adriatic Sea”、“the area” 和代名词 “It” 指的是**同一个东西**。

### 13.3 案例 3：空服员与飞行员（错误）

> (**The flight attendants**) have until 6:00 today to ratify labor concessions. (**The pilots’**) union and ground crew did so yesterday.

机器认为 “the flight attendants” 和 “the pilots’” 指的是同一个东西，**但其实不是**。虽然空服员和飞行员有关系，但他们**不是同一群人**。老师转述论文作者的评论：这是 **embedding 的问题**。不过这是用 GloVe + LSTM 的论文做出来的结果，老师说不知道换成 BERT 之后结果会不会好一些。

### 13.4 案例 4：查理王子的两位妻子（错误，需要世界知识）

> (**Prince Charles and his new wife Camilla**) have jumped across the pond and are touring the United States … (**Charles and Diana**) visited a JC Penney’s on the prince’s last official US tour. Twenty years later here’s the prince with his new wife.

这是一个很难的问题，老师觉得机器答错情有可原。

- 机器认为 “Prince Charles and his new wife Camilla” 是一个 mention，这没问题。
- 但它认为 “Prince Charles and his new wife Camilla” 和 “Charles and Diana” 是**同一群人**。机器读完整篇文章，可能觉得这里都有 Charles，Diana 和 Camilla 都是女性的名字，也许 Diana 就是 Camilla 的别名，所以认为这两个 mention 有共指关系。
- **实际上不是。Camilla 和 Diana 不是同一个人，是不同的人。**

**这个例子说明：要真正把指代消解做好，需要对世界有更深的理解，需要 background knowledge、world knowledge 和 common sense。这可能不是单纯读这一篇文章就能解决的问题。**

---

## 14. 更端到端的想法：用 Seq2Seq 做句子改写

老师认为，刚才讲的指代消解模型还不够端到端。有一个他觉得可能更端到端的想法，来自 ACL 2019 的论文 [Su, et al., ACL’19]。

![Seq2Seq 句子改写：把对话中的代名词和省略补全后再交给 Seq2Seq](slides/slide_23.webp)

这篇论文的主轴并不是专门解指代消解，而是解决**对话模型不容易考虑整个对话历史**的问题。

**Context 1：**

| | 内容 |
|---|---|
| Utterance 1 | Human: 梅西有多高？ / How tall is Messi? |
| Utterance 2 | ChatBot: 官方说法他的身高是5英尺7英寸。 / Officially he is 5ft 7 inches. |
| Utterance 3 | Human: 他和C罗谁是最好的球员？ / Who is the best, he or C.Ronaldo? |
| **Utterance 3′** | Human: 梅**西**和C罗谁是最好的球员？ / Who is the best, **Messi** or C.Ronaldo? |

如果聊天机器人是一个 Seq2Seq，但只看用户当前输入的句子来决定输出什么，它就不太可能答对，因为它不知道“他和C罗谁是最好的球员”里的“他”指的是谁。

这篇论文希望用类似指代消解的方法，让另一个模型读完整段对话记录，知道这里的“他”指的是梅西，**把“他”直接换成“梅西”**，把原句改写成“梅西和C罗谁是最好的球员”。这样聊天机器人回答时比较可能得到正确答案。

**Context 2：**

| | 内容 |
|---|---|
| Utterance 1 | Human: 你最喜欢什么电影？ / What movie do you like most? |
| Utterance 2 | ChatBot: 泰坦尼克。 / Titanic. |
| Utterance 3 | Human: 为什么呢？ / Why? |
| **Utterance 3′** | Human: 为什么**最喜欢泰坦尼克**？ / Why do you like **Titanic** most? |

这篇论文不只关注指代消解，而是想更一般地解决对话无法考虑历史信息的问题，所以还处理了另一种情况。如果机器不看上下文，用户问“为什么呢”，机器会不知道要回什么。可以把“为什么呢”根据上下文改写成“为什么最喜欢泰坦尼克呢”。**这不一定是标准的指代消解问题，而是一个更大的问题。** 改写后再丢给机器，机器比较可能得到正确答案。

**怎么做到改写？暴力收集数据。** 先告诉模型看到这个句子就要改成那样，找很多标注人员把这些成对的资料收集好，然后训练一个 **Seq2Seq 模型**：把对话读进去，输出修改后的句子，例如把代名词换成梅西的句子。

**从指代消解的角度看，这也许可以看作指代消解的一种新方法。** 做指代消解的目的，是让接下来的下游 NLP 任务更容易做：把代名词换成它真正指向的名词，下游系统（例如 QA）就比较不会犯错。前面的讲法需要搭一个很复杂的模型，去侦测哪些 mention 属于同一个 cluster。**如果目的就是把所有代名词换成某个名词，可以做得更简单：**

1. 标注一组训练数据：把代名词通通换成它正确指向的名词；
2. 训练一个 Seq2Seq：**输入**是含有代名词的句子，**输出**是把代名词换成目标名词后的句子。

老师评价：**这是一个很简单的、真正端到端、暴力解指代消解的方法。**

---

## 15. 进阶话题：全局信息与无监督指代消解

指代消解还有很多进阶问题，本讲没有全部覆盖。

![进阶话题：cluster 层级的全局信息矛盾，以及用预训练模型填空做无监督指代消解](slides/slide_24.webp)

### 15.1 Global Information（全局信息）

前面做的其实**不是真正的 clustering**，而是把 mention 两两拿出来，判断这两个 mention 是不是同一个东西；只要指同一个东西，就把它们放到同一个 cluster 里。

这样可能出问题。假设句子里已经确定有三个 mention：**Mr. Lee**、**Lee**、**she**。

- 模型看 **Mr. Lee** 和 **Lee**，觉得它们是同一个东西；
- 模型看 **Lee** 和 **she**，觉得它们是同一个东西；
- 但如果把三个 mention 都放进同一个 cluster，就会发现一定有问题：**Mr. Lee 已经告诉我们 Lee 指的是一个男性，而 she 是女性**，三者没办法放在同一个 cluster 里。

幻灯片：

> Cluster: {Mr. Lee, Lee, she}　Contradiction!

**所以需要在 cluster 的层级上判断指代消解的结果对不对。** 已经有一些文献考虑 cluster 层级的信息：[Lee, et al., NAACL’18]、[Kantor, et al., ACL’19]。

### 15.2 Unsupervised（无监督指代消解）

到目前为止讲的指代消解都是**监督**的：要有人先标好资料，标好哪些是 mention、哪些 mention 应该放在一起。有没有可能做**无监督**的指代消解？老师觉得好像也不是不可能。

EMNLP 2019 的论文 [Kocijan, et al., EMNLP’19] 提出了一个想法：**把代名词直接盖住，用预训练模型（例如 BERT）决定被盖住的部分应该是什么词。**

例句：

> Gina arrives and she is furious with Denise for not protecting Jody from Kingsley, as **he** was meant to be the parent.

“he” 指的是 Kingsley、Jody、Denise 还是 Gina？不知道，需要做指代消解来决定。

无监督的做法：

1. 把 **he** 换成 **MASK**，丢给 BERT。BERT 最擅长的事情，就是把被 mask 的词补回去。
2. 看 BERT 补进去哪一个人名：如果补进去 Denise，就说 he 是 Denise；如果补进去别的人名，就说 he 指的是那个人。
3. 可能会补回 he 本身。那就**要求模型不准补代名词**，在所有**不是代名词**的词里，看哪个词的概率最高、哪个词最正确。这样也许就能做到指代消解。

**未解问题：** he 只是一个 token，丢进 BERT 后它也只会补一个 token。**如果要指向的东西是两个 token，怎么办？** 老师说这算是一个未解的问题，还有待研究。

---

## 16. 核心直觉与工程经验

1. **指代消解是“找片段 + 分组”，不是普通的序列标注。** 输入是一串 token，输出既要找出 mention 对应的 token 序列（序列之间可以重叠、嵌套），又要判断哪些序列属于同一群。它落在 NLP 八大类之外，所以不能直接套用 token 级分类或 Seq2Seq。

2. **mention 可以嵌套，所以检测单位必须是 span，不能是 token。** “他的拳頭”和其中的“他”同时是 mention。逐 token 判断“是否属于某个 mention”无法表达这种包含关系，这也是它和一般 NER 的关键差别。做法是枚举 span，对每个 span 做二分类。

3. **两阶段可以做，但不是端到端。** 先 mention detection，再 mention pair detection，两个分类器分开训练。端到端的做法是合成一个分类器：输入两个 span，只有“两者都是 mention 且指向同一实体”时才输出 yes。

4. **端到端分数 = 两个 mention 分数 + 一个 pair 分数。** 结构上是预训练模型给出上下文相关的 token embedding，span feature extraction 把 span 压成一个向量，mention 模块各打一个分，mention pair 模块打一个分，三者相加。相加是文献中的常见做法；更复杂的整合并非必要。

5. **span 表示用“起点 + 终点 + attention 加权和”。** 起点和终点保留边界信息，attention 让模型聚焦 mention 里真正关键的词，例如“湖邊小屋”里的“小屋”、“a fire in a factory”里的“fire”。直接平均也可以，但加权更好。

6. **朴素端到端推理是 $O(N^4)$，工程上必须剪枝。** 所有 span 数约为 $N^2/2$，两两配对约为其平方。实作上先用 mention 分数只保留最高的 $K$ 个候选（$K \ll N$），并限制 mention 最大长度 $L$，使检测次数从 $O(N^2)$ 降到约 $L N$，完整模型只跑 $K(K-1)/2$ 次。**训练可以端到端，推理时仍然可以先过滤。**

7. **真正做好指代消解，二分类不够，还要考虑排序；两两判断也不够，还要看 cluster 全局一致性。** 本讲为了讲清楚“深度学习怎么解这类问题”，把模型简化成二分类，并明确省略 mention ranking。Mr. Lee / Lee / she 的例子说明，成对判断都对，合在一起仍可能性别矛盾，需要 cluster 层级的全局信息。

8. **错误往往来自缺少世界知识。** 空服员和飞行员相关但不是同一群人；Camilla 和 Diana 都是查理王子的妻子，但不是同一个人。只读当前文章、只靠 embedding 相似度，解决不了这类问题。Winograd Schema 同样依赖常识：只改 big / small，it 的指向就变了。

9. **如果下游只需要“把代名词换成名词”，可以直接用 Seq2Seq 改写。** 收集“原句 → 代名词已替换的句子”的成对数据，训练 Seq2Seq。这比先检测 mention 再聚类更简单，也更端到端，并且能顺带处理“为什么呢 → 为什么最喜欢泰坦尼克”这类省略补全。

10. **没有标注时，可以用 BERT 的填空能力做无监督指代。** 把代名词 mask 掉，看模型在非代名词中最倾向填哪个人名。限制是 BERT 一次只填一个 token，多 token 的指称对象仍是问题。

11. **复数指称是新的实体。** “他们”指鍾佳播和乐咖时，单独成为一个 cluster，不和原来的 cluster 重叠。

12. **标注上可以忽略 singleton。** 只出现一次、不与其他 mention 共指的 mention，有时不需要标出来。

---

## 17. 参考文献

![参考文献页](slides/slide_25.webp)

- [Lee, et al., EMNLP’17] Kenton Lee, Luheng He, Mike Lewis, Luke Zettlemoyer, *End-to-end Neural Coreference Resolution*, EMNLP, 2017
- [Su, et al., ACL’19] Hui Su, Xiaoyu Shen, Rongzhi Zhang, Fei Sun, Pengwei Hu, Cheng Niu, Jie Zhou, *Improving Multi-turn Dialogue Modelling with Utterance ReWriter*, ACL, 2019
- [Wu, et al., ACL’20] Wei Wu, Fei Wang, Arianna Yuan, Fei Wu, Jiwei Li, *Coreference Resolution as Query-based Span Prediction*, ACL, 2020
- [Lee, et al., NAACL’18] Kenton Lee, Luheng He, and Luke Zettlemoyer, *Higher-order coreference resolution with coarse-to-fine inference*, NAACL, 2018
- [Joshi, et al., EMNLP’19] Mandar Joshi, Omer Levy, Luke Zettlemoyer, Daniel Weld, *BERT for Coreference Resolution: Baselines and Analysis*, EMNLP, 2019
- [Kantor, et al., ACL’19] Ben Kantor, Amir Globerson, *Coreference Resolution with Entity Equalization*, ACL, 2019
- [Kocijan, et al., EMNLP’19] Vid Kocijan, Oana-Maria Camburu, Ana-Maria Cretu, Yordan Yordanov, Phil Blunsom, Thomas Lukasiewicz, *WikiCREM: A Large Unsupervised Corpus for Coreference Resolution*, EMNLP, 2019

说明：[Wu, et al., ACL’20] 出现在参考文献页上，课堂讲解中没有展开这篇论文的方法。

---

## 18. 公式与数字核对 / 口播勘误

| 项目 | 幻灯片 / 正确写法 | 说明 |
|---|---|---|
| 可能的 span 数 | $N(N-1)/2$ | 长度为 $N$ 的序列中枚举 span。老师口播说“从 $N$ 个 token 里取两个”，用来说明组合数的来源。 |
| 两两配对次数 | $K(K-1)/2$ | 两阶段中 $K$ 是检测出的 mention 数；端到端幻灯片中 $K = N(N-1)/2$，是所有可能 span 数。 |
| 端到端推理复杂度 | 约 $N^4$ | 因为 $K \sim N^2/2$，配对次数 $\sim K^2 \sim N^4$。不是指数级。 |
| 长度限制后的检测次数 | 约 $10 \times N$，一般为 $L \times N$ | 老师举例 mention 最长 10 个 token，从 $N^2$ 降到 $10N$。 |
| 过滤条件 | $K \ll N$ | 只保留 mention 分数最高的 $K$ 个 span 后，完整模型跑 $K(K-1)/2$ 次。 |
| 最终分数 | $s_i + s_{ij} + s_j$，Integration 旁标注 sum | 三个分数直接相加是常见做法。 |
| span 表示 | Start、End、Attention 三部分拼接 | 注意力是对 span 内 embedding 的加权和。 |
| 故事人名 | 鍾佳播、樂咖 | 语音识别常误成“钟家波”“钟嘉波”“乐卡”等，笔记按幻灯片用字。 |
| 故事句子 | 「它今天不搥倒高牆，它不放下」 | 部分框架页写成“錘倒”，以故事页“搥倒”为准。 |
| Winograd 例句 | too big → Trophy；too small → Suitcase | 与幻灯片一致。 |
| 教科书章节 | chapter 22.4 of *Speech and Language Processing* (3rd) | mention ranking model 的出处。 |
| 无监督例句人名 | 幻灯片：Denise、Jody、Kingsley、Gina | 口播识别有偏差，笔记按幻灯片。 |
| 结果图案例 | blaze、four-story building、region / area / It、flight attendants / pilots、Camilla / Diana | 按 Results 页原文核对。 |
| 复数指称 | 单独成为第三个 cluster，cluster 不重叠 | 课堂问答。 |

口播中的识别误差不影响上述幻灯片文字与数字；笔记中的专有名词、公式和例子均以课堂幻灯片为准。
