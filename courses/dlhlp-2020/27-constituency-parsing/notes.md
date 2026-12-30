# [DLHLP 2020] 第 27 讲：Deep Learning for Constituency Parsing（深度学习与成分句法分析）完整学习笔记

> **课程信息**：国立台湾大学 李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》
> **讲授者**：李宏毅
> **视频链接**：[https://www.youtube.com/watch?v=pHQ2lcDgoFs](https://www.youtube.com/watch?v=pHQ2lcDgoFs)
> **视频时长**：38 分 35 秒
> **核心主题**：**成分句法分析（Constituency Parsing）** 要找出句子里所有能构成「单位」的连续片段（constituent），并给每个 constituent 一个标签，最终组成一棵句法树。本课只讨论二叉树情形，并介绍两大类深度学习解法：**Chart-based（基于图表 / span 的方法）**：用一个分类器判断每个 span 是否为 constituent 及其标签，推理时**穷举所有合法树、用分类器打分、取最高分**，长句靠 **CKY 动态规划**；**Transition-based（基于转移的方法）**：用 **Stack、Buffer** 和 **CREATE(X)、SHIFT、REDUCE** 三种动作逐步构造树，动作由 **RNN Grammar** 预测，训练是普通的监督分类，**不需要强化学习**；以及与之几乎等价的 **Seq2Seq「Grammar as a Foreign Language」**：把树线性化成括号序列，让 Seq2Seq 直接生成。最后点到**无监督句法分析**是可行的。

![Constituency Parsing 课程封面](slides/slide_01.webp)

---

## 目录

1. [为什么单独讲 Parsing：它在 NLP 任务版图中的位置](#1-为什么单独讲-parsing它在-nlp-任务版图中的位置)
2. [什么是 Constituency Parsing](#2-什么是-constituency-parsing)
   - [2.1 Constituent 就是「单位」](#21-constituent-就是单位)
   - [2.2 每个 constituent 都有标签](#22-每个-constituent-都有标签)
   - [2.3 由小到大组合，形成一棵树](#23-由小到大组合形成一棵树)
3. [Chart-based 方法](#3-chart-based-方法)
   - [3.1 名字的由来与基本思路](#31-名字的由来与基本思路)
   - [3.2 两个分类头：是否为 constituent，以及是什么标签](#32-两个分类头是否为-constituent以及是什么标签)
   - [3.3 正例与反例](#33-正例与反例)
   - [3.4 分类器结构：预训练模型 + Span Feature Extraction](#34-分类器结构预训练模型--span-feature-extraction)
   - [3.5 直接逐 span 判断的致命问题：矛盾](#35-直接逐-span-判断的致命问题矛盾)
   - [3.6 推理：穷举合法树，用分类器打分](#36-推理穷举合法树用分类器打分)
   - [3.7 长句怎么办：CKY 动态规划](#37-长句怎么办cky-动态规划)
   - [3.8 训练不能只做二元分类：训练与推理要匹配](#38-训练不能只做二元分类训练与推理要匹配)
4. [Transition-based 方法](#4-transition-based-方法)
   - [4.1 Stack、Buffer 与三种动作](#41-stackbuffer-与三种动作)
   - [4.2 完整例子：deep learning is very powerful](#42-完整例子deep-learning-is-very-powerful)
   - [4.3 课堂插曲：Transition-based 与 RNN 的起源](#43-课堂插曲transition-based-与-rnn-的起源)
   - [4.4 RNN Grammar：用神经网络决定下一步动作](#44-rnn-grammar用神经网络决定下一步动作)
   - [4.5 训练：普通的监督分类，不需要强化学习](#45-训练普通的监督分类不需要强化学习)
5. [Seq2Seq：Grammar as a Foreign Language](#5-seq2seqgrammar-as-a-foreign-language)
   - [5.1 把树表示成序列](#51-把树表示成序列)
   - [5.2 其他树遍历方式](#52-其他树遍历方式)
   - [5.3 Seq2Seq 与 RNN Grammar 的一一对应](#53-seq2seq-与-rnn-grammar-的一一对应)
   - [5.4 括号不配对怎么办](#54-括号不配对怎么办)
6. [无监督句法分析](#6-无监督句法分析)
7. [参考文献](#7-参考文献)
8. [核心直觉与工程经验](#8-核心直觉与工程经验)
9. [公式与数字核对 / 口播勘误](#9-公式与数字核对--口播勘误)

---

## 1. 为什么单独讲 Parsing：它在 NLP 任务版图中的位置

![NLP 任务分类矩阵中被框出的 Parsing](slides/slide_02.webp)

- 句法分析（Parsing）有两种：**Constituency Parsing（成分句法分析）** 与 **Dependency Parsing（依存句法分析）**。本讲**只讲 Constituency Parsing**，Dependency Parsing 留待以后。
- 为什么要把 Parsing 单独拿出来讲？前面的课程已经说明，NLP 的几大类任务大多可以直接训练一个 **end-to-end** 模型。但有一些任务看起来比较复杂，如果让你马上设计一个深度学习模型，一时可能不知道怎么下手。所以课程把这些特例拿出来讲：上一讲讲了 **Coreference Resolution（指代消解）**，这一讲讲 **Parsing**。
- 在任务矩阵里，Parsing 与 Coreference Resolution 一起被放在 **Other?** 这一行，并用红框标出 Parsing。矩阵的其余部分按「输入是一个序列还是多个序列」以及「输出类型」划分：
  - **One Class**：情感分类、立场检测、真实性预测、意图分类、对话策略；多序列一侧是 NLI、搜索引擎、关系抽取。
  - **Class for each Token**：POS tagging、分词、抽取式摘要、Slot Filling、NER。
  - **Copy from Input**：多序列一侧是抽取式 QA。
  - **General Sequence**：摘要生成、翻译、语法纠错、NLG；多序列一侧是一般 QA、聊天机器人、状态追踪、任务型对话。

---

## 2. 什么是 Constituency Parsing

### 2.1 Constituent 就是「单位」

![Constituent 的定义与例子](slides/slide_03.webp)

- Constituency Parsing 假设：一个句子里，**某些 span（某些连续 token 组成的片段）构成 constituent**。
- 如果不知道 constituent 是什么，可以把它想成一个**单位（unit）**：**有些词组在一起是一个完整的单位，有些词组在一起就不是一个完整的单位**。
- 例句：**deep learning is very powerful**。
  - **learning is very** 这三个词拼在一起，你会觉得它**不是**一个单位（图中标为 not constituent）。
  - **deep learning** 这两个词拼在一起，**是**一个单位。
  - **very powerful** 拼在一起，**是**一个单位。
  - 单个词 **powerful** 也是一个单位。
- 怎么知道几个词组在一起是不是 constituent？语言学上有一系列检验方法，本课不讲。老师的经验是：**凭直觉判断往往就很准**。即使没有受过语言学训练，凭直觉觉得「这是一个单位」的片段，八九不离十就是 constituent。
- **Constituency Parsing 要做的事：把句子里所有能组成 constituent、能组成一个单位的 span 全部找出来。**
- **每一个单独的词本身也算一个 constituent**：deep、learning、is、very、powerful 都是。

### 2.2 每个 constituent 都有标签

![Penn Treebank 的句法标签表](slides/slide_04.webp)

- **每一个 constituent 都有一个 label（标签）**。例如：
  - **deep learning** 的标签是**名词短语（NP）**；
  - **very powerful** 的标签是**形容词短语（ADJP）**。
- 可能的标签来自 **Penn Treebank** 的句法标注（幻灯片 Table 1.2 *The Penn Treebank syntactic tagset*），再加上**所有 POS tags**：

| 标签 | 含义 |
|---|---|
| ADJP | Adjective phrase（形容词短语） |
| ADVP | Adverb phrase（副词短语） |
| NP | Noun phrase（名词短语） |
| PP | Prepositional phrase（介词短语） |
| S | Simple declarative clause（简单陈述子句） |
| SBAR | Subordinate clause（从句） |
| SBARQ | Direct question introduced by wh-element（由 wh 词引导的直接问句） |
| SINV | Declarative sentence with subject-aux inversion（主谓倒装的陈述句） |
| SQ | Yes/no questions and subconstituent of SBARQ excluding wh-element（一般疑问句，以及 SBARQ 中去掉 wh 成分后的子成分） |
| VP | Verb phrase（动词短语） |
| WHADVP | Wh-adverb phrase（wh 副词短语） |
| WHNP | Wh-noun phrase（wh 名词短语） |
| WHPP | Wh-prepositional phrase（wh 介词短语） |
| X | Constituent of unknown or uncertain category（类别未知或不确定的成分） |
| * | “Understood” subject of infinitive or imperative（不定式或祈使句中被理解出来的主语） |
| 0 | Zero variant of *that* in subordinate clauses（从句中 that 的零形式） |
| T | Trace of wh-Constituent（wh 成分的语迹） |
| + All POS tags | 动词、名词、形容词、介词等所有词性标签 |

- 因为**所有单个词也都是 constituent**，所以它们的 **POS tag** 也都是可能的标签。

### 2.3 由小到大组合，形成一棵树

![由 constituent 逐层组合成句法树](slides/slide_05.webp)

Constituency Parsing 的过程可以这样理解：

1. 给你一个句子，句子里**每一个词都是一个 constituent**，它们的标签就是各自的 **POS tag**。
2. **相邻的 constituent 可以组合起来，变成一个更大的单位**：
   - **deep** 与 **learning** 组合成 **deep learning**，标签是**名词短语 NP**；
   - **very** 与 **powerful** 组合成 **very powerful**，标签是**形容词短语**（树中写作 ADJV）；
   - **is** 与形容词短语 **very powerful** 组合成**动词短语 VP**；
   - 名词短语 **deep learning** 与动词短语 **is very powerful** 组合成**句子 S**。
3. 把所有组合出来的 constituent 放在一起，就形成**一棵树**。

幻灯片底部的两条要点：**Each word is a constituent (their labels are POS tags)**；**Some consecutive constituents can form a larger one.**

![每个 constituent 对应树中的一个节点](slides/slide_06.webp)

- 如果把**每一个 constituent 用树中的一个节点表示**，就得到树状结构：**每一个 constituent 就是树中的一个节点（Each constituent is a node）**。图中 S、NP、VP、ADJV 被画成树的内部节点，词是叶子。
- **本课程假设每个节点只有两个分支**，也就是只考虑**二叉树**。幻灯片顶部注明：*Only considering binary tree in this course for simplicity*。
- 老师补充：真实的 Constituency Parsing 中，一个节点**也可能分出多个分支**，即多个小 constituent 拼成一个大 constituent。这里忽略这种情况，只考虑 constituent **两两**拼成更大单位的二叉树。
- 课堂上有同学问是否会讲 CFG 用在深度学习上的做法。老师回答：会讲相关内容，但采用**最简单的讲法**，本课甚至不解释 CFG（上下文无关文法）这个缩写；不知道的同学可以自己查教科书。课程会**尽量省略语言学专有名词，尽快进入深度学习主题**。
- **本课要解的问题可以概括为两件事：决定哪些词组合起来会成为 constituent，以及每个 constituent 属于什么标签。**

---

## 3. Chart-based 方法

### 3.1 名字的由来与基本思路

![CKY chart parsing 示意图](slides/slide_07.webp)

- 解这个问题有**两大类方法**，第一类叫 **Chart-based（基于图表）**。
- 这个名字来自 **CKY 的 chart parsing**。老师说明本课**不会讲 CKY chart parsing 的细节**，但这套方法通常被归类为 Chart-based。
- 幻灯片展示了 CKY chart 的样子：对句子 *Book the flight through Houston*，表格的每个格子对应一个 span，格子里记录该 span 能构成的成分（如 S、VP、NP、PP、Nominal、Det 等），右侧用箭头表示由短 span 向长 span 逐步填表。图源：Jurafsky & Martin, *Speech and Language Processing* 第 13 章。

### 3.2 两个分类头：是否为 constituent，以及是什么标签

![Chart-based 分类器的两个输出头](slides/slide_08.webp)

- 目标是找出句子里所有的 constituent，做法是**训练一个分类器**：给它一串 token，也就是一个 **span**，由它决定这个 span **是不是 constituent**。
- 除了判断是否为 constituent，还要决定 constituent 的 **label**。做法同样是把这个 span 丢给分类器，让它说出这个 span 应该属于哪一个标签。
- 于是分类器有两个头：
  - **Constituent?**：**二元分类（binary classification）**，输出是或不是。
  - **Which label?**：**多分类（multi-class classification）**，输出名词短语、动词短语、形容词短语等标签之一。
- 然后把这个分类器**跑在句子的所有 span 上**，对每个 span 都判断一次，就结束了。

### 3.3 正例与反例

![正例：deep learning 为 NP，very powerful 为 ADJP](slides/slide_09.webp)

- 把 **deep learning** 丢进分类器：它是 constituent，答案为 **YES**；标签是**名词短语 NP**。
- 把 **very powerful** 丢进分类器：它是 constituent，答案为 **YES**；标签是**形容词短语 ADJP**。

![反例：deep learning is 不是 constituent](slides/slide_10.webp)

- 不是 constituent 的例子：**deep learning is** 丢进分类器，输出 **NO**，它不是 constituent。
- 此时「它是哪一个标签」是 **Don't Care**：标签头输出什么都没关系，因为我们不会去读它。

![反例：learning is very powerful 不是 constituent](slides/slide_11.webp)

- **learning is very powerful** 也不是一个 constituent，所以输出 **NO**；它的标签同样是 **Don't Care**，多分类标签头输出什么都不在意。

### 3.4 分类器结构：预训练模型 + Span Feature Extraction

![Chart-based 分类器结构](slides/slide_12.webp)

这个分类器与上一讲**指代消解（Coreference Resolution）的分类器大同小异**：

1. 输入一串文字 $w_1, w_2, \dots, w_{10}$，送进一个模型，得到一串 **embedding 序列**。幻灯片中这个模型是 **Pre-trained Model**，例如 **ELMo、BERT**。
2. 对当前关心的 span 做 **Span Feature Extraction**：例如关心 $w_4$ 到 $w_7$ 是不是 constituent，就把 $w_4$ 到 $w_7$ 对应的 embedding 用一个模块抽成**一个代表这个 span 的向量**。
3. 这个向量分成两路：
   - 送进若干层 **fully connected layer**，输出 **Yes/No**，决定这个 span 是不是 constituent；
   - 送进另外若干层 **fully connected layer**，决定如果它是 constituent，标签应该是什么（**Which Label?**）。
4. 然后 **end-to-end 训练**即可。

训练为什么可行：**训练时会给出 ground truth 的 parse tree**。给你一个句子，同时给出它的句法分析正确答案，告诉你 constituent 长什么样。因此训练时**完全知道每个 span 是不是 constituent，如果是，又是什么标签**，直接端到端训练分类器就行。

### 3.5 直接逐 span 判断的致命问题：矛盾

![两个重叠 span 同时被判为 constituent 造成矛盾](slides/slide_13.webp)

- 表面上这个问题很简单：一个句子有 $N$ 个 token，只要把分类器跑

$$
\frac{N(N-1)}{2}
$$

次（幻灯片写作 $N(N-1)/2$，口播说是「$N$ 取 2」的组合数），就能把所有 span 都拿来判断是不是 constituent。

- **但实际上问题没有这么简单，会遇到一个很大的问题：分类器并不完美。** 跑完分类器后，可能制造出**矛盾（Contradiction!）**的状况。
- 幻灯片的例子：左边分类器把 **deep learning is** 判为 **YES**，右边分类器把 **is very powerful** 判为 **YES**。这两个 span 在 **is** 上重叠，却互不包含。
- **矛盾在哪里**：如果两个互相重叠、又互不包含的片段都被当成 constituent，就**没有办法把找出来的 constituent 拼成一棵树**。树要求成分之间要么不相交，要么一个包含另一个，**两个 constituent 重叠是不允许的**。

### 3.6 推理：穷举合法树，用分类器打分

![推理时比较两棵候选树的得分](slides/slide_14.webp)

怎么避免矛盾？**实际使用训练好的分类器时，并不是逐个 span 独立做决定**，而是：

1. 给定一个句子，**先穷举所有可能的 Constituency Parsing 结果**，也就是**所有可能的合法树状结构**。
2. 再用训练好的分类器，看**哪一棵树得到的分数比较高**。

**先列出合法的树，再在合法的树里挑最好的一棵**，这样就不会挑到矛盾的结果。

例子：句子 **I am good** 只有三个词，可能的二叉树只有两种：

- **树 A（上）**：**I** 与 **am** 先组成一个 constituent，再与 **good** 组成更大的整句 constituent。
- **树 B（下）**：**am** 与 **good** 先组成一个 constituent，再与 **I** 组成更大的整句 constituent。

分类器虽然是二元分类器，但**不只输出 yes/no，也可以输出一个介于 0 到 1 之间的分数，代表它的信心**：

| 候选树 | 内部 span 的 constituent 分数 | 整句 span 的分数 | 树的总分 |
|---|---|---|---|
| 树 A：先组合 I am | I am：**0.1** | I am good：**0.9** | $0.1 + 0.9 = 1.0$ |
| 树 B：先组合 am good | am good：**0.8** | I am good：**0.9** | $0.8 + 0.9 = 1.7$ |

- **I am** 被分类器认为是 constituent 的信心很低，只有 **0.1**。
- **am good** 被分类器认为是 constituent 的信心很高，有 **0.8**。
- 整句 **I am good** 在两棵树里都出现，分数都是 **0.9**。
- 树 B 的总分更高，所以**最终输出树 B**。幻灯片在树 B 旁标了 **WIN!**。
- 幻灯片标注这一思路来自 **[Stern, et al., ACL'17]**，即 *A Minimal Span-Based Neural Constituency Parser*。

用公式写，设分类器给 span $s$ 是 constituent 的分数为 $f(s)$，一棵树 $T$ 的分数就是它包含的 constituent 分数之和：

$$
\mathrm{score}(T) = \sum_{s \in T} f(s), \qquad
\hat{T} = \arg\max_{T \in \mathcal{T}(x)} \mathrm{score}(T)
$$

其中 $\mathcal{T}(x)$ 是句子 $x$ 的所有合法树。

### 3.7 长句怎么办：CKY 动态规划

- 例子只有三个词，当然可以穷举所有树状结构。但如果句子很长，**怎么穷举所有可能的树，再用分类器评估每棵树的分数？**
- 这时需要 **CKY parsing algorithm**。**CKY 是一个动态规划（dynamic programming）算法**，它能在**合理的时间内**完成「穷举所有树状结构并用分类器给树打分」这件事。
- 老师说明本课不展开 CKY 的细节，感兴趣的同学可以参考过去的文献。幻灯片上对应的提示是：*where you need CKY algorithm*。

### 3.8 训练不能只做二元分类：训练与推理要匹配

- 推理时既然是穷举所有树、看哪棵树分数最高，那么**训练时也不完全把 Parsing 表述成简单的二元分类问题**。
- 原因是**训练与推理会不匹配（mismatch）**：如果训练时只是训练一个 span 分类器，而推理时是在评估整棵树的好坏，两边做的事情就不一样。
- **实际训练更复杂**：训练目标是让分类器**给正确的树最高的分数，给错误的树比较低的分数**。
- 因此真正的 loss **不只是二元分类的 cross entropy**，而是**考虑树状结构**的 loss：分类器输出的目标，是让正确的树得到较高分数、错误的树得到较低分数。
- 老师说这部分讲起来比较复杂，与课程主轴不同；课程只想说明这些任务都可以用深度学习来做，细节留给有兴趣的同学自己研究。幻灯片左侧因此写着 **Training?**。

---

## 4. Transition-based 方法

### 4.1 Stack、Buffer 与三种动作

![论文中的 Transition-based 分析过程表](slides/slide_15.webp)

- 另一类方法叫 **Transition-based（基于转移）**。它的精神是：把句子装进一个 **buffer**，再通过**一连串操作（action）** 做出 Constituency Parsing。
- 幻灯片是从论文中截下来的过程表，输入为 *The hungry cat meows .*：

| Step | Stack | Buffer | Action |
|---|---|---|---|
| 0 |  | The \| hungry \| cat \| meows \| . | NT(S) |
| 1 | (S | The \| hungry \| cat \| meows \| . | NT(NP) |
| 2 | (S \| (NP | The \| hungry \| cat \| meows \| . | SHIFT |
| 3 | (S \| (NP \| The | hungry \| cat \| meows \| . | SHIFT |
| 4 | (S \| (NP \| The \| hungry | cat \| meows \| . | SHIFT |
| 5 | (S \| (NP \| The \| hungry \| cat) | meows \| . | REDUCE |
| 6 | (S \| (NP The hungry cat) | meows \| . | NT(VP) |
| 7 | (S \| (NP The hungry cat) \| (VP | meows \| . | SHIFT |
| 8 | (S \| (NP The hungry cat) \| (VP meows | . | REDUCE |
| 9 | (S \| (NP The hungry cat) (VP meows) | . | SHIFT |
| 10 | (S \| (NP The hungry cat) (VP meows) \| . |  | REDUCE |
| 11 | (S (NP The hungry cat) (VP meows) .) |  |  |

图源：https://arxiv.org/pdf/1602.07776.pdf 。论文表中的 **NT(X)** 对应课堂上的 **CREATE(X)**。

![Stack、Buffer 与三种动作的定义](slides/slide_16.webp)

Transition-based 方法需要两个数据结构，幻灯片标注 **[Dyer, et al., NAACL'16]**：

- **Stack（栈）**：**一开始是空的**，之后可以往里放东西。
- **Buffer（缓冲区）**：放**当前准备做 Parsing 的句子**。

可以采取的动作有三种：

| 动作 | 作用 |
|---|---|
| **CREATE(X)** | **创建一个 constituent X**，X 可以是 NP、VP 等任何想创建的 constituent |
| **SHIFT** | **把一个 token 从 buffer 移到 stack**（Move a token from buffer to stack） |
| **REDUCE** | **结束一个 constituent 的生成**（Close a constituent），表示已经产生了一个完整的 constituent |

### 4.2 完整例子：deep learning is very powerful

这些定义比较抽象，老师用 **deep learning is very powerful** 逐步演示如何在 stack 里造出一棵 Constituency Parsing 树。每一步都**根据 stack 里的内容和 buffer 里的内容决定采取什么动作**。

![第一步 CREATE(S)](slides/slide_17.webp)

1. 开始时 stack 为空，句子 deep learning is very powerful 被读入 buffer。
2. 第一个动作是 **CREATE(S)**，S 代表一个句子。老师说这是一个**起手式**：一开始一定要先创建一个句子。
3. 执行后，把 **(S** 放进 stack，表示现在要开始创造一个句子。

![执行 CREATE(S) 之后，准备 CREATE(NP)](slides/slide_18.webp)

4. 接着在这个句子里创建一个名词短语：**CREATE(NP)**，stack 变成 **(S (NP**。
5. 然后采取 **SHIFT**：把 buffer 的第一个 token **deep** 移到 stack，stack 变成 **(S (NP deep**。
6. 此时有两个尚未完成的 constituent（S 和 NP），结束符号还没有出现，所以这两个 constituent 都还没产生完。**deep 被放进来后，就等于被放进了这个名词短语，也等于被放进了这个句子。**

![CREATE(NP) 之后执行 SHIFT，把 deep 移入 stack](slides/slide_19.webp)

7. 再执行一次 **SHIFT**，把 **learning** 拿进来，learning 被放进名词短语。
8. 接下来根据 stack 与 buffer 决定 **REDUCE**。REDUCE 的意思是**完成了一个 constituent**：**最近一个被创建、尚未结束的 constituent 会被结束**。于是 NP 完成，这个名词短语包含 **deep** 与 **learning** 两个 token，stack 中出现 **)**。

![两次 SHIFT 后执行 REDUCE，完成 NP](slides/slide_20.webp)

9. 下一个动作是 **CREATE(VP)**，创建一个动词短语。
10. 然后 **SHIFT**，把 **is** 从 buffer 移到 stack，is 被放进这个动词短语。

![CREATE(VP)、SHIFT 读入 is，再 CREATE(ADJV) 并 SHIFT 读入 very](slides/slide_21.webp)

11. 动词短语还没有结束，但模型决定创建一个形容词短语：**CREATE(ADJV)**。
12. **SHIFT**：把 **very** 从 buffer 移到 stack，形容词短语里多了 very。
13. 再 **SHIFT**：把 **powerful** 移到 stack，**buffer 变空**。形容词短语还没结束，所以 powerful 是形容词短语的一部分。

![SHIFT 读入 powerful 后，第一次 REDUCE 结束 ADJV](slides/slide_22.webp)

14. buffer 已经空了，模型看 stack 后决定 **REDUCE**：结束最近一个尚未结束的 constituent，即**形容词短语 ADJV**。
15. 再 **REDUCE** 一次：动词短语 VP 还没结束，于是 VP 结束。从 is 到 powerful 这一范围都属于这个动词短语。
16. 最后再 **REDUCE** 一次：尚未结束的是整个句子，于是句子结束。从 deep 到 powerful 都属于这个句子。这样就产生了一棵 Constituency Parsing 树。

![连续三次 REDUCE 完成整棵树](slides/slide_23.webp)

最终 stack 中的结果就是括号形式的树：

~~~text
(S (NP deep learning ) (VP is (ADJV very powerful ) ) )
~~~

完整动作序列为：

~~~text
CREATE(S)  CREATE(NP)  SHIFT  SHIFT  REDUCE
CREATE(VP) SHIFT  CREATE(ADJV)  SHIFT  SHIFT
REDUCE  REDUCE  REDUCE
~~~

- 老师总结：**即使刚才没有完全听懂也没关系**，重点是：通过一连串操作，**只需要定义 CREATE、SHIFT、REDUCE 三种动作，就可以创造出一棵 Constituency Parsing 树**。

### 4.3 课堂插曲：Transition-based 与 RNN 的起源

- 课堂上有同学（建成）分享一个说法：**Transition-based 好像与 RNN 的设计构想或诞生有关系**，因为各种 Transition-based 操作也许能对应到某种 latent state；意思是先有 Transition-based Parsing，人们再根据这个想法设计出 RNN。
- 老师表示自己**没有听过这个故事**，觉得很有趣，并欢迎同学如果找到更好的资料来源，在社团上分享。

### 4.4 RNN Grammar：用神经网络决定下一步动作

![RNN Grammar 的动作预测结构](slides/slide_24.webp)

- 到目前为止只讲了 Transition-based 方法**怎么操作**，还没讲深度学习在哪里。
- **关键问题是：怎么决定什么时候采取哪一个动作。** 因此需要一个基于深度学习的模型来决定动作。
- Transition-based 方法并不是有了深度学习才出现的。在深度学习时代之前就有 Transition-based 方法，只是过去不用深度学习来决定动作。后来出现了 **RNN Grammar**（**[Dyer, et al., NAACL'16]**），**用 RNN 来决定采取哪一个动作**。
- 决定动作的依据是 **stack 里的内容**和 **buffer 里的内容**，结构如下：
  - **Stack** 是一个序列，用一个 **RNN** 读过去；
  - **Buffer** 是一个序列，用一个 **RNN** 读过去；
  - **之前已经采取过的动作（Previous actions）** 也是一个序列，也用一个 **RNN** 读过去；
  - 三个 RNN 各自取出**最后一个时间步的输出**，一起送进一个 **Network**；
  - 这个 Network 最终决定采取 **CREATE(X)、SHIFT 还是 REDUCE**。

### 4.5 训练：普通的监督分类，不需要强化学习

![RNN Grammar 的监督训练](slides/slide_25.webp)

- 听到「动作（action）」，有人可能会以为要用**强化学习（Reinforcement Learning）**。老师强调：**这里完全不需要强化学习，和强化学习没有关系。**
- 原因是：**训练时已经有 ground truth**，有正确答案，所以知道**每一种状况下应该采取什么动作才是对的**。
- 例子：stack 中是尚未结束的句子、尚未结束的名词短语，以及 deep、learning；buffer 中是 is very powerful；之前已经采取了 CREATE(S)、CREATE(NP)、SHIFT、SHIFT。根据训练数据的标注，知道下一个正确动作是**结束这个名词短语**，也就是 **REDUCE**（图中红框标为 Ground truth）。
- 训练目标：RNN 读完 stack、已采取的动作和 buffer，经过 Network 后，**输出应该是 REDUCE**。
- 所以整个问题**就是一个一般的分类任务**：把不同的动作当作不同的类别，训练方法与一般分类器一样，**最小化 cross entropy**。它是**监督学习（supervised learning）**问题，因为每种状况都有正确答案。幻灯片写着：**typical classification task**、**RL is not needed**。

---

## 5. Seq2Seq：Grammar as a Foreign Language

- 还有一种做法，老师也把它归类为 **Transition-based**，因为它与 Transition-based 方法非常类似，只是讲法略有不同。
- 它比 RNN Grammar **出现得更早**，发表在 **NIPS 2015**，论文是 **Grammar as a Foreign Language**（Vinyals, Kaiser, Koo, Petrov, Sutskever, Hinton）。
- 标题为什么这样取：2015 年时 Seq2Seq 还不像今天这样到处都是，当时 Seq2Seq 最常见的应用是**机器翻译**。发明 Seq2Seq 的团队把这项技术用到 Parsing 上时，认为 **Parsing 也很像翻译问题**，于是用 **Seq2Seq 加 attention**，把解析出来的 **parse tree 当作外语（foreign language）**。

### 5.1 把树表示成序列

![Grammar as a Foreign Language 论文首页](slides/slide_26.webp)

![Tree to Sequence：按遍历顺序把树写成括号序列](slides/slide_27.webp)

- 要做的事情是：看一串文字，根据这串文字产生一个树状结构。
- **树状结构可以表示成一个序列**。表示方法有很多种，这里举论文当时的方法：**由上而下、由左而右**遍历。不一定非要这样，只要能把一棵树表示成序列即可。
- 以 deep learning is very powerful 的树为例，遍历顺序如图中编号 1 到 13：

| 顺序 | 访问位置 | 写入序列的符号 |
|---|---|---|
| 1 | 根节点 S 的左侧进入 | (S |
| 2 | S 的左孩子 NP | (NP |
| 3 | NP 的左孩子 deep | deep |
| 4 | NP 的右孩子 learning | learning |
| 5 | NP 的孩子都表示完，用右括号结束 | ) |
| 6 | 回到 S，进入右孩子 VP | (VP |
| 7 | VP 的左孩子 is | is |
| 8 | VP 的右孩子 ADJV | (ADJV |
| 9 | ADJV 的左孩子 very | very |
| 10 | ADJV 的右孩子 powerful | powerful |
| 11 | ADJV 结束 | ) |
| 12 | VP 结束 | ) |
| 13 | S 结束 | ) |

得到的序列是：

~~~text
(S (NP deep learning ) (VP is (ADJV very powerful ) ) )
~~~

- 逐步解释：
  1. 从树的 **root** 开始，root 是 S，就在序列里放 **(S**。
  2. 每个节点有左孩子和右孩子，**从左边开始**。S 的左孩子是 NP，表示 S 下面左边是 NP。
  3. NP 下面也有左右孩子：左边是 **deep**，右边是 **learning**。
  4. NP 的孩子都产生完后，放一个符号表示结束，用**右括号 )** 代表 NP 里面的东西都产生完了。
  5. 回到 S，左边的 NP 已经表示完，接着看右边，右边是 **VP**，于是放 **(VP**，表示进入 VP。
  6. VP 的左孩子是 **is**，右孩子是形容词短语 **ADJV**，依次写入。
  7. ADJV 里面有 **very** 和 **powerful**，写入后补 **)**，表示形容词短语产生完；再补 **)**，表示动词短语产生完；再补 **)**，表示句子产生完。
- 树已经转成序列后，**只需要一个 Seq2Seq 模型**：把 deep learning is very powerful 这个句子读进去，期待它产生上面这样的序列。

### 5.2 其他树遍历方式

- 刚才的方法是**由上而下、由左而右（top-down）**。
- 也可以用别的方法，不一定 top-down，可以 **bottom-up**：先产生 deep，再产生 learning，再产生 NP。
- 也可以用 **hybrid**：例如先产生 deep，再产生 NP，再产生 learning。
- 所以树遍历可以**由上而下**、**由下而上**，也可以**既由上而下又由下而上的 hybrid**。
- 哪一种比较好？前人比较过。老师用一句俏皮话概括：**由上而下是「见林不见树」，由下而上是「见树不见林」**，既见树又见林的也许是 hybrid 比较好。**文献里的结论是 hybrid 比较好。** 总之各种方法都可以尝试。幻灯片标注：*Of course, you can try other tree traversal approaches*，并引用 **[Liu, et al., TACL'17]**。

### 5.3 Seq2Seq 与 RNN Grammar 的一一对应

![Seq2Seq 输出序列与 RNN Grammar 动作序列的对应](slides/slide_28.webp)

- **Seq2Seq 方法与 RNN Grammar 没有想象中那么不同。**
- Seq2Seq 要产生一串序列；RNN Grammar 要决定动作，但也可以看成模型**产生了一串动作序列**。
- **动作序列与 Seq2Seq 的树序列有一一对应关系**：

| 树序列中的符号 | RNN Grammar 中的动作 |
|---|---|
| 左括号加短语标签，如 (S、(NP、(VP、(ADJV | **CREATE(X)**：要产生一个短语 |
| 一个词 | **SHIFT**：把一个词放进来 |
| 右括号 ) | **REDUCE**：结束一个 constituent |

对应关系如下：

~~~text
(S          (NP          deep    learning  )       (VP          is
CREATE(S)   CREATE(NP)   SHIFT   SHIFT     REDUCE  CREATE(VP)   SHIFT

(ADJV          very    powerful  )       )       )
CREATE(ADJV)   SHIFT   SHIFT     REDUCE  REDUCE  REDUCE
~~~

- 所以 **Seq2Seq 与 RNN Grammar 要产生的东西根本一样，只是说法不同**：一边说把树转成序列，另一边说采取一连串动作，而这些动作与树序列一一对应。
- 直接看幻灯片会发现一个差别：Seq2Seq 看起来要**把文字产生出来**，而 RNN Grammar **不用产生文字，只要产生 SHIFT**，看到 SHIFT 就代表产生一个文字。
- 但**原始的 Seq2Seq 论文其实已经不要求模型产生词汇**，而是把所有文字都用 **XX** 表示，论文称之为一种 **normalization**。模型只要产生 XX，就代表产生一个文字。
- 为什么不让模型直接产生文字？因为很麻烦：把 deep learning is very powerful 读进去，如果模型输出的词不完全一样，就不知道该算对还是算错。**Seq2Seq 有时难以掌控，不知道它会输出什么。**

### 5.4 括号不配对怎么办

- 有人可能会问：让 Seq2Seq 直接产生这棵树，会不会出现奇怪的问题？例如**还没有产生足够的右括号，生成过程就结束了**？
- 这不是不可能，但**发生的几率非常低**。原始论文指出，这个几率**大约 1%，甚至更低**，所以几乎不会发生。
- 如果真的发生了，**用规则把它修正掉**就可以了。

---

## 6. 无监督句法分析

![无监督句法分析是否可行](slides/slide_29.webp)

- 到目前为止讲的 Parsing 都是**监督式（supervised）**的：训练时要给每个句子标上 Constituency Parsing 的树，模型才能训练。
- 能不能做**无监督**学习？也就是给机器读一大堆句子之后，机器自动知道 **deep learning 合起来应该是一个 constituent**，**very powerful 合起来应该是一个 constituent**？
- 老师的回答是：**其实是有可能的（YES!）**，但本课不细讲。
- **張永松助教在前一年的机器学习课程中讲过 unsupervised parsing**，相关链接放在幻灯片上：https://youtu.be/YIuBHB9Ejok 。

---

## 7. 参考文献

- **[Vinyals, et al., NIPS'15]** Oriol Vinyals, Lukasz Kaiser, Terry Koo, Slav Petrov, Ilya Sutskever, Geoffrey Hinton. *Grammar as a foreign language*. NIPS, 2015.
- **[Dyer, et al., NAACL'16]** Chris Dyer, Adhiguna Kuncoro, Miguel Ballesteros, Noah A. Smith. *Recurrent Neural Network Grammars*. NAACL, 2016.
- **[Stern, et al., ACL'17]** Mitchell Stern, Jacob Andreas, Dan Klein. *A Minimal Span-Based Neural Constituency Parser*. ACL, 2017.
- **[Liu, et al., TACL'17]** Jiangming Liu, Yue Zhang. *In-Order Transition-based Constituent Parsing*. TACL, 2017.

---

## 8. 核心直觉与工程经验

1. **先把任务拆成两个标准分类问题。** Constituency Parsing 的目标可以拆成「这个 span 是不是 constituent」和「它是什么标签」。前者是二元分类，后者是多分类。**复杂的结构化任务，往往可以先还原成熟悉的分类任务**，再考虑结构约束。
2. **局部预测不等于全局合法。** 对每个 span 独立分类，分类器一旦不完美，就可能同时选出互相重叠的 constituent，导致结果**组不成树**。工程上要记住：**逐位置、逐片段的预测必须再经过一个保证结构合法的解码步骤。**
3. **推理时先限定合法空间，再打分。** Chart-based 的做法是先穷举合法树，再把树中各 constituent 的分类器分数相加，选总分最高的树。这样从机制上排除了矛盾结构。
4. **穷举不等于暴力枚举。** 合法二叉树的数量随句长快速增长，长句要靠 **CKY 动态规划**在合理时间内完成「枚举并打分」。结构化预测里，**搜索算法本身就是模型的一部分**。
5. **训练目标要和推理目标对齐。** 如果推理是比较整棵树的分数，训练却只优化单个 span 的二元 cross entropy，就会出现 train/inference mismatch。更合适的训练目标是**让正确的树得分高于错误的树**。
6. **分类器可以复用指代消解的 span 架构。** 预训练模型（ELMo、BERT）编码整句，Span Feature Extraction 把目标 span 汇成一个向量，再接两个全连接头。**同一套 span 表示可以服务多种结构化 NLP 任务。**
7. **不是 constituent 时，标签头用 Don't Care。** 标签损失只应在正例 span 上计算，负例的标签输出没有意义。
8. **Transition-based 用动作序列换掉全局搜索。** 只定义 CREATE(X)、SHIFT、REDUCE 三种动作，就能从左到右构造出合法的树。它天然按构造过程保证结构，代价是决策是逐步的。
9. **看到 action 不等于要用强化学习。** 只要能从标注树还原出每一步的正确动作，动作预测就是**普通的监督分类**，用 cross entropy 训练即可。RNN Grammar 正是这样训练的。
10. **动作决策要看三类上下文。** RNN Grammar 同时编码 stack、buffer 和 previous actions，再由一个 Network 汇总。设计逐步决策模型时，**当前部分结构、尚未处理的输入、历史决策**都是有用信息。
11. **Seq2Seq 做 Parsing 的关键是线性化。** 把树按某种遍历写成括号序列，结构化输出就变成了序列生成。遍历顺序是可选项，文献中 hybrid 顺序较好。
12. **输出词汇表要可控。** 原始 Grammar as a Foreign Language 不要求生成原句词汇，而用 XX 代表词，避免模型生成错误单词带来的评价困难。**生成任务里，能由规则确定的内容不必交给模型生成。**
13. **生成结果可能不合法，但可以后处理。** 括号不配对的概率约 1% 或更低，出现时用规则修正即可。
14. **两种路线可以互相翻译。** CREATE 对应左括号和标签，SHIFT 对应词，REDUCE 对应右括号。理解这种对应，就能看出 Seq2Seq Parsing 与 RNN Grammar 是同一件事的两种说法。
15. **监督标注不是唯一出路。** 无监督句法分析可以在没有标注树的情况下，从大量句子中发现 deep learning、very powerful 这类 constituent。

---

## 9. 公式与数字核对 / 口播勘误

| 项目 | 课件 / 正确写法 | 口播或识别情况 | 说明 |
|---|---|---|---|
| span 数量 | 幻灯片：$N(N-1)/2$ | 口播：「$N$ 乘以 $N$ 减一除以 2」，「$N$ 取 2」 | 按课件记录为 $N(N-1)/2$。若把所有长度至少为 1 的连续 span 都算上，数量是 $N(N+1)/2$；若只数长度至少为 2 的 span，则是 $N(N-1)/2$。单个词本身也是 constituent，但它们的标签由 POS 决定。 |
| 矛盾例子 | 幻灯片：deep learning is 与 is very powerful 都被判为 YES，二者在 is 上重叠 | 转写中出现「learning is」 | 以幻灯片为准：重叠的两个 span 是 **deep learning is** 与 **is very powerful**。 |
| 候选树得分 | 树 A：$0.1+0.9=1.0$；树 B：$0.8+0.9=1.7$，树 B 胜出 | 口播后半句识别不清 | 以幻灯片数字为准。 |
| 形容词短语标签 | 标签表与分类器输出写 **ADJP**；句法树与 Transition/Seq2Seq 例子写 **ADJV** | 口播均为「形容词片语」 | 两者都指形容词短语，笔记保留各图中的原写法。 |
| 论文表中的动作名 | 论文表写 NT(S)、NT(NP)、NT(VP) | 课堂定义写 CREATE(X) | NT 即创建非终结符，对应课堂上的 CREATE。 |
| 括号错误率 | 约 1% 或更低 | 口播：「大概 1% 或者甚至更低」 | 指 Seq2Seq 生成的括号序列不合法的比例。 |
| 课程范围 | 只考虑二叉树；不展开 CFG 与 CKY 细节 | 口播明确说明 | 多分支节点在真实任务中存在，本课忽略。 |
| 无监督参考 | https://youtu.be/YIuBHB9Ejok | 口播提到前一年机器学习课由助教讲授 | 链接按幻灯片记录。 |
