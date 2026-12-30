# 李宏毅《DLHLP 2020》第 17 讲：NLP 任务全景概览（Overview of NLP Tasks）

> **课程信息**：李宏毅《Deep Learning for Human Language Processing (DLHLP 2020)》第 17 讲
> **视频标题**：`[DLHLP 2020] Overview of NLP Tasks`（时长 1:28:47）
> **视频链接**：https://www.youtube.com/watch?v=tFBrqPPxWzE
> **核心主线**：从语音处理正式切入文字处理（NLP），先建立**按输入/输出形态划分的统一模型分类框架（2×4+1 矩阵）**，再沿着前处理与结构分析、文本生成与转换、文本分类与多序列推理、问答系统、对话系统、知识图谱构建、通用语言理解基准（GLUE / SuperGLUE / DecaNLP）七大板块，系统串讲几乎所有主流 NLP 任务的定义、直觉、典型案例与建模方式。

---

## 一、课程定位与「NLP」概念辨析（00:00–03:16）

### 1.1 本课程的六大模型全景

截至本讲之前，课程已经讲完了全部与**语音（Speech）**相关的四大类模型（语音→文字 ASR、语音→语音 VC/SS、语音→类别 Speaker Verification 等、文字→语音 TTS）。接下来进入本课程的文字处理篇章，聚焦右下角红框中的两类核心模型：

1. **输入一段文字 $\rightarrow$ 输出一段文字**（Text-to-Text）
2. **输入一段文字 $\rightarrow$ 输出一个类别**（Text-to-Class）

![本课程六大模型全景图与NLP定位](slides/slide_01_course_overview.webp)

### 1.2 为什么「NLP」这个词的定义其实很模糊？

老师在开场特别提醒：**「Natural Language Processing（NLP）」这个词汇在学界与业界的使用其实相当模糊，不同人心里的定义各不相同**。

- **按字面意思理解**：**Natural Language（自然语言）** 指人类彼此沟通所使用的语言，既包括**文字（Text）**，也包括**语音（Speech）**。从字面出发，语音技术理应也是 NLP 的一部分。
- **实际习惯上的矛盾**：
  - 大多数人口中的 NLP 专指**文字处理相关技术**。
  - 也有很多人把「文字处理 + 语音识别（ASR）」合称为 NLP，但这就产生了逻辑矛盾：如果定义是「模型输入是文字才叫 NLP」，那为什么把输入语音的 ASR 算进来，却不把输入文字的语音合成（TTS）算进来？如果定义是「完全不含语音才叫 NLP」，又为什么把 ASR 放进去？
  - 有人试图用 **Understanding（语义理解）** 作为分界线，认为需要理解语言的才叫 NLP。但正如前几讲 TTS 课程所见，现代 TTS 也会引入 BERT 模型与句法结构——机器同样需要理解句子才能念对停顿和重音，然而几乎没人把 TTS 划入 NLP。
- **实用建议**：当别人说自己在研究 NLP 时，**不要预设他的研究范围，最好直接问清楚具体做的是哪类任务**。本课程语境下，NLP 即指上述「输入文字→输出文字」与「输入文字→输出类别」两大类模型。

---

## 二、NLP 模型的输入/输出统一分类框架（03:16–08:42）

NLP 应用在文献中可谓「满坑满谷、变化多端」，但如果从**深度学习模型的输入与输出形态**抽象出来，绝大多数任务都不脱以下几个基本范式。

### 2.1 按输出端划分（Output Perspective）

#### （1）输入文字 $\rightarrow$ 输出类别（Classification）

输出类别又分为两种基本结构：

- **整个序列输出单一类别（Sequence $\rightarrow$ One Class）**：给定输入序列 $X = (w_1, w_2, \dots, w_T)$，模型输出单一标签 $y \in \mathcal{C}$，代表整段文字所属类别：
  $$y = f(w_1, w_2, \dots, w_T) \in \mathcal{C}$$
- **序列中每个 Token 各自输出一个类别（Sequence $\rightarrow$ Class for each Token）**：给定输入序列 $X = (w_1, w_2, \dots, w_T)$，模型为每个位置 $t$ 输出对应标签 $c_t \in \mathcal{C}$：
  $$(c_1, c_2, \dots, c_T) = f(w_1, w_2, \dots, w_T), \quad c_t \in \mathcal{C}$$

关于 **Token 的粒度**，老师强调其单位依任务与人而异：可以是**字母（Character）**、**子词单元（Subword Unit）**、**词汇（Word）**，甚至在抽取式摘要中可以是**整句话（Sentence）**。

**演进对比**：
- **前 BERT 时代**：常用 **LSTM** 建模——若只需单一类别，取出最后一个时间步（或池化后）的隐藏状态经线性变换输出类别；若需逐 Token 分类，则在 LSTM 每个时间步的输出上做变换得到 $c_t$。
- **BERT 时代**：这两类问题都可以直接用 **BERT 及其各种进阶预训练模型**统一求解。

![输入文字输出类别的两种基本架构](slides/slide_02_category_classification.webp)

#### （2）输入文字 $\rightarrow$ 输出文字（Seq2Seq 与 Copy Mechanism）

当输出也是一段不定长文字时，最直觉的方案是 **Sequence-to-Sequence（Seq2Seq）** 模型：由 **Encoder** 读取输入序列 $(w_1, \dots, w_5)$，**Decoder** 通过 **Attention** 机制自回归生成输出序列 $(w_6, w_7, w_8, w_9)$：
$$P(Y \mid X) = \prod_{k=1}^{L} P(y_k \mid y_{<k}, \text{Encoder}(X))$$

在 NLP 的 Seq2Seq 任务中，有一个非常关键的考量：**是否需要加入 Copy Mechanism（复制机制）？**
- 很多任务（如摘要、语法纠错、抽取式问答）的输出中，有大量词汇直接来源于输入文本。
- 加入 **Copy Mechanism** 后，Decoder 不必每次都从庞大词表中重新生成，而是可以直接通过注意力指针从 Encoder 输入中「拷贝」原词作为输出。

![输入文字输出文字的Seq2Seq与Copy机制](slides/slide_03_category_seq2seq.webp)

### 2.2 按输入端划分（Input Perspective）：单序列 vs 多序列

- **单序列输入（One Sequence）**：直接送入单个 Encoder 读取即可。
- **多序列输入（Multiple Sequences）**：很多任务（如问答、自然语言推理、立场检测）同时输入两个或多个句子 $(w_1, w_2, w_3)$ 与 $(w_4, w_5)$，主流有两种融合做法：
  1. **拼接法（Simply Concatenate，近年最流行）**：直接将多个序列首尾相接，中间插入特殊分隔符 **`<SEP>`** 拼成一条更长的序列 $(w_1, w_2, w_3, \texttt{<SEP>}, w_4, w_5)$，送入**同一个 Encoder** 处理，再用编码结果做后续预测。BERT 类模型普遍采用此法。
  2. **分别编码 + 交互整合法（Separate Encoders + Attention + Integrate）**：用两个 Encoder 分别编码左右序列，再送入 **Integrate** 模块融合；若认为编码左边句子时就需要参考右边句子的信息（反之亦然），还会在两个 Encoder 之间加入 **双向 Attention（Attention between sequences）**。

![多序列输入的两种处理范式](slides/slide_04_category_multi_seq.webp)

### 2.3 NLP 任务全景分类总表（2×4+1 矩阵）

将**输入维度（One Sequence / Multiple Sequences）**与**输出维度（One Class / Class for each Token / Copy from Input / General Sequence / Other?）**交叉组合，即可得到统领全讲的 **NLP 任务全景分类表**：

| 输出形态 \ 输入形态 | One Sequence（单序列输入） | Multiple Sequences（多序列输入） |
| :--- | :--- | :--- |
| **One Class**（单一类别） | Sentiment Classification、Stance Detection（注：实际常为双序列，总表归入首列示意）、Veracity Prediction、Intent Classification、Dialogue Policy | NLI、Search Engine、Relation Extraction |
| **Class for each Token**（逐 Token 分类） | POS Tagging、Word Segmentation、Extractive Summarization、Slot Filling、NER | — |
| **Copy from Input**（强制从输入复制） | — | Extractive QA |
| **General Sequence**（一般序列生成） | Abstractive Summarization、Translation、Grammar Correction、NLG | General QA、Chatbot、State Tracker、Task-Oriented Dialogue |
| **Other?**（结构化/特殊输出） | Parsing、Coreference Resolution | |

> **说明**：总表把 `Stance Detection` 和 `Veracity Prediction` 列在 `One Sequence / One Class` 格子中，而老师在后面具体讲授这两页 PPT 时明确标注它们是 `Input: two sequences` / `Input: several sequences`（输入原帖 + 回复 / 维基百科），阅读时以具体任务页的输入形态为准。

![NLP任务全景分类总表](slides/slide_05_nlp_taxonomy_table.webp)

---

## 三、传统前处理与结构化基础任务（08:42–19:58）

这类任务通常不直接面向终端用户，而是作为**前处理（Preprocessing）**为下游任务（Downstream Tasks，如摘要、翻译、问答）提供语言学特征。随着 BERT 等强预训练模型的出现，**「是否还需要显式做这些前处理」**本身已成为值得深入讨论的问题。

### 3.1 词性标注（Part-of-Speech Tagging, POS Tagging）

- **任务定义**：自动标出句子中每一个词的词性（动词 Verb、形容词 Adjective、名词 Noun、代词 Pronoun、限定词 Determiner 等）。
- **分类归属**：**Input: One Sequence $\rightarrow$ Output: Class for each Token**。
- **为什么重要（歧义消解实例）**：
  - 句子：`"John saw the saw."`
  - 表面上出现两个完全相同的词 `saw`，模型若只看字面可能误以为都是「看见」。
  - 经过 POS Tagging 模型标注后得到 **`PN`（John） `V`（saw） `D`（the） `N`（saw）**。第一个 `saw` 是动词（看见），第二个 `saw` 是名词（**锯木头的锯子**，老师特意调侃不是 sentence 那个「句子」，而是「锯子」）。
  - 将词性标注信息与原文字绑定后送入下游任务（如翻译、摘要），可以帮助下游模型区分同形异义词。
- **BERT 时代的反思**：现代下游模型（如 BERT）本身已经很强，内部可能已经隐式学到了 POS Tagging 的能力，因此**是否仍需先显式做 POS Tagging 作为前处理，不再是绝对必然**。

![词性标注POS Tagging示意图](slides/slide_06_pos_tagging.webp)

### 3.2 中文分词（Word Segmentation）

- **任务定义**：英文词与词之间有天然空格，不需要分词；但**中文词与词之间没有显式边界**，例如「台湾大学简称台大」包含「台湾大学」「简称」「台大」三个词。而且中文分词本身常存在**歧义（Ambiguity）**（如「台湾大学」算一个词还是「台湾」+「大学」两个词）。
- **分类归属**：**Input: One Sequence（逐字输入） $\rightarrow$ Output: Class for each Token（二分类 `Y/N`）**。
  - 模型逐字读入句子，对每个字做**二元分类**：输出 **`Y`（Yes）** 表示该字是词的边界（词尾），输出 **`N`（No）** 表示非边界。
  - 样例：`台(N) 灣(N) 大(N) 學(Y) 簡(N) 稱(Y) 台(N) 大(Y)` $\rightarrow$ 切分为 `台灣大學 | 簡稱 | 台大`，再以「词」为单位送入下游任务。
- **BERT 时代的反思**：**中文 BERT 本身是以「字（Character）」为单位处理的**，而非以词为单位。模型在预训练过程中很可能已经自动学会了断词规律，因此对于 BERT 类模型，先做分词再送入下游已不再是绝对必要步骤。

![中文分词Word Segmentation建模示意图](slides/slide_07_word_segmentation.webp)

- **经典分词歧义案例——《笑傲江湖》「杨公再兴之神」**：
  - 桃谷六仙进庙看到牌位写着 **`「楊公再興之神」`**。
  - 桃枝仙正确断词为「杨公·再兴·之神」，认出供奉的是抗金名将**杨再兴**。
  - 桃干仙却错误断词为 **`「楊公再」` + `「興之神」`**，一本正经地认为此人姓杨名「公再」（「好名字啊，好名字」）；桃叶仙接着附会解释「兴就是高兴，兴之神就是精神很高兴，杨公再死了有人供他，精神当然很高兴了」，桃干仙还连称「很是，很是」。
  - 这个幽默案例生动说明：**在中文里，词边界切错会导致语义理解彻底跑偏**。

![笑傲江湖杨公再兴之神分词歧义例子](slides/slide_08_word_seg_ambiguity.webp)

### 3.3 句法分析（Parsing — Outlier）

- **任务定义**：输入一个句子，输出描述其语法结构的**树状结构（Tree Structure）**，主要有两大流派：
  1. **成分句法分析（Constituency Parsing）**：自顶向下将句子递归切分为短语层级（如 $S \rightarrow N + VP$，$VP \rightarrow V + NP$，$NP \rightarrow D + N$）。
  2. **依存句法分析（Dependency Parsing）**：直接在词与词之间建立有向依存弧，标注中心词（Head）与修饰成分（Dependent）的关系（如 `"John hit the ball."` 中 `hit` 指向 `John` 和 `ball`，`ball` 指向 `the`）。
- **分类归属**：**Outlier（例外）**——输出是一棵树，不属于前述单一类别、逐词分类或纯序列生成范式，因此课程后续会单独专题讲解如何用深度学习生成树结构。
- **用途与 BERT 探索**：Parsing 结果通常作为额外特征喂给下游任务。课程作业中也会设计一个实验：**直接从 BERT 内部表征去探测（Probing）句法树信息**，让同学亲身体会 BERT 到底有没有隐式学会 Parsing。

![句法分析Constituency与Dependency Parsing对比](slides/slide_09_parsing.webp)

### 3.4 指代消解（Coreference Resolution — Outlier）

- **任务定义**：在一篇文章中，找出**所有指向同一个实体（Entity）的词汇或短语**，尤其关注代词（`he`、`she`、`they`、`their` 等）到底指代谁。
- **实例演示（AllenNLP Demo）**：
  > *"**Paul Allen** was born on January 21, 1953. **He** attended **Lakeside School**, where **he** befriended **Bill Gates**. **Paul** and **Bill** used a teletype terminal at **their** **high school, Lakeside**, to develop **their** programming skills on several time-sharing computer systems."*
  - 等价实体聚类结果：
    - 聚类 1：`Paul Allen` = `He` = `he` = `Paul`（同一人）
    - 聚类 2：`Lakeside School` = `their high school, Lakeside`（同一所学校）
    - 聚类 3：`Bill Gates` = `Bill`（同一人）
    - 聚类 4（组合实体）：`Paul and Bill` = `their` = `their`（两人组成的群体）
- **分类归属**：**Outlier（例外）**——输出是实体片段之间的等价聚类/链接关系，常作为前处理特征供下游任务使用，课程后续也将单独讲解深度学习如何求解。

![指代消解Coreference Resolution实例](slides/slide_10_coreference.webp)

---

## 四、文本生成与转换类任务（19:58–30:02）

### 4.1 文本摘要（Summarization）

文本摘要分为**抽取式（Extractive）**与**生成式（Abstractive）**两大路线：

#### （1）抽取式摘要（Extractive Summarization）

- **核心思想**：不要求机器自己造句，而是从原文众多句子中**挑选出若干重要句子直接拼成摘要**。老师笑称这就像小时候写课文摘要，老师虽说别抄原文，大家还是直接从课文里挑几句抄出来——过去学界也认为机器能力有限，做到抽取式就够了。
- **分类归属**：**Input: One Sequence $\rightarrow$ Output: Class for each Token**（注意：**这里的 Token 不再是词，而是「句子 Sentence」**）。
- **关键工程直觉（为什么不能把句子分开做独立二分类？）**：
  - 最朴素的做法是把每个句子单独送入一个二分类器（选入摘要 / 不选入摘要）。
  - **致命缺陷**：一篇文章里可能有**两句话都很重要，但表达的意思高度重复**；如果各自独立打分，模型会把两句都选进去造成冗余。
  - **正确深度学习做法**：先将每个句子编码为 **Sentence Embedding**，再用 **BiLSTM 或 Transformer 读完一整篇文章的所有句子**，在全局上下文下综合决定每个句子选或不选（即全局序列标注）。

![抽取式摘要Extractive Summarization示意图](slides/slide_11_extractive_summarization.webp)

#### （2）生成式摘要（Abstractive Summarization）

- **核心思想**：让机器读完长文档后，**用自己的话**写出简短流畅的摘要（Input: Long Sequence $\rightarrow$ Output: Short Sequence）。
- **分类归属**：**Input: One Sequence $\rightarrow$ Output: General Sequence（Seq2Seq）**。
- **关键机制**：摘要与原文之间往往存在大量共用词汇（人名、专有名词、核心术语），因此通常引入 **Pointer Network（指针网络 / Copy Mechanism）**，鼓励模型在生成时直接从输入文章中复制关键原词。

![生成式摘要Abstractive Summarization与Pointer Network](slides/slide_12_abstractive_summarization.webp)

### 4.2 机器翻译（Machine Translation, MT）

- **分类归属**：**Input: One Sequence $\rightarrow$ Output: General Sequence（Seq2Seq）**（例如输入英文 `"How are you?"` $\rightarrow$ 输出中文 `"你好嗎？"`）。
- **三种模态扩展**：
  1. **Text $\rightarrow$ Text**：经典文本翻译。
  2. **Speech $\rightarrow$ Text**：直接输入英文语音信号，端到端输出中文文字。对**世界上大量根本没有文字系统的口语语言**尤为重要（无法做 Text-to-Text）。
  3. **Speech $\rightarrow$ Speech**：当源语言和目标语言都没有文字时，直接输入语音信号、输出目标语言语音信号，文献中已有端到端探索。
- **核心研究痛点——无监督机器翻译（Unsupervised Machine Translation）**：
  - 世界上约有 **$7000$ 种语言**，两两配对共有 **$7000^2 \approx 4.9 \times 10^7$ 种语言对（Language Pairs）**。
  - 若每种语言对都必须收集大规模平行双语语料（Parallel Corpus）才能做有监督翻译，现实中完全不可行。
  - 因此，**仅给机器看大量单语英文句子与大量单语中文句子（不给任何对齐对应关系），让机器自动学会互译**的 Unsupervised MT 是极具价值的前沿研究方向（课程后续会详讲其原理）。

![机器翻译三种模态与无监督翻译挑战](slides/slide_13_machine_translation.webp)

### 4.3 语法纠错（Grammar Error Correction, GEC）

- **任务定义**：输入有语法错误的句子（如 `"I are good."`），输出修正后的正确句子（`"I am good."`）。
- **主流建模（Seq2Seq + Copy）**：
  - 分类归属：**Input: One Sequence $\rightarrow$ Output: General Sequence（鼓励 Copy）**。
  - 因为输入与输出绝大部分词汇完全相同，引入 Copy 机制能让模型直接保留无错词汇。
- **进阶简化思路——转化为逐 Token 编辑分类（ACL 2019, `D19-1435`）**：
  - 既然原句和改后句子高度重合，用完整 Seq2Seq 生成有时「杀鸡用牛刀」。
  - 论文将其转化为 **Input: One Sequence $\rightarrow$ Output: Class for each Token（编辑操作标签）**，对每个输入词预测编辑操作：
    - **`C`（Copy / Keep）**：保留原词；
    - **`R(word)`（Replace）**：将该词替换为另一词（由子分类器决定换哪个词）；
    - **`A(word)`（Append）**：在该词后面插入一个词（由子分类器决定插哪个词）；
    - **`D`（Delete）**：删除该词；
    - **`T_case`**：大小写转换。
  - **PPT 两则真实样例**：
    - **Example 1**：`x = [ Bolt can have run race ]` $\rightarrow$ `y = [ Bolt could have run the race ]`，只需两处修改：`can` $\rightarrow$ `R(could)`，`run` $\rightarrow$ `A(the)`，其余全为 `C`。
    - **Example 2**：`x = [ He still won race ! ]` $\rightarrow$ `y = [ However , he still won ! ]`，操作序列为 `[` $\rightarrow$ `A(However,)`、`He` $\rightarrow$ `T_case`、`still` $\rightarrow$ `C`、`won` $\rightarrow$ `C`、`race` $\rightarrow$ `D`、`!` $\rightarrow$ `C`、`]` $\rightarrow$ `C`。

![语法纠错GEC的Seq2Seq与Token编辑分类对比](slides/slide_14_grammar_error_correction.webp)

---

## 五、文本分类、多序列推理与检索（30:02–40:40）

### 5.1 情感分类（Sentiment Classification）

- **任务定义**：判断一段文字表达的情感倾向是正面（Positive）还是负面（Negative），广泛应用于电商商品评论分析、电影上映口碑监控等。
- **分类归属**：**Input: One Sequence $\rightarrow$ Output: One Class**。
- **难点——词序与转折结构对情感的翻转（柯南剧场版《绀青之拳》四例）**：
  1. `柯南劇場版《紺青之拳》還蠻有趣的` $\rightarrow$ 正面（赞）
  2. `柯南劇場版《紺青之拳》槽點很多` $\rightarrow$ 负面（踩）
  3. `柯南劇場版《紺青之拳》雖然槽點很多，但還蠻有趣的` $\rightarrow$ **正面**（老师课堂趣味吐槽：虽然京极真战斗时全身发光、宛如用念能力的《全职猎人》，但整体觉得还蛮有趣）
  4. `柯南劇場版《紺青之拳》雖然還蠻有趣的，但槽點很多` $\rightarrow$ **负面**（同样的正负词汇调换顺序后，重心落在吐槽京极真不去天空斗技场、柯南到底还推不推理，整体转为负面）
- **启示**：仅靠词袋（Bag-of-Words）统计正负词频无法处理转折句，模型必须真正理解语序与句法结构。

![情感分类Sentiment Classification柯南剧场版例子](slides/slide_15_sentiment_classification.webp)

### 5.2 立场检测（Stance Detection）

- **任务定义**：给定一则原帖（Source Post，如 Twitter/Facebook 贴文）与一条回复（Reply），判断该回复对原帖主张的**立场（Stance）**。
- **分类归属**：**Input: Two Sequences $\rightarrow$ Output: One Class**。
- **典型四分类标签——SDQC**：
  - **S（Support）**：支持
  - **D（Denying）**：否认/反对
  - **Q（Querying）**：质疑/追问
  - **C（Commenting）**：纯评论（不表态真假）
- **课堂样例**：
  - Source：`李宏毅是個型男`
  - Reply：`他只是個死臭酸宅`
  - 模型输出：**`DENIED`（否认）**。
- **核心应用**：立场检测的难点在于需要很深的语义与讽刺理解，它最常作为上游特征服务于**真实性预测（Veracity Prediction）**。

![立场检测Stance Detection与SDQC标签](slides/slide_16_stance_detection.webp)

### 5.3 真实性预测（Veracity Prediction / 事实核查）

- **任务定义**：判断社交媒体贴文或新闻的真伪（True / False），即假新闻/谣言侦测。
- **PPT 样例（SemEval-2017, `S17-2006`）**：
  - `u1: Hostage-taker in supermarket siege killed, reports say. #ParisAttacks –LINK–` $\rightarrow$ **`[true]`**
  - `u1: OMG. #Prince rumoured to be performing in Toronto today. Exciting!` $\rightarrow$ **`[false]`**
- **为什么不能只看原帖本身？**
  - 假新闻之所以能骗人，正是因为**单看文字本身连人类也分辨不出真假**。
- **多源融合建模**：
  - **输入多个序列**：原帖（**Post**） + 网友评论与回复（**Replies**，以及先经 Stance Detection 提取的立场分布——经验统计显示，若一则贴文发出后第一时间回复大多是 `Deny`，该贴文往往是谣言） + 外部权威知识（如相关 **Wikipedia** 条目）。
  - **输出**：**True / False** 二分类。
- **分类归属**：**Input: Several Sequences $\rightarrow$ Output: One Class**。老师坦承，虽然模型形式简单，但要真正彻底解决假新闻核查仍有很长的路要走。

![真实性预测Veracity Prediction多源输入框架](slides/slide_17_veracity_prediction.webp)

### 5.4 自然语言推理（Natural Language Inference, NLI）

- **任务定义**：给定一个**前提（Premise）**和一个**假设（Hypothesis）**，判断由前提能否逻辑推导出假设，输出三分类标签：
  1. **Contradiction（矛盾）**：前提与假设互相冲突。
  2. **Entailment（蕴含）**：从前提可以合理推导出假设。
  3. **Neutral（中立 / 无法判断）**：前提既不能推出假设，也不与之矛盾。
- **分类归属**：**Input: Two Sequences $\rightarrow$ Output: One Class**。
- **课堂完整样例**：
  - **Premise**：*"A person on a horse jumps over a broken down airplane."*（一个人骑在马上跳过一架报废的飞机。）
  - **Hypothesis 1**：*"A person is at a diner."*（一个人在小餐馆里。）$\rightarrow$ **`contradiction`**（正在户外骑马跳飞机，不可能在餐馆里吃饭）
  - **Hypothesis 2**：*"A person is outdoors, on a horse."*（一个人在户外、骑在马上。）$\rightarrow$ **`entailment`**（骑马跳飞机大概率在户外且确实在马上）
  - **Hypothesis 3**：*"Person is training his horse for a competition."*（这人正在训练他的马准备比赛。）$\rightarrow$ **`neutral`**（他也许只是纯粹开心想跳过飞机，未必是为了比赛，无法确定）

![自然语言推理NLI三分类样例](slides/slide_18_nli.webp)

### 5.5 搜索引擎（Search Engine）

- **机器学习视角抽象**：将用户在搜索框输入的**查询（Query）**与候选**网页文档（Document）**同时输入模型，输出二者的**相关性得分/类别（Relevant）**，再按相关性排序。
- **分类归属**：**Input: Two Sequences $\rightarrow$ Output: One Class**（当然真实搜索引擎还涉及倒排索引、海量召回等复杂工程问题）。
- **Google 引入 BERT 的真实效果对比（Google 官方博客案例）**：
  - **Query**：`"do estheticians stand a lot at work"`（美容师工作时需要经常站着吗？）
  - **BEFORE（未用 BERT）**：排在第一的结果文章讲的是 `"stand-alone"`（独立式美容院）——传统关键词匹配只看到字面都有 `stand`，却分不清 `stand`（站立）与 `stand-alone`（独立）的意思完全不同。
  - **AFTER（引入 BERT）**：BERT 具备**上下文语义消歧能力**，明白此处 `stand` 指「站立（physical demands）」，成功返回真正讨论美容师工作体能与站立需求的网页。

![搜索引擎与Google BERT前后检索对比](slides/slide_19_search_engine.webp)

---

## 六、问答系统（Question Answering, QA）（40:40–48:58）

### 6.1 传统管线式 QA 与 IBM Watson 深度拆解

在端到端深度学习（End-to-End Deep Model）流行之前，QA 系统（如白雪公主里的「魔镜」概念）都是由**大量独立模块串联而成的复杂 Pipeline**，每个模块往往用 SVM 或较简单的机器学习模型分别训练。

#### （1）标准传统 QA 管线（Jurafsky & Martin, SLP3）

1. **Question Processing（问题处理）**：包含 **Query Formulation**（提取关键词构造检索词）和 **Answer Type Detection**（判断答案类型，如数字、人名、地名）。
2. **Document and Passage Retrieval（文档与段落检索）**：从预先建立索引（Indexing）的海量文档库中召回相关文档（Relevant Docs），再切分筛选出相关段落（Passages）。
3. **Answer Extraction（答案抽取）**：早期甚至用极简单的启发式规则——统计候选词出现频率、或与问题关键词共现频率最高的词，再结合 Answer Type Detection 过滤出最终答案。

#### （2）IBM Watson 架构（在《Jeopardy!》击败人类冠军）

老师特别指出：**IBM Watson 并不是现代意义上的 End-to-End 深度神经网络，本质上仍是高度工程化的多模块管线系统**，只不过其内部模块极度精细庞大，拼凑在一起发挥了惊人威力：

1. **(1) Question Processing**：包含 Focus Detection、Lexical Answer Type Detection、Question Classification、Parsing、Named Entity Tagging、Relation Extraction、Coreference 等众多子模块。一般 QA 系统把问题分十几类就不错了，而 **Watson 将问题细分为多达 $2500$ 个类别**！
2. **(2) Candidate Answer Generation**：双路召回——不仅从**非结构化文本（Text Resources）**检索抽取候选答案，还从**结构化知识库（Structured Data，如 DBPedia、Freebase）**做关系检索，汇总出大量 Candidate Answers。
3. **(3) Candidate Answer Scoring**：从文本证据、时空信息（如 DBPedia 时间、空间约束）、答案类型等多维证据源中，为每个候选答案提取**上百个特征（Features）**并计算置信度分数。
4. **(4) Confidence Merging and Ranking**：合并等价答案，再用一个我们在机器学习入门就学过的 **Logistic Regression（逻辑回归）** 排序器综合上百个特征输出最终答案与置信度。

![传统QA管线与IBM Watson系统架构图](slides/slide_20_qa_traditional_watson.webp)

### 6.2 现代端到端 QA 与机器阅读理解（Reading Comprehension）

现代深度学习的解法大幅简化了上述管线：

- **统一框架**：一个端到端的 **QA Model** 同时吃进 **Question** 和 **Knowledge Source**，直接吐出 **Answer**。
- **分类归属**：**Input: Several Sequences $\rightarrow$ Output: General Sequence**。
- **结合搜索引擎的开放域阅读理解（Reading Comprehension）**：
  - 知识源不必局限于结构化数据库，可以是**通过 Search Engine 检索回来的十几篇非结构化网页文档**。
  - 即使搜索引擎不完美、返回了不少与问题无关的网页，QA Model 也能在端到端训练中**自动学会过滤并无视无关文档（Filter out irrelevant documents）**，只从有效段落中提炼答案。

![现代端到端QA与机器阅读理解架构](slides/slide_21_qa_reading_comprehension.webp)

### 6.3 抽取式问答（Extractive QA）

让模型凭空生成完整自由文本答案（Generative QA）目前仍极具挑战，因此当时阅读理解领域最主流的范式是 **Extractive QA**：

- **核心假设**：**正确答案一定原封不动地出现在给定文档（Document）的某一段连续片段（Span）中**。
- **极致的「强制 Copy」机制**：相比摘要和语法纠错只是「鼓励 Copy」，Extractive QA 是**100% 强制 Copy**——模型甚至不需要生成任何词，**只需输出两个整数索引 $s$（Start）和 $e$（End）**，直接标出答案在文档中的起始词位置与结束词位置：
  $$(s, e) = \text{QA\_Model}(\text{Question}, \text{Document}), \quad \text{Answer} = \text{Document}[s : e]$$
- **分类归属**：**Input: Several Sequences $\rightarrow$ Output: Copy from Input**。
- **PPT 完整样例（气象学段落 `precipitation`）**：
  - 问题 1：*"What causes precipitation to fall?"* $\rightarrow$ 答案 `gravity` 位于第 17 个词 $\rightarrow$ 模型输出 **$s = 17, e = 17$**。
  - 问题 2：*"What is another main form of precipitation besides drizzle, rain, snow, sleet and hail?"* $\rightarrow$ 答案 `graupel`。
  - 问题 3：*"Where do water droplets collide with ice crystals to form precipitation?"* $\rightarrow$ 答案 `within a cloud` 位于第 77–79 个词 $\rightarrow$ 模型输出 **$s = 77, e = 79$**。

![抽取式问答Extractive QA的起止位置预测](slides/slide_22_extractive_qa.webp)

---

## 七、对话系统（Dialogue Systems）（48:58–69:26）

对话系统分为两大阵营：**闲聊型（Chatting / 尬聊）** 与 **任务导向型（Task-oriented Dialogue）**。

### 7.1 闲聊机器人（Chatting / Open-domain Chatbot）

#### （1）Cleverbot 实测与启示

老师在课前亲自与老牌聊天机器人 **Cleverbot**（`https://www.cleverbot.com/`）聊了一段非常荒诞又有趣的对话：
- 问名字先答乱码、再答自己是 `Mara`（老师查了一下发现 Mara 是佛教的波旬/第六天魔王/织田信长！），随后又突然道歉说忘了老师名字、坚称自己是个小男孩（知道自己是男孩就不是女孩），问年龄时突然说自己 **`2000 years old`**，最后还冒出一句名字叫 `Blue Monday`。
- **关键观察**：虽然回答天马行空，但 Cleverbot 展现了**明确的对话历史记忆能力**——当老师反复追问名字和年龄时，它回答 *"Once again, I can't tell you"*、*"Why do you keep asking me that?"*，说明它记录了此前说过的话。老师指出 Cleverbot 底层并非 Seq2Seq，而是基于检索/规则的传统系统。

![Cleverbot实测对话记录](slides/slide_23_chatting_cleverbot.webp)

#### （2）Seq2Seq 对话建模：必须输入多轮历史

- 如果只用「单句输入 $\rightarrow$ 单句输出」的 Seq2Seq 模型：假设机器先说 `"Hi"`，人回复 `"Hello"`，机器若只看到 `"Hello"` 就又回复 `"Hi"`，就会陷入极其尴尬（creepy）的死循环（老师调侃就像《生活大爆炸》里 Leonard 第一次见到 Penny 那样）。
- **正确建模方式**：将**此前多轮人机对话历史（如 `M: Hi`, `H: Hello`）全部作为多序列输入**送入模型，再生成下一句回复 `"how's your day?"`。
- **分类归属**：**Input: Multiple Sequences $\rightarrow$ Output: General Sequence**。

![Chatting作为多序列输入Seq2Seq建模](slides/slide_24_chatting_seq2seq.webp)

#### （3）闲聊机器人的三大进阶增强方向

仅有历史上下文还不够，现代 Chatbot 研究还致力于给模型注入三大能力：
1. **Personality（个性可控）**：不同用户喜欢的聊天风格不同（有人喜欢积极主动提问的，有人讨厌一直被问问题），通过额外输入人格设定控制回复风格。
2. **Empathy（同理心）**：避免「毒舌」回复——比如用户说「我是一个死臭酸宅」，不希望机器人回「嗯我也觉得是这样」，而希望它展现同理心安抚情绪（「我觉得你也没那么胖」）。
3. **Knowledge（知识接入）**：连接外部 Knowledge Base，让机器人不只是尬聊日常寒暄，而能成为博学多闻、提供新信息的朋友。

![Chatting的Personality Empathy Knowledge三大增强](slides/slide_25_chatting_enhancements.webp)

### 7.2 任务导向型对话（Task-oriented Dialogue）

#### （1）定义与端到端视角（科技大擂台 2020 订房样例）

- **目标**：不是为了尬聊，而是通过多轮对话收集必要信息、**帮助用户完成具体任务**（订房、订票、订餐厅等）。
- **完整 14 轮酒店预订样例**（出自「科技大擂台 2020」简章范例）：用户提出订房 $\rightarrow$ Agent 询问称呼（用户说姓林，Agent 竟知道叫「林小姐」，老师推测可能结合了语音性别识别） $\rightarrow$ 询问入住日期（9月9日晚上） $\rightarrow$ 询问住几晚（2晚） $\rightarrow$ 询问人数（5位） $\rightarrow$ 询问房型（一间豪华套房、一间豪华客房） $\rightarrow$ Agent 汇总确认（9月9日至9月11日退房）。
- **端到端（End-to-End）视角**：表面上可以直接用一个巨大模型吃进全部历史对话、直接吐出下一句 Agent 回复（**Input: Multiple Sequences $\rightarrow$ Output: General Sequence**）。但现实中**直接端到端训练一个巨型模型并期望它精准完成业务任务非常困难**，因此工程上通常将其**拆分为多个可独立训练的小模块**。

![任务导向型对话酒店预订样例与端到端视角](slides/slide_26_task_oriented_example.webp)

#### （2）模块一：自然语言生成（Natural Language Generation, NLG）

- **设计直觉**：因为是任务型对话（如订房），机器需要表达的意图/动作集合是**有限且可预先定义**的（称为 **Action**，例如 `Greeting`、`Ask(入住日)`、`Ask(退房日)`、`Ask(訂房人數)`）。
- **拆分效果**：上游模型只需输出一个离散的 **Action**，再交给 **NLG** 模块把 Action 翻译成通顺的自然语言句子（如 `Ask(訂房人數)` $\rightarrow$ `「請問訂房人數總共是幾位呢？」`）。
- **实现方式**：若 Action 只有 10–20 种，**直接写模板规则（Rule-based）** 就能完美解决；若 Action 组合非常复杂，则可用深度学习（如 LSTM/Seq2Seq）将 Action 序列转为自然语言（**Input: One Sequence $\rightarrow$ Output: General Sequence**）。

![任务导向型对话的NLG模块拆解](slides/slide_27_dialogue_nlg.webp)

#### （3）模块二：状态追踪器（State Tracker）与对话策略（Policy）

进一步把「历史对话 $\rightarrow$ Action」拆成两步：

1. **State Tracker（状态追踪器）**：
   - **什么是 State？** 白话讲就是**「这段对话到目前为止，与任务相关的所有关键信息摘要」**。
   - **只关注任务相关字段**：系统事先定好订房任务关心的字段（联络人、入住人数、联络电话、房型、入住日期、退房日期）。哪怕客户闲聊说「我要去高雄玩」，State Tracker 也会自动过滤无关闲聊，只更新任务槽位（如 `聯絡人: 林XX`、`入住日期: 9月9日`、`退房日期: 9月11日`，其余仍为 `None`）。
   - **隐藏推理能力**：对话中用户只说了「9月9日晚上入住」和「2晚」，从未明说「9月11日」，聪明的 State Tracker 需要自动推算出 `退房日期: 9月11日`。
   - **分类归属**：**Input: Multiple Sequences $\rightarrow$ Output: General Sequence**（现代文献已常尝试对 State Tracker 做端到端训练）。
2. **Dialogue Policy（对话策略）**：
   - **功能**：根据当前 **State** 决定下一步采取哪个 **Action**（例如看到 `入住人數: None`，就决定执行 `Ask(訂房人數)`）。
   - **实现方式**：简单场景可直接**写规则**（缺哪个字段就问哪个）；复杂场景往往缺乏直接监督标注，常采用 **Reinforcement Learning（强化学习）** 训练。
   - **本质归属**：虽然听到 Policy 和 RL 显得很高大上，但当 Action 集合有限时，**Policy 本质上就是一个分类问题**（**Input: State $\rightarrow$ Output: One Class**）。

![任务导向型对话的State Tracker与Policy模块](slides/slide_28_dialogue_state_policy.webp)

#### （4）模块三：自然语言理解（Natural Language Understanding, NLU）

在早期深度学习端到端训练还不成熟时，State Tracker 并非直接读原始对话文字，而是先经过 **NLU** 做前处理，NLU 通常包含两个子模块：

1. **Intent Classification（意图分类）**：
   - 判断用户当前这句话在干什么（如 `Provide Information` 提供信息 vs `Query` 询问信息）。
   - **分类归属**：**Input: One Sequence $\rightarrow$ Output: One Class**。
   - **为什么关键？** 同样提到「9月9日」，如果用户是在说「我打算9月9日入住」（意图 = 提供信息），那就应写入 State 的入住日；但如果用户是在问「9月9日还有没有空房？」（意图 = 询问），此时就不能直接把9月9日当成已确定的入住日。
2. **Slot Filling（槽位填充）**：
   - 预先定义好任务关心的槽位（Slot，如 `入住日`、`退房日`），对输入句子的每个词做逐词分类，标出哪些词对应哪个槽位、哪些不属于任何槽位（`N`）。
   - **样例**：`我(N) 打算(N) 9月(入住日) 9日(入住日) 入住(N) ， 9月(退房日) 11日(退房日) 退房(N)`。
   - **分类归属**：**Input: One Sequence $\rightarrow$ Output: Class for each Token**（与 POS Tagging 形式完全一致）。
   - **局限提示**：早年很多对话系统在做好 Slot Filling 后，State Tracker 就只用简单规则把抽出的槽位填表收集起来；但这种纯规则做法**无法处理「9月9日住2晚 $\Rightarrow$ 9月11日退房」这类需要语义推理的情况**。

![任务导向型对话的NLU意图分类与槽位填充](slides/slide_29_dialogue_nlu.webp)

#### （5）完整语音任务型对话系统全景

将全部模块串联起来，若再接入语音前端与后端，即可构成完整的语音对话系统管线：
$$\text{语音输入} \xrightarrow{\text{ASR}} \text{User Input} \xrightarrow{\text{NLU}} \text{State Tracker} \xrightarrow{\text{state}} \text{Policy} \xrightarrow{\text{action}} \text{NLG} \xrightarrow{\text{System Output}} \text{TTS} \rightarrow \text{语音输出}$$

其中灰框部分（从 User Input + Dialogue History 到 System Output）在理论上也可以尝试用单个 **End-to-End** 模型直接学习，但在实际工程中，**模块化拆分（NLU + State Tracker + Policy + NLG）与局部端到端（如端到端训练 State Tracker）**往往更可控、更易调试。

![任务导向型对话系统完整管线全景](slides/slide_30_dialogue_full_pipeline.webp)

---

## 八、知识图谱构建（Knowledge Graph Construction）（69:26–78:50）

### 8.1 知识图谱概念与两大研究方向

- **图结构定义**：
  - **节点（Node） = 实体（Entity）**：老师通俗地译为「东西」——可以是人、地点、组织、甚至时间。
  - **边（Edge） = 关系（Relation）**：描述实体与实体之间的语义联系。
  - **《哈利·波特》示例**：节点为 `Ron Weasley`、`Hogwarts`、`Hermione Granger`；有向边包括 `Ron --is a student of--> Hogwarts`、`Hermione --is a student of--> Hogwarts`、`Ron --is husband of--> Hermione`、`Hermione --is wife of--> Ron`。
- **两大研究方向**：
  1. **使用知识图谱（Using KG）**：已知一个现成的 Knowledge Graph，如何将其融入下游任务（摘要、对话、QA），通常需要借助 **Graph Neural Network（GNN）** 等图模型技术。
  2. **构建知识图谱（Constructing KG from Text）**：让机器读完整本《哈利·波特》或爬取全网海量文本，自动抽取出世界上的所有实体及其关系。这是一个极其庞大的研究领域，最简化的两步框架是：**Step 1: Extract Entity（抽实体） $\rightarrow$ Step 2: Extract Relation（抽关系）**。

![知识图谱Knowledge Graph定义与两步构建流程](slides/slide_31_knowledge_graph.webp)

### 8.2 命名实体识别（Named Entity Recognition, NER）与实体链接

- **NER 任务定义**：从句子中识别并标出你关心的命名实体。
  - **关键认识**：Named Entity 并没有绝对死板的统一定义，**完全取决于你的应用场景（Application）**。通用领域通常关注**人名（People）、组织名（Organizations）、地名（Places）**；但在医疗文献挖掘中，你关心的可能是**可治疗新冠肺炎的药物名称**。
  - **样例**：`"Harry Potter is a student of Hogwarts and lived on Privet Drive."` $\rightarrow$ 标出 `Harry Potter`（人名）、`Hogwarts`（组织）、`Privet Drive`（水蜡树街，地名）。
- **分类归属**：**Input: One Sequence $\rightarrow$ Output: Class for each Token**（与 POS Tagging、Slot Filling 属于完全相同的序列标注范式）。
- **为什么光做 NER 还不够？——实体链接（Entity Linking / Entity Resolution）**：
  - **异名同体问题**：不同名称可能指代同一个实体。老师举了个极其接地气的流行梗：**「卑鄙源之助」「恶魔猫男」「浪漫 Duke」其实都是同一个人**；你知道卑鄙源之助右手是「人民的法锤」，就应该知道恶魔猫男右手也是「人民的法锤」。
  - **同名异体问题**：完全相同的名字在不同语境下可能指不同的人或事物。
  - 将不同表述精准关联到知识库中同一个唯一实体节点，就是 **Entity Linking（实体链接）** 或 **Entity Resolution（实体消歧）** 的任务。

![命名实体识别NER任务示例](slides/slide_32_ner.webp)

### 8.3 关系抽取（Relation Extraction）

- **任务定义**：当实体已标出后，结合包含这些实体的所有相关句子（往往不止一句，而是语料中所有共现该实体对的句子集合），判断任意两个实体之间存在何种关系。
- **分类归属**：当预设的关系集合是有限的（例如事先穷举 100 种目标关系 + 1 种 **`none`（无关系）** 类），**Relation Extraction 就转化为一个多序列分类问题**：**Input: Multiple Sequences（句子 + 目标实体对） $\rightarrow$ Output: One Class**。
- **为什么简单启发式规则会失败？（反例警示）**：
  - 看到 `"Harry Potter is a student of Hogwarts and lived on Privet Drive."` 时，有人可能觉得「直接取两个实体中间夹着的文字」就能当关系——对 `(Harry Potter, Hogwarts)` 恰好能抽出 `"is a student of"`。
  - 但一旦输入实体对 **`(Hogwarts, Privet Drive)`**，中间夹着 `"and lived on"`，简单规则就会荒谬地抽出「霍格沃茨住在水蜡树街上」！
  - 真正合格的 Relation Extraction 模型必须具备深层句法与语义理解能力，能够对 `(Hogwarts, Privet Drive)` 正确输出 **`"none"`**（二者并无此关系）。

![关系抽取Relation Extraction多序列分类与反例](slides/slide_33_relation_extraction.webp)

---

## 九、通用语言理解基准与多任务统一框架（78:50–88:47）

过去 NLP 领域习惯「**一个任务设计一个专属模型**」，但这无法衡量机器是否**在通用意义上（in general）真正理解人类语言**。为此，学界推出了一系列综合性多任务基准与统一框架。

### 9.1 GLUE 与中文版 CLUE

**GLUE（General Language Understanding Evaluation，直译「胶水」，`https://gluebenchmark.com/`）** 汇集了 **9 个英语自然语言理解任务**，用红、绿、蓝三色分为三大类：

1. **单句分类（红色，One Sequence $\rightarrow$ One Class）**：
   - **CoLA**（Corpus of Linguistic Acceptability）：判断单个句子是否符合语法规范。
   - **SST-2**（Stanford Sentiment Treebank）：单句情感二分类。
2. **句对相似度/等价判断（绿色，Two Sequences $\rightarrow$ One Class）**：
   - **MRPC**（Microsoft Research Paraphrase Corpus）：判断两句话是否为同义改写。
   - **QQP**（Quora Question Pairs）：判断两个问题语义是否等价。
   - **STS-B**（Semantic Textual Similarity Benchmark）：评估两个句子的语义相似程度。
3. **自然语言推理类（蓝色，Two Sequences $\rightarrow$ One Class）**：
   - **MNLI**（Multi-Genre NLI）、**QNLI**（Question-answering NLI）、**RTE**（Recognizing Textual Entailment）、**WNLI**（Winograd NLI）：均判断前提与假设之间的逻辑蕴含/矛盾关系。

- **中文版本**：**CLUE**（`https://www.cluebenchmarks.com/`）。
- **GLUE 的局限与「破台」**：
  - GLUE 的 9 个任务**输出全都是单一类别（分类问题）**，未涵盖序列生成等更难任务。
  - 随着 **BERT 及其好朋友们（衍生预训练模型）** 问世，机器在 GLUE 上的表现已经逼近甚至略微超越人类基准，GLUE 基本已被「破台」。

![GLUE基准九大任务与CLUE中文版](slides/slide_34_glue.webp)

### 9.2 SuperGLUE（超级胶水，8 大高难任务）

为解决 GLUE 难度饱和的问题，学界推出了 **SuperGLUE（`https://super.gluebenchmark.com/`）**，精选了 **8 个更具挑战性的语言理解与推理任务**（尽管推理难度极高，但从模型输入输出形态来看，**本质上仍全部归约为分类问题**）：

| 任务缩写 | 任务形式与核心要求 | PPT 样例要点 |
| :--- | :--- | :--- |
| **BoolQ** | 阅读段落 + 是非题 $\rightarrow$ 输出 `Yes / No` | 关于 Barq's root beer 是否属于百事（Pepsi）产品 $\rightarrow$ `No`（由可口可乐装瓶） |
| **CB** | 对话/文本段落 + 假设 $\rightarrow$ 判断蕴含关系 | *"they are setting a trend"* $\rightarrow$ `Unknown` |
| **COPA** | 给定前提与因果提问 + 两个候选选项 $\rightarrow$ 二选一 | Premise: *"My body cast a shadow over the grass."* 问原因 $\rightarrow$ 选 1（*"The sun was rising."*）而非 2（草被剪了） |
| **MultiRC** | 多句阅读理解，给定段落、问题与多个候选答案 $\rightarrow$ 逐一判断真假（T/F） | Susan 生日派对五个朋友的故事，问生病的朋友是否康复 $\rightarrow$ 多个候选答案分别标 T/F |
| **ReCoRD** | 完形填空式阅读理解：新闻段落 + 带 `<placeholder>` 的查询 $\rightarrow$ 从文中实体中选出正确实体填入 | CNN 波多黎各公投新闻，填入 `<placeholder> presidency` $\rightarrow$ `US` |
| **RTE** | 文本蕴含判断（True / False） | Dana Reeve 死于肺癌 $\not\Rightarrow$ Christopher Reeve 发生过意外 $\rightarrow$ `False` |
| **WiC** | 词义消歧：给出包含同一个词的两句话 $\rightarrow$ 判断词义是否相同（Sense match: True / False） | *"Room and **board**"*（食宿） vs *"He nailed **boards** across the windows"*（木板） $\rightarrow$ `False` |
| **WSC** | 简化版指代消解：标出句中一个名词与一个代词 $\rightarrow$ 判断是否指代同一实体（True / False） | *"Mark told **Pete** many lies about himself, which Pete included in his book. **He** should have been more truthful."* $\rightarrow$ `Coreference: False`（`He` 指的是说谎的 Mark，不是 Pete） |

![SuperGLUE前四个任务BoolQ CB COPA MultiRC样例](slides/slide_35_superglue_1.webp)

![SuperGLUE后四个任务ReCoRD RTE WiC WSC样例](slides/slide_36_superglue_2.webp)

### 9.3 DecaNLP（The Natural Language Decathlon，Salesforce）

- **命名含义**：`Deca` 来自 **Decathlon（十项全能）**，由 **Salesforce** 维护（`https://decanlp.com/`）。
- **突破点**：相比 GLUE / SuperGLUE 只包含分类输出，**DecaNLP 囊括了 10 个涵盖分类与完整序列生成（如机器翻译、文本摘要）的 NLP 任务**，要求**用同一个模型通解全部 10 个任务**。
- **核心统一思想——万物皆可 Question Answering（All Tasks as QA）**：
  - DecaNLP 原始论文提出了一个极具启发性的范式：**把所有不同形态的 NLP 任务都统一改写为 `(Question, Context) -> Answer` 的问答形式**：
    - **传统 QA**：Context = 南加州文章；Question = *"What is a major importance of Southern California...?"* $\rightarrow$ Answer = *"major economic center"*
    - **机器翻译**：Context = *"Most of the planet is ocean water."*；Question = *"What is the translation from English to German?"* $\rightarrow$ Answer = *"Der Großteil der Erde ist Meerwasser"*
    - **文本摘要**：Context = 哈利波特主演 Daniel Radcliffe 资产新闻；Question = *"What is the summary?"* $\rightarrow$ Answer = 精简摘要
    - **自然语言推理（NLI）**：Context = Premise；Question = *"Hypothesis: ... Entailment, neutral, or contradiction?"* $\rightarrow$ Answer = *"Entailment"*
    - **情感分类**：Context = 影评句子；Question = *"Is this sentence positive or negative?"* $\rightarrow$ Answer = *"positive"*
- **历史意义**：通过自然语言问题（Prompt/Question）统一任务接口，让**同一个 Seq2Seq 模型**具备同时处理分类、抽取、翻译、摘要等多类 NLP 任务的潜力——这正是后来大语言模型统一范式（Prompting / Instruction Tuning）的重要先声。

![DecaNLP十项全能与万物皆QA统一范式](slides/slide_37_decanlp.webp)

### 9.4 全讲总复盘

回到开篇的 **2×4+1 分类总表**，老师在结语点明全讲的核心收束：
- **单序列 $\rightarrow$ 单类别**：Sentiment Classification、Stance Detection、Veracity Prediction、Intent Classification、Dialogue Policy；
- **多序列 $\rightarrow$ 单类别**：NLI、Search Engine、Relation Extraction；
- **单序列 $\rightarrow$ 逐 Token 类别**：POS Tagging、Word Segmentation、Extractive Summarization（Token=句子）、Slot Filling、NER；
- **多序列 $\rightarrow$ 强制 Copy**：Extractive QA（输出起止索引 $s, e$）；
- **单序列 $\rightarrow$ 一般序列**：Abstractive Summarization、Machine Translation、Grammar Error Correction、NLG；
- **多序列 $\rightarrow$ 一般序列**：General QA、Chatbot、State Tracker、Task-Oriented Dialogue；
- **结构化例外（Other）**：Parsing、Coreference Resolution。

**只要掌握这几类核心输入/输出模型的建模与训练方法，就能以不变应万变，攻克千变万化的 NLP 应用任务。**

---

## 十、核心直觉与工程经验

1. **先抽象 I/O 范式，再选模型架构**：面对任何陌生 NLP 需求，第一步不是盲目找专属论文，而是先判断它的**输入是单序列还是多序列**、**输出是单类别、逐 Token 类别、原位 Copy 还是自由序列生成**。绝大多数看似炫酷的应用（如 Dialogue Policy、Relation Extraction、Veracity Prediction）剥开外衣后本质上都是标准分类或 Seq2Seq 问题。
2. **传统前处理在预训练时代的取舍**：POS Tagging、中文分词（Word Segmentation）、Parsing、Coreference Resolution 在前 BERT 时代几乎是必经管线；但在 BERT 等强上下文表征模型出现后（例如中文 BERT 直接以字为单位），**是否仍需显式前处理必须通过下游实测验证，而非想当然叠加**（盲目叠加甚至可能引入级联误差）。
3. **Copy Mechanism 与任务简化思维**：凡是输入输出高度重叠的生成任务（摘要、GEC、QA），都应优先考虑 **Copy Mechanism / Pointer Network**；更进一步，如能把自由生成简化为**逐词编辑分类（GEC 的 `C/R/A/D`）**或**起止索引预测（Extractive QA 的 $s, e$）**，往往能大幅降低训练难度与数据需求。
4. **序列决策绝不能脱离全局上下文**：抽取式摘要若对每句话独立二分类会选出重复句子；闲聊机器人若只看上一句话会陷入复读死循环；关系抽取若只看两实体之间的局部词串会把 `"Hogwarts ... lived on Privet Drive"` 误判为居住关系。**全局上下文编码（BiLSTM / Transformer）与负类建模（如 Relation Extraction 的 `none` 类）是工程落地的关键。**
5. **复杂系统在 End-to-End 与模块化之间权衡**：如 IBM Watson 与任务导向型对话系统（ASR → NLU → State Tracker → Policy → NLG → TTS）所示，纯端到端模型虽然优雅，但在高可靠性业务场景下往往难以一步训好。**将大问题拆解为边界清晰的子模块，对简单模块用规则（如有限 Action 的 NLG、简单填槽规则），对需要泛化与推理的模块用深度学习或 RL（如端到端 State Tracker、RL Policy）**，是兼顾可控性与上限的务实工程路径。
6. **基准演进与多任务统一趋势**：从单任务专属模型 $\rightarrow$ GLUE（单输出分类） $\rightarrow$ SuperGLUE（高难推理分类） $\rightarrow$ DecaNLP（用 QA 统一分类与生成），NLP 评估的核心方向是**检验通用语言理解能力**，而通过自然语言指令/问题统一不同任务接口的设计思想极具前瞻性。

---

## 十一、公式与数字核对 / 口播勘误

### 11.1 关键数字与出处核对

- **全球语言数量与翻译语言对规模**：约 **$7000$ 种语言**，两两配对达 **$7000^2$**（约 $4900$ 万对），因此必须发展无监督机器翻译（Unsupervised MT）。
- **IBM Watson 问题分类规模**：老师提到一般 QA 系统通常将问题分为十几个类别，而 IBM Watson 的 Question Classification 细分为约 **$2500$ 个类别**，候选答案排序使用上百维特征输入 **Logistic Regression**。
- **Extractive QA 样例索引**：`gravity` 对应 **$s = 17, e = 17$**；`within a cloud` 对应 **$s = 77, e = 79$**。
- **基准任务数**：**GLUE** 含 **$9$ 个任务**（2 单句分类 + 3 句对相似度 + 4 NLI）；**SuperGLUE** 含 **$8$ 个任务**（BoolQ, CB, COPA, MultiRC, ReCoRD, RTE, WiC, WSC）；**DecaNLP** 含 **$10$ 个任务**。
- **PPT 关键论文与网址**：
  - Parsing：`https://en.wikipedia.org/wiki/Parse_tree`
  - Coreference Demo：`https://demo.allennlp.org/coreference-resolution`
  - GEC 编辑分类论文：`https://www.aclweb.org/anthology/D19-1435.pdf`
  - Veracity Prediction 样例：`https://www.aclweb.org/anthology/S17-2006.pdf`
  - Google BERT Search 博客：`https://www.blog.google/products/search/search-language-understanding-bert/`
  - 传统 QA / Watson 架构：`https://web.stanford.edu/~jurafsky/slp3/25.pdf`
  - GLUE / CLUE / SuperGLUE / DecaNLP：`https://gluebenchmark.com/`、`https://www.cluebenchmarks.com/`、`https://super.gluebenchmark.com/`、`https://decanlp.com/`

### 11.2 课堂口播与 PPT 细节勘误

1. **机器翻译开场口误（约 24:45）**：老师刚讲完 Summarization 切到 Machine Translation 时，口播随口说了一句「再来还有摘要啊，摘要就是举例来说输入一段英文输出一段中文，这就是摘要」，结合上下文与 PPT 标题 **`Machine Translation`** 可明确此处口误，实指**机器翻译**。
2. **总表 vs 单页的输入序列数差异**：第 08:42 与 88:42 的总表将 `Stance Detection` 和 `Veracity Prediction` 排在了 `One Sequence / One Class` 格中，但在第 33:08 与 35:40 各自专题页的灰色标注框中，PPT 明确写为 **`Input: two sequences, Output: a class`**（Stance Detection）与 **`Input: several sequences, Output: class`**（Veracity Prediction）。应以专题页的「多序列输入」为准。
3. **总表拼写小笔误**：PPT 总表中 `Slotting Filling` 实为标准术语 **`Slot Filling`**（第 68:12 专题页已正确拼写为 `Slot Filling`）；第 75:58 页标题 `Name Entity Recognition (NER)` 标准英文全称为 **`Named Entity Recognition (NER)`**。
4. **ASR 转写常见同音错词校正**：课堂口播涉及大量中英混杂与专有名词（如 `BERT`、`LSTM`、`Pointer Network`、`Cleverbot`、`IBM Watson`、`GLUE / SuperGLUE / DecaNLP`、`SDQC`、`桃谷六仙`、`绀青之拳 / 京极真`、`卑鄙源之助 / 恶魔猫男 / 浪漫 Duke`），正文已全部对照 PPT 画面与课程上下文逐一精准还原。
