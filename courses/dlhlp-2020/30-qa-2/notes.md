# 李宏毅 DLHLP 2020 第 30 讲：Deep Learning for Question Answering (2/2)

- 课程：台大《Deep Learning for Human Language Processing》（DLHLP 2020）
- 讲者：李宏毅（Hung-yi Lee）
- 视频：https://www.youtube.com/watch?v=h_Lptoq8spQ
- 时长：1:13:07
- 本讲位置：承接上一讲《Question Answering (1/2)》结尾的通用 QA 架构，按**问题难度**把问答分成三类来讲：简单问题（Match & Extract）、复杂问题（Reasoning / Multi-hop）、对话式问答（Dialogue QA），最后讨论「排行榜上超过人类」是否等于真的会答题。

> 说明：开放域问答、DrQA 等检索式设定属于上一讲已经铺垫的内容。本讲开场只回顾通用架构，随后进入三类问题。下文以本讲实际讲授为准。

---

## 目录

1. 承接上一讲：通用问答架构
2. 三类问题总览
3. 简单问题：Match & Extract
4. Query-to-context Attention
5. Context-to-query Attention 与 BERT 之前的经典模型
6. 双向注意力：BiDAF、Dynamic Coattention、QANet
7. BERT 如何把过去的注意力机制收进同一套结构
8. 复杂问题：需要推理，不能只靠匹配抽取
9. Multi-hop：Memory Network、ReasoNet、Graph Neural Network
10. 对话式问答：CoQA、QuAC 与跨问题传递历史
11. 问题真的解决了吗：排行榜、消融与数据集偏差
12. 核心直觉与工程经验
13. 公式与数字核对 / 口播勘误

---

## 1. 承接上一讲：通用问答架构

![通用问答架构：知识源、问题、注意力与答案模块](slides/slide_01.webp)

老师开场说：「我们上次讲到这个地方。」画面是上一讲留下的通用 QA 框架：

- **Knowledge source**（知识源）可以是文档、网页、音频或视频。
- **question** 进入 **Module for Question**。
- 知识源进入 **Module for Source**。
- 两边通过 **Attention** 交互。
- **Module for Answer** 输出 answer。

答案的形态并不固定，右上角列出四种：

| 答案形态 | 含义 |
|---|---|
| word | 一个词，常见于把问答当成分类 |
| span in source | 知识源里的一段连续文字，SQuAD 一类抽取式问答 |
| correct choice | 从给定选项中选出正确项 |
| paragraph | 一整段，或需要生成的较长答案 |

接下来要讲的，不是再换一种答案格式，而是**问题本身有多难**，以及不同类型问题各自可能的解法。

---

## 2. 三类问题总览

![三类问题由上到下难度递增](slides/slide_02.webp)

老师把接下来要讲的问题分成三大类，**由上到下由简单到越来越难**：

1. **Simple Question: Match & Extract**（简单问题：匹配再抽取）
2. **Complex Question: Reasoning**（复杂问题：需要推理）
3. **Dialogue QA**（对话式问答）

左侧红色箭头标着 **Difficulty**，箭头向下，表示难度递增。

---

## 3. 简单问题：Match & Extract

![SQuAD 风格例子：先匹配关键词，再抽出答案](slides/slide_03.webp)

这里的 **simple** 不是说题目对人都简单，而是说：**这类问题只需要两步就可以解决**。

1. **Match（匹配）**：找出文章里哪些段落、哪些句子出现了问题中的关键词。
2. **Extract（抽取）**：在这些句子里抽出某一个词或某一段，作为答案。

### 3.1 SQuAD 例子

右边是 SQuAD 里很标准的文章和问题。文章大意是：

> In meteorology, **precipitation** is any product of the condensation of atmospheric water vapor that falls under **gravity**. The main forms of precipitation include drizzle, rain, sleet, snow, **graupel** and hail. Precipitation forms as smaller droplets coalesce via collision with other rain drops or ice crystals **within a cloud**. Short, intense periods of rain in scattered locations are called "showers".

第一个问题：

> What causes precipitation to fall?

即使不知道 precipitation 是什么也没关系。可以先把文章里出现这个词的位置圈出来，它出现了不止一次。再看问题里另一个比较重要的词 **fall**，它也出现在文章里。问题中两个比较重要的词落在同一句：

> ... condensation of atmospheric water vapor that falls under **gravity**.

于是从这一句抽出 **gravity**，这就是正确答案。

同一页还给出另外两问，用来说明 SQuAD 的许多题都可以这样解：

- What is another main form of precipitation besides drizzle, rain, snow, sleet and hail? 答案是 **graupel**。
- Where do water droplets collide with ice crystals to form precipitation? 答案是 **within a cloud**。

**Match 的意思**：看文章里有没有哪些段落、哪些句子，出现了问题里的关键词。  
**Extract 的意思**：在匹配到的句子里，找出某一个词汇当作答案。  
先 match 找出重要句子，再 extract 把词抽出来，就结束了。

---

## 4. Query-to-context Attention

### 4.1 问题压成一个向量

![Query-to-context Attention：用注意力做匹配，用加权和做抽取](slides/slide_04.webp)

这类简单问题用神经网络实现时，经典做法是 **query-to-context attention**（问题到上下文的注意力）。

流程：

1. 知识源通常是一篇文章，丢进 **Module for Source**。文章里的每一个 token、word 或 sentence（取决于选用的单位）变成一个 embedding。
2. 问题丢进 **Module for Question**，输出**一个**向量，代表整个问题。
3. 在还没有 Transformer 的年代，source 这边常用双向 LSTM；问题这边可以用一个 LSTM 把问题读完，取出最后一个 time step 的 embedding。
4. 如果是今天，可能会用 Transformer：每个 token 都有 embedding；若只要一个向量，可以取 **CLS** 那个 token 的 embedding。

总之：**知识源变成一排 vector，问题变成一个 vector。**

### 4.2 注意力就是在做 match

用这个 query vector 和文章里的每一个 embedding 计算相似度，得到 attention weight $\alpha_1,\ldots,\alpha_5$。这些权重表示各位置与问题的相似度。**计算相似度，就是在做 match**：找出和问题有关的词汇出现在文章的哪些部分。

### 4.3 加权和就是在做 extract

把这些权重对向量做 weighted sum，得到一个新向量，再交给 **Module for Answer**。

图上特别标出：

$$
\text{Extract}\sum_{n=1}^{5}\alpha_n x^n
$$

注意一个工程细节：**算 matching 用的向量，和做 weighted sum 用的向量，不一定是同一组。**

- 蓝色向量用来和问题计算 attention，得到 $\alpha$。
- 绿色向量才是被 $\alpha$ 加权求和的对象。
- source module 因此可以产生两组向量，每组都是每个 token 一个 vector。

得到加权后的向量后，再看 answer module 怎么把答案找出来。

### 4.4 Answer module 取决于题型

如果是 bAbI 那种答案只是一个单词的任务，answer module 就是一个 **classifier**，根据这个向量选出正确的词。

如果是 SQuAD 这种题型，answer module 必须找出一个 **time span**（起止位置）。在 BERT 之前，answer module 可能是一个 LSTM。

所以，用 query-to-context attention，就可以做到 match，再配合抽取，有机会解这种只要 match 和 extract 就能解的简单问题。

### 4.5 End-to-end Memory Network

![End-to-end Memory Network：query-to-context attention 的早期代表](slides/slide_05.webp)

这种 QA 模型的起源非常早。第一个使用 query-to-context attention 的模型，是 **End-to-end Memory Network**（Sukhbaatar et al., NIPS 2015）。老师称之为上古神兽：五年前的东西，在深度学习领域已经显得很古老。

图和刚才的示意图几乎一样：

- 问题进来，文章进来。
- 当时不是以 token 或 word 为单位做 embedding，而是以 **sentence** 为单位，每个句子一个向量。
- 有两个 transform：一个制造**拿来算 matching** 的向量，另一个制造**拿来做 weighted sum** 的向量。
- 根据 question 算出 attention weight，再和用于加权和的向量做 weighted sum，得到新向量 $o$。
- 把 $o$ 和原来的问题表示 $q$ **加起来**，一起丢进 answer module，得到答案。

End-to-end Memory Network 最早用在 bAbI 上，所以把 QA 当成 **classification**：预测正确的答案是哪个词汇就结束了。

### 4.6 问题也是一排向量时：逐词 attention 再取 max

![Query-to-context Attention v2：问题有多个向量时，对同一位置取 max](slides/slide_06.webp)

问题不一定只用一个向量表示。它也可以和知识源一样，是一排向量：问题里每个 token 一个 embedding。这时 query-to-context attention 有不同做法。老师举一个常见做法：

1. 问题的第一个向量对文章做 attention，得到一排 attention weight。
2. 第二个向量再做一次，得到另一排。
3. 第三个向量再做一次，又得到一排。

于是文章里每个位置都有多个 attention weight。用哪一个？可以做 **max**：在这些 $\alpha$ 里取最大的那个，代表这个位置。

图上写成：

$$
\max
\begin{bmatrix}
\alpha_1^3 & \alpha_2^3 & \alpha_3^3 & \alpha_4^3 & \alpha_5^3 \\
\alpha_1^2 & \alpha_2^2 & \alpha_3^2 & \alpha_4^2 & \alpha_5^2 \\
\alpha_1^1 & \alpha_2^1 & \alpha_3^1 & \alpha_4^1 & \alpha_5^1
\end{bmatrix}
\qquad
\sum_{n=1}^{5}\alpha_n x^n
$$

每一列对应文章的一个位置，每一行对应问题的一个向量。对每一列取 max 之后，每个位置只剩一个 $\alpha$，再做 weighted sum，得到一个向量，交给 answer module。

### 4.7 VQA 例子：word-guided attention

![VQA 中的 query-to-context attention v2：对多个词的注意力图取 max](slides/slide_07.webp)

文献例子来自 VQA（Visual Question Answering）：给机器看一张图，再问一个问题，例如猫有没有在篮子里面，希望它给出正确答案。出处是 Xu et al., CVPR 2016。

做法：

1. 图片先通过 **CNN**。图片上每一个位置都被一个向量表示。
2. 每个位置的向量做两种不同的变换：一种拿来做 **match**，另一种拿来做 weighted sum，也就是 **extract** 资讯。
3. 问题是一排文字，每个文字一个 embedding，所以问题是一个 vector sequence。
4. 用问题去和图片各区域的 matching 向量计算 attention。图中右下角位置的 attention 比较大，表示那里特别需要关注。
5. 用 attention weight 对另一组向量做 weighted sum，抽出一个向量，再和问题表示 $Q$ 相加，经过 answer prediction 得到答案。

VQA 通常被当成分类问题，直接输出一个词。这个例子要输出的是 **no**。

这篇 CVPR 2016 用的就是刚才的 v2：问题被表示成 $T$ 个向量，每个向量都去算一组 attention，得到 $T$ 组 attention。再对同一位置取 **max**，得到最终 attention，然后 softmax 成 $W_{att}$。

直觉：问题若是 *Is there a cat in the basket?*，**cat** 和 **basket** 是关键词。输入 cat 时，猫的位置 attention 较大；输入 basket 时，篮子的位置 attention 较大。做 max 之后，猫和篮子都会被 attend 到。机器既知道猫在哪，也知道篮子在哪。

---

## 5. Context-to-query Attention 与 BERT 之前的经典模型

### 5.1 反过来：用文章去看问题

![Context-to-query Attention：文章每个位置从问题里取出不同资讯](slides/slide_08.webp)

刚才是用 query 对 context（知识源）做 attention。也可以反过来，用 **context 对 query** 做 attention。

- context 里每个 token 有一个 embedding。
- 用这个 embedding 对 question 里的每一个 embedding 做 attention，得到一组 attention weight $\alpha_1,\alpha_2,\alpha_3$。
- 用这些权重做 weighted sum，得到一个黄色向量。图上是 $\sum_{n=1}^{3}\alpha_n x^n$。
- 再把黄色向量和「正在做 attention 的那个 context embedding」结合起来。

结合方式在文献里有很多花式做法：

- 直接相加；
- element-wise 相乘；
- 直接拼接；
- 把上述方法都用上，拼成一个很大的向量。

结合之后，蓝色向量变成绿色向量。**绿色向量里带有来自 question 的资讯。**

文章里每个蓝色向量都会对问题做 attention。问题这一排向量是一样的，但 source 的每个向量不同，所以每个位置算出的 attention 不同，weighted sum 的结果不同，结合后的绿色向量也不同。

**Context-to-query attention 的作用**：把 query 的资讯加到文章的这些 embedding 里。每个位置从问题里取出来的资讯可以不一样。加上问题资讯之后，这一排 embedding 变成绿色的一排，再交给 answer module。

在 SQuAD 这类任务上，**context-to-query attention 是 BERT 之前相当主流的解法**。下面几个经典模型，老师说当作化石看名字和要点即可，不逐层细讲。

### 5.2 R-Net：Question-Passage Matching 与 Passage Self-Matching

![R-Net：问题到文章的匹配，以及文章内部的 self-matching](slides/slide_09.webp)

**R-Net**（Wang et al., ACL 2017）做了刚才的 context-to-query attention。

结构从下到上：

1. **Question & Passage Encoding**：问题和文章都同时使用 **word embedding** 和 **character embedding**。
2. **Question-Passage Matching（QP attention）**：文章里的每个 embedding 都去对 question 做 attention，抽出问题里的资讯。来自 question 的资讯和来自 passage 的资讯 **concatenate** 在一起。
3. **Passage Self-Matching（PP attention）**：文章内部，每个向量都和其他向量互相做 attention，抽出资讯。
4. **Answer Prediction**：输出每个 token 是 begin 的概率 $P(\text{Begin})$，以及是 end 的概率 $P(\text{End})$，从而抽出答案 span。answer module 也会看 question 这边的资讯。

为什么要 self-matching？当年 R-Net 的说法是：输入是一整篇文章，太长了，模型在处理某个 token 时可能不知道整篇文章的内容。让每个 token 都对其他 token 做 attention，处理每个 token 时就能了解整篇文档。

R-Net 把这招叫做 **self-matching**。从现在的观点看，**self-matching 就是 self-attention**。R-Net 发表于 2017 年 ACL，当时 *Attention Is All You Need* 甚至还没有出现，人们还不知道 self-attention 这个词，所以用了 self-matching 这个名字。

### 5.3 FusionNet：多层 fully-aware attention 与 self-boosted fusion

![FusionNet：多层问题表示上的 fully-aware attention，以及 self-boosted fusion](slides/slide_10.webp)

另一个知名模型是 **FusionNet**（Huang et al., ICLR 2018）。老师提到，这是台大一位同学去微软实习时做的。

它也有 context 对 question 的 attention，但问题会经过很多层，得到**不同 level** 的 question embedding。context 不会只对一种问题表示做 attention，而是对多种不同层级的问题表示都做 attention，再把不同层级的结果综合起来。图上标了：

- Fully-Aware Multi-level Fusion
- 3-Level Fully-Aware Attention
- 7-Level Fully-Aware Attention
- Concat w/ Multi-level Q Infor.

在得到答案之前，还有一个结构叫 **Fully-Aware Self-Boosted Fusion**。所谓 self-boosted fusion，**也是 self-attention**。当时还不知道 self-attention 这个词，类似机制有各种名字；FusionNet 把它叫做 self-boosted fusion。图上注明：The above can be used to capture long range info. 细节老师没有展开，建议自己看论文。

---

## 6. 双向注意力：BiDAF、Dynamic Coattention、QANet

### 6.1 BiDAF：两个方向都用

![BiDAF 的 Query2Context 与 Context2Query](slides/slide_11.webp)

query-to-context 和 context-to-query 哪个比较好？**不必比较，两种都用。**

**Bi-directional Attention Flow**，缩写 **BiDAF**（Seo et al., ICLR 2017），两种 attention 都用。

图中 $h_1$ 到 $h_T$ 是 context，$u_1$ 到 $u_J$ 是 query。

- **Query2Context**：query 有多个向量时，对应前面 query-to-context 的第二种形态。query 的每个向量都和 context 的每个向量计算 attention，context 的每个位置得到一排 attention weight，再沿 query 方向做 **Max**，选出代表该 context 位置的权重。
- **Context2Query**：每个 context vector 用 query 的各个向量做 attention，再 weighted sum，把 query 资讯和该 context 位置的资讯并在一起。这里对 query 方向做 **Softmax**。

### 6.2 BiDAF 整体结构，以及先找 start 再找 end

![BiDAF 网络：字符与词嵌入、双向注意力流、先预测 Start 再预测 End](slides/slide_12.webp)

BiDAF 从下到上：

1. **Character Embed Layer**：把 character sequence 通过 CNN 加 max pooling，得到 character embedding。
2. **Word Embed Layer**：每个词的 word embedding。
3. 两者并起来作为模型输入。老师说，这给人一种 BERT 时代之前的历史感。
4. **Contextual Embed Layer**：用 LSTM 得到上下文表示。
5. **Attention Flow Layer**：同时做 Query2Context 和 Context2Query，得到 $g_1,\ldots,g_T$。
6. **Modeling Layer**：再经过 LSTM，得到 $m_1,\ldots,m_T$。
7. **Output Layer**：预测 **Start** 和 **End**。

一个小设计：**先找出起始位置，再根据起始位置找出结束位置。** Start 用 Dense + Softmax；End 用 LSTM + Softmax，并且依赖已经得到的 start 信息。

这个设计合理：起始和结束通常很靠近。尤其在 SQuAD 里，**答案通常不会超过 5 个词汇**。如果已经找到起始位置，结束位置往往就在起始位置之后的 5 个词之内。所以过去不少 QA 模型都是先找 start，再找 end。

### 6.3 Dynamic Coattention Networks：第三种组合方式

![Dynamic Coattention Networks：先 query 到 document，再 document 到 query](slides/slide_13.webp)

另一个同时使用两个方向的模型是 **Dynamic Coattention Networks**（Xiong et al., ICLR 2017）。图很密，老师说听不懂也没关系，重点是：除了 BiDAF，两个方向的 attention 还有别的用法。

示意中，query 用 3 个向量表示，document / context 用若干向量表示。

1. 先做 **query to document attention**：query 的每个向量都去对 document 做 attention，各自 weighted sum 抽出一个向量。query 有几个向量，就抽出几个向量。这是 query-to-document 的**第三种**做法，和前面两种都不一样。这些结果合成 **New query**。
2. 再做 **document to query attention**：document 的各个向量分别对这组新的 query 向量做 attention，weighted sum 得到另一组向量。
3. 把新资讯和旧的 document 资讯拼接，得到新的 document embedding。
4. 再用 attention 相关模块和双向 LSTM，找出最终答案。

只需要记住：**context-to-query 和 query-to-context 用起来有各种各样的变化。**

### 6.4 QANet：BERT 家族之外的最后一道荣光

![QANet：不用 RNN，用卷积加 self-attention](slides/slide_14.webp)

**QANet**（Yu et al., ICLR 2018）和刚才的模型没有本质差异：

- 文章和问题各自先做 embedding。
- 再做 **Context-Query Attention**。名字里没有写双向，但这里 **context-to-query 和 query-to-context 两个方向都用了**。
- 之后经过多层网络。answer module 比较复杂，有很多层，分别预测 Start Probability 和 End Probability。

QANet 和过去模型不一样的地方：它已经进入 2018 年，那时已经知道 self-attention。所以 **QANet 不用 RNN**，靠 self-attention 考虑整篇文章或整个问题的资讯。右侧 One Encoder Block 里是卷积、self-attention 和 feedforward，并带残差与 LayerNorm。

老师认为 QANet 是 **「BERT 家族之外的最后一道荣光」**。它在 SQuAD 上得到很好的结果。BERT 出来以后，就再也没有人提这些过去的模型了。QANet 是最后一个没有使用 BERT 的知名模型。老师甚至说，当时 BERT 一出来，如果手上的研究还没投出去，不是 BERT 的工作就很难再被会议接受。随后进入大家熟悉的 BERT 时代。

---

## 7. BERT 如何把过去的注意力机制收进同一套结构

![BERT 做抽取式问答：知识源与问题用 SEP 拼接，预测 start 和 end](slides/slide_15.webp)

BERT 怎么解 QA？

1. 在 knowledge source 和 question 中间放一个特殊 token **SEP**，表示两者的分界。
2. 把知识源和问题一起丢进 BERT。
3. 知识源得到一排 embedding，问题也得到一排 embedding。
4. Answer module 在这些 embedding 里找出 **start** 和 **end**。若是 SQuAD 这种题型，就用 start 和 end 确定答案 span。

为什么 BERT 的 performance 会好？前面铺那么长的历史，就是为了说明这一点。

BERT 里有非常大量的 **self-attention layer**。这些 self-attention 可以做到：

- **Context-to-query**：context 的内容会去 attend question 的内容。
- **Query-to-context**：question 的内容也会去 attend context 的内容。
- 过去论文里的 **self-matching** 和 **self-boosting**：过去不知道 self-attention 这个名字，所以叫 self-matching 或 self-boosting，其实就是 self-attention。BERT 里有很多层，等于做了很多次 self-matching / self-attention。

过去这些 module 不一定同时出现在同一个模型里。**在 BERT 里，这些可以想象到的 attention 通通都有。**

所以把过去的模型当化石拿出来，是为了看 QA 一路怎么演化到 BERT。从 BERT 回头看过去的模型，会发现 BERT 里有过去模型都有的机制。BERT 是新模型，但它的机制是过去 QA 模型流淌下来的血脉，并且结合了过去 QA 模型里的各种机制，难怪可以得到最好的结果。

幻灯片上的总结是：**你想要的 BERT 裡面通通都有了！**

---

## 8. 复杂问题：需要推理，不能只靠匹配抽取

![进入复杂问题：Complex Question: Reasoning](slides/slide_16.webp)

前面讲的是 simple question。这种简单问题已经不能满足需求，人们期待机器能解更复杂的问题，也就是**做到推论**。

简单说，**更复杂的问题，就是没办法直接用 match and extract 解的那些问题。**

### 8.1 Qangaroo：跨文档跳跃

![Qangaroo：Hanging Gardens 在哪个国家，需要跨文档推理](slides/slide_17.webp)

第一个例子是 **Qangaroo**（Welbl et al., TACL 2018）。

有好几段文章。问题类似：孟买的 Hanging Gardens 在哪一个国家？孟买不是国家，所以不能回答孟买。要回答的是这个花园到底在哪一个国家。

如果只用 extract 和 match，找不到正确答案，因为知识源里**没有任何一段直接告诉你这个花园在哪一个国家**。

老师特别去看了这个花园，据说特色是把植物修剪得很有艺术感的造景。他开玩笑说看不出那是人拿着吉他、金鱼，还是停在弯曲枝干上的蜻蜓。

要解这种问题，机器必须：

1. 先读提到花园的文章，知道花园在 **Mumbai**。
2. 再读另一篇和孟买有关的文章，知道孟买在 **India**。
3. 选出正确答案 India。

Qangaroo 是**选择题**。除了 India，还会故意放其他国家来误导。提到花园的文章里出现了 **Arabian Sea**；另一篇说 Arabian Sea 邻近 **Pakistan、Iran、Somalia** 等。这些国家名字也会出现在选项里。

幻灯片上的题目是：

> Q: (Hanging gardens of Mumbai, country, ?)  
> Options: {Iran, India, Pakistan, Somalia, ...}

比较让人诟病的地方：它的「问题」不是真正的自然语言问题，而是从 knowledge base 的一个 triple 里拿掉一块，用问号替换，要求把问号填回去。

为什么叫 Qangaroo？和袋鼠有关。回答问题时，必须在不同文章之间**跳来跳去**截取资讯，像袋鼠一样，所以叫 Qangaroo。

### 8.2 HotpotQA：真正的问题，以及要数成员

![HotpotQA 的三类推理例子](slides/slide_18.webp)

另一个语料是 **HotpotQA**（Yang et al., EMNLP 2018）。这里的问题是真正的问题，不是从 knowledge base 截一块出来当问题。

幻灯片表格：

| Reasoning Type | 比例 | 例子 |
|---|---|---|
| Inferring the bridge entity to complete the 2nd-hop question (Type I) | 42% | 见下 |
| Comparing two entities (Comparison) | 27% | 见下 |
| Locating the answer entity by checking multiple properties (Type II) | 15% | 见下 |

**Type I（42%）**：

- Paragraph A：The 2015 Diamond Head Classic was a college basketball tournament ... **Buddy Hield** was named the tournament's MVP.
- Paragraph B：**Chavano "Buddy" Hield** is a Bahamian professional basketball player for the **Sacramento Kings** of the NBA.
- Q：Which team does the player named 2015 Diamond Head Classic's MVP play for?

要先找出 2015 年的 MVP 是谁，是 Buddy Hield；再看 Buddy Hield 属于哪个球队，是 Sacramento Kings。不能只看一段文字，必须看多段文字，把不同资讯综合起来。

**Comparison（27%）**：

- Paragraph A：LostAlone were a British rock band ... consisted of Steven Battelle, Alan Williamson, and Mark Gibson.
- Paragraph B：Guster is an American alternative rock band ... Founding members Adam Gardner, Ryan Miller, and Brian Rosenworcel began...
- Q：Did LostAlone and Guster have the same number of members? **(yes)**

这是特别难的一类。两段文字分别提到两个乐团及其成员，但机器必须自己从文字里**数出** LostAlone 有几名成员、Guster 有几名成员，再比较，才能得到 yes。这远超过过去 simple question 能回答的范围。

**Type II（15%）**：

- Paragraph A：Several current and former members of the Pittsburgh Pirates ... John Milner, Dave Parker, and Rod Scurry.
- Paragraph B：David Gene Parker, nicknamed "The Cobra", is an American former player in Major League Baseball.
- Q：Which former member of the Pittsburgh Pirates was nicknamed "The Cobra"?

为什么叫 HotpotQA？次要原因是作者据说在吃火锅时想到这个计划。主要原因是：回答这些问题时，必须从多个不同段落抽取资讯。就像煮火锅要把各种食材丢进同一个锅里，HotpotQA 也要从文章各个段落截取资讯，才能得到正确答案。

### 8.3 DROP：离散推理，而且专门出 BiDAF 答错的题

![DROP：减法、比较、选择、加法与计数，并标出 BiDAF 的错误答案](slides/slide_19.webp)

HotpotQA 之后还有 **DROP**：Discrete Reasoning Over the text in the Paragraph（Dua et al., NAACL 2019）。这里的 discrete reasoning，其实就是要机器**算数学问题**。DROP 里很多题像数学应用题。

幻灯片按推理类型列出例子，并给出 BiDAF 的错误输出。老师说 DROP **怀抱恶意出题**：出题时特别拿 BiDAF 来卡，题目要让 BiDAF 答错才行。

| Reasoning | 文章要点 | 问题 | 答案 | BiDAF |
|---|---|---|---|---|
| Subtraction (28.8%) | Untitled (1981) 以 \$16.3 million 卖出，高于原先 \$12 million 的高估价 | How many more dollars was the Untitled (1981) painting sold for than the 12 million dollar estimation? | 4300000 | \$16.3 million |
| Comparison (18.2%) | 1517 年 Charles 先到 Castile，1518 年 5 月才到 Aragon | Where did Charles travel to first, Castile or Barcelona? | Castile | Aragon |
| Selection (19.4%) | Baldwin 教授与 Don Mueller、Phyllis E. Braun 等人相关 | Who was the University professor that helped produce The Ballad Of Black Jack, Ivan Boyd or Don Mueller? | Don Mueller | Baker |
| Addition (11.7%) | 1992 年 3 月 2 日事件之后，JNA 在隔天组成战斗群 | What date did the JNA form a battlegroup to counteract after the village of Nos Kalik was captured? | 3 March 1992 | 2 March 1992 |
| Count and Sort (16.5% 与 11.7%) | 文中多次提到不同踢球者的 field goal | Which kicker kicked the most field goals? | John Kasay | Matt Prater |

讲解要点：

- **减法**：答案 4.3 million（幻灯片写成 4300000）没有出现在文章任何地方。机器要把 16.3 和 12 抽出来，知道做 $16.3-12=4.3$。BiDAF 只会从文章抽一段，抽出 \$16.3 million，是错的。
- **加法 / 日期**：文章只明确出现 1992 年 3 月 2 日，但说的是事件发生后的**隔天**才成立战斗群。正确答案是 3 月 3 日，不是 3 月 2 日。机器要知道「隔天」就是日期加一。BiDAF 抽出 2 March 1992。
- **计数**：问哪一个 kicker 踢进最多 field goal。机器要一边读文章一边计数，答案是 **John Kasay**。BiDAF 给出 Matt Prater。

如果坚持用 BiDAF 做 DROP，正确率会很差，因为出题时就是故意出 BiDAF 答不对的题。BiDAF 做的是两个方向的 context-to-query 与 query-to-context attention，但它仍倾向于从文章里抽出一段。

---

## 9. Multi-hop：Memory Network、ReasoNet、Graph Neural Network

### 9.1 一次 match 不够：青蛙颜色的例子

![Multiple-hop：抽出 frog，改变匹配目标，再抽出 Brian，最后得到 yellow](slides/slide_20.webp)

需要 reasoning 的问题其实早就有。比 SQuAD 更早的 **bAbI** 里就已经有这类问题。

例子 Story (16: basic induction)：

> Brian is a frog.  
> Lily is gray.  
> Brian is yellow.  
> Julius is green.  
> Greg is a frog.  
> What color is Greg? Answer: yellow

如果模型只会 match and extract：问题里 Greg 是关键词，文章里只有第五句提到 Greg，第五句的 attention 特别高。从第五句抽资讯，可能抽出和 **frog** 有关的内容。但问的是颜色，答案是 frog 显然不对。

于是有了 **multi-hop**：

1. 第一次 Match，Extract 出 **frog**，先不急着当答案。
2. **Change**：把 frog 拿去改变要 match 的目标。现在改成匹配出现 frog 的句子。
3. 第二次 Match 时，第一句 *Brian is a frog* 的 attention 特别大，Extract 出 **Brian**。
4. 再 Change，接下来匹配出现 Brian 的句子。
5. 第三次 Match 时，*Brian is yellow* 得到很大的 attention，Extract 出 **yellow**。这才是正确答案。

幻灯片上的 attention 数值：

| 句子 | Support | Hop 1 | Hop 2 | Hop 3 |
|---|---|---|---|---|
| Brian is a frog. | yes | 0.00 | **0.98** | 0.00 |
| Lily is gray. | | 0.07 | 0.00 | 0.00 |
| Brian is yellow. | yes | 0.07 | 0.00 | **1.00** |
| Julius is green. | | 0.06 | 0.00 | 0.00 |
| Greg is a frog. | yes | **0.76** | 0.02 | 0.00 |

问题：What color is Greg? Answer: yellow。Prediction: yellow。

过去做 multi-hop 时，要 hop 几次、要改变几次匹配对象，往往是**事先定好的**。在 bAbI 里通常做 **三次 hop**，也就是改变两次匹配对象。

### 9.2 Memory Network 如何改变要匹配的对象

![Memory Network 多跳：抽出的资讯加回问题，改变下一跳要匹配的内容](slides/slide_21.webp)

Memory Network 就是这样做 multi-hop 的：

1. 文章里每个句子变成 embedding。通常产生两种：一种拿来 **Match**（蓝色），一种拿来 **Extract**（橙色）。
2. 问题 $q$ 进来，先 Match，再 Extract。
3. 抽出来的资讯和原来的问题**相加**。这个相加的目的，就是 **Change what to match**。
4. 本来只匹配和原问题有关的部分。问题被改变后，有了新的问题表示，就会 match 到不一样的资讯，extract 出不一样的内容。
5. 再把新抽出的资讯加回去，再次改变要 match 的对象，进入下一跳。

### 9.3 要 hop 几次：ReasoNet 让模型自己决定

![ReasoNet：每一跳之后决定停止作答，还是继续 hop](slides/slide_22.webp)

到底应该 hop 几次？过去通常把 hop 数当成 **hyperparameter**，就像网络有几层，由人来定。

**ReasoNet**（Shen et al., KDD 2017）试图让机器自己决定 hop 的数目。训练时有点像强化学习。模型每次 hop 完都要做一个 decision：现在停止并输出答案，还是继续 hop、找出新的答案。

图中 Controller 根据 Memory 和 Query 更新状态 $S_t, S_{t+1}, S_{t+2}$，每一步由 termination 判断 False 或 True。为 True 时才输出 Answer。细节老师不展开，只强调：ReasoNet 在训练时用到 reinforcement learning 的算法，机器可以在每次要 hop 之前决定继续还是停止。

### 9.4 Graph Neural Network：不改问题，靠图传播注意力

![用实体图连接跨段落的 Tom Clancy 与 Jack Ryan](slides/slide_23.webp)

近年来解 reasoning、multi-hop 问题，往往会使用 **Graph Neural Network**。老师说本课不细讲 GNN，想了解可以看机器学习课程里助教讲的相关内容。幻灯片给出：

- Graph neural network (part 1): https://youtu.be/eybCCtNKwzA
- Graph neural network (part 2): https://youtu.be/M9ht8vsVEw8

GNN 想做的事，和刚才 multi-hop 非常类似。差别在于改变匹配对象的方式：

- Memory Network 一系列工作：改变原来的 question，从而 match 到不一样的内容。
- GNN 一系列工作：**不改变 question**，靠一张 graph。

做法：

1. 把文章里的 entity 抽出来，建成 graph。
2. 比较简单的连边方式：同一篇文章里出现的 entity 连起来；或者不同段落里提到同一个 entity，就把它们连起来。
3. 问题若问和某个实体有关的事，第一次 match 时，文章里出现该实体的位置 attention 最大。
4. 通过 graph，这些 entity 会把 attention **分享**给有连接的 entity。

幻灯片例子（Qiu et al., ACL 2019）：

> The Sum of All Fears is a best-selling thriller novel by **Tom Clancy** ... It was the fourth of Clancy's **Jack Ryan** books to be turned into a film ...  
> Dr. **John Patrick Jack Ryan** Sr., KCVO (Hon.), Ph.D. is a fictional character created by **Tom Clancy** ...  
> **Net Force Explorers** is a series of young adult novels created by **Tom Clancy** and Steve Pieczenik ...

> Question: What fiction character created by Tom Clancy was turned into a film in 2002?  
> Answer: **Jack Ryan**

第一次匹配时，出现 Tom Clancy 的位置 attention 最大。Tom Clancy 把 attention 分享给相连的实体。Jack Ryan 在不同段落里都和 Tom Clancy 有连接，因此可能得到最多的 attention，它就可能是答案。细节建议自己看论文。

老师也说，复杂问题今天仍是尚待解决的问题，什么方法最好还没有固定答案。

### 9.5 图结构是否必要：fine-tune BERT 后可以拿掉 graph

![Dynamically Fused Graph Network，以及 Graph is not needed 的结论](slides/slide_24.webp)

常见结构（Qiu et al., ACL 2019，Dynamically Fused Graph Network）：

1. 用 BERT 抽出 embedding。
2. 根据 query 建 graph。
3. 在 graph 上用 GNN 做 propagation。
4. 再进入下一层，重复用 graph 做 propagation。
5. 同时用 Bi-Attention 更新 query。

但几个月前 arXiv 上有一篇论文说，**graph 好像没那么必要**（Shao et al., arXiv 2020，*Is Graph Structure Necessary for Multi-hop Reasoning?*）。把 graph 拿掉，performance 也差不多。

为什么前人会觉得一定要用 graph？这篇论文发现：

- 如果只把 BERT 当 **feature extractor**，训练 QA 模型时**没有 fine-tune BERT**，graph 是需要的。
- 如果**有 fine-tune BERT**，graph 就可以拿掉。

原因是 BERT 里的 self-attention 本身可以取代 graph 的部分功能。甚至可以把 self-attention 看成一张图：它把文章里所有 entity 连在一起，是一张 **fully connected graph**。这张全连接图上的边权重大小，是模型自己学出来的。所以如果 fine-tune 了 BERT，BERT 里的 self-attention layer 就可以取代 graph neural network 原本想做的事。

课堂上有同学问：是不是把 graph 塞进 attention 里面的感觉？老师回答：没错。如果有 fine-tune BERT，BERT 就会做 graph neural network 本来想做的事，也就不需要那个 graph layer。

复杂问题的 reasoning 还有很多尚待研究的问题，离解决还有很长的路。

---

## 10. 对话式问答：CoQA、QuAC 与跨问题传递历史

![进入第三类：Dialogue QA](slides/slide_25.webp)

第三类问题叫 **Dialogue QA**。它希望机器不是回答一个问题，而是回答**一连串问题**，也就是一个题组。

### 10.1 CoQA：后面的问题依赖前面的问题和答案

![CoQA：对话中的指代依赖前文](slides/slide_26.webp)

第一个知名 benchmark 是 **CoQA**（Reddy et al., TACL 2019）。

文章开头：

> The Virginia governor's race, billed as the marquee battle of an otherwise anticlimactic 2013 election cycle, is shaping up to be a foregone conclusion. Democrat Terry McAuliffe, the longtime political fixer and moneybags, hasn't trailed in a poll since May. Barring a political miracle, Republican Ken Cuccinelli will be delivering a concession speech on Tuesday evening in Richmond. ...

对话：

| 轮次 | 问题 | 答案 | 文章中的 rationale |
|---|---|---|---|
| Q1 | What are the candidates **running** for? | Governor | The Virginia governor's race |
| Q2 | **Where**? | Virginia | The Virginia governor's race |
| Q3 | Who is the democratic candidate? | Terry McAuliffe | Democrat Terry McAuliffe |
| Q4 | Who is **his** opponent? | Ken Cuccinelli | Republican Ken Cuccinelli |
| Q5 | What party does **he** belong to? | Republican | Republican Ken Cuccinelli |
| Q6 | Which of **them** is winning? | Terry McAuliffe | Terry McAuliffe, the longtime political fixer and moneybags, hasn't trailed in a poll since May |

讲解：

- 第二个问题只有 **Where?**。如果没有第一个问题，会不知道在问哪里。这里的 where，指的是这些 candidates running for 这件事发生在哪里。机器要知道前一个问题问了什么。
- 第四个问题 *Who is his opponent?* 里的 his 是谁，要看前一题答案，才知道指 Terry，于是对手是 Ken Cuccinelli。
- 第五个问题 *What party does he belong to?* 里的 he，指前一个问题的答案 Ken。前一题必须答对 Ken，才能回答第五题。
- 第六个问题 *Which of them is winning?* 里的 them，指 Terry 和 Ken。机器要成功回答第三题和第四题，才知道 them 是谁。

在 Dialogue QA 里，机器要回答一个题组，每个问题可能承接上一个问题。某一个问题单独拿出来可能没有答案。例如单独问 *What party does he belong to?*，不知道 he 是谁；放在题组里，根据上下文，期待机器推论出指的是 Ken。

### 10.2 QuAC：提问的人没看过文章

![QuAC：学生看不到文章，老师根据文章回答，并可能回答无法回答](slides/slide_27.webp)

另一个知名语料是 **QuAC**（Choi et al., EMNLP 2018）。

和 CoQA 不一样的地方：

- **CoQA** 里，问问题的人看得到文章，所以不会问出很荒谬、无法回答的问题。
- **QuAC** 里，出问题的人**没有看过文章**，不知道文章里有什么，可能问出文章没有的内容，也可能问出无法回答的问题。机器必须知道哪些问题无法回答。

幻灯片是 Daffy Duck 的例子，Section: Daffy Duck, Origin & History。

- STUDENT: What is the origin of Daffy Duck? TEACHER: first appeared in Porky's Duck Hunt
- STUDENT: What was he like in that episode? TEACHER: assertive, unrestrained, combative
- STUDENT: Was he the star? TEACHER: No, barely more than an unnamed bit player in this short
- STUDENT: Who was the star? TEACHER: **No answer**
- STUDENT: Did he change a lot from that first episode in future episodes? TEACHER: Yes, ...
- 后面还有 How has he changed?、Why did they add the lisp?、Is there an "unofficial" story? 等追问。

### 10.3 把每个问题当独立 QA：只能当 baseline

![最直觉的 baseline：每个问题独立丢进同一个 QA 模型](slides/slide_28.webp)

最直觉的解法，通常当作很 trivial 的 baseline：把 Dialogue QA 当成一般 QA。每个问题都视为独立，分别和文档 $D$ 一起丢进 QA Model，得到各自的答案 $A_1,A_2,A_3$。

这样不会在 Dialogue QA 上得到太好的结果，只适合作为 baseline。

### 10.4 FlowQA：用 RNN 把不同问题的同一层表示串起来

![FlowQA：不同问题在同一层的表示用 RNN 沿对话方向传递](slides/slide_29.webp)

如果每个问题独立，可以把 document 和 question 接起来丢进模型。第 $l$ 层产生一排 embedding，第 $l+1$ 层再产生一排。Q1、Q2、Q3 各自如此。问题是：怎么把不同问题之间的资讯串联起来？

ICLR 2019 的 **FlowQA**（Huang et al., ICLR 2019）使用 **RNN**：产生某个 embedding 时，不只看上一层的 embedding，还看**前一个问题**在对应位置的 embedding。不同 question 的 embedding 用 RNN 串在一起。

老师解释，当时用 RNN，是因为 2019 年 BERT 还没有 everywhere。这是当时 Dialogue QA 一个蛮主流的解法。

### 10.5 用 attention 从其他问题的历史中取资讯

![用 attention 从前几个问题的表示中加权汇总历史](slides/slide_30.webp)

今天 self-attention 已经到处都是。CIKM 2019 的论文（Qu et al., *Attentive History Selection for Conversational Question Answering*）用了 attention：

每个 embedding 产生时，不只从上一层抽取资讯，还从**其他问题的相同位置**用 attention 抽取资讯，再做 weighted sum。图上标出的权重是 **0.1、0.3、0.6**，表示当前问题可以从更早的 Q1、Q2 以及当前上下文按不同权重取历史。

这也是 Dialogue QA 的主流解法之一。

---

## 11. 问题真的解决了吗：排行榜、消融与数据集偏差

![过渡页：Problem Solved?](slides/slide_31.webp)

有了 BERT 之后，question answering 是不是就被解决了？如果看 SQuAD 的 leaderboard，确实会给人一种已经被解决的错觉。

### 11.1 SQuAD 2.0 排行榜：前几名超过人类

![SQuAD 2.0 排行榜：人类 EM 86.831，前列模型超过 90](slides/slide_32.webp)

这是 SQuAD 2.0 的 leaderboard。

- **EM**（Exact Match）：机器答案和正确答案一模一样才得分。
- **F1**：即使不完全一样，只要有一部分重叠，也可以得分。

人类（Human Performance, Stanford University, Rajpurkar & Jia et al. 2018）：

- EM **86.831**
- F1 **89.452**

当时前列：

| Rank | Model | EM | F1 |
|---|---|---|---|
| Human | Human Performance | 86.831 | 89.452 |
| 1 | SA-Net on Albert (ensemble), QIANXIN, Apr 06 2020 | 90.724 | 93.011 |
| 2 | SA-Net-V2 (ensemble), QIANXIN, May 05 2020 | 90.679 | 92.948 |
| 2 | Retro-Reader (ensemble), Shanghai Jiao Tong University, Apr 05 2020 | 90.578 | 92.978 |
| 3 | ELECTRA+ALBERT+EntitySpanFocus (ensemble), SRCB DML, May 04 2020 | 90.442 | 92.839 |
| 4 | ALBERT + DAAF + Verifier (ensemble), PINGAN Omni-Sinitic, Mar 12 2020 | 90.386 | 92.777 |
| 5 | Retro-Reader on ALBERT (ensemble), Shanghai Jiao Tong University, Jan 10 2020 | 90.115 | 92.580 |

只看 EM：人类约 86.8，第一名已经超过人类，而且前 5 名都在 90 分以上。这些模型都以 BERT 为基础，尤其多以 **ALBERT** 为基础。所以用 BERT 类模型，好像在很大程度上解决了 QA。

**但是，QA 真的已经被解决了吗？**

### 11.2 bAbI：只看问题或只看文章

![bAbI 20 个任务上，完整输入时的正确率](slides/slide_33.webp)

接下来这篇分析是比较旧的论文（Kaushik et al., EMNLP 2018），实验做在 bAbI 上。完整数据上，机器往往正确率很高，很多任务在 90% 以上，少数任务较难。

bAbI Tasks 1–10，True dataset：

100%, 100%, 39%, 100%, 99%, 100%, 94%, 97%, 99%, 98%

bAbI Tasks 11–20，True dataset：

94%, 100%, 94%, 96%, 100%, 48%, 57%, 93%, 30%, 100%

![只给问题、不给文章时，正确率大多下降](slides/slide_34.webp)

如果只让机器看问题：把文章随机置换掉，只保留问题。结果当然通常比看得到文章时差。

Question only：

- Tasks 1–10：18%, 17%, 22%, 22%, 34%, 50%, 48%, 34%, 64%, 44%
- Tasks 11–20：17%, 15%, 18%, 18%, 34%, 26%, 48%, 91%, 10%, 70%

![只给文章、不给问题时，部分任务反而更高，任务 20 仍是 100%](slides/slide_35.webp)

神奇的是：如果让机器**只看文章**，随机给一个错误的问题，会发生什么？

Passage only：

- Tasks 1–10：53%, 86%, **60%**, 59%, 31%, 48%, 85%, 79%, 63%, 47%
- Tasks 11–20：71%, 74%, **94%**, 50%, 64%, 47%, 48%, 53%, 21%, **100%**

$\Delta(min)$ 比较的是：完整输入，相对于「只看问题」和「只看文章」两者中较好的那个，差了多少。

- Tasks 1–10：-47, -14, **+21**, -41, -65, -52, -9, -18, -35, -51
- Tasks 11–20：-23, -26, **0**, -46, -36, -1, -9, -2, -9, **0**

在好几个任务上，不给问题、只给文章，反而正确率更高。任务 3 的完整输入只有 39%，只看文章却有 60%，所以 $\Delta$ 是 +21。

任务 20：完整输入 100%，只看文章、没看到问题，也是 **100%**。这代表模型**不需要看问题**，光看文章就可以知道正确答案。任务 13 同样是完整输入 94%、只看文章 94%，$\Delta$ 为 0。

### 11.3 CBT：完形填空可以不看前文

![CBT 上只看问题有时比看文章更好](slides/slide_36.webp)

作者还设了 **CBT**。在 CBT 上，给机器看文章也看问题，得到一组正确率。只给问题、不给文章时，四种问题类型里有两种，机器居然比看得到文章还好。

Key-Value Memory Networks：

| Task | Full | Q-only | P-only | $\Delta(min)$ |
|---|---|---|---|---|
| CBT-NE | 35.0% | 29.1% | 24.1% | -5.9 |
| CBT-CN | 37.6% | 32.4% | 24.4% | -5.2 |
| CBT-V | 52.5% | **55.7%** | 36.0% | +3.2 |
| CBT-P | 55.2% | **56.9%** | 30.1% | +1.7 |

CBT-V 和 CBT-P 的 Q-only 高于 Full。

原因是 CBT 的设计有点怪异。CBT 要机器做 **cloze**：一篇文章取 21 个句子，前 20 句当文章，第 21 句当问题。第 21 句里有一个词被挖空，答案就是把挖空的词填回去。往往只看第 21 句，就能把空填回去；给它看前面 1 到 20 句，其实没有帮助。这说明 CBT 的设计有问题：不看文章、只看问题，就可以得到答案。

### 11.4 SQuAD 上只看问题或只看文章会崩，但仍有捷径

![QANet 在 SQuAD 上：完整输入、只看问题、只看文章](slides/slide_37.webp)

SQuAD 上没有严重到 CBT 那种程度。当时还没有用后来那些超强模型，实验对象是 QANet。

Table 4: Performance of QANet on SQuAD

| Metric | Full | Q-only | P-only | $\Delta(min)$ |
|---|---|---|---|---|
| EM | 70.7% | 0.6% | 10.9% | -59.8 |
| F1 | 79.1% | 4.0% | 14.8% | -64.3 |

如果只看问题，正确率暴跌；只看文章，正确率也暴跌。所以 SQuAD 并不是「完全不看问题也能答」。但后面的缩短问题实验说明，SQuAD 仍可能被捷径利用。

### 11.5 问题被缩短后，机器仍答对，而且更有信心

![把完整问题缩成一个词，机器仍给出原答案](slides/slide_38.webp)

EMNLP 2018 还有一个现象（Feng et al., EMNLP 2018），幻灯片标题是「機器居然料事如神！」。

**SQuAD**

文章：

> In 1899, John Jacob Astor IV invested \$100,000 for Tesla to further develop and produce a new lighting system. Instead, Tesla used the money to fund his **Colorado Springs experiments**.

- Original：What did Tesla spend Astor's money on ?
- Reduced：did
- Confidence：0.78 → **0.91**

完整问题时，机器给出深蓝色框起来的正确答案，信心 0.78。问题改成只剩一个词 **did**，人根本不知道在问什么，机器仍得到正确答案，信心反而升到 0.91。

**VQA**

图是插在花瓶里的向日葵。

- Original：What color is the flower ?
- Reduced：flower ?
- Answer：yellow
- Confidence：0.827 → 0.819

只问 flower，人不知道是在问颜色、有几朵，还是有没有插在花盆里。机器仍回答 yellow，信心只略微下降。

### 11.6 缩短问题后，人接近随机，机器正确率不变

![缩短问题后的长度分布、信心分布，以及人类在缩短问题上的表现](slides/slide_39.webp)

作者把 SQuAD、SNLI、VQA 的问题都缩短。蓝色是原来的问题长度分布，橙色是缩短后的分布。平均长度：

| 数据集 | 原问题平均长度 | 缩短后平均长度 |
|---|---|---|
| SQuAD | 11.5 | 2.3 |
| SNLI | 7.5 | 1.5 |
| VQA | 6.2 | 2.3 |

缩短时特别设计过要拿掉哪些词：**刻意只拿掉不会改变机器答案的词**。所以原问题和缩短后的问题，机器给出的答案一模一样，机器正确率完全没有改变。

下方信心分布（SQuAD Start、SQuAD End、SNLI、VQA）显示，缩短问题对机器信心的影响不大。

再把原问题和缩短后的问题拿给人看。人在原问题上有不错的正确率；一旦看到缩短后的问题，人根本看不懂，正确率接近随机。

Human Performance：

| Dataset | Original | Reduced |
|---|---|---|
| SQuAD | 80.58 | 31.72 |
| SNLI-E | 76.40 | 27.66 |
| SNLI-N | 55.40 | 52.66 |
| SNLI-C | 76.20 | 60.60 |
| VQA | 76.11 | 40.60 |

这时不会说「太神奇了，机器超越人类了」。会觉得哪里怪怪的：**机器到底学到了什么？**

也许在 SQuAD 上看到的好 performance 只是假象。机器抓到了人类出题的倾向，知道人类会怎么出题，甚至不用看完整问题，只给问题的一小部分也能猜中。它不一定真的理解了文章。

这不代表机器真的超越人类，而是这些 benchmark 的设计可能没有真正检验机器的能力。

课堂上有同学说，人也有这种凭关键词猜答案的现象。老师同意：考驾照时，补习班会教你看到问题里某个词就选某个选项。机器很有可能学到的就是类似的东西。所以单看 SQuAD 的结果，并不能真正知道机器的能力到了什么阶段。我们也许需要更好的 benchmark。

### 11.7 VQA-CP：故意让测试分布和训练分布不同

![VQA-CP：训练集和测试集中，同一类问题的高频答案被对调](slides/slide_40.webp)

在 VQA 上（Agrawal et al., CVPR 2018），测试资料和训练资料有非常明显的 bias。例如问题提到运动，就回答网球。出题的人特别常出现网球，一问运动就答网球，常常会对。这样没办法通过 VQA 真正衡量机器看图答题的能力。

于是有人设计了 **VQA-CP**（Changing Priors）。它故意让训练资料和测试资料的分布不同：

- 训练时，what sport 这类问题出现频率最高的答案是 **tennis**；测试时，出现频率最高的变成滑雪相关答案。
- 训练时，which 相关问题最常出现的方位答案是 **left**；测试时故意改成 **right** 更常见。
- 训练时，是否类问题最常回答 **no**；测试时故意改成 **yes** 更多。

看机器在这种情况下，能不能真正学会看图回答问题。

### 11.8 原 VQA 上，只看问题或只看问题类型也能很高

![VQA v1：只看问题类型或只看问题，正确率已经不低](slides/slide_41.webp)

还没有换成 VQA-CP、只用原本 VQA 做实验时，机器可以得到颇高的正确率。下面四个 deep learning 模型都在 50% 以上。奇怪的是：

- 只给问题，d-LSTM 也有 **48.23%**。
- 给得更少，只告诉它问题属于哪一个类别（per Q-type prior），也有 **35.13%**。

| Model | Dataset | Overall | Yes/No | Number | Other |
|---|---|---|---|---|---|
| per Q-type prior (question type only) | VQA v1 | 35.13 | 71.31 | 31.93 | 08.86 |
| d-LSTM Q (question only) | VQA v1 | 48.23 | 79.05 | 33.70 | 28.81 |
| d-LSTM Q + norm I | VQA v1 | 54.40 | 79.82 | 33.87 | 40.54 |
| NMN | VQA v1 | 54.83 | 80.39 | 33.45 | 41.07 |
| SAN | VQA v1 | 55.86 | 78.54 | 33.46 | 44.51 |
| MCB | VQA v1 | 60.97 | 81.62 | 34.56 | 52.16 |

### 11.9 换成 VQA-CP 后，依赖偏差的模型掉下去

![VQA-CP v1：训练和测试分布不同后，各模型正确率明显下降](slides/slide_42.webp)

换成 VQA-CP，测试分布和训练分布不一样，机器直接崩掉。原本 60%、50% 以上的模型，正确率掉到 30% 左右。只给 question type、只给 question 的设定也直接掉下去。

| Model | Dataset | Overall | Yes/No | Number | Other |
|---|---|---|---|---|---|
| per Q-type prior (question type only) | VQA v1 | 35.13 | 71.31 | 31.93 | 08.86 |
|  | VQA-CP v1 | 08.39 | 14.70 | 08.34 | 02.14 |
| d-LSTM Q (question only) | VQA v1 | 48.23 | 79.05 | 33.70 | 28.81 |
|  | VQA-CP v1 | 20.16 | 35.72 | 11.07 | 08.34 |
| d-LSTM Q + norm I | VQA v1 | 54.40 | 79.82 | 33.87 | 40.54 |
|  | VQA-CP v1 | 23.51 | 34.53 | 11.40 | 17.42 |
| NMN | VQA v1 | 54.83 | 80.39 | 33.45 | 41.07 |
|  | VQA-CP v1 | 29.64 | 38.85 | 11.23 | 27.88 |
| SAN | VQA v1 | 55.86 | 78.54 | 33.46 | 44.51 |
|  | VQA-CP v1 | 26.88 | 35.34 | 11.34 | 24.70 |
| MCB | VQA v1 | 60.97 | 81.62 | 34.56 | 52.16 |
|  | VQA-CP v1 | 34.39 | 37.96 | 11.80 | 39.90 |

所以 VQA-CP 上的 performance，可能更接近机器真实的能力。

老师强调：虽然有各种说法称 benchmark 上机器阅读理解已经超越人类，**并不代表机器回答问题的能力真的超越人类**。

### 11.10 在 SQuAD 上训练，直接测 bAbI

![Train on SQuAD, Test on bAbI：多数任务正确率很低](slides/slide_43.webp)

如果把用 BERT 做出来、在 SQuAD 上号称可以和人匹敌的模型，直接拿到 bAbI 上测试，会怎样？

bAbI 在课程一开始就提过：它是 artificial 的语料，句子由某种模板生成。

把训练在 SQuAD 上的模型直接测 bAbI 的任务，结果都还蛮惨。任务 4 和任务 5 还有超过 50% 的正确率，其他基本上都坏掉了。图上任务 5 接近 70%，任务 4 约 60%，任务 1 约 40%，任务 20 约 40%，任务 3 和任务 15 接近 0。

不要忘了：bAbI 在好几年前就已经号称被「全破」，已经有模型说在所有 bAbI 任务上都可以得到 95% 以上的正确率。

当然有人会说：SQuAD 本来就是 extract and match 的 QA；bAbI 比较难，需要推理。所以训练在 SQuAD 上的模型，不太可能在 bAbI 上得到正确答案。

这显示：**就算在 SQuAD 上机器和人的 performance 差不多，也不代表机器在阅读能力上超越人类。** 这种说法太浮夸了。有关 QA 的研究其实还有很长一段路要走。

幻灯片注明：感谢吴侑學同学提供实验结果。右上角例子是 Task 5: Three Argument Relations：

> Mary gave the cake to Fred.  
> Fred gave the cake to Bill.  
> Jeff was given the milk by Bill.  
> Who gave the cake to Fred? A: Mary  
> Who did Fred give the cake to? A: Bill

![结束页：There is still a long way to go.](slides/slide_44.webp)

结尾：「有关 QA 的研究其实还有很长一段路要走。」关于 QA 的部分就分享到这里。

---

## 12. 核心直觉与工程经验

1. **先判断问题属于哪一类，再选机制。** 能靠关键词定位句子再抽 span 的，是 Match & Extract。必须跨段、计数、做加减、比较的，是 Reasoning。后一问的指代依赖前一问的，是 Dialogue QA。用错类别的模型，会表现为「从文章里随便抽一段」。

2. **Attention 权重是 match，weighted sum 是 extract。** 实现时可以把「算相似度的表示」和「被加权汇总的表示」分开。Memory Network 就是两套 embedding：一套 matching，一套 extract。

3. **问题若是一排向量，不要强行先压成一个向量。** 可以让问题的每个 token 各算一组 attention，再对文章同一位置取 max，从而同时保留多个关键词，例如 cat 和 basket。

4. **Context-to-query 是把问题资讯写回文章的每个位置。** 每个位置从问题里取到的内容可以不同。结合方式可以是相加、逐元素相乘或拼接，没有唯一做法。

5. **BERT 之前的名字不等于新机制。** R-Net 的 self-matching、FusionNet 的 self-boosted fusion，从后来的观点看就是 self-attention。读旧论文时，先把这些名字翻译回 self-attention，再看它 attend 的是问题、文章，还是文章内部。

6. **两个方向的注意力可以同时用，而且组合顺序可以不同。** BiDAF 并行使用 Query2Context 与 Context2Query。Dynamic Coattention 先做 query 到 document，得到 new query，再做 document 到 query。

7. **抽取式答案的 start 和 end 可以有依赖。** SQuAD 答案通常不超过约 5 个词，先预测 start、再在附近预测 end，是合理的归纳偏置。

8. **BERT 做 SQuAD 的输入格式是：知识源 + SEP + 问题。** 输出头预测 start 和 end。它强，不只是因为预训练，也因为它的 self-attention 同时覆盖了 query-to-context、context-to-query 和文章内部的 self-attention。

9. **Multi-hop 的关键是改变下一跳要找什么。** 第一次抽出的中间实体不一定是答案。Memory Network 把抽出的资讯加回问题表示；GNN 则不改问题，而让实体沿图把注意力传给邻居。

10. **Hop 数不必固定。** 固定 3 hop 适合 bAbI 这类人工任务。ReasoNet 把「继续读还是停止作答」做成可学习的决策，训练时用强化学习。

11. **Graph 不是永远必要。** 若 BERT 只当冻结的特征抽取器，显式实体图有用；若 fine-tune BERT，self-attention 形成的全连接图可能已经能传播实体之间的关系，再叠一层 GNN 收益不大。

12. **Dialogue QA 不要把每一问当独立样本。** 独立 QA 只能当 baseline。要把历史问题和历史答案传下去：早期用 RNN 沿对话方向串同一层表示，后来用 attention 从先前问题的对应位置加权取历史。

13. **QuAC 比 CoQA 多一个「不可回答」。** 提问者没看文章，系统必须能判断问题无法回答，而不能假设每个问题都有文章内的答案。

14. **排行榜超过人类，不等于会阅读。** 要做输入消融：只给问题、只给文章、缩短问题但保持模型答案不变。若模型不看问题仍能答对，或人看不懂缩短后的问题而机器仍对，说明模型可能在利用出题偏差。

15. **评测分布要和训练捷径错开。** VQA-CP 把同一问题类型的高频答案在测试集对调。只靠「运动就答网球」的模型会掉下去。跨数据集测试也一样：SQuAD 上训练的模型直接测 bAbI，多数任务会坏掉。

16. **工程上报告分数时，同时报告 EM 和 F1，并写清楚是否 ensemble、是否只看问题或只看文章。** 否则无法判断提升来自理解，还是来自数据集偏差。

---

## 13. 公式与数字核对 / 口播勘误

### 13.1 公式

Query-to-context，问题压成一个向量后，抽取写成：

$$
\sum_{n=1}^{5}\alpha_n x^n
$$

问题有多个向量时，先对同一文章位置的多组权重取 max，再加权：

$$
\alpha_n=\max_t \alpha_n^{t},\qquad
\sum_{n=1}^{5}\alpha_n x^n
$$

Context-to-query 中，某个文章位置对问题各位置的加权和：

$$
\sum_{n=1}^{3}\alpha_n x^n
$$

End-to-end Memory Network 把加权得到的 $o$ 与问题表示 $q$ 相加后送入答案模块。VQA 的 word-guided attention 则对各个词得到的注意力图做

$$
\max_i(C_i)
$$

再 softmax 得到 $W_{att}$。

### 13.2 口播与幻灯片不一致之处

| 口播容易听成的说法 | 以幻灯片为准 |
|---|---|
| 「挂」「s」「cos」 | 多半是 **SQuAD** 或 corpus |
| 「baby」「bAbI」 | **bAbI** |
| 「que rule」「捆格 rule」 | **Qangaroo** |
| 「哈 QA」「哈 Y」 | **HotpotQA** |
| 「puty hill」「by hill」 | **Buddy Hield** |
| 「los alone」「gasster」 | **LostAlone** 与 **Guster** |
| 「无题」售价比 12 million 高多少 | 幻灯片答案是 **4300000**，即 4.3 million；BiDAF 输出 \$16.3 million |
| 计数题里的 matt 与 jo | 幻灯片答案是 **John Kasay**，BiDAF 是 **Matt Prater** |
| 「tc」 | 幻灯片实体是 **Tom Clancy**，答案是 **Jack Ryan** |
| 「口 QA」 | **CoQA** |
| 「cck」「夸克」 | **QuAC** |
| 「ICLR 219」 | **ICLR 2019**，FlowQA |
| 「CI can 19」 | **CIKM 2019**，Attentive History Selection |
| 「brt」「birt」「berrt」 | **BERT** |
| 「by death」「白 de」「百大夫」 | **BiDAF** |
| 「arenet」「阿内」 | **R-Net** |
| 「fuion内」 | **FusionNet** |
| 人类在「挂 1.0」上的 EM | 幻灯片是 **SQuAD 2.0**，人类 EM **86.831**，F1 **89.452**。口播说 86.8%，与 86.831 一致，但数据集版本以幻灯片的 SQuAD 2.0 为准 |
| 「性侵分数」 | 应为 **信心分数**（confidence） |
| DROP 比较题口播未展开 | 幻灯片还有 Comparison：答案 Castile，BiDAF 为 Aragon；Selection：答案 Don Mueller，BiDAF 为 Baker |

### 13.3 关键数字复核

- SQuAD 答案通常不超过 **5** 个词汇。这是老师解释「先找 start 再找 end」时的说法。
- bAbI 的 multi-hop 例子通常做 **3** 次 hop，改变 **2** 次匹配对象。
- HotpotQA 三类比例：bridge / Type I **42%**，Comparison **27%**，Type II **15%**。
- DROP 类型比例：Subtraction **28.8%**，Comparison **18.2%**，Selection **19.4%**，Addition **11.7%**，Count **16.5%**，Sort **11.7%**。
- QANet on SQuAD：Full EM **70.7%**、F1 **79.1%**；Q-only EM **0.6%**、F1 **4.0%**；P-only EM **10.9%**、F1 **14.8%**；$\Delta(min)$ 为 **-59.8** 与 **-64.3**。
- 缩短问题后的人类正确率：SQuAD 80.58 → 31.72；VQA 76.11 → 40.60。
- VQA v1 上 MCB Overall **60.97**；VQA-CP v1 上 MCB Overall **34.39**。只看问题类型从 35.13 掉到 08.39。

### 13.4 本讲没有展开的内容

本讲没有讲授开放域检索管线里的 DrQA、ORQA、REALM、DPR。开场回顾的是通用 QA 模块，随后按简单问题、复杂问题和对话式问答展开。不要把上一讲的开放域内容误记成本讲的主体。
