# [DLHLP 2020] 第 21 讲：Multilingual BERT（多语言 BERT）完整学习笔记

> **课程信息**：国立台湾大学 李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》
> **视频链接**：[https://www.youtube.com/watch?v=8rDN1jUI82g](https://www.youtube.com/watch?v=8rDN1jUI82g)
> **视频时长**：39 分 14 秒
> **核心主题**：Multilingual BERT（mBERT）的联合预训练机制、Zero-shot 跨语言迁移奇迹（阅读理解 / NER / POS / XTREME）、跨语言表征对齐的定量度量（MRR）与数据量/模型架构分析、对齐成因假说与 Fake-English 反例实验、隐含语言身份信息（Language Identity）的发现、类比 GAN 属性向量的零样本「均值平移翻译」，以及测试期免重训的 Mean Difference Shifting（MDS）跨语言增强方法。

![Multilingual BERT 课程封面](slides/slide_01.webp)

---

## 目录

1. [为什么需要 Multilingual BERT？联合预训练的极简做法](#1-为什么需要-multilingual-bert联合预训练的极简做法)
2. [Zero-shot 跨语言迁移奇迹：在英文微调，直接考中文](#2-zero-shot-跨语言迁移奇迹在英文微调直接考中文)
   - [2.1 Zero-shot Reading Comprehension（SQuAD 到 DRCD）](#21-zero-shot-reading-comprehensionsquad-到-drcd)
   - [2.2 中/英/韩跨语言 QA 矩阵与「机器翻译基线」对比](#22-中英韩跨语言-qa-矩阵与机器翻译基线对比)
   - [2.3 跨语言迁移的普遍证据：NER、POS、词表重合度与 XTREME 基准](#23-跨语言迁移的普遍证据nerpos词表重合度与-xtreme-基准)
3. [为什么跨语言能成功？用 MRR 验证 Cross-lingual Alignment](#3-为什么跨语言能成功用-mrr-验证-cross-lingual-alignment)
   - [3.1 跨语言语义对齐假说与 Contextualized Embedding 平均法](#31-跨语言语义对齐假说与-contextualized-embedding-平均法)
   - [3.2 Mean Reciprocal Rank（MRR）定量评测协议](#32-mean-reciprocal-rankmrr定量评测协议)
   - [3.3 两大核心实验结论：数据规模与 BERT 架构缺一不可](#33-两大核心实验结论数据规模与-bert-架构缺一不可)
4. [跨语言对齐究竟是如何发生的？共享词表假说与 Fake-English 反例](#4-跨语言对齐究竟是如何发生的共享词表假说与-fake-english-反例)
   - [4.1 传统直觉解释：共享 Token、Code-Switching 与中介语言](#41-传统直觉解释共享-tokencode-switching-与中介语言)
   - [4.2 颠覆直觉的 Fake-English 实验（K et al., ICLR 2020）](#42-颠覆直觉的-fake-english-实验k-et-al-iclr-2020)
5. [反转与悖论：如果表征完全语言无关，mBERT 如何正确还原原语言？](#5-反转与悖论如果表征完全语言无关mbert-如何正确还原原语言)
   - [5.1 MLM 重建目标推导出的必然结论：表征中必含语言身份信息](#51-mlm-重建目标推导出的必然结论表征中必含语言身份信息)
   - [5.2 语系聚类证据（Libovický et al., arXiv 2020）](#52-语系聚类证据libovický-et-al-arxiv-2020)
6. [提取语言身份向量：均值相减实现「零样本翻译」与跨语言 NLI 增强](#6-提取语言身份向量均值相减实现零样本翻译与跨语言-nli-增强)
   - [6.1 极简语言偏移向量：中文均值减去英文均值](#61-极简语言偏移向量中文均值减去英文均值)
   - [6.2 类比 GAN/VAE 的 Attribute Representation（短发变长发）](#62-类比-ganvae-的-attribute-representation短发变长发)
   - [6.3 实验验证「It works!!!」：缩放系数控制英译中比例](#63-实验验证it-works缩放系数控制英译中比例)
   - [6.4 工程应用：测试期 Mean Difference Shifting（MDS）提升跨语言 NLI](#64-工程应用测试期-mean-difference-shiftingmds提升跨语言-nli)
7. [核心直觉与工程经验](#7-核心直觉与工程经验)
8. [公式与数字核对 / 口播勘误](#8-公式与数字核对--口播勘误)

---

## 1. 为什么需要 Multilingual BERT？联合预训练的极简做法

全世界大约有 **5,000 到 7,000 种语言**。我们已经知道 BERT 是一个极其强大的预训练模型，只需预训练一次就能微调解决各式各样的 NLP 下游任务。但一个非常现实的问题随之而来：**我们真的需要为每一种语言都单独训练一个 BERT 模型吗？**

答案是**不一定需要**——我们可以只训练**一个精通多国语言的 BERT 模型**，这就是 **Multilingual BERT（简称 Multi-BERT 或 mBERT）**。

它的训练方法出人意料地简单，**完全不需要任何平行语料（Parallel Corpus / 翻译对照句对），也不需要显式的语言标签（Language ID）**：

1. **构建统一的大词表（Shared Vocabulary / Token Set）**：由于中文、英文等不同语言拥有不同的 token（英文是 WordPiece 子词，中文通常是单字字符），训练 mBERT 只需准备一个**足够大的联合词表**，把所有参与训练的语言所包含的全部 token 合并在一起。
2. **把多语言单语语料直接倒在一起做标准 MLM 预训练**：
   - 拿到英文句子（例如 `high`、`est`、`[Mask]`、`tain`），直接输入同一个 Multi-BERT，使用 **Masked Language Modeling（MLM）** 遮住部分 token 并要求模型重建原词；
   - 拿到中文句子（例如 `深`、`[Mask]`、`學`、`習`），同样直接输入**同一个** Multi-BERT，继续做相同的遮罩重建训练。

形式化地说，设参与预训练的语言集合为 $\mathcal{L}$（Google 官方发布的 mBERT 覆盖 $|\mathcal{L}| = 104$ 种语言的维基百科文本），各语言的单语语料为 $\mathcal{D}_\ell$，则 mBERT 的预训练目标只是所有语言标准 MLM 损失的联合优化：

$$\mathcal{L}_{\text{mBERT}}(\theta) = \sum_{\ell \in \mathcal{L}} \mathbb{E}_{x \sim \mathcal{D}_\ell} \left[ - \sum_{i \in M(x)} \log P_\theta\!\left(x_i \mid x_{\setminus M(x)}\right) \right]$$

其中 $M(x)$ 表示句子 $x$ 中被遮罩的位置集合，所有语言**共享全部 Transformer 参数 $\theta$ 与统一词表**。训练完成后，你就得到了一个天然会多国语言的 BERT。

![Multi-lingual BERT 联合预训练示意图：中英文共用同一个 Multi-BERT 进行 MLM 遮罩重建](slides/slide_02.webp)

---

## 2. Zero-shot 跨语言迁移奇迹：在英文微调，直接考中文

训练一个多语言 BERT 相比于「每个语言各训一个单语 BERT」究竟有什么独特优势？研究人员发现，Google 开源的 **104 种语言预训练 Multilingual BERT** 展现出了一种极其神奇的能力——**Zero-shot Cross-lingual Transfer（零样本跨语言迁移）**。

### 2.1 Zero-shot Reading Comprehension（SQuAD 到 DRCD）

以**抽取式阅读理解 / 问答（Reading Comprehension / QA）**为例：
- BERT 仅仅做完预训练还不会直接解下游任务，必须用下游任务的标注数据进行微调（Fine-tune）。
- 一条 QA 训练数据包含三要素：**文章（Document）+ 问题（Query）+ 答案（Answer）**。人工标注这类数据的成本非常高，很多低资源语言根本收集不到足够多的 QA 数据。
- 假设我们手上**只有英文的 QA 训练资料**，把 mBERT 在英文 QA 数据上微调后，它自然能回答英文问题。
- **奇迹发生在测试阶段**：把这个**只在英文 QA 上微调过、从未见过任何中文 QA 标注数据**的 mBERT，直接拿去做**中文阅读理解测试（裸考）**，它竟然可以直接给出高质量的中文答案！

![Zero-shot Reading Comprehension 流程：104 种语言预训练，英文 QA 微调，直接测试中文 QA](slides/slide_03.webp)

李宏毅老师展示了实验室同学（**劉記良、許宗嫄**，发表于 **Hsu, Liu, et al., EMNLP 2019**）的真实实验结果。实验使用的两个数据集分别是：
- **英文 QA 语料**：**SQuAD**
- **中文 QA 语料**：**DRCD**（台达阅读理解数据集）
- **评测指标**：**EM（Exact Match，精确匹配率）** 与 **F1 Score**（越高代表回答越准确；**人类在 DRCD 上的 F1 分数为 93.30%**）。

| Model | Pre-train 语料 | Fine-tune 语料 | Test 语料 | EM (%) | F1 (%) | 关键解读 |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **QANet** | none（无预训练） | Chinese（DRCD） | Chinese | 66.1 | 78.1 | 前 BERT 时代直接在中文 QA 上从头训练的强基线 |
| **BERT（单语中文）** | Chinese | Chinese（DRCD） | Chinese | 82.0 | 89.1 | 单语中文预训练 + 中文微调，逼近人类 93.30% |
| **mBERT** | 104 languages | Chinese（DRCD） | Chinese | 81.2 | 88.7 | 多语言容量分摊，略低于纯中文 BERT（-0.4 F1） |
| **mBERT（Zero-shot）** | 104 languages | **English（SQuAD）** | **Chinese** | **63.3** | **78.8** | **从未见过中文 QA，裸考 F1 达 78.8，超过中文监督训练的 QANet（78.1）！** |
| **mBERT（联合微调）** | 104 languages | **Chinese + English** | Chinese | **82.6** | **90.1** | **中英文 QA 联合微调取得全场最高分，甚至超过单语中文 BERT（89.1）** |

这一组数字极具冲击力：
1. **Zero-shot 裸考击败前代有监督模型**：mBERT 在预训练时只读过中文普通句子，微调时只看过英文 SQuAD，直接考中文 DRCD 就拿到 **78.8% F1**，比专门在中文 DRCD 上监督训练的 QANet（**78.1% F1**）还要高出 0.7 个百分点。
2. **跨语言数据增广增益**：当同时用中文 + 英文 QA 数据微调 mBERT 时，F1 飙升至 **90.1%**（EM 82.6%），**反超了纯中文预训练的中文 BERT（89.1%）**，说明跨语言迁移不仅能做零样本，还能在有标注语言上借用英文标注数据进一步提分。

![Zero-shot Reading Comprehension 实验表格：SQuAD 与 DRCD 上的 QANet 与 BERT 对比](slides/slide_04.webp)

---

### 2.2 中/英/韩跨语言 QA 矩阵与「机器翻译基线」对比

面对「只有 A 语言 QA 标注数据，却要测试 B 语言」的场景，工程师最直觉的 Baseline 往往不是用 mBERT，而是**先用机器翻译把训练数据翻译过去（Translate-Train）**。研究团队（**Hsu, Liu, et al., EMNLP 2019**）在 **英文、中文、韩文** 三种语言的 QA 语料上做了系统对比。

#### 实验一：三语两两 Zero-shot 迁移矩阵（EM / F1）

| Train \ Test | English | Chinese | Korean |
| :--- | :---: | :---: | :---: |
| **English** | **81.2 / 88.6** | 63.3 / 78.8 | 49.2 / 69.3 |
| **Chinese** | 34.1 / 53.8 | **81.2 / 88.7** | **56.4 / 78.2** |
| **Korean** | 58.5 / 68.4 | **73.4 / 82.7** | **69.4 / 89.3** |

观察亮点：
- **对角线（同语种训练与测试）永远最高**，符合直觉；
- **非对角线（跨语言零样本）普遍表现不俗**，尤其是**中文与韩文之间的双向迁移特别强**：用韩文训练直接考中文拿到 **73.4 / 82.7**，用中文训练直接考韩文拿到 **56.4 / 78.2**，说明语言亲缘或文化/词汇结构接近时迁移效果更加显著。

#### 实验二：把中文训练数据用 Google Translate 翻译成多语后再训练，结果反而变差！

表中 `Zh` 表示直接用原始中文 QA 微调 mBERT；`Zh-En`、`Zh-Fr`、`Zh-Jp`、`Zh-Kr` 表示将中文 QA 数据经 **Google Translate** 翻译成对应语言后再微调：

| Train \ Test | English | Chinese | Korean |
| :--- | :---: | :---: | :---: |
| **Zh（原始中文直接跨语言）** | **34.1 / 53.8** | **81.2 / 88.7** | **56.4 / 78.2** |
| **Zh-En（中文译英文）** | 26.6 / 44.1 | 57.7 / 71.1 | 40.5 / 59.5 |
| **Zh-Fr（中文译法文）** | 23.4 / 39.8 | 44.9 / 62.0 | 39.6 / 59.9 |
| **Zh-Jp（中文译日文）** | 25.5 / 42.6 | 60.9 / 72.4 | 44.9 / 65.7 |
| **Zh-Kr（中文译韩文）** | 26.5 / 42.2 | 58.2 / 69.5 | 47.4 / 67.7 |

**惊人结论**：哪怕目标测试语言是英文，把中文训练资料翻译成英文（`Zh-En`）再训练，在英文测试集上只有 **26.6 / 44.1**，**竟然明显输给直接用中文微调 mBERT 裸考英文（34.1 / 53.8）**！同样地，把中文译成韩文（`Zh-Kr`）去考韩文拿到 **47.4 / 67.7**，也远不如直接用原始中文微调去考韩文（**56.4 / 78.2**）。

- **原因分析**：机器翻译（尤其是 QA 任务中文章与答案 span 对齐极易出错）引入的翻译噪声和错误代价太大；**与其把数据翻译错再去训练，不如直接让 mBERT 在高质量原语数据上微调并做跨语言迁移**。
- **课堂问答（08:06）**：
  - **学生提问**：老师，这边有去看翻译结果的 BLEU score 吗？
  - **老师回答**：没有量 BLEU score。这里的翻译是直接调用现成的 **Google Translate**（不是自己训练的翻译模型）；而且仔细想想，QA 语料本身并没有目标语言的人工参考译文（Ground Truth Translation），所以也无从计算 BLEU 分数，当时就是直接跑 Google Translate 作为实用基线。

![Multi-BERT 中英韩跨语言 QA 矩阵以及 Google Translate 翻译训练对比表](slides/slide_05.webp)

---

### 2.3 跨语言迁移的普遍证据：NER、POS、词表重合度与 XTREME 基准

Zero-shot 跨语言迁移绝非阅读理解独有的现象，而是在整个 NLP 领域普遍成立的规律：

1. **命名实体识别（NER）与词性标注（POS）——Pires et al., ACL 2019**：
   - **Table 1（CoNLL 数据集 NER F1）**：在英文（EN）微调后，零样本测试德语（DE）69.74、荷兰语（NL）77.36、西班牙语（ES）73.59（英文自身 90.70）；在德/荷/西语上微调也同样能双向迁移。
   - **Table 2（UD 语言子集 POS 准确率）**：在英文（EN）微调后，零样本测试德语（DE）89.40%、西班牙语（ES）85.91%、意大利语（IT）91.60%（英文自身 96.82%）。
2. **五类任务的系统评测与 WordPiece 重合度分析——Wu et al., EMNLP 2019**：
   - 在 **MLDoc（文档分类）、XNLI（自然语言推理）、NER、POS、Dependency Parsing（依存句法分析）** 五个任务上统一「英文训练、多语言测试」。
   - 横轴是**测试语言与英文训练集之间共享 WordPiece 子词的重合比例（Percentage of observed WordPiece of test in English train）**，纵轴是任务得分，分别按 Type（词类）和 Token（词例）统计：
     - **总体趋势**：共享子词越多（越靠右、与英文越接近），跨语言迁移表现通常越好（如 NER 上 $R = 0.99, p = 0.0014$；MLDoc 上 $R = 0.8, p = 0.017$）。
     - **重要反例**：在 **XNLI** 任务上，按 Type 统计的相关系数仅为 $R = -0.036, p = 0.9$（按 Token 为 $R = 0.36, p = 0.18$），说明**词表重合度高并不总是决定性因素，很多与英文差异极大的语言依然能迁移成功**。

![多任务跨语言迁移证据：Pires et al. ACL 2019 的 NER/POS 表格与 Wu et al. EMNLP 2019 的词表重合度相关性散点图](slides/slide_06.webp)

3. **行业标准基准 XTREME——Hu et al., arXiv 2020（Google）**：
   - 因为跨语言迁移已成为学界共识（Common Sense），Google 专门推出了标准评测集 **XTREME**（**Cross-lingual TRansfer Evaluation of Multilingual Encoders**，网址 `https://sites.research.google/xtreme`）。（李宏毅老师还调侃了一句：XTREME 这名字好像跟芝麻街 BERT 家族没啥谐音梗关系了。）
   - **覆盖规模**：**40 种语言 × 9 个任务**，统一规则是**只在英文上训练，然后在其余 39 种语言上做 Zero-shot 测试**，汇总为一个 **Combined Score**。
   - **四大类、九项任务**：
     - **Sentence Classification（句子分类）**：`XNLI`、`PAWS-X`
     - **Structured Prediction（结构化预测）**：`POS`、`NER`
     - **Sentence Retrieval（句子检索）**：`BUCC`、`Tatoeba`
     - **Question Answering（问答）**：`XQuAD`、`MLQA`、`TyDiQA`

![XTREME 跨语言基准架构图：40 种语言、4 大类 9 项任务](slides/slide_07.webp)

---

## 3. 为什么跨语言能成功？用 MRR 验证 Cross-lingual Alignment

### 3.1 跨语言语义对齐假说与 Contextualized Embedding 平均法

既然在英文上训练的模型能够直接解中文任务，最自然的核心假说是：**mBERT 在内部隐空间中抹掉了不同语言的表层差异，只保留了纯粹的语义信息，从而实现了 Cross-lingual Alignment（跨语言对齐）**。

具体而言，对 mBERT 来说，中文的「兔」和英文的 `rabbit`、中文的「魚」和英文的 `fish`、中文的「跳」和英文的 `jump`、中文的「游」和英文的 `swim`，它们对应的 embedding 向量在空间中可能非常接近。如果不同语言在 mBERT 眼中「本质上都是同一种语言」，那么只要用一种语言教会它解题，它自然就会在所有语言上解题。

![Cross-lingual Alignment 假说示意图：中英文同义词在 mBERT 向量空间中彼此靠近](slides/slide_08.webp)

### 3.2 Mean Reciprocal Rank（MRR）定量评测协议

为了严格检验「mBERT 是否真的把不同语言的同义词对齐在了一起」，研究团队（以下实验来自**許宗嫄同学硕士论文口试投影片**）设计了一套基于**双语词典（Bi-lingual Dictionary）**的定量评测流程：

1. **从上下文向量聚合出词级别静态表征**：
   - 由于 BERT 输出的是 **Contextualized Embedding（上下文相关表征）**，同一个词在不同语境下向量不同（例如 `take off the train` 中的火车、`with unsupervised train#ing` 中的训练、`train my dog to catch fish` 中的训狗，在空间中分布在三个不同蓝色点）。
   - 因此，对每一个英文词 $w$ 或中文字符 $c$，我们在语料中收集它在所有出现上下文中的 BERT 隐藏层向量，**取平均以消除上下文差异**，得到代表该词的中心向量（图中红点）：
     $$\bar{\mathbf{e}}(w) = \frac{1}{|C(w)|} \sum_{u \in C(w)} \mathbf{h}(w \mid u)$$
2. **计算跨语言余弦相似度矩阵**：
   - 构造一个矩阵，行是英文词（`year`、`month`、`and`、`village`、`man`、`big`、`he`...），列是中文字符（`年`、`月`、`和`、`村`、`人`、`大`、`他`...），每个单元格填入两者表征向量的 **Cosine Similarity（余弦相似度）**：
     $$\operatorname{sim}\!\left(\bar{\mathbf{e}}(w_i), \bar{\mathbf{e}}(c_j)\right) = \frac{\bar{\mathbf{e}}(w_i)^\top \bar{\mathbf{e}}(c_j)}{\|\bar{\mathbf{e}}(w_i)\|_2 \, \|\bar{\mathbf{e}}(c_j)\|_2}$$

![MRR 评测第一步：对上下文相关向量取平均后计算中英文 Cosine Similarity 矩阵](slides/slide_09.webp)

3. **查双语词典并计算倒数排名（Reciprocal Rank）**：
   - 准备一份人工双语词典 $D$（例如 `year ↔ 年`、`month ↔ 月`、`village ↔ 村`、`big ↔ 大`）。
   - 对每个英文词 $w_i$，将其对应行与所有中文候选词的余弦相似度从高到低排序，查出正确翻译 $c_i^*$ 排在第几名，记为 $\operatorname{rank}_i$：
     - 例如 `year` 这一行中，`年` 的相似度 0.7 排第 **1** 名，得分 $= \frac{1}{1} = 1.0$；
     - 例如 `month` 这一行中，相似度最高的是 `村`（0.8）、其次是 `和`（0.7），正确翻译 `月`（0.6）排第 **3** 名，因此得分 $= \frac{1}{3}$。

![MRR 评测第二步：对照双语词典找到正确翻译的排名并计算倒数得分](slides/slide_10.webp)

4. **对所有词对取平均得到 Mean Reciprocal Rank（MRR）**：

$$\text{MRR} = \frac{1}{|D|} \sum_{(w_i, c_i^*) \in D} \frac{1}{\operatorname{rank}\!\left(c_i^* \mid w_i\right)}$$

**MRR 分数的直觉意义**：MRR 越高（上限为 1），代表跨语言对齐越好。如果一个语言对的 **MRR 超过 0.5**，考虑到排第 2 名才得 0.5 分、排第 3 名只有 0.33 分，这意味着**绝大多数词汇在跨语言检索中不是排第 1 名就是排第 2 名**，这是极其惊人的对齐精度！

![MRR 评测第三步：汇总所有词对的倒数排名取平均得到最终 MRR](slides/slide_11.webp)

---

### 3.3 两大核心实验结论：数据规模与 BERT 架构缺一不可

团队用上述 MRR 指标评测了英文与 **10 种其他语言**（`de` 德语、`es` 西班牙语、`ar` 阿拉伯语、`el` 希腊语、`fr` 法语、`hi` 印地语、`ru` 俄语、`th` 泰语、`vi` 越南语、`zh` 中文）之间的对齐程度，对比了 7 个模型：**GloVe (200k / 1000k)**、**Word2Vec (200k / 1000k)**、自训练 **BERT (200k / 1000k)** 以及 **Google 官方 mBERT**。

#### 结论一：训练数据量是对齐涌现的关键阈值（The amount of training data is critical for alignment）

- **Google 官方 mBERT（最右侧浅蓝柱）**：在绝大多数语言上 MRR **超过 0.5**，其中**泰语（`th`）与希腊语（`el`）甚至高达 0.9 左右（远超 0.75）**，即便对中文（`zh`）也能达到约 0.56。
- **自训练 BERT (200k 句子/语言，橙色柱)**：每种语言仅采样 20 万句混合训练，对齐效果极差（多数语言 MRR 在 0.05–0.25 徘徊）。
- **自训练 BERT (1000k 句子/语言，青色柱)**：**把数据量扩大 5 倍后，所有语言的 MRR 瞬间「起飞」**，在 `es`、`el`、`fr`、`ru`、`th` 等语言上直接逼近 Google mBERT！
- **核心启示**：**跨语言对齐是一种需要数据规模触发的能力**——数据量不够时，即使架构完全是 BERT，也无法自发学出跨语言对齐。

![MRR 实验结果一：BERT 200k 与 BERT 1000k 及 Google BERT 对比，展示数据量对跨语言对齐的决定性影响](slides/slide_12.webp)

#### 结论二：仅有大数据还不够，传统词向量（Word2Vec / GloVe）即便加大数据也无法对齐

老师进一步追问了一个很深刻的问题：**既然数据量如此关键，会不会其实以前的 Word2Vec 和 GloVe 也能做到跨语言对齐，只是当年大家没喂这么多数据而已？**

实验将同样规模（200k 与 1000k 句子）的多语言语料直接倒给 **GloVe** 和 **Word2Vec** 训练：
- 结果显示，除了**泰语（`th`）这个少数例外**之外，在绝大多数语言上（尤其是 `de`、`es`、`ar`、`el`、`fr`、`hi`、`ru`、`tr`、`zh`），**GloVe 和 Word2Vec 即使数据量扩大 5 倍到 1000k，MRR 依然远低于 BERT (1000k) 和 Google mBERT**。
- **最终归因**：**成功实现无监督跨语言对齐 = BERT 架构（深层双向 Transformer 上下文建模） + 海量多语言预训练数据，二者缺一不可。**

![MRR 实验结果二：GloVe 和 Word2Vec 即使在 1000k 数据下仍远逊于 BERT](slides/slide_13.webp)

---

## 4. 跨语言对齐究竟是如何发生的？共享词表假说与 Fake-English 反例

### 4.1 传统直觉解释：共享 Token、Code-Switching 与中介语言

mBERT 在完全没有平行语料的情况下，究竟是怎么把不同语言的同义词拉到一起的？学界最初最普遍的回答（Typical Answer）是：**不同语言之间共享了一部分相同的 Token，这些共享 Token 充当了「锚点（Anchor）」**。
- 对于亲缘相近的同语系语言（如英语、法语、西班牙语），它们共享大量同源词或子词，这些共享词在不同语言中往往意思相同，自然可以把两种语言的向量空间「钉」在一起。

但这个解释立刻面临一个尖锐的质疑：**那中文和英文怎么解释？中文是方块字，英文是拉丁字母，两者几乎没有共享词！** 对此，大家提出了两种延伸猜想：
1. **Code-Switching（语码转换 / 中英夹杂）与共享数字/标点**：
   - 维基百科的中文文章里常常夹杂英文专业术语，例如 `... DNA 的構造很像螺旋梯 ...`，模型借此把英文 `DNA` 与中文「螺旋」建立语义关联；
   - 即使完全没有中英夹杂，中英文文章都共用**阿拉伯数字（digits）和标点符号（punctuations）**。例如中英文维基百科讲到「法国大革命」时都会出现 **1789**，模型看到两边都出现 `1789`，就可能顺藤摸瓜把中英文的「法国大革命」对齐。
2. **Intermediate Language（中介语言传递）**：
   - 既然 mBERT 同时在 104 种语言上训练，也许存在某种神秘的中介语言 $X$，它既与中文共享一部分 token，又与英文共享另一部分 token；于是 mBERT 先把「中文 ↔ $X$」对齐，再把「$X$ ↔ 英文」对齐，间接把中文和英文拉到了一起。

![How alignment happens 传统猜想图：共享 Token、Code-Switching（DNA 与数字/标点）以及中介语言假说](slides/slide_14.webp)

---

### 4.2 颠覆直觉的 Fake-English 实验（K et al., ICLR 2020）

上述两个看似无懈可击的猜想，被 **Karthikeyan K et al., ICLR 2020** 的一篇经典论文用一个极其巧妙的实验直接打破了。

#### 实验设计：人造零重合语言 `Fake-English` + 双语 `B-BERT`
1. **彻底消灭共享 Token 与 Code-Switching**：将英文语料中的**每一个 token**，都一一映射替换成一个英文中绝对不存在的全新符号，构造出人造语言 **Fake-English（`enfake`）**。例如：
   - `English`：`the  cat  is  a  good  cat`
   - `Fake-English`：`甲   乙   天  地  人    乙`
   这样一来，`en` 与 `enfake` 之间 **0% 共享词汇、0% 数字标点重合、0% Code-Switching**。
2. **彻底消灭中介语言**：不再用 104 种语言训练 mBERT，而是**只拿两种语言**从头预训练一个 **Bilingual BERT（B-BERT）**——即只喂给模型 `en` 和 `enfake`（或其他双语组合如 `enfake-es`、`enfake-hi`、`enfake-ru`），物理隔绝任何第三种中介语言的可能。

#### 实验结果（XNLI 准确率 & NER Span F1）

| B-BERT 预训练双语 | Fine-tune（Train） | Test | XNLI Accuracy (%) | Wordpiece Contribution | NER Span F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `en-es` | `en` | `es` | 72.3 | 1.4 | 61.9 (±0.8) |
| `enfake-es` | `enfake` | `es` | **70.9** | — | **62.6 (±1.6)** |
| `en-hi` | `en` | `hi` | 60.1 | 0.5 | 61.6 (±0.7) |
| `enfake-hi` | `enfake` | `hi` | **59.6** | — | **62.9 (±0.7)** |
| `en-ru` | `en` | `ru` | 66.4 | 0.7 | 57.1* (±0.9) |
| `enfake-ru` | `enfake` | `ru` | **65.7** | — | **54.2 (±0.7)** |
| **`en-enfake`** | **`enfake`** | **`enfake`** | **78.0** | **0.5** | **78.9* (±0.7)** |
| **`en-enfake`** | **`enfake`** | **`en`** | **77.5** | — | **76.6 (±0.8)** |

**震撼结论**：
- 看红框内的最后两行：在只用 `en` 和 `enfake` 预训练的 B-BERT 上，**只用假英文（`enfake`）微调**，同语种测试 `enfake` 在 XNLI 上拿到 **78.0%**、NER 拿到 **78.9%**；而**直接零样本测试在真英文（`en`）上**，XNLI 高达 **77.5%**（仅差 0.5%！），NER 高达 **76.6%**！
- 同样地，把 `en` 替换成与西班牙语/印地语/俄语毫无词表交集的 `enfake` 后，跨语言迁移性能几乎没有损失（Wordpiece 共享词表的贡献仅有 **0.5%–1.4%**，在 NER 上 `enfake-es` 和 `enfake-hi` 甚至略高于 `en-es` 和 `en-hi`）。
- **结论**：**mBERT 的跨语言迁移能力，既不需要两种语言共享任何 Token，也不需要 Code-Switching，也不需要任何中介语言！** 至于在完全没有锚点的情况下 Transformer 究竟是靠什么机制（例如语言结构同构性、参数容量共享逼迫特征复用）自发完成对齐的，在当时依然是一个值得持续深挖的开放研究问题。

![Fake-English 破坏性实验表格（K et al., ICLR 2020）：零共享词表且无中介语言下 B-BERT 依然几乎无损迁移](slides/slide_15.webp)

---

## 5. 反转与悖论：如果表征完全语言无关，mBERT 如何正确还原原语言？

### 5.1 MLM 重建目标推导出的必然结论：表征中必含语言身份信息

讲到这里，李宏毅老师提出了一个极其敏锐的逻辑反问（**Sounds weird?**）：
- 前面我们一直在强调，mBERT 把不同语言的同义词对齐在了一起，仿佛去掉了语言差异、只保留了语言无关的纯语义向量（Language-independent Embedding）。
- **但如果表征真的完全「语言无关」，这在逻辑上根本说不通！**
- 因为 mBERT 的预训练任务是 **MLM Reconstruction（遮罩重建）**：
  - 当你输入英文句子 `high est moun tain` 时，模型必须重建出**英文**的 `high est moun tain`；
  - 当你输入中文句子 `深 度 學 習` 时，模型必须重建出**中文**的 `深 度 學 習`。
- **反证法**：如果 mBERT 的隐藏层表征把语言差异彻底抹掉了，模型在输出层就根本不可能分辨当前输入的是中文还是英文，也就不可能稳定地「输入英文还原英文、输入中文还原中文」。既然它能完美完成重建，**mBERT 的表征中必然保留着某种语言身份信息（Language Information）**——只是这些信息不像「中文聚一团、英文聚另一团」那样肉眼可见地分家，而是巧妙地隐含在看似混杂的语义空间之中。

![Sounds weird 悖论示意图：如果表征完全语言无关，Multi-BERT 将无法正确重建对应语言的原词](slides/slide_16.webp)

---

### 5.2 语系聚类证据（Libovický et al., arXiv 2020）

其他文献也从侧面对此给出了强力佐证。**Libovický et al., arXiv 2020**（`https://arxiv.org/abs/2004.05160v3`）将 mBERT 中**每种语言所有 token 的表征向量取平均**，再投影到二维平面上观察：
- 图中每一个标签代表一种语言的「平均表征位置」；
- 结果不仅证明**不同语言的平均表征存在明确的位置差异**，更令人惊叹的是：**属于同一语系（Language Family）的语言会自动聚类在一起**！例如图中的 **Turkic（突厥语族）**、**Slavic（斯拉夫语族）**、**Romance（罗曼语族）**、**Germanic（日耳曼语族）**、**Celtic（凯尔特语族）**、**Indic（印度语族）**、**S. Dravidian（南达罗毗荼语族）**、**Semitic（闪米特语族）** 各自形成清晰簇团。

这说明：**mBERT 的表征空间里不仅藏着语言信息，还以高度符合语言学谱系的结构编码了语言身份。**

![mBERT 各语言平均表征的二维聚类图（Libovický et al., arXiv 2020）：同语系语言自然聚簇](slides/slide_17.webp)

---

## 6. 提取语言身份向量：均值相减实现「零样本翻译」与跨语言 NLI 增强

### 6.1 极简语言偏移向量：中文均值减去英文均值

既然语言信息确实藏在表征里，它究竟是以什么几何形态存储的？实验室的 **劉記良、許宗嫄、莊永松** 三位同学提出了一个**「一秒就能讲完、简单到老师一开始都觉得不可能 work」**的假说与方法：

- 表面上看，在语义空间里「魚」和 `fish`、「兔」和 `rabbit`、「跳」和 `jump`、「游」和 `swim` 彼此贴得很近、混杂在一起；
- **但如果仔细观察每个同义词对的相对方向，也许所有中文词向量都系统性地偏移在对应英文词向量的「左上方」**（存在一个近似全局恒定的平移向量）！
- 要把这个隐藏的语言偏移向量提取出来，只需计算**所有中文表征的均值**减去**所有英文表征的均值**（图中蓝色向量）：

$$\boldsymbol{\mu}_{\text{zh}} = \frac{1}{N_{\text{zh}}} \sum_{x \in \mathcal{D}_{\text{zh}}} \mathbf{h}(x), \qquad \boldsymbol{\mu}_{\text{en}} = \frac{1}{N_{\text{en}}} \sum_{x' \in \mathcal{D}_{\text{en}}} \mathbf{h}(x')$$

$$\boldsymbol{\Delta}_{\text{en}\to\text{zh}} = \boldsymbol{\mu}_{\text{zh}} - \boldsymbol{\mu}_{\text{en}}$$

**大胆推论（If this is true ...）**：如果这个蓝色向量 $\boldsymbol{\Delta}_{\text{en}\to\text{zh}}$ 真的代表了 mBERT 眼里「从英文变成中文」的语言身份差异，那么只要我们：
1. 把一句英文（如 `there is a cat`）输入 mBERT，取出某一层的隐藏表征 $\mathbf{h}_i$；
2. 强行给每个 token 的表征都**加上这个蓝色向量**：$\tilde{\mathbf{h}}_i = \mathbf{h}_i + \boldsymbol{\Delta}_{\text{en}\to\text{zh}}$；
3. 把修改后的表征继续送入 mBERT 原生的 **MLM Reconstruction 输出头**；
4. mBERT 就会「以为自己看到的是中文表征」，从而直接重建出意思相同的中文句子（如 `那 裡 有 一 隻 貓`）——**没有任何翻译训练，单靠向量加法就能做翻译**！

![If this is true 思想实验：给英文句子表征加上中文均值减英文均值的蓝色向量，经重建头输出中文](slides/slide_18.webp)

---

### 6.2 类比 GAN/VAE 的 Attribute Representation（短发变长发）

李宏毅老师立刻指出，这种「类别均值相减提取属性向量」的思想，与他在生成模型课程（GAN / VAE）中讲过的 **Attribute Representation（属性表征）** 如出一辙（参考课程录像：`https://youtu.be/Lhs_Kphd0jg`）：

- 用编码器 $En(\cdot)$ 将所有长发人脸和短发人脸映射到隐空间，计算两类隐向量的均值差得到「长发属性向量」 $z_{\text{long}}$：

$$z_{\text{long}} = \frac{1}{N_1} \sum_{x \in \text{long}} En(x) - \frac{1}{N_2} \sum_{x' \notin \text{long}} En(x')$$

- 将一张短发人脸 $x$ 编码后加上该属性向量，再交给生成器 $Gen(\cdot)$ 解码，就能把短发人脸直接变成保留原人物特征的长发人脸：

$$x \;\Longrightarrow\; En(x) + z_{\text{long}} = z' \;\Longrightarrow\; Gen(z') \quad (\text{Long Hair})$$

在 mBERT 中，**「语义」相当于人脸的身份特征，而「中文 / 英文」就相当于「长发 / 短发」这样的属性向量！**

![类比 GAN/VAE 的 Attribute Representation：用均值差向量将短发人脸变换为长发人脸](slides/slide_19.webp)

---

### 6.3 实验验证「It works!!!」：缩放系数控制英译中比例

三位同学（**劉記良、許宗嫄、莊永松**，发表于 **Liu, et al., arXiv 2020**）真的动手跑了这个实验，并给蓝色向量乘上一个可调的缩放系数 $\alpha$：

$$\tilde{\mathbf{h}}_i = \mathbf{h}_i + \alpha \cdot \boldsymbol{\Delta}_{\text{en}\to\text{zh}}$$

以下是真实模型输出记录：

| 条件 | 句子内容 | 现象解读 |
| :--- | :--- | :--- |
| **Input (en)** | `The girl that can help me is all the way across town. There is no one who can help me.` | 原始英文输入 |
| **Ground Truth (zh)** | `能帮助我的女孩在小镇的另一边。没有人能帮助我。。` | 参考中文翻译 |
| **`en→zh, α = 1`** | `. 孩，can 来我是all the way across 市。。There 是无人人can help 我。` | **变成「晶晶体」（中英混杂）**！已精准译出 `girl→孩`、`me→我`、`town→市`、`is→是`、`no one→无人` |
| **`en→zh, α = 2`** | `. 孩的的家我是这个人的市。。他是他人人的到我。` | **100% 全部变成中文输出**，几乎完全消除了英文词 |
| **`en→zh, α = 3`** | `。，的的的他是的个的的，。。：他是他人，的。他。` | 偏移过度，语义被破坏，坍缩为高频中文虚词（`的`、`他`） |

**核心意义**：虽然从翻译质量来看这当然是个「差劲到不行」的翻译器（毕竟是逐词位置独立平移、无语序重排），但它**铁证如山地证明了**：
1. **mBERT 表征空间中确实存在线性可分离的语言身份方向（均值差向量）**；
2. 只需在中间层对该方向做线性加减（并通过 $\alpha$ 控制强度），就可以直接操控 mBERT 输出的语言种类！

![It works 实验结果图：通过调节缩放系数 alpha 将英文句子逐步转换为中文输出](slides/slide_20.webp)

---

### 6.4 工程应用：测试期 Mean Difference Shifting（MDS）提升跨语言 NLI

看起来「加个向量变晶晶体」好像只是个好玩的现象，**那这招在实际任务中到底有什么用？** 实验室的**莊永松**同学想出了一个非常实用的落地思路：

- **问题根源**：在做 Zero-shot 跨语言迁移（例如在英文上微调 NLI 自然语言推理分类器，然后直接测试中文及其他语言）时，我们原本假设 mBERT 已经把不同语言完全对齐了。但刚刚的实验证明，**不同语言的 token embedding 之间依然残留着一层系统性的均值偏移（Language Shift）**。
- **解法——Mean Difference Shifting（MDS）**：既然我们能够把这层语言差异向量算出来，就可以在 **Testing（推理测试阶段）** 对表征加上对应的均值偏移向量（将测试语言的表征拉向训练语言/消除语言偏移），**整个过程与预训练和微调完全无关，不需要重新训练模型，零训练成本即插即用**！

团队在 **XNLI（11 种非英语测试语言）** 上验证了该方法，完整实验数据如下（**Liu, et al., arXiv 2020**）：

| 方法设置 | en | de | es | ar | el | fr | hi | ru | th | tr | vi | zh | **avg w/o en** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `finetune all layers` | 80.86 | 67.05 | 70.6 | 59.94 | 56.67 | 70.42 | 46.65 | 66.97 | 41.70 | 50.10 | 40.68 | 67.20 | **58.00** |
| `finetune last 6 layers` | 82.16 | 69.34 | 74.73 | 63.91 | 61.52 | 72.95 | 51.00 | 69.46 | 48.94 | 57.23 | 40.76 | 69.96 | **61.80** |
| **`finetune last 6 layers + MDS`** | - | **69.72** | 74.57 | **64.53** | **62.02** | 72.42 | **51.28** | **69.56** | **49.90** | **57.45** | **43.07** | **70.16** | **62.24** |
| `shifting weight`（$\alpha$） | - | 1.5 | 0.2 | 1.0 | 0.9 | 0.7 | 0.3 | 1.0 | 0.4 | 0.4 | 0.5 | 2.0 | — |

从表格中可以读出两条极具价值的工程结论：
1. **冻结底层（`finetune last 6 layers`）比微调全部层（`finetune all layers`）平均暴涨 +3.80 分（58.00 → 61.80）**：只微调后 6 层可以保护底层已经学好的跨语言对齐空间不被英文微调数据「拉偏」（防止灾难性遗忘）。
2. **叠加测试期 MDS 后，11 种非英语测试语言中有 9 种获得稳定提升**（仅 `es` 和 `fr` 略有微降），非英语平均分从 **61.80** 进一步提升至 **62.24（+0.44）**，其中越南语（`vi`）提升 +2.31、泰语（`th`）提升 +0.96、阿拉伯语（`ar`）提升 +0.62。
3. 老师最后也客观指出：**直接用全局均值相减来抹除语言信息的方法还非常粗糙**（需要为不同语言调节 `shifting weight` $\alpha$），但它清晰指明了「解耦语义表征与语言身份表征」的研究方向，期待未来出现更精细的去语言偏移技术。

![跨语言 NLI 测试期加入均值偏移向量（MDS）的架构图与 11 国语言完整实验结果表](slides/slide_21.webp)

---

## 7. 核心直觉与工程经验

1. **多语言联合预训练的「低成本高回报」**：不需要平行语料、不需要语言 ID，仅靠「统一大词表 + 多语言单语 MLM 联合训练」，就能让单一模型涌现出强大的 Zero-shot 跨语言迁移能力。
2. **跨语言落地实战：优先直迁，慎用 Translate-Train**：在低资源语言缺乏标注数据时，**不要盲目用机器翻译把英文/中文训练集翻成目标语言再微调**。对于对字符位置/跨度敏感的任务（尤其是抽取式 QA），翻译噪声带来的掉点往往大于语种一致带来的收益，直接用 mBERT 原语微调零样本迁移反而更强；如果手头同时有目标语言和英文标注，**将两者合并联合微调（如中文 + 英文 QA → 90.1 F1）** 甚至能反超单语预训练模型。
3. **跨语言微调的黄金技巧——冻结底层**：从 NLI 表格对比可以看到，在单语（英文）数据上微调 mBERT 时，**冻结前 6 层、只微调后 6 层**，非英语跨语言平均准确率直接从 58.00% 跃升至 61.80%（+3.8%），有效防止单语微调破坏底层的多语言对齐几何结构。
4. **对齐涌现的两个先决条件**：如果想自训练多语言表征模型，务必保证**每语种具备足够规模的预训练语料**（如从 200k 提升至 1000k 句级别才出现 MRR 质变），并且使用 **Transformer 深度上下文架构**而非静态词向量（Word2Vec / GloVe）。
5. **表征空间的「语义 + 语言偏移」线性近似**：mBERT 的表征并非完全语言无关，而是近似满足 $\mathbf{h}_{\text{lang}}(w) \approx \mathbf{h}_{\text{semantic}}(w) + \mathbf{v}_{\text{lang}}$。工程上可以在不重新训练的前提下，通过在推理阶段做 **Mean Difference Shifting（均值平移）** 或均值中心化（Mean-Centering），低成本缓解源语言与目标语言之间的分布偏移。

---

## 8. 公式与数字核对 / 口播勘误

为了确保学习笔记严谨无误，以下列出本讲中老师口播与投影片细节的精确核对：

1. **XNLI 口误为 SNLI（26:20）**：
   - 老师在讲解 **K et al., ICLR 2020**（Fake-English 实验）时，口播称「在 SNLI 的正确率是 77.5」，实际投影片表格中的评测基准是跨语言自然语言推理数据集 **XNLI**（`en-enfake` 训练 `enfake`、测试 `en` 的 XNLI 准确率为 **77.5%**，NER Span F1 为 **76.6 ± 0.8%**）。
2. **测试期 MDS 平移方向的口播与投影片细节（37:40–38:10）**：
   - **口播与示意图标注**：老师在讲解 NLI 实验时口播称「测试在中文上，就让这些 embedding 看起来更像中文，加上中文和英文间的差异」；且投影片右侧 `Test on Chinese` 下方的输入文字仍保留了从左侧复制过来的 `there is a cat`（属于投影片排版笔误）。
   - **严谨数学方向**：由于下游 NLI 分类器是在**英文**上微调的，当测试阶段输入**中文**句子时，为了消除语言偏移、让下游分类器看到熟悉的分布，应当把中文表征向**英文**空间平移（即减去 $\boldsymbol{\mu}_{\text{zh}} - \boldsymbol{\mu}_{\text{en}}$，等价于加上 $\alpha(\boldsymbol{\mu}_{\text{en}} - \boldsymbol{\mu}_{\text{zh}})$），从而使中文测试表征「更像英文」。
3. **关键人名与文献链接核对**：
   - 台大实验室参与本讲多项核心实验的三位同学姓名准确写法为：**劉記良（Chi-Liang Liu）、許宗嫄（Tsung-Yuan Hsu，注意是「嫄」非「維」）、莊永松（Yung-Sung Chuang）**（语音转写中易误识别为「许宗元 / 庄永生 / 钟永松」）。
   - 投影片引用的核心文献与链接：
     - **Hsu, Liu, et al., EMNLP 2019**：Zero-shot Reading Comprehension（SQuAD / DRCD / KorQuAD 与 Google Translate 对比）
     - **Pires, et al., ACL 2019**：NER（CoNLL）与 POS（UD）跨语言迁移
     - **Wu, et al., EMNLP 2019**：5 项任务跨语言迁移与 WordPiece 重合度相关性分析
     - **Hu, et al., arXiv 2020**：XTREME 基准（`https://sites.research.google/xtreme`）
     - **K, et al., ICLR 2020**：Fake-English 与 B-BERT 消融实验
     - **Libovický, et al., arXiv 2020**：mBERT 语言平均表征语系聚类（`https://arxiv.org/abs/2004.05160v3`）
     - **Liu, et al., arXiv 2020**：语言均值差向量零样本翻译与 MDS 跨语言 NLI 增强
     - GAN Attribute Representation 参考视频：`https://youtu.be/Lhs_Kphd0jg`（注意末尾为数字 `0`，非字母 `D`）。
