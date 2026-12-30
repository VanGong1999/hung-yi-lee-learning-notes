# [DLHLP 2020] 第 18 讲：BERT and its family - Introduction and Fine-tune

> **课程来源**：李宏毅《Deep Learning for Human Language Processing (DLHLP 2020)》第 18 讲  
> **视频链接**：https://www.youtube.com/watch?v=1_gRK9EIQpc  
> **视频时长**：50:09（源分辨率 960×720）  
> **核心内容**：预训练语言模型（Pre-trained Model）的范式与动机、从静态词向量到上下文词向量（Contextualized Word Embedding）、模型规模与长序列架构演进、BERT 适配全部 8 类 NLP 下游任务的 Fine-tune 方法、Feature Extraction vs Full Fine-tune、Adapter 参数高效微调、多层特征加权融合（Weighted Features），以及预训练与微调为何有效的实证与 Loss Landscape 原理解析。  
> **课程衔接说明**：本讲大纲包含三部分——（1）What is pre-train model、（2）How to fine-tune、（3）How to pre-train。本讲实际完整讲授了前两部分，在第 50:00 翻到「Training Methods」标题页时因下课时间已到而结束，BERT 的预训练任务细节（MLM、NSP 等）留待下一讲展开。

---

## 一、NLP 范式演进：从「一任务一模型」到「Pre-train + Fine-tune」

### 1.1 为什么需要预训练模型？

在过去的 NLP 领域中，主流做法是 **「一个任务训练一个独立模型」**（例如情感分析训一个、问答训一个、命名实体识别再训一个）。但现代 NLP 的核心追求已经转向：**先让机器通用（general）地理解人类语言，再去解各式各样的下游 NLP 任务**。

具体工程范式分为两个阶段：

1. **预训练阶段（Pre-train）**：
   - 从网络上爬取海量无标注文本（Text without annotation），这些文章与任何具体 NLP 任务都没有直接关系。
   - 用这些无标注语料训练出一个**「能读懂人类文字的模型」**（A model that can read text）。
2. **微调阶段（Fine-tune）**：
   - 针对某个具体的下游任务（如图中的蓝色、绿色、灰色三个不同任务），只需收集**少量带标注的任务专属数据**（Task-specific data with annotation）。
   - 在预训练模型的基础上做**极少量结构修改**（加上 Task-specific 模块），用有限标注数据微调模型，即可在各个任务上取得极佳表现。

### 1.2 人类学语言的类比

老师用**考托福（TOEFL）、雅思（IELTS）、多益（TOEIC）**来类比这一范式：

- 语言检定考试里有听说读写、填空、选择等各式题型（对应不同的下游 NLP 任务）。
- 人类学英文并不是靠疯狂刷海量选择题「莫名其妙」学会英文的，而是先通过**阅读大量英文文章（Pre-train）**，在通用层面掌握每个词汇的含义与语言规律；
- 考试前只需要做**少量考古题（Task-specific labeled data / Fine-tune）**，就能快速适应不同题型并拿到高分。

![Pre-train 与 Fine-tune 两阶段总范式流程图](slides/slide_01_pretrain_finetune_paradigm.webp)

---

## 二、芝麻街家族命名梗与本讲大纲

### 2.1 NLP 预训练模型的「芝麻街（Sesame Street）」命名传统

讲到预训练语言模型，知名度最高的就是 **BERT**。圈内常调侃「今天的 NLP 领域全都是芝麻街」，因为大量代表性模型都以芝麻街角色命名（老师课堂上还晒出了自己穿女友送的 STAYREAL 芝麻街 T 恤的照片，调侃线上课大家看不到衣服，专门放照片展示）。

老师逐一拆解了各个模型的缩写由来（并狠狠吐槽了后面几篇论文「硬凑缩写」的套路）：

| 模型名称 | 完整英文展开 | 老师点评 |
| --- | --- | --- |
| **ELMo** | **E**mbeddings from **L**anguage **Mo**dels | 最早出圈的芝麻街命名，缩写自然无硬伤 |
| **BERT** | **B**idirectional **E**ncoder **R**epresentations from **T**ransformers | 知名度最高，首字母缩写工整合理 |
| **ERNIE** | **E**nhanced **R**epresentation through K**n**owledge **I**nt**e**gration | **凑得很硬**：`N` 取自 Knowledge 第 2 个字母，`E` 取自 Integration 第 4 个字母；本质是先定好要叫 BERT 的好朋友 Ernie，再硬抽字母 |
| **Grover** | **G**enerating a**R**ticles by **O**nly **V**iewing m**E**tadata **R**ecords | 蓝色角色 Grover（Cookie Monster 太难凑没人凑），同样硬凑：`R` 和 `E` 均非词首字母 |
| **BERT & PALs** | **P**rojected **A**ttention **L**ayers | 对应「BERT 和他的好朋友们」 |
| **Big Bird** | 老师现场编的：Big **B**inary **R**ecursive **D**ecoder? | 2020 年录课时老师纳闷「这么好凑的名字怎么还没人用」，并提及其他未认领角色（Cookie Monster、Oscar、伯爵等） |

![芝麻街家族预训练语言模型命名对照图](slides/slide_02_sesame_street_models.webp)

### 2.2 本讲三段式大纲

整份讲义围绕三个核心问题展开：

1. **What is pre-train model**：所谓「能读懂人类语言的预训练模型」到底长什么样？它能做什么？
2. **How to fine-tune**：手上拿到一个预训练模型后，如何改造并微调它来解各式各样的下游 NLP 任务？
3. **How to pre-train**：这样的预训练模型本身是如何被训练出来的？（本讲最后翻到标题页后因时间结束，留待下一讲详细讲授。）

![本讲三段式课程大纲](slides/slide_03_outline.webp)

---

## 三、What is Pre-train Model：从静态词向量到上下文词向量

### 3.1 静态词向量（Static Word Embedding）及其演进

在 ELMo、BERT 出现之前，NLP 领域就已经有预训练模型了。它们的核心任务是：**把输入的每一个 token 表示成一个 Embedding 向量**，并要求：
- 语义相近的 token 拥有更接近的向量；
- 向量的某些维度隐含着与语义的关联性。

#### （1）查表式模型：Word2vec 与 GloVe

最经典的静态词向量模型（如 **Word2vec**，Mikolov et al., NIPS'13；**GloVe**，Pennington et al., EMNLP'14）在推理时本质上就是 **「吃一个 token，吐一个向量」**——实现上只需维护一张 **查找表（Table Look-up）**，例如「羊、猫、狗、鸡、猪」各对应一个固定向量。

![静态词向量查表模型 Word2vec 与 GloVe 示意图](slides/slide_04_static_embedding_lookup.webp)

#### （2）英文词级 OOV 难题与子词/字符级解法：FastText

如果把英文的 **word** 当作 token，查表法会遇到致命问题：**英文词汇量无穷无尽，新词不断被创造出来**，查表法永远会遇到词表中找不到的 OOV（Out-of-Vocabulary）词汇。

解决办法是将模型输入改为**英文字符序列（character sequence）**，例如把单词 `reuse` 拆成 `r, e, u, s, e` 送入模型输出一个向量。这样模型就有机会通过**词首、词根（prefix / root）**推断从未见过的新词的语义。代表模型即 **FastText**（Bojanowski et al., TACL'17）。

![英文字符级词向量模型 FastText 示意图](slides/slide_05_fasttext_char_embedding.webp)

#### （3）中文汉字的独特解法：汉字图像 + CNN

中文还有一种非常有意思的思路：中文常说「有边读边」，**部首偏旁本身就带有很强的语义信息**（例如看到虫部多与昆虫有关、水部与水有关、木部与植物/木头有关）。同时每个汉字本身就像一幅方块图画。

因此有研究（Su et al., EMNLP'17）直接将单个汉字（如「信」字）渲染为 **$60 \times 60$ 分辨率的图像（image）**，直接输入 **CNN** 生成该字的 Embedding。虽然 CNN 未必真能达到「人言为信」「止戈为武」那样高端的造字法理解，但至少能捕捉偏旁部首的视觉共性，带来一定增益。

![将中文汉字作为图像输入 CNN 提取词向量示意图](slides/slide_06_chinese_char_cnn.webp)

### 3.2 静态词向量的致命痛点：一词多义（Polysemy）

无论是 Word2vec、GloVe、FastText 还是汉字 CNN，它们共同的最大缺陷在于：**完全不考虑上下文（Context）——只要 token 相同，输出的向量就完全一样**。

老师举了一个非常形象的中文例子：**「养只狗」的「狗」** vs **「单身狗」的「狗」**（课堂配图热梗：「大家都听我说！我们都是狗！」）：

- 静态词向量模型会给这两个「狗」分配**一模一样的向量**，但它们在语义上显然不同（一个是动物宠物，一个是自嘲单身的人）。
- **为什么不能简单粗暴地拆成两个不同 token（`狗₁` 和 `狗₂`）？**
  - 老师指出，过去确实有人尝试为不同词义加下标来区分，但这并非好方案——因为这两个「狗」的语义**并非毫无关联**。
  - 为什么网络上说「单身狗」，而不是「单身猫」「单身猪」「单身鸡」「单身狮子」？因为在中文语境里，「狗」常带贬义或轻贱色彩（如「狐群狗党」「猪朋狗友」），「单身狗」正是借用了这种语义延伸。把它们硬拆成完全独立的 token 会丢失这种内在语义联系。

![静态词向量的一词多义痛点：养只狗与单身狗得到相同向量](slides/slide_07_polysemy_problem.webp)

### 3.3 上下文词向量（Contextualized Word Embedding）

**ELMo、BERT 等现代预训练模型的核心突破，就是提出了 Contextualized Word Embedding**：

- **与静态词向量的本质区别**：过去是「吃一个 token，吐一个向量」；现在是 **「吃进一整句话（整个 token 序列），完整看过上下文之后，再为每一个 token 输出对应的向量」**。
- 这样一来，「养只狗」的「狗」和「单身狗」的「狗」虽然字面相同，但由于上下文不同，模型就能为它们输出**不同的向量**（图中用不同颜色的向量条表示）。

![上下文词向量机制：输入整句后再为每个 token 生成不同向量](slides/slide_08_contextualized_embedding.webp)

### 3.4 模型架构与课堂 Q&A：为什么不用 Tree-based Model？

从架构上看，Contextualized Word Embedding 模型需要做的事情极其明确：**输入一个 token 序列，输出一个等长的向量序列**——这本质上就是 Seq2Seq 模型中的 **Encoder**。

现代预训练 Encoder 通常**非常深（Many Layers）**，动辄 6 层、12 层、24 层。常见的底层神经网络模块包括：
- **LSTM**（例如 **ELMo** 采用双向 LSTM）；
- **Self-attention layers**（例如 **BERT** 采用多层 Transformer Encoder）；
- **Tree-based model (?)**：将句法树结构显式编码进模型（参考视频：`https://youtu.be/z0uOq2wEGcc`）。

![深度上下文词向量编码器架构：LSTM、Self-attention 与 Tree-based 对比](slides/slide_09_encoder_architectures.webp)

#### 课堂实时问答（16:43 – 18:35）：Tree-based Model 为什么不流行？

有同学提问：**「大家少用 Tree-based model，是因为它不好写吗？」**

老师给出了非常透彻的工程与学术双重视角回答：
1. **代码实现难度不是根本原因**：好不好写固然是一个因素，但如果某个模型真的碾压一切，社区自然会有人把它封装成 TensorFlow / PyTorch 的标准 module，封装好之后大家用起来就很简单了。
2. **根本原因是实证效果没有明显优势**：早期 Tree-based model 刚出来时大家觉得「好潮」，认为处理语言就该显式利用文法结构；但后来大量任务对比发现，**在 NLI、文本摘要（Summarization）、问答（QA）等通用 NLP 任务上，LSTM 往往更强，Tree-based 就算赢也只是微弱小胜，没有大胜**。
3. **Tree-based 的真正主场**：它只有在**文法结构极其清晰、严格无歧义**的问题上才会明显赢过 LSTM，典型例子是**处理数学表达式**（输入一个数学式，输出运算结果）。
4. **反过来看**：Self-attention 和 LSTM 经过大规模预训练之后，**其实已经隐式学到了句法/文法信息**，因此不再需要人工硬编码句法树。

### 3.5 中文 BERT 实测验证：「苹」字的 10 句余弦相似度热力图

为了直观验证 Contextualized Word Embedding 是否真的能区分多义词，老师用**中文 BERT** 实际编码了 **10 个都包含「苹」字的句子**，提取每个句子中「苹」字的向量并计算两两之间的**余弦相似度（Cosine Similarity）**：

$$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$

- **前 5 句（「苹」指水果苹果）**：
  1. 今天买了苹果来吃
  2. 进口苹果(富士)平均每公斤下跌12.3%
  3. 苹果茶真难喝
  4. 老饕都知道智利的苹果季节即将到来
  5. 进口苹果因防止水分流失故添加人工果蜡
- **后 5 句（「苹」指苹果公司 Apple Inc.）**：
  6. 苹果即将于下月发表新款 iPhone
  7. 苹果获新 Face ID 专利
  8. 今天买了苹果手机
  9. 苹果的股价又跌了
  10. 苹果押宝指纹辨识技术

热力图结果呈现出极为清晰的 **$2 \times 2$ 块对角结构**：左上角 $5 \times 5$（水果之间）与右下角 $5 \times 5$（科技公司之间）颜色明亮（相似度高），而左下与右上交叉区域呈深蓝/深紫色（相似度低）。这直观证明了 **BERT 确实能依据上下文把同一个字映射到不同的语义表示**。

![中文 BERT 对 10 个含苹字句子的余弦相似度热力图](slides/slide_10_bert_apple_cosine_sim.webp)

---

## 四、模型规模两极分化与长序列架构演进

### 4.1 趋势一：Bigger Model（像盖高楼大厦与金字塔）

近年来预训练模型参数量呈指数级暴涨（图示来自微软 Turing-NLG 博客：`https://www.microsoft.com/en-us/research/blog/turing-nlg-a-17-billion-parameter-language-model-by-microsoft/`）：

- **2018 年**：ELMo（94M）→ OpenAI GPT（110M）→ BERT-Large（340M）；
- **2019 年初至年中**：Transformer ELMo（465M）→ **GPT-2（1.5B）**（刚发布时大家已经惊呼「太大了、上亿参数」）→ MT-DNN（330M）、XLM（665M）、XLNet（340M）、Grover-Mega（1.5B）、RoBERTa（355M）；
- **2019 年底**：NVIDIA 发布 **Megatron-LM**（Shoeybi et al., arXiv'19，**8.3B** 参数）；
- **2020 年初**：Microsoft 发布 **Turing-NLG**（**17B** 参数，超过 Megatron-LM 的两倍）。

![预训练语言模型参数规模指数增长趋势图](slides/slide_11_bigger_models.webp)

### 4.2 趋势二：Smaller Model（「穷人的 BERT」与网络压缩）

有同学在弹幕/课堂中吐槽「感觉只有大公司才用得起」，老师顺势引出另一个同样火热的研究方向——**让模型变小**（老师幽默称之为「穷人做的 BERT」「穷人的蔷薇」）：

- **代表性轻量化 BERT 家族**：
  - **Distill BERT**（Sanh et al., NeurIPS workshop'19）
  - **Tiny BERT**（幻灯片标注 Jian et al., arXiv'19，原论文一作 Jiao）
  - **Mobile BERT**（Sun et al., ACL'20）
  - **Q8BERT**（Zafrir et al., NeurIPS workshop 2019）
  - **ALBERT**（Lan et al., ICLR'20）——老师特别重点强调了 **ALBERT** 的神奇之处：**它与原版 BERT 架构几乎完全一样，但原版 BERT 的 12 层或 24 层各自拥有独立参数，而 ALBERT 让所有 12 层/24 层共享同一套参数**。结果参数量大幅缩减的同时，效果不仅没有下降，反而比原版 BERT 还略好一点。

![轻量化 BERT 家族模型列表与 ALBERT 参数共享示意图](slides/slide_12_smaller_models.webp)

这些模型变小的底层技术均属于经典 **Network Compression（网络压缩）** 范畴（参考李宏毅机器学习课程视频：`https://youtu.be/dPp8rCAnU_A`）：
1. **Network Pruning（网络剪枝）**
2. **Knowledge Distillation（知识蒸馏）**
3. **Parameter Quantization（参数量化）**
4. **Architecture Design（高效架构设计）**

老师特别推荐了一篇极佳的综述博客，系统梳理了压缩 BERT 的所有方法：`http://mitchgordon.me/machine/learning/2019/11/18/all-the-ways-to-compress-BERT.html`。

![Network Compression 四大技术方向与 BERT 压缩综述参考链接](slides/slide_13_network_compression.webp)

### 4.3 趋势三：突破长度限制的新型网络架构

除了压缩模型，近年在网络架构设计上的另一大突破是**让模型能够阅读超长序列**——不再局限于 BERT 默认的 512 个 token，而是希望一口气读完一整篇文章甚至一整本书：

1. **Transformer-XL: Segment-Level Recurrence with State Reuse**（Dai et al., ACL'19）：
   - 传统 Transformer 每次只能处理固定长度片段（如 512 tokens），片段之间信息割裂。
   - Transformer-XL 通过**跨片段复用前一段的隐藏状态**（训练时对前段状态做 `Fixed (No Grad)` 阻断梯度以省显存），使模型能够捕捉跨 segment 的长程依赖，在推理评估阶段有效上下文窗口大幅延展。
2. **Reformer**（Kitaev et al., ICLR'20）与 **Longformer**（Beltagy et al., arXiv'20）：
   - 标准 Self-attention 的计算复杂度为 **$O(N^2)$**（其中 $N$ 为序列长度）。当 $N$ 达到整本书的量级时，$O(N^2)$ 会导致计算与显存彻底爆炸。
   - Reformer 与 Longformer 的共同目标正是**降低 Self-attention 的复杂度**，从而支持超长文本处理。

![面向超长序列的新型 Transformer 架构：Transformer-XL、Reformer 与 Longformer](slides/slide_14_long_sequence_architectures.webp)

---

## 五、How to Fine-tune：用预训练模型统一解决全部 8 类 NLP 任务

### 5.1 微调总框架与 NLP 任务 $2 \times 4$ 分类法

拿到一个「输入 token 序列、输出向量序列」的预训练模型后，微调的基本做法是：**在预训练模型顶部叠加一个 Task-specific Layer**，组成面向特定 NLP 任务的完整模型。

![Fine-tune 总框架：Pre-trained Model 叠加 Task-specific Layer](slides/slide_15_finetune_overview.webp)

延续第 17 讲对 NLP 任务的系统分类，所有主流 NLP 任务都可以按 **输入 2 类 × 输出 4 类 = 共 8 种组合** 来统一建模：

- **输入（Input）2 类**：
  1. `one sentence`（单个句子）
  2. `multiple sentences`（多个句子）
- **输出（Output）4 类**：
  1. `one class`（整句/整段输出一个类别）
  2. `class for each token`（为每个 token 输出一个类别）
  3. `copy from input`（从输入中直接抽取片段）
  4. `general sequence`（生成任意长度的新序列）

下面逐一拆解如何把 Pre-trained Model 改造成支持全部这 2 + 4 种输入输出形态。

![NLP 任务按输入 2 类与输出 4 类的系统分类](slides/slide_16_nlp_tasks_taxonomy.webp)

### 5.2 输入侧改造：单句与多句（`[SEP]`）

- **单句输入（one sentence）**：直接把句子的 token 序列送进预训练模型即可。
- **多句输入（multiple sentences）**：典型应用包括：
  - **QA（问答）**：Sentence 1 = `Query`，Sentence 2 = `Document`；
  - **NLI（自然语言推理）**：Sentence 1 = `Premise`（前提），Sentence 2 = `Hypothesis`（假设）。
- **标准解法**：在两个句子之间插入一个特殊分隔符 **`[SEP]`**，将多句拼接为一条完整的长序列送入模型，模型同样为每个位置（包括 `[SEP]`）输出一个向量。
- **重要前提**：为了让模型真正懂得 `[SEP]` 代表句子边界，**在 Pre-train 阶段就必须让模型见过 `[SEP]` 符号**。

![多句输入处理：使用 SEP 分隔符拼接两句再输入模型](slides/slide_17_input_multiple_sentences.webp)

### 5.3 输出侧四大范式详解

#### 范式一：Output — One Class（单标签分类）

目标：机器读完整个输入后，只输出**一个类别**（例如情感分析、新闻分类、NLI 三分类等）。

- **原版 BERT 的经典做法**：
  - 在输入序列的最开头强制加上一个特殊符号 **`[CLS]`**；
  - 在预训练阶段就引导模型：看到 `[CLS]` 时，该位置输出的向量应当聚合**整个句子的全局语义**；
  - 下游微调时，只需取出 `[CLS]` 位置的输出向量，送入一个 Task-specific 分类器即可。老师特别指出：**在原版 BERT 论文中，这个 Task-specific 分类器甚至简单到只是一层线性变换（Linear Transform）就足够了**；如果觉得太简单，也可以多叠几层。
- **替代做法（如果预训练模型没有 `[CLS]`）**：
  - 将**所有 token 的输出向量**一起送入一个 Task-specific 模型（例如 RNN / LSTM）读取后再输出类别；
  - 或者更简单地把所有输出向量**做平均（Average Pooling）**后直接送入分类器。

![输出范式一：One Class，通过 CLS 向量或全序列汇聚进行分类](slides/slide_18_output_one_class.webp)

#### 范式二：Output — Class for Each Token（序列标注）

目标：为输入的**每一个 token** 都预测一个类别（如词性标注 POS Tagging、命名实体识别 NER、槽位填充 Slot Filling）。

- **做法**：将预训练模型为每个 token 输出的 contextualized embedding 序列直接送入一个 Task-specific 模型（如逐位置的线性分类层，或一层 LSTM 再分类），为每个 token 输出对应类别。

![输出范式二：Class for Each Token，为每个 token 预测类别](slides/slide_19_output_token_class.webp)

#### 范式三：Output — Copy from Input（抽取式问答 Extraction-based QA）

虽然「完全从输入拷贝」的任务不算特别多，但其中最经典的代表就是 **抽取式问答（Extraction-based QA，如 SQuAD）**：

- **形式化定义**：
  - 输入一篇文章 $D = \{d_1, d_2, \dots, d_N\}$ 和一个问题 $Q = \{q_1, q_2, \dots, q_M\}$；
  - QA 模型只需输出**两个整数 $(s, e)$**，分别代表答案在文章中的起始与结束位置；
  - 最终答案即为直接从原文截取的连续片段：$A = \{d_s, \dots, d_e\}$。
- **课堂 SQuAD 实例**：
  - 原文为一段关于气象学降水（precipitation）的英文介绍；
  - 问题 1：*"What causes precipitation to fall?"* → 答案：`gravity`；
  - 问题 2：*"Where do water droplets collide with ice crystals to form precipitation?"* → 答案：`within a cloud`（在原文中对应第 $s = 77$ 到第 $e = 79$ 个词，模型只需输出整数 `77` 和 `79`）。

![输出范式三：抽取式问答 Extraction-based QA 的问题定义与 SQuAD 实例](slides/slide_20_output_extraction_qa.webp)

- **原版 BERT 的极简实现**：
  - 将输入拼为：`[CLS]` + $q_1, q_2$（question）+ `[SEP]` + $d_1, d_2, d_3$（document）。
  - **Task-specific 参数极度精简——整个任务专属模块只有两个可学习的向量**：
    - **橙色起始向量 $\mathbf{v}_s$**：专门负责侦测答案起点（start）；
    - **蓝色结束向量 $\mathbf{v}_e$**：专门负责侦测答案终点（end）。
  - 设文章第 $i$ 个 token 经 BERT 输出的向量为 $\mathbf{h}_i \in \mathbb{R}^d$（$i=1,\dots,N$），分别计算与 $\mathbf{v}_s$、$\mathbf{v}_e$ 的**内积（Dot Product）**并通过 **Softmax** 得到起点与终点的概率分布：

$$p_i^{\text{start}} = \frac{\exp(\mathbf{v}_s^\top \mathbf{h}_i)}{\sum_{j=1}^{N} \exp(\mathbf{v}_s^\top \mathbf{h}_j)}, \qquad p_i^{\text{end}} = \frac{\exp(\mathbf{v}_e^\top \mathbf{h}_i)}{\sum_{j=1}^{N} \exp(\mathbf{v}_e^\top \mathbf{h}_j)}$$

$$s = \arg\max_{i} p_i^{\text{start}}, \qquad e = \arg\max_{i} p_i^{\text{end}}$$

- **课堂数值示例**：
  - 起始位置 Softmax 分布为 $[0.3, \mathbf{0.5}, 0.2]$ → 最大值在第 2 位，得 $s = 2$；
  - 结束位置 Softmax 分布为 $[0.1, 0.2, \mathbf{0.7}]$ → 最大值在第 3 位，得 $e = 3$；
  - 最终抽取答案即 `"d_2 d_3"`。
- **工程扩展**：如果你觉得只用两个向量太简单，完全可以把 Task-specific 模块换成 LSTM 等更复杂的网络来预测 $(s, e)$，这完全取决于你的任务设计。

![BERT 求解抽取式 QA：起点与终点向量内积加 Softmax 预测答案跨度](slides/slide_21_bert_qa_start_end.webp)

#### 范式四：Output — General Sequence（Seq2Seq 文本生成）

目标：输入一段序列，输出任意长度的全新序列（如机器翻译、摘要、对话生成）。老师介绍了两种截然不同的改造方案：

##### 方案 v1：预训练模型当 Encoder + 新建 Task-specific Decoder

- 最直观的做法：预训练模型本身就是「输入 token 序列、输出向量序列」，天然适合直接充当 Seq2Seq 架构的 **Encoder**；
- 然后在外面接一个常规的 **Attention + Task-specific Decoder**，自回归生成 $w_4, w_5, \langle\text{EOS}\rangle$。
- **核心缺点**：**整个 Decoder 的参数完全没有经过预训练**。在下游任务标注数据很少时，我们希望**模型中绝大多数参数都是预训练过的、未预训练的 Task-specific 参数越少越好**，因此 v1 未必是最优设计。

![输出范式四 v1：预训练模型作为 Encoder 搭配未预训练的 Decoder](slides/slide_22_output_seq2seq_v1.webp)

##### 方案 v2：单预训练模型自回归解码（Encoder + Decoder 一体化）

- 将输入序列 $w_1, w_2$ 送入预训练模型后，在末尾接上一个特殊分隔符 **`[SEP]`**；
- 取出 `[SEP]` 位置对应的输出向量，送入一个极轻量的 Task-specific 预测头，输出目标序列的第一个词 $w_3$；
- 将刚生成的 $w_3$ **反馈拼回输入序列末尾**，再经预训练模型和 Task-specific 头预测 $w_4$；
- 反复自回归执行，直到预测出 $\langle\text{EOS}\rangle$ 结束解码。
- 这样就让**同一个预训练模型同时扮演了 Encoder 与 Decoder 的角色**，最大化利用了预训练参数。

![输出范式四 v2：利用 SEP 与自回归反馈将预训练模型同时用作 Decoder](slides/slide_23_output_seq2seq_v2.webp)

---

## 六、微调策略进阶：全量微调、Adapter 与多层特征加权

### 6.1 Feature Extractor（冻结） vs Full Fine-tune（全量微调）

有了下游任务的标注数据后，更新参数有两种基本策略：

1. **Feature Extractor（固定预训练模型）**：
   - 预训练模型训练完毕后**完全冻结（Fix）**，只当作特征提取器吐出 Embedding；
   - 只用下游数据训练顶部的 Task-specific 层。
2. **Full Fine-tune（端到端全量微调）**：
   - 把 Pre-trained Model 与 Task-specific 层拼接成一个**巨大的整体模型（a gigantic model）**，端到端同时更新所有参数。
   - **直觉困惑与解答**：按理说在少量标注数据上训练这么庞大的模型极易过拟合（Overfit），但因为**主体参数来自预训练初始化而非随机初始化**（只有极小的 Task-specific 层是随机初始化的），实际并没有那么容易过拟合。
   - **实证结论**：在大量文献中，**全量微调整个模型的效果普遍显著优于冻结预训练模型做 Feature Extractor**。

![Feature Extractor 冻结特征提取与 Full Fine-tune 全量微调对比](slides/slide_24_finetune_vs_feature_extractor.webp)

### 6.2 多任务存储瓶颈与 Adapter（参数高效微调）

#### 痛点：每个任务都要存一份上亿参数的完整副本

如果采用全量微调，当你有 3 个（甚至几十个）不同下游任务时，原本共享的黄色预训练模型在各自微调后会变成蓝色、绿色、灰色三个**完全不同的大模型**。对于动辄数亿参数的大模型而言，为每个任务单独保存一份完整权重会带来灾难性的存储开销（**「Large Memory is needed QQ」**）。

![全量微调多任务带来的巨大存储开销问题](slides/slide_25_adapter_memory_problem.webp)

#### 解法：Adapter（Stickland et al., ICML'19; Houlsby et al., ICML'19）

**核心思想**：能否在微调时**只调整预训练模型中极小一部分新增参数**？

- 在预训练模型内部插入少量轻量化网络层，称为 **Adapter（简写 `Apt`）**；
- 微调时**冻结预训练模型主体参数，只更新 Adapter 和 Task-specific 层的参数**（图中大块黄色模型保持原色不变，只有小小的 `Apt` 变成蓝/绿/灰色）；
- 部署存储时，**只需保存一份共享的冻结预训练底座 + 每个任务极小的 Adapter 权重**，总存储量大幅下降。

![Adapter 方案：共享冻结底座模型，每个任务仅保存极小 Adapter 参数](slides/slide_26_adapter_solution.webp)

#### Adapter 的具体内部结构（Houlsby et al., ICML'19）

论文链接：`https://arxiv.org/abs/1902.00751`

- **插入位置**：**预训练阶段完全没有 Adapter**，准备微调时才插入。在每个 Transformer Layer 中插入两处：
  1. `Multi-headed attention` + `Feed-forward layer` 之后、`Add & Layer Norm` 之前；
  2. `2× Feed-forward layer` 之后、`Add & Layer Norm` 之前。
- **内部瓶颈架构（Bottleneck + Residual）**：
  - 输入维度 $d$ → `Feedforward down-project`（线性降维到很小的瓶颈维度 $m \ll d$）→ `Nonlinearity`（非线性激活）→ `Feedforward up-project`（线性升维回原维度 $d$）→ 加上**残差跳跃连接（Skip Connection）**。
  - 设输入向量为 $\mathbf{h} \in \mathbb{R}^d$，降维矩阵 $\mathbf{W}_{\text{down}} \in \mathbb{R}^{m \times d}$，升维矩阵 $\mathbf{W}_{\text{up}} \in \mathbb{R}^{d \times m}$，则 Adapter 输出为：

$$\text{Adapter}(\mathbf{h}) = \mathbf{h} + \mathbf{W}_{\text{up}}\,\sigma(\mathbf{W}_{\text{down}}\mathbf{h})$$

- 通过控制瓶颈维度 $m$，可将新增参数量压到极低。

![Transformer Layer 中 Adapter 插入位置与瓶颈残差结构图](slides/slide_27_adapter_architecture.webp)

#### 实证效果：Adapter vs 只微调顶层（Fine-tune top layers）

在 Houlsby et al. (ICML'19) 的多任务基准测试中：
- **横轴**：每个任务的可训练参数量（对数坐标 $10^5 \sim 10^9$，越往右参数越多）；
- **纵轴**：`Accuracy delta (%)`，以**全量微调整个模型的效果为 $0\%$ 基准**；阴影带宽表示在多个不同 NLP 任务上的波动范围。
- **蓝色曲线（Fine-tune top layers）**：
  - 只微调最顶层（约 $10^6$ 参数）：平均精度暴跌接近 **$-10\%$**，个别任务甚至跌超 **$-20\%$**；
  - 微调顶部多层（约 $10^7$ 参数）：仍跌约 **$-8\%$**；
  - 必须一直放开到接近 $10^8$ 级别（几乎全量微调）才能逼近 $0\%$。
- **橙色曲线（Adapters）**：
  - 仅需约 **$3 \times 10^5 \sim 10^6$ 个参数/任务**（比全量微调少两个数量级），精度就能稳定贴近 **$0\%$**（平均损失不到 $1\%$），且不同任务间的波动区间极窄。
- 老师同时指出：Adapter 具体如何设计、插在网络哪个位置最优，依然存在很大的研究空间。

![Adapter 与 Fine-tune top layers 的精度损失与可训练参数量对比曲线](slides/slide_28_adapter_vs_top_layers.webp)

### 6.3 Weighted Features（多层隐状态加权融合）

前面所有方案都默认只取预训练模型**最顶层（例如第 12 层或第 24 层）**的输出送给下游任务。但深度预训练模型的**不同层提取的语言学信息并不相同**（浅层与深层关注点各异），不同下游任务对各层特征的需求也不同。

因此一种常见的增强做法是 **Weighted Features**（也是 ELMo 等模型常用的技巧）：
- 对同一个输入 token，取出每一层的隐状态输出 $\mathbf{x}^1, \mathbf{x}^2, \dots, \mathbf{x}^L$；
- 引入一组可学习标量权重 $w_1, w_2, \dots, w_L$，将各层特征做加权求和后再送入 Task-specific 层（PPT 以两层为例写作 $w_1 \mathbf{x}^1 + w_2 \mathbf{x}^2$）：

$$\mathbf{x}_{\text{fused}} = \sum_{\ell=1}^{L} w_\ell \mathbf{x}^\ell$$

- **权重来源**：$w_1, w_2, \dots, w_L$ 直接作为 **Task-specific Layer 参数的一部分**，在下游任务训练过程中端到端自动学出，由任务自己决定哪一层更重要。

![Weighted Features 多层隐状态加权融合机制示意图](slides/slide_29_weighted_features.webp)

---

## 七、为什么需要预训练模型？为什么微调如此有效？

### 7.1 实证一：GLUE 基准上的性能飞跃

最直接的答案：**预训练模型实实在在带来了颠覆性的性能提升**。

在通用语言理解基准 **GLUE** 上（图示来源：`https://arxiv.org/abs/1905.00537`）：
- **黑色水平实线（1.0）**：代表人类平均表现（Human Performance，已归一化为 1.0）；
- **各个散点**：代表模型在 9 项子任务（CoLA、SST-2、MRPC、STS-B、QQP、MNLI、QNLI、RTE、WNLI）上的相对得分；
- **蓝色虚线**：代表各模型在全部子任务上的平均 GLUE Score。

可以看到清晰的技术跃升轨迹：
- 早期 `BiLSTM+ELMo+Attn`：平均分约 **0.80**；
- `OpenAI GPT`：提升至约 **0.84**；
- `BERT + Single-task Adapters` / `BERT (Large)`：跃升至 **0.92+**；
- 随后 `BERT on STILTs`、`BERT + BAM`、`SemBERT`、`Snorkel MeTaL`、`ALICE (Large)` 持续推进至 **0.94–0.96**；
- 到 `MT-DNN (ensemble)` 与 `XLNet-Large (ensemble)`：**机器平均分已经突破 1.0，在 GLUE 基准上达到甚至超越人类表现**。

> **老师的严谨提醒**：我们不敢说有了这些模型后，机器对语言的真正理解能力已经能与人类相提并论，但至少在 GLUE 这个基准测试上，机器表现确实已经和人类不相上下。

![预训练模型在 GLUE 基准上的分数演进与人类表现对比图](slides/slide_30_why_pretrain_glue.webp)

### 7.2 实证二：优化视角——相同容量下微调收敛极快（Hao et al., EMNLP'19）

除了性能数字，文献也深入剖析了「为什么预训练 + 微调有效」。老师引用了 **Hao et al., EMNLP'19**（`https://arxiv.org/abs/1908.05620`）中的两个经典实验。

第一个实验对比了 **有预训练后微调（实线，fine-tune）** 与 **完全相同架构、相同参数量从零随机初始化训练（虚线，scratch）** 在 4 个任务（MNLI、RTE、MRPC、SST-2）上的 **Training Loss vs Epochs** 曲线：

- **惊人现象**：按理说两者的模型大小完全相同，模型容量（capacity）完全一致，拟合训练数据的难易程度应该差不多才对；
- **实测结果**：
  - **实线（Fine-tune）**：所有 4 个任务在短短 **2–4 个 Epoch 内**，Training Loss 就断崖式跌至接近 **0**；
  - **虚线（Train from scratch）**：随机初始化的模型非常难以拟合训练数据（例如 `RTE scratch` 在前 8 个 Epoch 几乎卡死在 `0.7` 附近，跑满 20 Epoch 依然高于 `0.13`；`MNLI scratch` 20 Epoch 后仍停在 `0.09` 左右）。
- **结论**：**预训练为庞大的深度网络提供了一个极其优越的优化起点，使其能够轻松快速地拟合下游训练数据**。

![预训练微调与从零训练在 4 个任务上的 Training Loss 收敛曲线对比](slides/slide_31_why_finetune_loss.webp)

### 7.3 实证三：泛化视角——Loss Landscape 中的「峡谷」与「盆地」

光看 Training Loss 低还不够——压低训练误差会不会只是过拟合（Overfit）？在未见过的测试集上**泛化能力（Generalization）**又如何？

Hao et al. (EMNLP'19) 通过将上亿维参数空间投影到二维平面，可视化了模型的 **3D Loss Landscape**（二维 $x$-$y$ 平面上每个点代表一组模型参数，海拔高度代表训练集 Loss；可视化绘制方法参考李宏毅 Deep Learning Theory 课程视频：`https://youtu.be/XysGHdNOTbg`）：

- **左图（Training from scratch）**：从随机 `start point` 出发，虽然也能优化走到一个 `end point`（局部极小值），但这个极小值是一个**极其陡峭狭窄的「峡谷」（sharp local minimum）**；
- **右图（Fine-tuning BERT）**：从预训练权重 `start point` 出发，优化落入的 `end point` 是一个**非常宽阔平滑的「盆地」（flat / wide local minimum）**。

**深度学习理论核心结论**：
- **局部极小值的山凹（谷底）越陡峭（峡谷）**，参数稍有偏移或遇到分布微小的测试集偏移时 Loss 就会剧烈飙升，**模型泛化能力越差**；
- **局部极小值的山凹越宽阔平滑（盆地）**，对数据扰动鲁棒性极强，**模型泛化能力越强**。
- 这正是预训练 + 微调不仅训得快（优化好），而且测试集表现好（泛化强）的深层几何原因。

![从零训练与微调 BERT 的 3D Loss Landscape 对比：陡峭峡谷 vs 宽阔盆地](slides/slide_32_why_finetune_landscape.webp)

---

## 八、本讲小结与下讲预告

- 本讲系统回答了前两个核心问题：**「什么是预训练模型（Contextualized Word Embedding 及其大小与架构演进）」**与**「如何 Fine-tune 预训练模型解决全部 8 类 NLP 下游任务，以及 Adapter、Weighted Features 与微调有效性的深层原理」**。
- 课程在第 50:00 进入第三部分标题页 **「Training Methods（How to pre-train）」** 时恰逢下课时间，预训练的具体训练方法（包括 MLM、NSP 等）将在下一讲展开。

---

## 九、核心直觉与工程经验

1. **Contextualized Embedding 的本质不是「更贵的词表」，而是「带上下文编码能力的通用特征底座」**：判断一个下游任务是否受益于 BERT 类模型，关键看语义是否高度依赖语境（多义词、指代、长距离修饰）。
2. **下游改造的第一原则：最大化复用预训练参数，最小化随机初始化参数**：
   - 在标注数据稀缺时，Task-specific 头越轻量越好（如分类只需一层 Linear，抽取式 QA 只需两个向量 $\mathbf{v}_s, \mathbf{v}_e$）；
   - 做生成任务（Seq2Seq）时，若从零训练一个庞大 Decoder（v1），小样本场景下效果往往受限，让预训练模型同时承担解码职责（v2）更符合参数复用原则。
3. **输入特殊符号（`[CLS]`、`[SEP]`）必须与预训练阶段对齐**：微调时引入 `[SEP]` 区分句对或用 `[CLS]` 汇聚整句，前提是模型在 Pre-train 时已经见过并学习过这些符号的语义；若所用模型无 `[CLS]`，应采用全序列平均池化或接轻量 RNN 聚合。
4. **全量微调 vs 冻结 vs Adapter 的工程权衡**：
   - 单任务且追求极致精度：**Full Fine-tune** 几乎总是优于冻结 Feature Extraction；
   - 多任务部署、显存/磁盘受限：**Adapter**（仅需 $10^5 \sim 10^6$ 可训练参数/任务）几乎无损逼近全量微调，性价比远高于「只微调最后几层（Fine-tune top layers）」。
5. **不要盲目只用最后一层输出**：当冻结底座或面对偏句法/词法类任务时，给各层隐状态加上可学习权重（Weighted Features，$\sum_\ell w_\ell \mathbf{x}^\ell$）是低成本高收益的常用工程技巧。
6. **架构选择的务实态度**：不要迷信「显式加入语言学先验（如句法树）」一定更强。除非面对数学表达式求值这类文法绝对严格的场景，否则大规模预训练的 Self-attention / LSTM 往往在通用 NLP 任务上更具优势。
7. **长文本场景提前规划架构**：标准 BERT 受 $O(N^2)$ 复杂度与 512 token 长度限制，面对整篇文章或整本书级输入，需要考虑 Transformer-XL（段级递归复用）或 Reformer / Longformer（稀疏/高效注意力）。

---

## 十、公式与数字核对 / 口播勘误

### 10.1 关键公式与图表数字核对

- **余弦相似度（中文 BERT「苹」字实验）**：$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$，10 句（5 句水果 + 5 句苹果公司）呈清晰 $2 \times 2$ 块对角矩阵。
- **抽取式 QA 起点/终点预测**：
  - $p_i^{\text{start}} = \text{Softmax}_i(\mathbf{v}_s^\top \mathbf{h}_i)$，$p_i^{\text{end}} = \text{Softmax}_i(\mathbf{v}_e^\top \mathbf{h}_i)$；
  - 课堂 SQuAD 实例：`within a cloud` 对应 $s = 77, e = 79$；
  - 课堂示意图数值：起点分布 `[0.3, 0.5, 0.2]`（$s=2$），终点分布 `[0.1, 0.2, 0.7]`（$e=3$），输出 `"d_2 d_3"`。
- **Adapter 瓶颈公式**：$\text{Adapter}(\mathbf{h}) = \mathbf{h} + \mathbf{W}_{\text{up}}\,\sigma(\mathbf{W}_{\text{down}}\mathbf{h})$；在 Houlsby et al. (ICML'19) 实验中，约 $3 \times 10^5 \sim 10^6$ 参数/任务即可达到接近 $0\%$ 的 Accuracy delta，而只微调顶层在 $10^6$ 参数时平均跌约 $-10\%$。
- **Weighted Features**：$\mathbf{x}_{\text{fused}} = \sum_{\ell=1}^L w_\ell \mathbf{x}^\ell$，幻灯片以两层为例写作 $w_1 \mathbf{x}^1 + w_2 \mathbf{x}^2$。
- **Self-attention 复杂度**：标准 Transformer 为 $O(N^2)$，BERT 默认单次最大长度 512 tokens。

### 10.2 课堂口播与幻灯片勘误说明

1. **Megatron-LM 相对 GPT-2 的倍数（19:14）**：老师口播估算「Megatron 是 GPT-2 大概 8 倍大」。核对幻灯片原图（微软博客原图）精确标注：**GPT-2 为 1.5B，Megatron-LM 为 8.3B**，精确倍数为 **$8.3 / 1.5 \approx 5.53$ 倍**；而 **Turing-NLG 为 17B**，确为 Megatron-LM（8.3B）的 2 倍多（约 $2.05$ 倍）。
2. **TinyBERT 作者姓氏拼写（`slide_12`）**：幻灯片上写作 `[Jian, et al., arXiv'19]`，该论文实际第一作者为 **Xiaoqi Jiao**（`Jiao, et al., arXiv'19 / EMNLP'20 Findings`）。
3. **芝麻街角色「公爵」（05:51）**：老师口播「还有个公爵」，实际指芝麻街中爱数数的吸血鬼角色 **Count von Count（伯爵）**。
4. **Big Bird 命名（05:06–05:40）**：本讲录制于 2020 年春季，当时尚未出现以 Big Bird 命名的知名模型，因此老师现场调侃编了 `Big Binary Recursive Decoder`。注：2020 年下半年 Google Research 正式发布了稀疏注意力长序列模型 **BigBird**（Zaheer et al., NeurIPS'20），正好呼应了老师在本讲的调侃。
5. **语音转写同音词校准**：原视频无官方字幕，本地 ASR 对部分英文术语（如 BERT、ELMo、FastText、Tree-based、GLUE、Adapter、Task-specific、Loss Landscape）与中文例句（如「苹」字、「养只狗」「单身狗」）存在同音误写，正文已全部结合原版高清 PPT 逐字核对校准。
