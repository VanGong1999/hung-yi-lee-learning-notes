# 《DLHLP 2020》第 19 讲：BERT 及其家族全景（ELMo、BERT、GPT、XLNet、MASS、BART、UniLM、ELECTRA 等）

> **课程来源**：台湾大学 李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》第 19 讲
> **原视频标题**：`[DLHLP 2020] BERT and its family - ELMo, BERT, GPT, XLNet, MASS, BART, UniLM, ELECTRA, and more`
> **视频链接**：https://www.youtube.com/watch?v=Bywo7m6ySlk （时长 1:11:47）
> **笔记定位**：完整还原课堂全部知识点、数学形式化推导、对比表格与实验数据、直觉类比、课堂问答与工程经验，配合全部 32 张高清 PPT 关键帧，**可替代完整观看原视频**。

---

## 目录

1. [课程引入：从 Fine-tune 回到 Pre-training 与 CoVe](#1-课程引入从-fine-tune-回到-pre-training-与-cove)
2. [自监督学习（Self-supervised Learning）的核心思想](#2-自监督学习self-supervised-learning的核心思想)
3. [Token 级预训练（一）：预测下一个词（Predict Next Token）与自回归模型](#3-token-级预训练一预测下一个词predict-next-token与自回归模型)
   - 3.1 [自回归语言模型的训练目标与防作弊原则](#31-自回归语言模型的训练目标与防作弊原则)
   - 3.2 [LSTM 路线（ULMFiT、ELMo）与受限 Self-Attention 路线（GPT、GPT-2、Megatron、Turing NLG）](#32-lstm-路线ulmfitelmo与受限-self-attention-路线gptgpt-2megatronturing-nlg)
   - 3.3 [生成能力演示与课堂趣闻：“人在模仿机器模仿人”](#33-生成能力演示与课堂趣闻人在模仿机器模仿人)
   - 3.4 [语言学根基（Firth 名言）与 ELMo 双向语言模型的局限](#34-语言学根基firth-名言与-elmo-双向语言模型的局限)
4. [Token 级预训练（二）：遮罩输入（Masking Input）与 BERT 改进家族](#4-token-级预训练二遮罩输入masking-input与-bert-改进家族)
   - 4.1 [BERT 的 Masked Language Model（MLM）与“上古神兽”CBOW 深度对比](#41-bert-的-masked-language-modelmlm与上古神兽cbow-深度对比)
   - 4.2 [随机遮罩够好吗？WWM 与百度 ERNIE（短语级/实体级遮罩）](#42-随机遮罩够好吗wwm-与百度-ernie短语级实体级遮罩)
   - 4.3 [SpanBERT：几何分布连续片段遮罩与边界目标（SBO）+ 课堂 Q&A](#43-spanbert几何分布连续片段遮罩与边界目标sbo-课堂-qa)
5. [XLNet：排列语言模型（PLM）与双重视角理解](#5-xlnet排列语言模型plm与双重视角理解)
6. [BERT 不善言辞吗？Seq2Seq 预训练（MASS、BART）与统一模型（UniLM）](#6-bert-不善言辞吗seq2seq-预训练massbart与统一模型unilm)
   - 6.1 [为什么 BERT 不擅长自回归生成？](#61-为什么-bert-不擅长自回归生成)
   - 6.2 [MASS 与 BART：去噪自编码与五种 Input Corruption 详析](#62-mass-与-bart去噪自编码与五种-input-corruption-详析)
   - 6.3 [UniLM：用一张共享参数的 Transformer 统一 BERT、GPT 与 Seq2Seq](#63-unilm用一张共享参数的-transformer-统一-bertgpt-与-seq2seq)
7. [ELECTRA：从“重构生成”转向“替换检测（RTD）”的算力革命](#7-electra从重构生成转向替换检测rtd的算力革命)
8. [句子级（Sentence-Level）预训练：Skip-Thought、Quick-Thought、NSP、SOP 与 StructBERT](#8-句子级sentence-level预训练skip-thoughtquick-thoughtnspsop-与-structbert)
9. [T5 统一对比实验与前沿延伸（知识图谱 ERNIE、Audio BERT）](#9-t5-统一对比实验与前沿延伸知识图谱-ernieaudio-bert)
10. [核心直觉与工程经验总结](#10-核心直觉与工程经验总结)
11. [公式与数字核对 / 口播与 PPT 勘误](#11-公式与数字核对--口播与-ppt-勘误)

---

## 1. 课程引入：从 Fine-tune 回到 Pre-training 与 CoVe

在上一讲（第 18 讲）中，我们确立了现代 NLP 的核心范式：**不再为每一个下游任务从零设计并训练一个独立模型，而是先预训练（Pre-train）一个通用的语言表示模型，再将其微调（Fine-tune）到各式各样的下游任务上**。上一讲假设已经拿到了预训练好的 BERT 并重点讲了如何 Fine-tune；**本讲的核心任务则是系统回答：这样一个“会读文字”的预训练模型究竟是怎么训练出来的？**

![如何预训练一个能读懂文本的模型](slides/01_how_to_pretrain.webp)

### 1.1 预训练模型的输入与输出目标

我们希望得到的预训练模型是一个序列编码器 $f_\theta$：
- **输入**：一串未标注文本的 token 序列 $W = (w_1, w_2, \dots, w_n)$；
- **输出**：与每个输入 token 一一对应的向量序列 $(h_1, h_2, \dots, h_n)$。

与传统静态词向量（如 Word2Vec、GloVe）的本质区别在于，我们要求输出的每个嵌入向量 $h_i$ 都是 **上下文相关的（Contextualized）**——也就是说，哪怕是同一个词（例如英文的 *bank* 或中文的“苹果”），在不同语境下通过模型后也应当产出截然不同的表示向量。

### 1.2 早期有监督路线：CoVe（Context Vector）——通过机器翻译预训练

虽然今天绝大多数预训练模型都采用无监督/自监督方法，但李老师特别指出：**历史上最早提出抽取 Contextualized Word Vector 的代表性文献之一其实是 CoVe（Context Vector，McCann et al., NeurIPS 2017）**。CoVe 这个名字取自 **Co**ntext **Ve**ctor 的首字母，在英文里刚好是“海湾”的意思（配图是一张海湾照片）。李老师幽默点评：那个年代研究者起名还没有后来那么硬凑，也不必非得凑成芝麻街人物。

![CoVe 利用机器翻译任务预训练上下文词向量](slides/02_cove_translation.webp)

**CoVe 的做法非常直接**：
1. 搭建一个标准的神经机器翻译（NMT）Seq2Seq 模型：由 **Encoder**（读取源语言 $A$ 的序列 $w_1, w_2, w_3, w_4$）和 **Decoder**（通过 Attention 读取 Encoder 输出并生成目标语言 $B$ 的序列 $w_5, w_6, w_7$）组成。
2. 使用大量 $(A\text{ 语言}, B\text{ 语言})$ 的平行双语语料（Paired Data）进行端到端（End-to-End）有监督训练。
3. 训练完成后，**直接把 Encoder 拆下来当作预训练模型**，用来为下游任务抽取每个 token 的上下文词向量。

### 1.3 为什么选“翻译”而不是“摘要”做预训练？

李老师在这里给出了一个非常深刻的工程直觉分析：
- **如果选摘要（Summarization）**：摘要任务的本质是**筛选出关键信息、丢弃不重要的修饰词和冗余内容**。在这种目标驱动下，Encoder 很可能会学会偷懒——只要看到不重要的词，就统一给它们分配一个代表“不重要”的退化向量，从而无法真正为每一个 token 学到精细语义。
- **选择翻译（Translation）**：翻译任务要求把源语言句子中的**几乎全部语义资讯如实、无损地传达给目标语言**。因此，源句子里的每一个词都必须被 Encoder 认真理解并编码进对应向量中，这样得到的 Contextualized Embedding 质量才会高。

**CoVe 的根本瓶颈**：机器翻译需要**海量的高质量平行双语语料（Paired Data）**，收集和标注成本极高。因此，NLP 界迫切需要一种**只依赖唾手可得的海量无标注纯文本（Text without annotation）**就能完成预训练的方法——由此引出了自监督学习。

---

## 2. 自监督学习（Self-supervised Learning）的核心思想

过去，从无标注数据中学习表示通常被称为**无监督学习（Unsupervised Learning）**。但在近年来，这一范式越来越普遍地被称为**自监督学习（Self-supervised Learning）**。

![Yann LeCun 关于自监督学习的定义以及监督与自监督学习对比](slides/03_self_supervised.webp)

这一改名的重要推动者是 **Yann LeCun**。他在 **2019 年 4 月 30 日**的 Facebook 贴文中明确表示：
> *"I now call it 'self-supervised learning', because 'unsupervised' is both a loaded and confusing term. In self-supervised learning, the system learns to predict part of its input from other parts of its input. In other words a portion of the input is used as a supervisory signal to a predictor fed with the remaining portion of the input."*

核心含义非常清晰：**系统学习用输入的一部分去预测输入的另一部分；换言之，输入本身的一部分被拿来当作监督信号（Supervisory Signal），去训练一个吃进剩余部分输入的预测器**。

我们可以对比图中的两种学习范式：
- **监督学习（Supervised Learning）**：给定输入 $x$，必须由**人类标注者**提供标签 $y$，构造 $(x, y)$ 训练对来训练模型。
- **自监督学习（Self-supervised Learning）**：手上只有无标注原始数据 $x$，我们通过某种**极低成本、完全无需人工介入的规则**，将 $x$ 拆分为模型输入 $x'$ 与预测目标 $x''$，自动生成海量 $(x', x'')$ 训练对，随后**仍然沿用完全标准的监督学习损失函数（如交叉熵）来训练模型**。

接下来整节课的绝大部分内容，本质上都是在回答一个问题：**在自然语言文本上，如何巧妙地设计 $x \to (x', x'')$ 的自监督任务，以及配套的模型架构与注意力机制？**

---

## 3. Token 级预训练（一）：预测下一个词（Predict Next Token）与自回归模型

### 3.1 自回归语言模型的训练目标与防作弊原则

在自然语言处理中，最经典、最自然的自监督任务就是**预测下一个 token（Predict Next Token）**——这在 NLP 历史上早已存在，它正是传统的**语言模型（Language Model, LM）**。

![预测下一个词的训练流程与防偷看未来答案的约束](slides/04_predict_next_token_training.webp)

**具体训练流程与数学推导**：
给定一段长度为 $T$ 的文本序列 $(w_1, w_2, \dots, w_T)$：
1. 在第 $t$ 步，模型读入前缀序列 $(w_1, \dots, w_t)$，在位置 $t$ 输出隐藏表示向量 $h_t \in \mathbb{R}^d$。
2. 将 $h_t$ 送入一个**线性变换（Linear Transform）**（李老师指出：也不一定要限制为单层线性变换，换成更复杂的 MLP 等同样可以，看个人设计）再经过 **Softmax**，得到覆盖整个词表 $\mathcal{V}$ 的概率分布：
   $$\hat{p}(\cdot \mid w_{1:t}) = \operatorname{Softmax}(W_{\text{out}} h_t + b_{\text{out}}) \in \Delta^{|\mathcal{V}|-1}$$
3. 我们的训练目标是真实下一个词 $w_{t+1}$ 对应的 **one-hot 分布**（即在 $w_{t+1}$ 处概率为 $1$，其余所有词概率为 $0$）。
4. 最小化预测分布与目标分布之间的**交叉熵损失（Cross-Entropy Loss）**，等价于最大化整个语料的对数似然：
   $$\mathcal{L}_{\text{LM}} = -\sum_{t=1}^{T-1} \log \hat{p}(w_{t+1} \mid w_1, w_2, \dots, w_t)$$

如此依次递推：读入 $w_1$ 产出 $h_1$ 预测 $w_2$；读入 $w_1, w_2$ 产出 $h_2$ 预测 $w_3$；读入 $w_1, w_2, w_3$ 产出 $h_3$ 预测 $w_4$；读入 $w_1, \dots, w_4$ 产出 $h_4$ 预测 $w_5$。

**最关键的架构铁律——绝对不能让模型偷看未来答案（No Cheating / Causal Constraint）**：
如上图左下角打了红叉的箭头所示，在设计模型时，**绝对不能把 $w_1, w_2, w_3, w_4$ 一次性无限制地全部输入模型、同时输出 $h_1, \dots, h_4$ 去预测下一个词**。否则模型会瞬间学到一个极其平凡的“作弊捷径”：在计算 $h_1$ 时直接偷看右边的输入 $w_2$ 并原样复制出来，就能 100% 完美预测 $w_2$，却完全学不到任何语言规律与语义表示！

### 3.2 LSTM 路线（ULMFiT、ELMo）与受限 Self-Attention 路线（GPT、GPT-2、Megatron、Turing NLG）

为了既能并行或顺序处理文本、又严格防止偷看未来词，历史上演化出两大主流架构路线：

#### 路线 A：基于 LSTM 的语言模型（ULMFiT & ELMo）

![基于 LSTM 的语言模型预训练 ULMFiT 与 ELMo](slides/05_ulmfit_elmo_lstm.webp)

单向 LSTM 天生就是按时间步从左到右逐词递推的，在计算 $h_t$ 时物理上只能看到 $w_1 \dots w_t$，绝无偷看未来之虞。这一路线的两大代表作是：
- **ULMFiT**（Universal Language Model Fine-tuning, Howard et al., ACL'18）：同样采用 LSTM 预训练语言模型并微调至各类下游任务，思想与 ELMo 高度一致，只是知名度略逊于 ELMo。
- **ELMo**（Peters et al., NAACL'18）：将双向 LSTM 语言模型的表示引入各类下游 NLP 任务，正式引爆了预训练上下文词向量的浪潮（下文 3.4 节详述其双向拼接机制）。

#### 路线 B：基于受限 Self-Attention 的语言模型（GPT 家族）

![基于带因果约束 Self-Attention 的语言模型 GPT GPT-2 Megatron Turing NLG](slides/06_gpt_megatron_turing.webp)

如今人们越来越偏好用 **Self-Attention（Transformer）** 取代 LSTM。但标准的 Self-Attention 是**全连接并行计算**的——每个位置默认都能 attend 到序列中其他任意位置。**如果直接把无约束的 Self-Attention 用来做 Predict Next Token，模型就会因为偷看下一位而彻底“惨掉”**。

解决方案是**对 Self-Attention 施加因果掩码约束（Self-Attention with Constraint / Causal Mask）**。如上图绿色矩阵所示（涂色格代表允许 attend，空白格代表禁止 attend）：
- 位置 $w_1$：只准 attend $\{w_1\}$；
- 位置 $w_2$：只准 attend $\{w_1, w_2\}$；
- 位置 $w_3$：只准 attend $\{w_1, w_2, w_3\}$；
- 位置 $w_4$：才允许 attend $\{w_1, w_2, w_3, w_4\}$。

形式化地说，在计算缩放点积注意力时，对所有满足 $j > i$ 的位置在 Softmax 之前加上 $-\infty$ 的掩码矩阵 $M$：
$$\operatorname{Attention}(Q, K, V) = \operatorname{Softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V, \quad M_{ij} = \begin{cases} 0, & j \le i \\ -\infty, & j > i \end{cases}$$

采用这一范式的著名巨型模型包括：**GPT**（Alec Radford et al., 2018）、**GPT-2**（Alec Radford et al., 2019）、**Megatron**（NVIDIA, Shoeybi et al., arXiv'19）以及 **Turing NLG**（Microsoft）。

### 3.3 生成能力演示与课堂趣闻：“人在模仿机器模仿人”

由于 Predict Next Token 的预训练模型本质上就是一个标准的语言模型，它们不仅能拿去做下游任务微调，还天生具备强大的**长文本生成（Generation）能力**。

![GPT-2 与 talktotransformer.com 独角兽文本生成演示](slides/07_gpt2_unicorn.webp)

- 李老师提到当年大家可以在网站 **https://talktotransformer.com/** 上亲自体验 GPT-2 续写文章；而 GPT-2 在李老师心目中的形象之所以是一只**独角兽（Unicorn）**，正是因为 OpenAI 在发布 GPT-2 时展示的那篇极其出圈的“安第斯山脉发现会说流利英语的独角兽群”的假新闻续写。
- 接着李老师分享了一个风靡网络的搞笑案例：推特博主 **Keaton Patti** 发帖声称自己*“强迫一个机器人看了 1,000 个小时的蝙蝠侠电影，然后让它自己写了一页蝙蝠侠剧本”*。剧本里荒诞又充满诡异冷幽默的桥段让李老师忍不住逐段念了出来：
  - 小丑（Joker）和双面人（Two-Face）炸进蝙蝠洞，剧本吐槽双面人*“是个男人，但也是个律师”*；蝙蝠侠反驳说*“不，小丑才是单面人（One-Face）”*；
  - 蝙蝠侠把管家阿福（Alfred）扔给双面人，双面人像抛硬币一样把阿福抛到空中然后径直回家；
  - 小丑对蝙蝠侠说出神台词：**"You drink water, I drink anarchy."（你喝水，我喝混乱）**，蝙蝠侠回敬 *"I drink bats just like a bat would."*；
  - 蝙蝠侠命令 *"Alfred, give birth to Robin."*，于是阿福真的生下了罗宾；
  - 最后小丑送给蝙蝠侠一份礼物并祝贺 **"Happy Batday, Birthman"**（把 Happy Birthday, Batman 倒换双关），蝙蝠侠拆开一看是一张**“新父母兑换券，但已经过期了”**（*"a coupon for new parents, but it is expired. This is a Joker joke."*）。

![Keaton Patti 1000 小时系列梗图与澄清 人在模仿机器模仿人](slides/08_bot_1000_hours_meme.webp)

李老师一开始还认真从工程角度思考：*“看 1,000 小时电影应该是指喂了 1,000 小时电影剧本吧？不过单靠 1,000 小时剧本的数据量远远不够从头训出这么通顺的语言模型，估计是在 GPT-2 上微调的吧？”* 结果一查才发现自己上当了——**“I forced a bot to watch over 1,000 hours of XXX” 根本是一个网络喜剧梗！** 作者 Keaton Patti 是用人类大脑故意模仿早期 AI 语无伦次的风格写了一系列段子（包括 Olive Garden 广告、Jerry Springer 脱口秀、电锯惊魂 Saw 等），用李老师的金句总结就是：**“这不是机器在模仿人，这是人在模仿机器模仿人！”** 这也从侧面反映了 GPT-2 时代大众对 AI 文本生成能力的普遍认知与想象。

### 3.4 语言学根基（Firth 名言）与 ELMo 双向语言模型的局限

回到严肃的科学问题：**为什么仅仅训练模型去“预测下一个词”，就能让隐藏向量 $h_t$ 学到词的语义？**

![语言学家 John Rupert Firth 名言与右侧上下文缺失的问题](slides/09_firth_right_context.webp)

这背后是分布语义学的奠基名言——英国语言学家 **John Rupert Firth** 在 1950 年代提出的：
> **“You shall know a word by the company it keeps.”**（观其伴，知其词——要知道一个词的意思，就要看它经常和哪些词一起出现。）

无论是早期的静态词向量（Word2Vec）还是今天的语言模型，都践行着同一条哲学：为了能用 $h_4$ 准确预测下一个词 $w_5$，模型必须把 $w_4$ 及其左侧出现过的所有上下文 $(w_1, w_2, w_3)$ 的语义共同压缩编码进 $h_4$。因此，$h_4$ 自然承载了 $w_4$ 与其左邻右舍共同决定的语境含义。

但顺着这一直觉往下推，立刻就会暴露出一个致命问题：**$h_4$ 只看了左侧上下文（Left Context），为什么不看右侧邻居（Right Context）呢？**

![ELMo 正向 LSTM 与反向 LSTM 各自预测后拼接输出向量](slides/10_elmo_bidirectional.webp)

**ELMo（Embeddings from Language Models）** 正是针对这一问题提出的双向语言模型方案：
1. 训练一个**从左到右的正向 LSTM**（$\overrightarrow{\text{LSTM}}$）：读入 $w_1, w_2, w_3, w_4$ 生成 $\overrightarrow{h}_4$，用于预测 $w_5$；
2. 另行训练一个**从右到左的反向 LSTM**（$\overleftarrow{\text{LSTM}}$）：从句尾读入 $w_7, w_6, w_5$（以及 $w_4$）生成 $\overleftarrow{h}_4$，用于预测左侧词；
3. 最终将两个方向在位置 $t$ 产出的向量**直接拼接（Concatenate）**作为 $w_t$ 的上下文表示：
   $$h_t^{\text{ELMo}} = \left[\overrightarrow{h}_t \; ; \; \overleftarrow{h}_t\right]$$

**ELMo 仍然不够完美——深层缺陷在于“浅层拼接、左右未交汇”**：
虽然最终向量同时包含了左侧和右侧的信息，但**正向 LSTM 在编码 $w_1, w_2, w_3$ 时完全看不到句子的后半段，反向 LSTM 在编码句子后半段时也完全看不到前半段**。两个方向各自为战、各自只看到半个不完整的句子，直到最后才硬拼在一起。我们真正渴望的是：**在处理左侧上下文的每一层计算中就能融合右侧信息，在处理右侧上下文的每一层中也能同时参考左侧信息——即真正的深度双向交互（Deep Bidirectionality）**。这正是 BERT 登场的历史使命。

---

## 4. Token 级预训练（二）：遮罩输入（Masking Input）与 BERT 改进家族

### 4.1 BERT 的 Masked Language Model（MLM）与“上古神兽”CBOW 深度对比

为了实现真正的深度双向编码，**BERT（Devlin et al., NAACL'19）** 彻底抛弃了“预测下一个词”的范式，转而采用**遮罩输入（Masking Input / Masked Language Model, MLM）**（类似完形填空）。

![BERT 的 Masking Input 机制 使用无限制双向 Transformer 预测被遮罩词](slides/11_bert_masking_input.webp)

**BERT 的核心机制**：
1. 在输入序列 $(w_1, w_2, w_3, w_4)$ 中，随机挑选一部分 token 进行遮罩。遮罩有两种具体形式（原论文中选中 15% 的 token，其中 80% 替换为 `[MASK]`、10% 替换为词表中的随机 token、10% 保持原词不变）：
   - 替换为特殊占位符 **`[MASK]`**（special token，本身不代表任何词义，仅表示此处被盖住）；
   - 或替换为**随机采样的另一个词（Random Token）**。
2. 将遮罩后的序列送入**没有任何注意力方向限制的 Transformer Encoder**——每一个 token 都可以自由 attend 到序列中其他**所有**位置（包括左侧和右侧）。
3. 取出被遮罩位置对应的输出向量，通过线性层 + Softmax **预测该位置原本被盖住的词是什么**。
4. 因为 $w_2$ 的原始信息已经被 `[MASK]` 或随机词替换掉，即便 Self-Attention 畅通无阻、全向互看，也不用担心模型偷看到 $w_2$ 的答案；同时，模型在编码 $w_3, w_4$ 时可以通过 Self-Attention 参考 $w_1$，编码 $w_1$ 时也能参考 $w_3, w_4$，实现了**每一层都在看完整双向语境**的深度交互。

![BERT 与 Word2Vec 上古神兽 CBOW 的深度对比](slides/12_bert_vs_cbow.webp)

**历史回响：BERT 与七八年前的“上古神兽”CBOW（Word2Vec）有何异同？**
李老师把时光倒流回 Word2Vec 时代，指出 **CBOW（Continuous Bag-of-Words）的训练目标与 BERT 本质上如出一辙**：都是用中间词左边和右边的上下文去预测中间缺失的那个词 $w(t)$。当年在课堂讲 CBOW 时，总有同学提问：*“为什么 CBOW 要用纯线性的？改成 Deep Learning 不行吗？为什么不考虑上下文词跟中心词的距离远近、离得近的权重给大一点？”* 当年不好回答，如今回头一看——**把当年大家提过的所有深度化、动态权重化设想全部拉满，造出来的就是今天的 BERT！**

二者的**两大本质差异**总结如下：

| 对比维度 | CBOW（Word2Vec） | BERT（MLM） |
| :--- | :--- | :--- |
| **上下文视野（Context Window）** | **固定窗口宽度**（例如只看左右各 2 个或最多左右各 20 个词） | **任意长度双向视野**（只要在输入序列最大长度内，Self-Attention 可看遍整句/整段） |
| **模型深度与非线性** | 极浅（**仅 2 层线性变换，中间甚至没有 Activation Function**，简单求和后预测） | 极深（**12 层 Base 或 24 层 Large 堆叠的非线性 Self-Attention Transformer**，能动态分配不同词的注意力权重） |

### 4.2 随机遮罩够好吗？WWM 与百度 ERNIE（短语级/实体级遮罩）

在原版 BERT 中，遮罩哪些 token 是**以单个子词（Subword）或单字（中文 Character）为单位独立随机决定的**。那么问题来了：**随机遮罩单个 token 真的够好吗？**

李老师举了一个极具说服力的中文例子：**“黑龙江”**。如果只把中间的“龙”字盖住变成 `黑 [MASK] 江`，模型根本不需要理解整句话的意思、也不需要学任何长距离依赖，只看左右相邻两个字就能 100% 猜出是“龙”——*“难道还能是黑狗江、黑猫江吗？”* 同样，在英文里 `probability` 被 WordPiece 切分成 `pro`、`##babi`、`##lity` 三个 subword，如果只盖住中间的 `##babi`，看前后缀就能秒猜，模型同样偷了懒。

![Whole Word Masking 与百度 ERNIE 短语级和实体级遮罩](slides/13_wwm_and_ernie.webp)

为了加大完形填空的难度、逼迫模型真正学习深层语义与长程依赖，研究者提出了更有结构的遮罩策略：

1. **Whole Word Masking（WWM，全词遮罩，Cui et al., arXiv'19）**：
   - **英文**：只要一个词的任意一个 subword 被选中遮罩，就将该词对应的**所有 subword 全部一起遮罩**（如 `pro`、`##babi`、`##lity` 全部变为 `[MASK] [MASK] [MASK]`）。
   - **中文**：需要先引入一个**中文分词系统（Chinese Word Segmentation, CWS）**切出完整词语，再按整词遮罩。如图中 PPT 示例：
     - 原句：`使用语言模型来预测下一个词的probability。`
     - 分词后：`使用 语言 模型 来 预测 下 一个 词 的 probability 。`
     - 原版 BERT 输入：`使用 语言 [MASK] 型 来 [MASK] 测 下 一个 词 的 pro [MASK] ##lity 。`（只盖单字/单个 subword，极易靠紧邻字猜出）
     - **WWM 输入**：`使用 语言 [MASK] [MASK] 来 [MASK] [MASK] 下 一个 词 的 [MASK] [MASK] [MASK] 。`（将“模型”、“预测”、“probability”整体抹掉，难度陡增）

2. **Phrase-level & Entity-level Masking —— 百度 ERNIE（Sun et al., ACL'19）**：
   - 更进一步，不止遮罩单个词，而是遮罩**短语（Phrase，由多个词构成）**以及**命名实体（Named Entity，如人名、地名、组织名）**。
   - 做法上需要先借助短语切分与 **NER（Named Entity Recognition）模型**标出句子里的短语和实体，然后将整个短语或实体一并遮罩。
   - 全称为 **E**nhanced **R**epresentation through K**n**owledge **I**ntegration（**ERNIE**）——李老师笑着吐槽这是“凑芝麻街人物名凑得最硬的一个”，其所谓的 Knowledge Integration 正是指利用外部短语与实体边界知识来指导遮罩。

### 4.3 SpanBERT：几何分布连续片段遮罩与边界目标（SBO）+ 课堂 Q&A

WWM 和 ERNIE 都依赖外部语言学工具（分词器、短语分析器或 NER 模型）。**SpanBERT（Joshi et al., TACL'20）** 则提出了一个更简洁、语言无关的思路：**不用管什么是词、短语或实体，直接随机遮罩一整段连续的 token 片段（Span）！**

![SpanBERT 几何分布片段长度采样与五种遮罩策略实验对比表](slides/14_spanbert_geometric.webp)

#### 1. 几何分布采样连续片段（Geometric Spans）
SpanBERT 在每次遮罩时，不是挑单个词，而是按**几何分布（Geometric Distribution，截断在最长 10 个词）**采样本次要盖掉的连续词数 $\ell \in \{1, 2, \dots, 10\}$：长度越短采样概率越高（长度 1 约 0.225，长度 2 约 0.18，……，长度 10 约 0.03），直到总遮罩比例达到预设阈值。

PPT 展示了 SpanBERT 论文中对 5 种不同遮罩粒度的系统对比结果（均为同一框架下控制变量的消融实验）：

| 遮罩策略（Masking Scheme） | SQuAD 2.0 | NewsQA | TriviaQA | Coreference | MNLI-m | QNLI | GLUE (Avg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Subword Tokens**（原版 BERT） | 83.8 | 72.0 | 76.3 | **77.7** | 86.7 | 92.5 | 83.2 |
| **Whole Words**（WWM） | 84.3 | 72.8 | 77.1 | 76.6 | 86.3 | 92.8 | 82.9 |
| **Named Entities**（实体级） | 84.8 | 72.7 | 78.7 | 75.6 | 86.0 | 93.1 | 83.2 |
| **Noun Phrases**（名词短语级） | 85.0 | **73.0** | 77.7 | 76.7 | 86.5 | 93.2 | **83.5** |
| **Geometric Spans**（SpanBERT） | **85.4** | **73.0** | **78.8** | 76.4 | **87.0** | **93.3** | 83.4 |

李老师顺带总结了一条非常务实的学术观察：**在预训练方法研究里，几乎不存在某一种技术能在“所有”下游任务上全面碾压其他方法；通常都是在大多数核心任务上提升、少数任务上略微持平或下降，只要绝大多数任务受益且无需额外依赖外部工具，就是非常优秀的改进。**

#### 2. 片段边界目标（Span Boundary Objective, SBO）

除了几何连续遮罩，SpanBERT 还提出了第二个关键创新——**Span Boundary Objective（SBO）**（李老师幽默强调：“不是 HBO，是 SBO”）。

![SpanBERT 的 Span Boundary Objective 机制示意图](slides/15_spanbert_sbo.webp)

如上图所示，假设连续片段 $w_4, w_5, w_6, w_7$ 全部被遮罩：
- 常规 MLM 是用被遮罩位置 $i$ 自己的输出向量去预测 $w_i$；
- **SBO 则额外训练一个小模块 $\operatorname{SBO}(\cdot)$**：只输入**被遮罩片段左边界外侧第一个词的输出向量 $x_{s-1}$**（图中为 $w_3$ 的输出）、**右边界外侧第一个词的输出向量 $x_{e+1}$**（图中为 $w_8$ 的输出），以及**目标词在片段内部的相对位置编码 $p_{i-s+1}$**（例如输入数字 `2` 代表要预测片段内第 2 个词 $w_5$，输入 `3` 代表预测第 3 个词 $w_6$）：
  $$y_i = \operatorname{SBO}(x_{s-1}, x_{e+1}, p_{i-s+1})$$
  并要求仅靠 $y_i$ 就能准确还原被遮罩的词 $w_i$！总损失为常规 MLM 损失与 SBO 损失之和：$\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{SBO}}$。

**乍看之下匪夷所思，背后直觉却极为精妙**：SBO 强迫**一个片段前后两个边界词的表示向量，必须把整个片段内部蕴含的全部语义信息都吸收、压缩进去**。而在抽取式问答（QA）和**指代消解（Coreference Resolution）**等下游任务中，我们常常正是用一段话（Mention/Span）的起止边界向量来代表整个片段的语义！

#### 3. 课堂实时问答（Q&A）
> **李欣颖同学提问**：老师刚才说 SpanBERT 特别适合 Coreference，但前面那张表格里 Geometric Spans 在 Coreference 上的分数（76.4）反而比原版 Subword Tokens（77.7）低，这是为什么？
> **李老师解答**：非常敏锐！那张表比较的仅仅是“遮罩策略（Span Masking 本身）”的消融结果；**SpanBERT 真正对 Coreference 有巨大帮助的部分是后面加上的 SBO（Span Boundary Objective）**。李老师还笑着猜测：“我甚至怀疑作者当初跑完 Geometric Spans 发现 Coreference 分数竟然掉了，才赶紧紧急设计了一个 SBO 目标加上去，结果成功把 Coreference 救回来并且大幅刷新了成绩！”


---

## 5. XLNet：排列语言模型（PLM）与双重视角理解

接下来进入同样红极一时、但论文数学细节相对晦涩的 **XLNet（Yang et al., NeurIPS'19）**。
- **命名含义**：XLNet 终于不再强凑芝麻街人物，其中的 **XL** 指的是它底层的骨干架构并非标准 Transformer，而是 **Transformer-XL**（具备跨 Segment 记忆机制、相对位置编码等长文本增强特性；李老师说明这些属于骨干架构优化，与预训练方法本身正交，留给同学自行研读）。

### 5.1 XLNet 对 BERT 的批评与李老师的批判性思考

XLNet 论文中重点强调了原版 BERT 的一个理论缺陷（独立性假设问题）：
- 假设句子是 *`This is New York City`*，如果 BERT 同时遮罩了 `New` 和 `York`，那么在给定剩余词的条件下，BERT 是**相互独立地**分别预测 `New` 和 `York` 的，即最大化：
  $$\log P(\text{New} \mid \text{This is \_ \_ City}) + \log P(\text{York} \mid \text{This is \_ \_ City})$$
  XLNet 认为这样模型无法学到 `New` 与 `York` 之间的联合条件依赖（看到 `New` 后面常接 `York`，看到 `York` 前面常接 `New`）。

**李老师的独到质疑与历史还原**：
- 李老师直言他**并不非常认同**这一批评在现代实践中的严重性：如果在每个 epoch 里都是动态随机采样遮罩位置，那么在大量训练步中，有时候只遮住 `New`（就可以用 `York` 预测 `New`），有时候只遮住 `York`（就可以用 `New` 预测 `York`）。
- 但李老师也理解这一批评的历史背景：**最早版本的原版 BERT 竟然采用了静态固定遮罩（Fixed Masking）**——在数据预处理时如果第一次随机决定盖住第 1、3、5 个词，之后整个训练过程就永远只盖这几个位置。直到后来的 **RoBERTa** 才正式引入**动态遮罩（Dynamic Masking）**，每次喂入同一句话时重新随机采样遮罩。有了动态遮罩后，`New` 与 `York` 被独立预测的问题其实就没那么严重了。

### 5.2 从双重视角彻底看懂 XLNet 的排列语言模型（Permutation Language Modeling, PLM）

为了把 XLNet 讲透，李老师给出了**两种等价且互补的直觉视角**：

![XLNet 的语言模型视角 通过随机排列顺序实现多方向上下文预测](slides/16_xlnet_plm_order.webp)

#### 视角一：自回归语言模型（Predict Next Token）视角
传统语言模型的痛点在于只能按从左到右的固定顺序预测下一个词：比如给定四字序列 **“深1 度2 學3 習4”**，预测 **“學3”** 时只能看到左侧的 **“深1 度2”**。
- **XLNet 的做法**：**在概念上随机打乱句子的因式分解顺序（Permutation）**，仍然做自回归的“预测下一个词”！
  - 在顺序 `1 \to 2 \to 3 \to 4`（`深1 度2 學3 習4`）下，用 **“深1、度2”** 预测 **“學3”**；
  - 在顺序 `4 \to 2 \to 3 \to 1`（`習4 度2 學3 深1`）下，用 **“習4、度2”** 预测 **“學3”**；
  - 在顺序 `1 \to 3 \to 2 \to 4`（`深1 學3 度2 習4`）下，用 **“深1”** 预测 **“學3”**。
- 形式化地说，设 $\mathcal{Z}_T$ 为长度 $T$ 序列的所有 $T!$ 种排列构成的集合，对随机采样出的一个排列 $\mathbf{z} \in \mathcal{Z}_T$，XLNet 最大化该排列下的自回归对数似然期望：
  $$\max_\theta \; \mathbb{E}_{\mathbf{z} \sim \mathcal{Z}_T} \left[ \sum_{t=1}^{T} \log p_\theta\!\left(x_{z_t} \;\middle|\; \mathbf{x}_{\mathbf{z}_{<t}}\right) \right]$$
- 这样模型不仅保留了自回归模型完整的联合概率分解（没有独立性假设），还通过遍历不同排列，学会了利用**左右两侧各种不同子集组合**去预测目标词。

![XLNet 的 BERT 视角 保持原序并通过随机注意力掩码与位置信息预测](slides/17_xlnet_mask_view.webp)

#### 视角二：BERT 遮罩与注意力掩码视角（实际实现机制）
注意：**XLNet 实际上并不会真的把输入句子的词序物理打乱**（否则模型就会彻底丧失对真实语序的认知），而是**保持原始词序和原始位置编码不变，通过控制 Self-Attention 的注意力掩码（Attention Mask）来实现等价的排列效果**！
- 如上图对比所示：
  - **原版 BERT**：预测 `學3` 时，把 `學3` 换成 `[MASK]`，且该位置可以 attend 到句子里**全部**其他词（`深1、度2、習4`）；
  - **XLNet**：预测 `學3` 时，根据当前随机采样到的排列，**只允许 attend 到排在它前面的那部分词**——例如左下角对应排列 `4 \to 2 \to 3 \to 1`，预测位置 3 时只准 attend `度2` 和 `習4`；右下角对应排列 `1 \to 3 \to 2 \to 4`，预测位置 3 时只准 attend `深1`。

#### XLNet 的第二个关键卖点：消除 `[MASK]` 失配与双流自注意力（Two-Stream Self-Attention）
XLNet 论文指出 BERT 的另一大痛点：**预训练时输入里充斥着 `[MASK]` token，但下游微调任务中从未出现过 `[MASK]`，存在预训练-微调失配（Pretrain-Finetune Discrepancy）**。
- XLNet **不在输入中喂入 `[MASK]` token**。但这里立刻遇到一个精妙的技术难题：如果预测位置 3 时既不能给它看内容 `學3`（否则作弊），又不放 `[MASK]`，那模型怎么知道此刻要预测的是“第 3 个位置”而不是别的被遮位置呢？
- 答案是：**必须只把目标位置的“位置信息（Positional Information）”告诉模型，而绝对不泄露它的“内容信息（Content Information）”**；同时，当后面排在位置 3 之后的其他词（如 `深1`）反过来 attend 位置 3 时，位置 3 又必须能提供完整的内容信息。
- 为此，XLNet 专门设计了著名的**双流自注意力（Two-Stream Self-Attention）**——为每个位置同时维护**内容流（Content Stream，含内容+位置，供后续词 attend）**和**查询流（Query Stream，只含位置、不含自身内容，用于预测自身）**。课堂上李老师点出了“只给 Positional Information 不给 Content Information”的核心设计动机，并鼓励大家在精读原论文时细细品味其精妙矩阵实现。

---

## 6. BERT 不善言辞吗？Seq2Seq 预训练（MASS、BART）与统一模型（UniLM）

### 6.1 为什么 BERT 不擅长自回归生成？

在 NLP 社区常流传一句话：**“BERT 不善言辞（BERT cannot talk）”**——也就是说，BERT 极其擅长理解类任务（分类、抽取、匹配），但**不擅长文本生成（Generation / Seq2Seq）任务**。为什么？

![BERT cannot talk 对比 LM-Style 与 BERT-Style 在自回归生成上的差异](slides/18_bert_cannot_talk.webp)

要生成一个句子，在传统的**自回归（Autoregressive）生成**设定下（即人类写字那样从左到右逐字吐出 $w_1 \to w_2 \to w_3 \to w_4 \dots$），核心能力是：**给定一段已生成的前缀部分序列（Partial Sequence），预测下一个 token**。
- **LM-Style（如 GPT）**：**天生为此而生（What LM born for）**！它预训练的每一秒都在做“给 $w_1, w_2, w_3$ 预测 $w_4$”，因此做自回归生成顺风顺水、手到擒来。
- **BERT-Style**：虽然理论上你可以硬把已生成的 $w_1, w_2, w_3$ 后面拼一个 `[MASK]` 喂给 BERT 让它吐出 $w_4$，但效果往往会非常凄惨。根本原因在于**分布严重失配（Never seen partial sequence）**：BERT 预训练时永远面对的是**完整的句子**，它在猜 `[MASK]` 时既依赖左侧上下文，也严重依赖右侧上下文；而在自回归生成时，右侧根本还没有生成出来（一片空白），这是 BERT 从未见过的极端场景！

**李老师的重要补充与预告**：上述“BERT 不善言辞”的结论**仅仅局限于传统的自回归（Autoregressive）从左到右生成范式**。如果不强求从左到右生成——也就是采用**非自回归生成（Non-Autoregressive Generation，下周课程重点）**——BERT 反而可能非常擅长说话，只是之前没有被放到合适的位置上。而在本周，我们仍聚焦于自回归生成范式，看看**如何直接预训练一个天生会说话的 Seq2Seq 模型**。

### 6.2 MASS 与 BART：去噪自编码与五种 Input Corruption 详析

如果下游任务需要 Seq2Seq 架构（如摘要、翻译、对话生成），只拿 BERT 当 Encoder，那么庞大的 Decoder 就完全没有被预训练到。能不能**用自监督学习直接端到端预训练整个 Seq2Seq 模型（Encoder + Attention + Decoder）**？答案是肯定的！

![MASS 与 BART 的 Seq2Seq 去噪重构预训练框架](slides/19_mass_bart_seq2seq.webp)

#### 核心思想：带破坏的重构（Denoising Autoencoder）
- 输入原始序列 $w_1, w_2, w_3, w_4$，经 Encoder 编码、Decoder 通过 Cross-Attention 读取，要求 Decoder **重构（Reconstruct）出原始序列** $w_1, w_2, w_3, w_4$。
- **必须对输入施加某种程度的破坏（Corrupted Input）**！如果不破坏原句，Decoder 只需学会极其愚蠢的“逐位 Copy 机制”（第 1 步复制第 1 个词、第 2 步复制第 2 个词……），完全学不到任何语言理解与生成能力。

这一思路的两大代表作是 **MASS**（**MA**sked **S**equence to **S**equence Pre-training, Song et al., ICML'19）与 **BART**（**B**idirectional and **A**uto-**R**egressive **T**ransformers, Lewis et al., ACL'20）。李老师调侃：虽然两篇论文也都在凑梗（MASS 谐音“质量”，所以 PPT 上画了个砝码；BART 借用了辛普森一家的 Bart），但比之前某些硬凑的缩写合理多了。

![BART 的五种 Input Corruption 加噪方式以及与 MASS 的对比](slides/20_bart_input_corruption.webp)

#### MASS 与 BART 五种 Input Corruption 逐一拆解
假设原始文档包含两个句子：`A \; B \; [SEP] \; C \; D \; E`。

1. **MASS（片段遮罩 + 局部重构）**：
   - Encoder 输入端随机将连续一段 token 替换为 `[MASK]`（例如把 `D` 遮住变成 `A \; B \; [SEP] \; C \; [MASK] \; E`）；
   - **关键细节**：在 MASS 原论文中，**Decoder 并不需要重构整个完整句子**（因为未遮罩部分直接复制太容易），**Decoder 只被要求自回归地还原被遮罩的那一段**（如只生成 `D`），并且未遮罩位置在 Decoder 端被屏蔽。

2. **BART（五种加噪方式 + 完整重构）**：BART 的 Decoder 始终要求重构完整的原始文档 `A \; B \; [SEP] \; C \; D \; E`，并在论文中系统评测了以下 **5 种 Input Corruption（输入破坏方式）**：
   - **① Token Masking（词元遮罩）**：与 BERT 相同，随机将单个 token 替换为 `[MASK]`（如 `A \; B \; [SEP] \; C \; [MASK] \; E`）。
   - **② Token Deletion（词元删除）**：直接删掉某些 token（如删掉 `D`，变成 `A \; B \; [SEP] \; C \; E`）。与 Masking 的本质区别在于**“船过水无痕”**——Masking 明确告诉模型“这里有个虫蛀的洞要补”，而 Deletion 迫使模型自己发现哪儿缺了东西以及缺了什么！
   - **③ Sentence Permutation（句子排列打乱）**：把文档内的多个句子顺序随机打乱（如 `A \; B \; [SEP] \; C \; D \; E` 打乱为 `C \; D \; E \; [SEP] \; A \; B`），要求还原原顺序。
   - **④ Document Rotation（文档旋转）**：随机挑选文档中的一个 token 作为新起点，把尾部挪到前面循环移位（如以 `D` 为起点变成 `D \; E \; A \; B \; [SEP] \; C`），要求模型识别出文档真正开头并还原。
   - **⑤ Text Infilling（文本填充）**：借鉴 SpanBERT 的连续片段遮罩，但比 SpanBERT **更狠、更难**——
     - **变长片段合并为单个 `[MASK]`**：不管连续盖掉了几个词（例如同时盖掉 `C \; D` 两个词），**都只放一个 `[MASK]` 占位符**，模型必须自己判断这个洞里原本有几个词并全部还原；
     - **允许长度为 0（空洞误导）**：可以在原本没有少任何词的地方（如 `A` 和 `B` 之间）**凭空插入一个假的 `[MASK]`**（变成 `A \; [MASK] \; B \; [SEP] \; [MASK] \; E`），模型必须识别出这是“假警报（False Alarm）”并将其过滤掉、什么都不填！

#### BART 消融实验结论与直觉解释
- **Permutation 与 Rotation 表现不佳（do not perform well）**：李老师一针见血地解释道，这两种破坏把自然语言的正常语序彻底搞乱了，导致模型在预训练时整天看语序颠倒的怪句子，仿佛在模型认知里“世界上的句子都是颠三倒四的”，到了下游任务面对正常语序的文本时反而无所适从。
- **Text Infilling 一致表现最好（consistently good）**：它既保持了自然语言的正常语序结构，又同时涵盖了判断缺失长度、还原多词片段、识破假遮罩等多重高难度挑战，综合收益最高！

### 6.3 UniLM：用一张共享参数的 Transformer 统一 BERT、GPT 与 Seq2Seq

在 MASS 和 BART 中，Encoder 和 Decoder 是两个参数独立的模块。微软提出的 **UniLM（Unified Language Model, Dong et al., NeurIPS'19）** 则展示了一个极为精妙的设计：**不拆分 Encoder 和 Decoder，只用唯一一个参数共享的多层 Transformer 模型，就能“十项全能”地同时扮演 Encoder（BERT）、Decoder（GPT）和 Seq2Seq（BART/MASS）三种角色！**

![BART 和 MASS 与 UniLM 的架构定位对比](slides/21_bart_mass_vs_unilm.webp)

![UniLM 详细架构与三种 Self-Attention Masks 矩阵设计](slides/22_unilm_attention_masks.webp)

**UniLM 实现“一机三用”的秘密武器：动态切换 Self-Attention Mask 矩阵**。
如上图所示（白格 = Allow to attend 允许关注，灰格 = Prevent from attending 禁止关注），同一个共享参数的 Transformer（输入均由 Token Embedding + Position Embedding + Segment Embedding 相加构成）在预训练时同时混合执行以下三种任务：

1. **Bidirectional LM（对应 BERT 模式）**：
   - **Mask 矩阵**：$S_1$ 与 $S_2$ 全部为白格（全 0 矩阵），**所有 token 双向自由互看**；
   - **任务**：标准双向 MLM 完形填空，此时模型充当通用 **Encoder**。
2. **Left-to-Right LM（对应 GPT 模式）**：
   - **Mask 矩阵**：严格下三角白格（右上角全灰），**每个 token 只能 attend 自身及左侧上下文**；
   - **任务**：标准单向自回归预测下一个词，此时模型充当自回归 **Decoder / LM**。
3. **Seq-to-Seq LM（对应 BART / MASS 模式）**：
   - **Mask 矩阵（分块混合掩码）**：输入拼接为 `[SOS] \; S_1 \; [EOS] \; S_2 \; [EOS]`。
     - 对于源序列 $S_1$ 对应的行：左半块（$S_1 \to S_1$）**全白**（双向互看，等价于 Encoder），右半块（$S_1 \to S_2$）**全灰**（源句不能偷看目标句）；
     - 对于目标序列 $S_2$ 对应的行：左半块（$S_2 \to S_1$）**全白**（目标句每一步都可以看完整源句，等价于 Cross-Attention），右半块（$S_2 \to S_2$）**下三角白**（目标句内部只能看已生成的左侧，等价于 Causal Self-Attention）。
   - **任务**：完美在单个共享 Transformer 内部等价实现了完整的 Encoder-Decoder Seq2Seq 生成！

---

## 7. ELECTRA：从“重构生成”转向“替换检测（RTD）”的算力革命

到此为止，无论是 GPT、BERT、XLNet、MASS、BART 还是 UniLM，它们的共同本质都是**“预测/重构缺失的 token”**（在几万维的词表上做多分类生成）。**但重构生成极其耗费算力！**

为了彻底打破预训练算力瓶颈，Google 与 Stanford 提出了 **ELECTRA（Clark et al., ICLR'20）**——全称 **E**fficiently **L**earning an **E**ncoder that **C**lassifies **T**oken **R**eplacements **A**ccurately（李老师笑称特意硬加了 *Accurately* 就是为了凑出希腊神话人物 *Electra* 的名字）。

![ELECTRA 的核心任务 Replace or Not 逐位置二分类判别](slides/23_electra_replace_or_not.webp)

### 7.1 核心任务：Replaced Token Detection（RTD）及其两大优势

ELECTRA **完全不做“猜词重构”**，而是把预训练改造成一个极其干脆的**逐位置二分类任务（Replace or Not?）**：
- 原句：`the \; chef \; cooked \; the \; meal`（厨师煮了这顿饭）；
- 经过局部替换后喂给 ELECTRA：`the \; chef \; ate \; the \; meal`（厨师“吃了”这顿饭——语法完全通顺，但结合语境语义略微怪异）；
- ELECTRA 需要对**每一个输入位置**分别输出二分类判断（是否被替换过）：
  - `the` $\to$ NO、`chef` $\to$ NO、`ate` $\to$ YES、`the` $\to$ NO、`meal` $\to$ NO。

**相比 MLM，RTD 带来两大决定性效率红利**：
1. **任务更简单（Predicting yes/no is easier than reconstruction）**：只需输出二分类（Sigmoid），无需在数万词表上做高维 Softmax 重构；
2. **100% 位置全利用（Every output position is used）**：在 BERT 中，只有 15% 被 `[MASK]` 的位置计算 loss 并产生梯度回传，其余 85% 的输出直接被浪费掉；而 **ELECTRA 对序列中 100% 的每一个输出位置都计算二分类交叉熵 loss**，每一条训练样本榨取出的有效梯度信号密度暴增！

### 7.2 替换词从哪来？Small BERT 生成器与“这不是 GAN”的关键澄清

![ELECTRA 生成器与判别器协同训练架构图 明确标注不是 GAN](slides/24_electra_generator_discriminator.webp)

一个立刻浮现的关键问题：**怎么制造出像 `ate` 这样“语法通顺、语义略怪”的高质量难负样本？** 如果只是从词表里纯随机乱塞一个不搭嘎的词，判别器一眼就能识破，根本学不到深层语义。

ELECTRA 的巧妙做法：
1. 引入一个**参数量小得多的辅助模型——Small BERT 作为生成器（Generator, $G$）**：先将原句的某些位置遮罩（`the \; chef \; [MASK] \; the \; meal`），让 Small BERT 用标准 MLM 预测该填什么词，并从其输出分布中采样出一个词（例如 `ate`）填回原句，构造出伪造句 `the \; chef \; ate \; the \; meal`。
2. **为什么 Generator 故意要用“小”BERT、不能太强？** 李老师特别强调：**如果 Generator 训练得太完美，它把每个 `[MASK]` 都 100% 精准猜回了原词 `cooked`，那就根本没有替换发生，判别器（ELECTRA 主模型 $D$）什么也学不到！** 用一个容量较小的 BERT，刚好能造出“似是而非、偶有失手”的合理替换词，让主模型 $D$ 在真假难辨中飞速成长。
3. **重磅澄清：`Note: This is not GAN.`（这不是 GAN！）**：
   - 虽然结构上看起来很像 GAN（Small BERT 造假、ELECTRA 抓假），但**二者绝对不是对抗训练关系**！
   - 在真正的 GAN 中，Generator 的损失函数来自 Discriminator（$G$ 要想方设法骗过 $D$）；而在 ELECTRA 中，**Small BERT 完全是“自己玩自己的”**，它仅仅按照最普通的 **MLM 最大似然目标独立训练**（只关心把 `[MASK]` 还原成原词），与 Discriminator 之间没有对抗梯度回传，联合损失就是简单相加：
     $$\min_{\theta_G, \theta_D} \; \mathcal{L}_{\text{MLM}}(\theta_G) + \lambda \mathcal{L}_{\text{Disc}}(\theta_D)$$
   - 原论文也解释了原因：**GAN 本身就极难训练，在大规模离散文本语言模型上用 GAN 训练极其不稳定**，反而简单的联合最大似然训练又稳又快。训练结束后，直接丢弃 Small BERT，只保留判别器主模型 ELECTRA 用于下游微调。

### 7.3 惊人的算力效率对比：1/4 算力逼近 XLNet

![ELECTRA 与 BERT GPT RoBERTa XLNet 的 GLUE 分数对预训练 FLOPs 效率对比图](slides/25_electra_flops_glue.webp)

上图横轴是预训练总计算量（**Pre-train FLOPs**），纵轴是 **GLUE 基准平均分**（红色方块曲线为 ELECTRA 的 Replaced Token Detection，蓝色圆点曲线为传统的 Masked Language Model）：
- 在相同量级的 FLOPs 下，**ELECTRA 全面碾压同级别 MLM 模型**：
  - **ELECTRA-Small**（极低算力）GLUE 逼近 **80 分**，远超 **BERT-Small**（约 75 分）甚至略胜 **GPT**（约 79 分）；
  - **ELECTRA-Base**（约 $0.6 \times 10^{20}$ FLOPs）达到 **85 分**，不仅大幅领先 **BERT-Base**（约 82.2 分），甚至以不到 1/3 的算力反超 **BERT-Large**（约 84 分，约 $1.9 \times 10^{20}$ FLOPs）；
  - **ELECTRA-Large** 在 100k～400k steps（约 $7 \times 10^{20}$ FLOPs）时就已逼近约 **89 分**，与 **RoBERTa（500k steps，约 $3.2 \times 10^{21}$ FLOPs）** 及 **XLNet（约 $3.9 \times 10^{21}$ FLOPs）** 持平——**仅需约 1/4（甚至不到 1/5）的算力便追平了 XLNet！**
- **李老师的课堂算账趣谈**：推特上曾有人估算过，如果自己租 Google Cloud TPU 从头训练一个 XLNet，大概需要花 **600 万台币**；换成 ELECTRA，算力只要 1/4，也就是说 **150 万台币**就能训出来——*“不过你大概还是没有 150 万就是了。”*

---

## 8. 句子级（Sentence-Level）预训练：Skip-Thought、Quick-Thought、NSP、SOP 与 StructBERT

前面七节聚焦于**为每个 token 生成上下文向量**。但在许多下游任务（例如情感分类、文本主题分类、语义检索）中，我们需要的是**用一个单一的全局向量（Global Embedding）来代表整个句子或整段序列**。这一节专门梳理句子级预训练的演进脉络。

![Token 级表示与 Sentence-Level 全局表示对比](slides/26_sentence_level_intro.webp)

### 8.1 Skip-Thought 与 Quick-Thought：从生成下一句到对比判别

沿用 Firth 的分布语义学哲学，把“词”升级为“句子”：**“You shall know a sentence by the company it keeps?”（要理解一句话的意思，就看它前后常接哪些句子！）**

![Skip-Thought 与 Quick-Thought 句子级表示预训练架构对比](slides/27_skip_thought_quick_thought.webp)

1. **Skip-Thought（Kiros et al., NeurIPS'15）**：
   - 采用 Seq2Seq 架构：Encoder 读入当前句 $(w_1, w_2, w_3)$ 压缩成一个蓝色句向量，再送入 Decoder **直接生成下一句（Next Sentence）** $(w_4, w_5, w_6, w_7)$（原论文也同时预测上一句）。
   - **直觉**：如果两个不同的句子后面能接的下一句非常相似，Encoder 就会把它们映射到相近的句向量。
   - **瓶颈**：与 MLM/LM 同样的问题——**要求 Decoder 逐词生成整句话，训练计算量极大且收敛慢**。

2. **Quick-Thought（Logeswaran & Lee, ICLR'18）**：
   - 名字里带“Quick”，思路与 ELECTRA **异曲同工——彻底抛弃生成，改为判别/对比学习！**
   - 两个句子分别通过 Encoder 各自编码得到句向量 $u$ 和 $v$；
   - **目标**：如果两句在原文中是**连续相邻的（Consecutive = Yes）**，就最大化它们的向量相似度（如内积/余弦相似度）；如果不是相邻的负样本，就推远它们的距离。避开了昂贵的 Decoder 生成步骤，训练速度大幅飞跃。

### 8.2 BERT 的 NSP 及其兴衰：RoBERTa、ALBERT（SOP）与 StructBERT（Alice）

![BERT 的 NSP 与 RoBERTa ALBERT 的 SOP 以及 StructBERT 对比](slides/28_nsp_roberta_sop_structbert.webp)

在原版 BERT 中，为了让句首特殊符号 `[CLS]` 的输出向量能够汇总整个输入序列的全局语义，BERT 设计了**下一句预测任务（NSP, Next Sentence Prediction）**：
- **输入格式**：`[CLS] \; w_1 \; w_2 \; [SEP] \; w_3 \; w_4 \; w_5`（用 `[SEP]` 分隔两个句子）；
- **输出**：取 `[CLS]` 对应的输出向量送入线性二分类器，判断两句在原文中是否相邻（正样本 50%：原文中连续的两句 $\to$ YES；负样本 50%：从不同文档随机抽的两句 $\to$ NO）。

然而，后续一系列重磅研究对 NSP 展开了“**墙倒众人推**”式的实证反思：
1. **RoBERTa（Robustly optimized BERT approach, Liu et al., arXiv'19）**（李老师幽默地查了一下说 RoBERTa 在现实中似乎是个名牌包包的名字，所以 PPT 上配了个包包图）：通过严谨的消融实验发现，**去掉 NSP 任务后模型在下游任务上的表现反而更好或持平**；同时期的 XLNet、SpanBERT 也都报告 NSP 几乎没有正面帮助，NSP 由此失势。
   - **为什么 NSP 没用？** 核心原因在于**负样本太简单了**！从不同文章随机抽的两个句子往往话题风马牛不相及（一篇讲体育、一篇讲金融），模型根本不需要理解句子间的逻辑连贯性，只需要当一个肤浅的**主题重合度检测器（Topic Prediction）**就能轻松拿高分，因此学不到深层句间关系。
2. **SOP（Sentence Order Prediction，句序预测）—— 应用于 ALBERT（Lan et al., ICLR'20）**：
   - **ALBERT**（A Lite BERT，轻量级参数共享版 BERT，PPT 配图是爱因斯坦 Albert Einstein）提出用 **SOP** 替代 NSP：
   - **正样本**：同一文档中连续相邻的两句 $(S_1, S_2)$（正序 $\to$ YES）；
   - **负样本**：**仍然取同一文档中这相邻的两句，但把它们的前后顺序颠倒为 $(S_2, S_1)$**（逆序 $\to$ NO）！
   - **为什么 SOP 有效？** 因为正负样本的两句话**来自同一篇文章、主题和词汇分布完全相同**，靠猜主题彻底失效！模型被迫深入理解语义因果、指代承接与篇章逻辑顺序，才能判断谁前谁后。实验证明 SOP 在 ALBERT 上确实能稳定提升下游表现。
3. **StructBERT（又名 Alice, Wang et al., ICLR'20，阿里巴巴提出）**：
   - PPT 上画了爱丽丝对着 RoBERTa 包包犯花痴的趣味配图（李老师还笑着问大家“Alice 的 Ali 肯定是 Alibaba，那 CE 是什么意思呢？”）。
   - StructBERT 将句子级任务升级为**三分类（把 NSP 和 SOP 合二为一）**：给定 $(S_1, S_2)$，判断它是 ① **正序相邻**、② **逆序相邻（交换顺序）**，还是 ③ **来自不同文档的随机不相邻句子**。

---

## 9. T5 统一对比实验与前沿延伸（知识图谱 ERNIE、Audio BERT）

### 9.1 T5（Transfer Text-to-Text Transformer）：Google 豪掷算力的终极消融大考

学完这么多五花八门的预训练方法，大家最想知道的问题一定是：**到底哪一种预训练目标、哪一种加噪策略和超参数组合最好？**

由于从零预训练大模型耗资巨大、普通学术实验室难以逐一控制变量横向对比，Google 在 **T5（Transfer Text-to-Text Transformer, Raffel et al., arXiv'19）** 这篇长达五十余页的巨作中，展现了惊人的财力与算力资源，**在统一框架与统一超大规模语料 C4（Colossal Clean Crawled Corpus）上，把当时能想到的几乎所有预训练目标与加噪方式系统性地从头跑了一遍**！
- 李老师忍不住再次膜拜 Google 的命名艺术：**T5** 因为全称里刚好有 **5 个 T**（**T**ransfer **T**ext-**t**o-**T**ext **T**ransformer）；**C4** 故意挑了一个极冷僻的词 **C**olossal（巨大的）来凑 **4 个 C**（**C**olossal **C**lean **C**rawled **C**orpus），堪称“凑梗王命名大师”。

![T5 论文中七种不同预训练目标的输入与目标输出对比表](slides/29a_t5_table.webp)

T5 系统对比的 **7 种典型预训练目标（Objective）** 如下表所示（以原句 *`Thank you for inviting me to your party last week .`* 为例）：

| 预训练目标（Objective） | 模型输入（Inputs） | 目标输出（Targets） |
| :--- | :--- | :--- |
| **Prefix language modeling** | `Thank you for inviting` | `me to your party last week .` |
| **BERT-style** | `Thank you <M> <M> me to your party apple week .` | *(original text)* 完整原句 |
| **Deshuffling**（乱序还原） | `party me for your to . last fun you inviting week Thank` | *(original text)* 完整原句 |
| **I.i.d. noise, mask tokens** | `Thank you <M> <M> me to your party <M> week .` | *(original text)* 完整原句 |
| **I.i.d. noise, replace spans** | `Thank you <X> me to your party <Y> week .` | `<X> for inviting <Y> last <Z>` |
| **I.i.d. noise, drop tokens** | `Thank you me to your party week .` | `for inviting last` |
| **Random spans**（最终胜出） | `Thank you <X> to <Y> week .` | `<X> for inviting me <Y> your party last <Z>` |

![T5 消融实验决策树 对比高层方法 加噪策略 破坏比例与片段长度](slides/29_t5_comparison.webp)

如上图右下角的消融实验决策树所示，T5 逐层筛选出了最优预训练配方：
1. **High-level approaches（高层范式）**：对比 Language modeling、**BERT-style（胜出）**、Deshuffling；
2. **Corruption strategies（破坏策略）**：对比 Mask、**Replace spans（用单个哨兵符 `<X>` 替换连续片段并只预测被遮片段，胜出）**、Drop；
3. **Corruption rate（破坏比例）**：对比 10%、**15%（胜出）**、25%、50%；
4. **Corrupted span length（平均片段长度）**：对比 2、**3（胜出）**、5、10。

### 9.2 前沿延伸预告：知识增强（清华 ERNIE）与语音版 BERT（Audio BERT）

在课程尾声，李老师预告了两个重要的拓展方向（“This is another story……”）：

![清华版 ERNIE 将外部知识图谱融入语言模型预训练](slides/30_knowledge_ernie_thu.webp)

1. **融入外部知识图谱的 ERNIE（清华版 ERNIE，Zhang et al., ACL'19）**：
   - 全称 **E**nhanced Language **R**epresentatio**N** with **I**nformative **E**ntities。李老师打趣说这个缩写至少每个字母都取在单词的开头或结尾，比百度版 ERNIE 稍微没那么硬；论文里还特意加了个脚注说明“已经存在另一篇也叫 ERNIE 的论文，但按照 NLP 界 ELMo $\to$ BERT 之后的芝麻街传统，我们也叫 ERNIE”（李老师吐槽：“其实也就俩芝麻街人物，哪算什么传统啊！”）。
   - **核心区别**：百度 ERNIE 是改遮罩粒度（短语/实体级遮罩），而**清华 ERNIE 是把外部知识图谱（Knowledge Graph）中的实体与关系结构信息真正融合进 BERT 的预训练表示中**。

![Audio BERT 语音版自监督预训练预告](slides/31_audio_bert.webp)

2. **Audio BERT（语音版 BERT）**：
   - 既然 BERT 能从海量无标注纯文本中自监督学会语言理解，那能不能让模型听海量无标注语音信号，通过遮罩声学帧的方式自监督学习通用的语音表示，再微调到语音识别、说话人识别等各类语音任务上？
   - 李老师预告：**5 月 27 日**将专门邀请 Audio BERT 代表作之一 **Mockingjay** 的第一作者**刘廷伟**同学来做专题分享。

---

## 10. 核心直觉与工程经验总结

### 10.1 BERT 家族全景横向速查总表

| 模型 | 架构类型 | 核心预训练目标 | 注意力方向 | 关键创新 / 解决的核心痛点 |
| :--- | :--- | :--- | :--- | :--- |
| **CoVe** | Seq2Seq（取 Encoder） | 有监督机器翻译 | 双向（BiLSTM） | 最早的上下文词向量思路；缺点是需要海量平行双语语料 |
| **ULMFiT / ELMo** | 单向 / 双独立 LSTM | Predict Next Token（LM） | 单向 / 双向浅层拼接 | 利用无标注文本自监督；ELMo 左右 LSTM 独立编码后拼接，未深度交汇 |
| **GPT / GPT-2 / Megatron** | Transformer Decoder | Predict Next Token（Causal LM） | 单向（下三角 Causal Mask） | 解决 Self-Attention 偷看未来问题；天生擅长自回归长文本生成 |
| **BERT** | Transformer Encoder | MLM（15% 随机遮罩）+ NSP | 全双向无限制 | 深度双向交互（可视为深度版任意窗口 CBOW）；但不擅长自回归生成，且存在 `[MASK]` 失配 |
| **WWM / 百度 ERNIE** | Transformer Encoder | 全词 / 短语 / 实体级 MLM | 全双向 | 解决单字/单子词遮罩太简单（“黑[MASK]江”）的问题；需借助分词或 NER 工具 |
| **SpanBERT** | Transformer Encoder | Geometric Span MLM + **SBO** | 全双向 | 无需外部工具直接遮连续片段；SBO 强迫片段左右边界向量压缩内部语义，利好 QA 与指代消解 |
| **RoBERTa** | Transformer Encoder | Dynamic MLM（**移除 NSP**） | 全双向 | 动态遮罩 + 更大批次/语料 + 证实 NSP 无益甚至有害 |
| **ALBERT** | 轻量参数共享 Encoder | MLM + **SOP（句序预测）** | 全双向 | 轻量化参数共享；用同文档正逆序 SOP 替代简单主题分类的 NSP |
| **StructBERT (Alice)** | Transformer Encoder | 词序 + 句序三分类（NSP+SOP） | 全双向 | 将正序相邻、逆序相邻、跨文档不相邻统一为三分类 |
| **XLNet** | Transformer-XL | **PLM（排列语言模型）** | 随机排列掩码 + 双流注意力 | 兼具自回归无独立性假设与双向语境，消除 `[MASK]` 失配；算力需求极大 |
| **MASS / BART** | Seq2Seq（Enc + Dec） | 去噪重构（MASS 局部 / BART 全句） | Enc 双向 + Dec 单向 | 赋予预训练模型强 Seq2Seq 生成能力；BART 证实 **Text Infilling** 最佳、语序打乱有害 |
| **UniLM** | 单一共享 Transformer | 混合 MLM + Causal LM + Seq2Seq | 动态切换 3 种 Mask 矩阵 | 单模型共享参数同时胜任理解、自回归生成与 Seq2Seq 任务 |
| **ELECTRA** | Small BERT ($G$) + Encoder ($D$) | **RTD（替换词二分类检测）** | 全双向 | **100% 位置参与 loss + 判别比生成简单**；非 GAN；仅约 1/4 算力追平 XLNet |
| **T5** | Seq2Seq（Enc + Dec） | Span Replacement（哨兵符重构） | Enc 双向 + Dec 单向 | 在 C4 巨量语料上完成系统消融，验证 BERT-style + Replace Spans + 15% + 长度 3 最优 |

### 10.2 八条硬核工程与研究直觉

1. **预训练任务的信息保真原则**：选定自监督或有监督代理任务时（如 CoVe 选翻译而非摘要），**任务本身必须迫使模型忠实编码输入中的每一个 token**，避免出现可被模型偷懒跳过的“冗余丢弃捷径”。
2. **防信息泄露是自监督设计的生命线**：在语言模型中必须加严格下三角 Causal Mask；在 Seq2Seq 去噪中必须破坏输入（否则退化为 Copy）；在 XLNet 中必须把 Content Stream 与 Query Stream 严格隔离，绝不能让预测位置偷看到自身内容。
3. **加大“完形填空”难度以逼出长程语义**：单字/单子词遮罩极易被局部搭配（如“黑\_江”）秒解；**连续片段遮罩（Span / Text Infilling）+ 变长单遮罩符**迫使模型跨越局部窗口，真正理解长距离句法与语义结构。
4. **不要破坏自然语言的基本语序先验**：BART 与 T5 的大规模实验一致表明，**打乱词序（Deshuffling）、打乱句序（Permutation）或循环移位（Rotation）往往损害下游效果**，因为这会造成预训练语料分布与真实自然语言语序的严重偏移。
5. **“判别”往往比“生成”算力效率高得多**：无论是 Token 级的 **ELECTRA（RTD 替代 MLM）**，还是 Sentence 级的 **Quick-Thought（对比判别替代 Skip-Thought 生成）**，将高维词表生成转化为二分类/对比判别，同时利用 100% 位置回传梯度，都是突破算力瓶颈的利器。
6. **负样本难度决定表征上限**：ELECTRA 用“偏弱但语法通顺的 Small BERT”而非纯随机词来造替换词；ALBERT 用“同文档相邻句倒序（SOP）”而非“跨文档随机句（NSP）”来构造负样本——**核心共性都是构造“表面相似、深层有破绽”的难负样本（Hard Negatives）**。
7. **训练与推理的分布一致性（Train-Test Mismatch）**：BERT 做自回归生成惨败是因为“从未见过右侧全空的部分序列”；BERT 静态遮罩和 `[MASK]` 符号引发的失配催生了 RoBERTa 动态遮罩与 XLNet 双流注意力。做任何预训练或微调设计时，务必检查输入格式与掩码分布在前后阶段是否对齐。
8. **理性看待预训练消融榜单**：没有任何一种预训练目标能在全部下游任务上 100% 全面碾压其他方案；工程选型时应结合**自身任务形态（纯理解选 Encoder/ELECTRA，生成或改写选 BART/T5，需兼顾多形态选 UniLM）与算力预算**综合权衡。

---

## 11. 公式与数字核对 / 口播与 PPT 勘误

为了确保本学习文档严谨无误，以下逐一核对课堂 PPT 中的关键数字、引用拼写以及口播中的细微失误：

1. **口播勘误 —— Electra Complex 含义（约 54:15 处）**：
   - 李老师课堂上随口将 **Electra complex** 解释为“恋母情结”。
   - **更正**：在精神分析心理学中，**Electra complex（厄勒克特拉情结）实际指的是“恋父情结”**，而“恋母情结”对应的是 **Oedipus complex（俄狄浦斯情结）**。
2. **PPT 拼写勘误两处**：
   - 第 13 张图（Whole Word Masking 示例）中，最后一行标题原文拼写为 `[Whold Word Masking Input]`，应为 **`Whole Word Masking Input`**（原论文截图自带拼写笔误）。
   - 第 28 张图（StructBERT 引用）中，右下角蓝色引用写为 `[Want, et al., ICLR'20]`，第一作者姓氏实际应为 **Wang**（Wei Wang et al., ICLR 2020）。
3. **转写术语与口播还原核对**：
   - 课程尾声（71:15 处）提及 5 月 27 日邀请**刘廷伟**同学分享 Audio BERT 论文，该论文正式名称为 **Mockingjay: Unsupervised Speech Representation Learning with Deep Bidirectional Transformer Encoders**（Liu et al., ICASSP 2020）。
   - 第 3.3 节蝙蝠侠剧本台词核对：*"You drink water, I drink anarchy."*（你喝水，我喝混乱）；*"Happy Batday, Birthman"*（而非 Happy Birthday, Batman）。
4. **实验表格与核心数字核对**：
   - **SpanBERT 消融表（第 14 张图）**：5 行 × 7 列全部 35 个数字已逐一对照 1920×1080 高清截图核实无误（如 Geometric Spans：SQuAD 2.0 = **85.4**，NewsQA = **73.0**，TriviaQA = **78.8**，Coreference = **76.4**，MNLI-m = **87.0**，QNLI = **93.3**，GLUE Avg = **83.4**；Subword Tokens Coreference = **77.7**）。
   - **ELECTRA 算力对比（第 25 张图）**：ELECTRA-Large（400k steps，约 $7 \times 10^{20}$ FLOPs）达到约 89 分 GLUE，以约 **1/4 算力**逼近 XLNet（约 $3.9 \times 10^{21}$ FLOPs）；课堂提及租 Google TPU 训练成本估算为 XLNet 约 **600 万台币** vs ELECTRA 约 **150 万台币**。
   - **T5 消融超参数（第 29 张图）**：Corruption rate 测试梯度为 **10%、15%、25%、50%**；Corrupted span length 测试梯度为 **2、3、5、10**。
