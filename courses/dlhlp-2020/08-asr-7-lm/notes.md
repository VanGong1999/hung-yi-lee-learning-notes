# [DLHLP 2020] 第 08 讲：Speech Recognition (7/7) - Language Modeling

> **课程信息**：李宏毅（Hung-yi Lee）《Deep Learning for Human Language Processing (DLHLP 2020)》  
> **视频链接**：https://www.youtube.com/watch?v=dymfkWtVUdo  
> **视频时长**：45:14（源分辨率 1440×1080）  
> **本讲定位**：语音识别（Speech Recognition）7 讲系列的最后一讲，系统讲解**语言模型（Language Model, LM）**在端到端语音识别中的必要性、从统计 N-gram 到 Continuous LM 再到神经语言模型（NNLM / RNN-LM）的完整演化脉络，以及将外部 LM 融入端到端 ASR（以 LAS 为例）的三大经典方法——**Shallow Fusion、Deep Fusion 与 Cold Fusion**。讲完本讲后课程将进入 Voice Conversion 主题。

![封面：Language Modeling for Speech Recognition](slides/slide_01_title.webp)

---

## 目录

1. [为什么端到端 ASR 依然需要语言模型（Why Language Model?）](#一为什么端到端-asr-依然需要语言模型why-language-model)
2. [传统统计语言模型：N-gram 与平滑问题](#二传统统计语言模型n-gram-与平滑问题)
3. [从推荐系统到神经网络：Continuous LM（矩阵分解视角）](#三从推荐系统到神经网络continuous-lm矩阵分解视角)
4. [神经网络语言模型：前馈 NNLM 与 RNN-based LM](#四神经网络语言模型前馈-nnlm-与-rnn-based-lm)
5. [将语言模型融入端到端 ASR：Shallow / Deep / Cold Fusion](#五将语言模型融入端到端-asrshallow--deep--cold-fusion)
6. [全讲总结与三大融合方式全景对比](#六全讲总结与三大融合方式全景对比)
7. [核心直觉与工程经验](#七核心直觉与工程经验)
8. [公式与数字核对 / 口播勘误](#八公式与数字核对--口播勘误)

---

## 一、为什么端到端 ASR 依然需要语言模型（Why Language Model?）

### 1.1 语言模型（LM）的定义

**语言模型（Language Model, 缩写为 LM）**的核心任务是：**估测一串 token 序列（token sequence）出现的概率**。

- 过去文献中常说 LM 是估测「词序列（word sequence）」的概率，但在现代端到端语音识别中，建模单位不一定是词（word），也可能是**字符（character）**、**语素（morpheme）**或子词（subword）。
- 因此用更通用的 **token sequence** 表示：给定输出序列 $Y = y_1, y_2, \dots, y_n$，语言模型负责估计联合概率：
  $$P(Y) = P(y_1, y_2, \dots, y_n)$$

### 1.2 从 HMM 到 LAS：为什么端到端模型乘上 $P(Y)$ 依然有效？

- **传统 HMM（Hidden Markov Model）架构**：  
  HMM 通过贝叶斯定理将解码目标写为：
  $$Y^* = \arg\max_Y P(X \mid Y)\, P(Y)$$
  其中 $P(X \mid Y)$ 是声学模型，$P(Y)$ 就是语言模型。在 HMM 框架下，**$P(Y)$ 是数学推导上必然存在的组成部分**。

- **现代端到端深度模型（以 LAS 为例）**：  
  端到端语音识别模型（如 Listen, Attend and Spell, LAS）直接建模后验概率 $P(Y \mid X)$，其原始解码目标为：
  $$Y^* = \arg\max_Y P(Y \mid X)$$
  表面上看，**模型内部似乎已经隐式学到了语言规律，不再需要单独的 $P(Y)$**。

- **神奇的实证现象**：  
  如果在解码时**强行直接乘上一个外部语言模型 $P(Y)$**，将目标改写为：
  $$Y^* = \arg\max_Y P(Y \mid X)\, P(Y)$$
  从纯概率论角度看，这个式子其实「奇奇怪怪」、并不严谨（因为 $P(Y \mid X)$ 中已经包含了训练数据中的先验 $P(Y)$，再乘一次 $P(Y)$ 相当于重复计入先验）；**但实践中这样做几乎总能让识别效果显著提升**。

- **更广泛的适用规律**：  
  **只要模型的输出是自然语言文本（LM is usually helpful when your model outputs text）**，例如语音识别（ASR）、机器翻译（Machine Translation）、自动文本摘要与标题生成（Summarization），在深度学习时代加入外部语言模型通常都依然非常有效。

![Why Language Model：HMM 与 LAS 解码目标对比](slides/slide_02_why_lm_hmm_las.webp)

### 1.3 根本原因：成对数据与纯文本数据的量级鸿沟

为什么不严谨的 $P(Y \mid X) P(Y)$ 反而更准？核心原因在于**两项概率的训练数据来源与收集成本完全不同**：

1. **$P(Y \mid X)$ 需要成对的「语音-转写文本」数据（Need paired data）**：标注语音耗时耗力、成本高昂，数据规模受限，因此 $P(Y \mid X)$ **较难估计得非常精准**。
2. **$P(Y)$ 只需要纯文本数据（Easy to collect）**：互联网上有近乎无限的纯文本语料，无需人工对齐音频，因此 $P(Y)$ **可以轻易用海量数据估计得极其准确**。

老师用一组具体量级对比直观说明这种差距：

- **成对语音数据（Words in Transcribed Audio）**：  
  以 Google 公开文献中提到的 **12,500 小时** 标注语音为例（注：工业界线上实际规模远大于论文数字）。根据统计网站（`numberofwords.com/faq/how-many-words-are-in-a-1-minute-speech/`），人类说话平均语速约为 **130 词/分钟**，则 12,500 小时语音包含的总词数为：
  $$12{,}500 \times 60 \times 130 = 97{,}500{,}000 \approx \mathbf{1\text{ 亿词}}$$
  对比参考：《哈利·波特》全套 7 部（从《神秘的魔法石》到《死神的圣物》）总共约 **100 万词**。1 亿词相当于机器读了 **100 套《哈利·波特》全集**，听起来已经极其庞大。
  > **课堂趣味插曲**：说到平均语速 130 词/分钟，老师顺手查了吉尼斯世界纪录中说话最快的人——**John Moschitta Jr.**（最快超过 **600 词/分钟**），还在课堂上播放了他的连珠炮演说片段，并补充道这位纪录保持者在访谈中表示自己在电视节目里其实是刻意放慢了速度，真要加速还能更快。

- **纯文本数据（Just Words）**：  
  以 **BERT**（一个大型预训练语言模型，课程视频参考 `https://youtu.be/UYPa347-DdE`）为例，其训练语料包含 **30 亿个以上的词**——这还远不是后来最大模型的语料上限，但仅 BERT 的词量就已经是 12,500 小时标注语音词量的 **30 倍以上**。

结论一目了然：**正因为纯文本规模比成对语音大出 1～2 个数量级以上，用海量文本训出的精准 $P(Y)$ 去辅助数据受限的 $P(Y \mid X)$，才是端到端 ASR 依然离不开语言模型的根本原因。**

![Why we need LM：12,500 小时语音词量与 BERT 30 亿词量对比](slides/slide_03_why_need_lm_data_scale.webp)

---

## 二、传统统计语言模型：N-gram 与平滑问题

### 2.1 为什么不能直接统计整句频率？

要估计 $P(y_1, y_2, \dots, y_n)$，最朴素的想法是收集海量语料，直接数这个完整句子出现了多少次。但**人类语言组合极其丰富，任意给定一个正常的新句子，在训练集中出现次数几乎都是 0**。不能因为训练集没见过，就断定该句子概率为 0。

### 2.2 N-gram 分解与极大似然估计

**N-gram 语言模型**的核心思想是**将整句概率拆解为局部条件概率的连乘**。以 **2-gram（Bigram）** 为例，每个词只依赖于它前面紧邻的 1 个词（句首词依赖起始符 $\text{BOS}$ / $\text{START}$）：
$$P(y_1, y_2, \dots, y_n) \approx P(y_1 \mid \text{BOS})\, P(y_2 \mid y_1) \cdots P(y_n \mid y_{n-1})$$

- **语音识别经典同音例句**：  
  语音界讲解 LM 时最爱举的例子是 **"wreck a nice beach"**（毁掉一片好海滩）与 **"recognize speech"**（识别语音）——两者在英文连读中发音几乎完全相同，声学模型难以区分，必须靠语言模型打分。用 Bigram 计算前者概率为：
  $$P(\text{"wreck a nice beach"}) = P(\text{wreck} \mid \text{START})\, P(\text{a} \mid \text{wreck})\, P(\text{nice} \mid \text{a})\, P(\text{beach} \mid \text{nice})$$

- **条件概率的统计方式**：  
  直接通过语料计数相除（极大似然估计），例如：
  $$P(\text{beach} \mid \text{nice}) = \frac{C(\text{nice beach})}{C(\text{nice})}$$
  其中分子是短语 `"nice beach"` 在语料中出现的次数，分母是词 `"nice"` 出现的次数。

- **向高阶推广**：  
  - **2-gram (Bigram)**：给定前 1 个词预测当前词；
  - **3-gram (Trigram)**：给定前 2 个词预测当前词（传统统计 LM 的工程主流）；
  - **4-gram / 5-gram**：给定前 3 / 4 个词预测当前词（计算与存储开销急剧上升）。

![N-gram 语言模型分解与条件概率统计公式](slides/slide_04_ngram.webp)

### 2.3 N-gram 的核心痛点：数据稀疏性与平滑（Smoothing）

即使把整句拆成了短的 N-gram，**数据稀疏性（Data Sparsity）依然非常严重，尤其是当 $n$ 较大时**，大量完全合理的词组在训练集中从未出现过。

- **直观反例**：  
  假设训练语料中只有 `"The dog ran ..."` 和 `"The cat jumped ..."`。按纯计数统计，得到：
  $$P(\text{jumped} \mid \text{the, dog}) = 0, \qquad P(\text{ran} \mid \text{the, cat}) = 0$$
  模型会得出「狗不会跳、猫不会跑」的荒谬结论，而且只要连乘中有一项为 0，整句概率就会直接归零。

- **语言模型平滑（Language Model Smoothing）**：  
  为了解决零概率灾难，不能直接给未见过的 N-gram 赋 0，而是要**从已见事件中匀出一小部分概率质量，分给未见事件一个很小的非零概率（如 $0.0001$）**。
  > 传统 LM Smoothing（如 Add-k、Good-Turing、Kneser-Ney 等）有极多变体，老师推荐想深入了解细节的同学去修台大**李琳山老师的《数位语音处理》**课程。这些传统方法本质上大多依赖**人工设计的启发式规则（Heuristic）**。

![Challenge of N-gram：数据稀疏性与 Language Model Smoothing](slides/slide_05_challenge_of_ngram.webp)

---

## 三、从推荐系统到神经网络：Continuous LM（矩阵分解视角）

在深度学习全面接管语言模型之前（约 2010–2011 年），学界曾红极一时一种被称为 **Continuous Language Model（连续语言模型）** 的技术，它的灵感居然「超展开」地来自**推荐系统（Recommendation System）**。

### 3.1 技术演进的深层规律：渐进演化而非「天降入侵」

老师在此分享了一个非常重要的科研史观：**许多人误以为深度学习像外星入侵者（invader）一样突然降临某个领域并瞬间淘汰所有旧技术；但实际上，技术演进通常是渐进的**——旧领域的人们在解决传统方法痛点时，往往会先发明一种类似「深度学习弱化版」的过渡技术，然后再自然走向深度学习：

- **声学模型演进**：HMM（State Tying 痛点） $\rightarrow$ **Subspace GMM**（DL 弱化版） $\rightarrow$ Deep Learning；
- **语言模型演进**：N-gram（Smoothing 痛点） $\rightarrow$ **Continuous LM**（DL 弱化版） $\rightarrow$ Deep Learning（NN-based LM）。

### 3.2 推荐系统与矩阵分解（Matrix Factorization）类比

假设在一个动漫网站（如 Niconico）上有 5 位用户（A–E）和 4 部动画，用户对看过的动画打 1–5 分：
- 已知用户 B 给《凉宫春日的忧郁》打了 5 分，但还没看过《某科学的超电磁炮》（御坂美琴）；
- 观察其他用户发现，喜欢凉宫春日的人（如 A、C）也都很喜欢御坂美琴——因为两部作品/角色背后共享相似的隐含属性（例如「傲娇」属性）；
- 因此可以通过**矩阵分解（Matrix Factorization）**，用低维隐向量刻画用户偏好与动画属性，从而自动补全表格中的缺失值，推测用户 B 也会给御坂美琴打 5 分。

![Continuous LM：借用推荐系统与 Matrix Factorization 的思想](slides/slide_06_continuous_lm_recsys.webp)

### 3.3 将矩阵分解迁移到语言模型

把上述思想照搬到语言模型上，只需将矩阵的横纵轴都换成**词表中的所有 token**：
- **纵轴（Vocabulary）**：当前待预测的词（如 `ran`, `jumped`, `cried`, `laughed`）；
- **横轴（History）**：历史上下文词（如 `dog`, `cat`, ..., `child`）；
- **矩阵元素 $n_{ij}$**：在训练语料中，历史词 $j$ 后面紧接目标词 $i$ 出现的统计次数（例如 `dog ran` 出现 2 次，`cat ran` 出现 3 次，`cat jumped` 出现 2 次，`child cried/laughed` 各 3 次；而 `dog jumped`、`dog/cat cried/laughed` 均未观测到，记为 0）。

具体建模与训练方式：
1. **赋予隐向量**：为每个目标词 $i$ 分配待学习向量 $v^i$（如 $v^1$ 对应 `ran`，$v^2$ 对应 `jumped`），为每个历史词 $j$ 分配待学习向量 $h^j$（如 $h^1$ 对应 `dog`，$h^2$ 对应 `cat`）。这些向量刻画词的隐含语义属性。
2. **内积近似共现次数**：假设矩阵元素可由对应向量的**内积（inner product）**还原：
   $$n_{ij} \approx v^i \cdot h^j$$
   （如 $n_{12} = v^1 \cdot h^2$、$n_{21} = v^2 \cdot h^1$ 等）。
3. **梯度下降求解**：最小化所有矩阵位置上的平方误差损失函数：
   $$L = \sum_{(i, j)} \left( v^i \cdot h^j - n_{ij} \right)^2$$
   通过**梯度下降（Gradient Descent）**即可同时学出所有的 $v^i$ 和 $h^j$。

![Continuous LM：Vocabulary×History 共现矩阵分解与损失函数](slides/slide_07_continuous_lm_mf_loss.webp)

### 3.4 自动完成平滑（Smoothing is Automatically Done）

学出 $v^i$ 和 $h^j$ 后，推理时**不再直接查原始计数表，而是用内积 $v^i \cdot h^j$ 作为估计值**：
- 因为 `dog` 和 `cat` 在语料中上下文分布相似（都会接 `ran`，都不接 `cried`/`laughed`），优化得到的隐向量会非常接近：$h^{\text{dog}} \approx h^{\text{cat}}$；
- 训练集中常见 `"cat jumped"`，故 $v^{\text{jumped}} \cdot h^{\text{cat}}$ 很大；
- 由此直接推导出 **$v^{\text{jumped}} \cdot h^{\text{dog}}$ 也会自动变得很大**——即使训练集中从未出现过 `"dog jumped"`！

这就是 Continuous LM 最惊艳的地方：**不再需要人工设计启发式平滑公式，语言模型平滑通过向量学习自动完成了（Smoothing is automatically done）**。

![Continuous LM：相似历史向量自动实现语言模型平滑](slides/slide_08_continuous_lm_auto_smoothing.webp)

### 3.5 关键桥梁：把 Continuous LM 看作一个神经网络

把矩阵分解写成前向计算图，会发现 **Continuous LM 本质上就是一个「只有 1 个线性隐层（无激活函数）」的神经网络**：
1. **输入层**：将历史词（如 `dog`）表示为词表长度的 **1-of-N encoding（one-hot 向量）**，仅 `dog` 对应位置为 1，其余为 0；
2. **第一层权重（输入 $\rightarrow$ 隐层）**：把所有历史向量 $h^{\text{cat}}, h^{\text{dog}}, \dots$ 排成权重矩阵。one-hot 向量乘以该矩阵，等效于直接查表取出 $h^{\text{dog}}$ 作为隐层输出；
3. **第二层权重（隐层 $\rightarrow$ 输出层）**：把所有词向量 $v^{\text{ran}}, v^{\text{sit}}, \dots$ 作为输出层权重，与 $h^{\text{dog}}$ 做内积，得到词表上每个词的预测次数；
4. **训练目标**：与训练数据统计出的真实目标向量（例如 `dog` 后接 `ran` 为 3 次、`sit` 为 2 次）计算 **L2 损失**。

既然它本质上只是个单层线性网络，那么**只要加深网络层数、加入非线性激活函数，并把输出改成概率分布（Softmax + 交叉熵）**，就顺理成章地进入了 **NN-based LM** 的时代！

![Continuous LM 等价于单隐层线性神经网络](slides/slide_09_continuous_lm_as_nn.webp)

---

## 四、神经网络语言模型：前馈 NNLM 与 RNN-based LM

### 4.1 前馈神经网络语言模型（NN-based LM）

#### 训练方式：用神经网络直接替代 N-gram

以替代 **Trigram（看前 2 个词预测下 1 个词）** 为例，先收集大量纯文本语料（课堂上老师用了台湾经典网络语录作为例子）：
- `「潮水 退了 就 知道 谁...」`
- `「不爽 不要 买...」`
- `「公道价 八万 一...」`

通过滑动窗口构造「输入历史 $\rightarrow$ 预测下一词」的监督样本：
- 输入 `(潮水, 退了)` $\rightarrow$ 目标输出 `就`；
- 输入 `(退了, 就)` $\rightarrow$ 目标输出 `知道`；
- 输入 `(就, 知道)` $\rightarrow$ 目标输出 `谁`。

网络的核心目标就是：**Learn to predict the next word**。输出层维度等于词表大小 $V$，经过 Softmax 后给出词表中每一个 token 作为下一个词的概率。

![NN-based LM 训练示例：滑动窗口预测下一个词](slides/slide_10_nn_lm_training.webp)

#### 推理方式：计算整句概率

训练好 NN-based LM 后，即可完全替代 N-gram 的条件概率。仍以 Bigram 形式的 `"wreck a nice beach"` 为例：
1. 输入 `START` 的 1-of-N 编码 $\rightarrow$ 读取输出分布中 `wreck` 的概率 $P(\text{wreck} \mid \text{START})$；
2. 输入 `wreck` 的 1-of-N 编码 $\rightarrow$ 读取输出分布中 `a` 的概率 $P(\text{a} \mid \text{wreck})$；
3. 输入 `a` 的 1-of-N 编码 $\rightarrow$ 读取输出分布中 `nice` 的概率 $P(\text{nice} \mid \text{a})$；
4. 输入 `nice` 的 1-of-N 编码 $\rightarrow$ 读取输出分布中 `beach` 的概率 $P(\text{beach} \mid \text{nice})$；
5. 将上述概率连乘，即得整句概率 $P(\text{"wreck a nice beach"})$。

![NN-based LM 推理过程：逐步计算 wreck a nice beach 句概率](slides/slide_11_nn_lm_inference.webp)

### 4.2 历史溯源：Bengio et al. (JMLR 2003) ——「穿越时空的论文」

老师特别纠正了一个常见的时间线误解：**NN-based LM 实际上出现得比 Continuous LM 更早**！最早的奠基性论文是 Yoshua Bengio 等人发表于 **JMLR 2003** 的 *A Neural Probabilistic Language Model*（距授课已超过 15 年）。只是它在语音识别领域早期未受广泛重视，直到 2010 年左右 Continuous LM 掀起热潮后，学界才重新发掘出 NN-based LM 并使其成为绝对主流。

该论文架构的经典设计（见下图）：
- 输入前 $n-1$ 个词的索引 $w_{t-n+1}, \dots, w_{t-2}, w_{t-1}$；
- 通过**共享参数矩阵 $C$（shared parameters across words）** 查表映射为连续词向量 $C(w_{t-n+1}), \dots, C(w_{t-1})$；
- 拼接后送入 `tanh` 隐层（论文还保留了从词向量直连输出层的虚线跳跃连接）；
- 最后经 `softmax` 输出第 $i$ 个词的条件概率 $P(w_t = i \mid \text{context})$，图中明确标出**绝大部分计算量（most computation here）集中在隐层到全词表的输出映射上**。

> **老师的亲身回忆**：老师大学时代读到这篇论文时极其震撼——一是用神经网络自动平滑语言模型的思路太超前，二是论文最后大规模实验动用了当时个人根本不敢想象的算力集群跑了三周还没完全收敛（见文末勘误说明），三是**这篇 2003 年的论文早在 Tomas Mikolov 2013/2014 年提出 Word2Vec 之前十余年，就已经提出了 Word Embedding 的概念并对词向量进行了可视化**，堪称「穿越时空的 Paper」。

![Bengio et al. JMLR 2003 经典前馈神经语言模型架构图](slides/slide_12_bengio_2003_nnlm.webp)

### 4.3 循环神经网络语言模型（RNN-based LM）

#### 前馈 NNLM 的瓶颈与 RNN 解法（Mikolov et al., INTERSPEECH 2010）

前馈 NNLM 如果想看更长的历史上下文，就必须把更多历史词的 1-of-N 编码拼在一起，**输入维度和第一层参数量会随上下文长度急剧膨胀**，因此历史窗口不可能很长（`If we use 1-of-N encoding to represent the history, history cannot be very long`）。

**RNN-based LM** 引入循环单元 $f$ 彻底打破固定窗口限制：
- 从初始隐状态 $h^0$ 开始，依次读入历史词序列 $w_1, w_2, \dots, w_t$，逐步更新隐状态：
  $$h^1 = f(h^0, w_1), \quad h^2 = f(h^1, w_2), \quad \dots, \quad h^t = f(h^{t-1}, w_t)$$
- 用当前隐状态 $h^t$ 与词表各词对应的输出向量（如 $v^{\text{ran}}, v^{\text{cried}}, \dots$）做内积并经 Softmax 预测下一个词的概率分布；
- 训练时，将真实下一词 $w_{t+1}$ 对应的位置设为 $1$、其余位置设为 $0$（one-hot 目标）进行监督训练。

**核心优势**：传统统计 N-gram 中 **3-gram** 是主流、**4-gram** 已非常耗费算力、**5-gram** 几乎只有 Google 等巨头才训得起；而 **RNN-based LM 等效于可以覆盖整句长度的「超长 N-gram」**，句子有多长就能看多长的历史。

![RNN-based LM 架构：Mikolov et al. INTERSPEECH 2010](slides/slide_13_rnn_lm.webp)

### 4.4 架构演进的反思：极致复杂 vs 好好调优的 LSTM

RNN-LM 流行之后，研究者一度热衷于设计极其复杂的循环/记忆结构以期刷出最强语言模型：
- 例如 **Ko et al., ICASSP 2017** 将 **神经图灵机（Neural Turing Machine, NTM）** 改造成语言模型，包含 Controller、外部记忆矩阵 $M^t$、读写注意力 $w^t$、包含 Match / Normalization / Interpolation / Shift / Sharpening 五步的寻址机制（Addressing）以及记忆更新公式 $m_i^{t+1} = m_i^t + w_i^{t+1} a^t - w_i^{t+1} e^t \odot m_i^t$（老师幽默吐槽：「看起来非常复杂，就算我想讲，你也不想知道就是了」）。
- 然而 **Merity et al., ICLR 2018（AWD-LSTM）** 给出了发人深省的结论：**普通的标准 LSTM，只要做好优化（proper optimization）与正则化（regularization），就能取得非常优异的效果（LSTM with proper optimization and regularization can be good）**，并不一定需要花哨的「奇技淫巧」。

![复杂记忆网络 LM（Ko et al. ICASSP 2017）与 AWD-LSTM 反思（Merity et al. ICLR 2018）](slides/slide_14_lstm_memory_lm.webp)

---

## 五、将语言模型融入端到端 ASR：Shallow / Deep / Cold Fusion

既然已经训好了强大的神经语言模型，如何将其与端到端语音识别模型（本讲以 **LAS, Listen, Attend and Spell** 为例）结合？

### 5.1 二维分类总览框架

文献中常见的三大融合方法——**Shallow Fusion、Deep Fusion、Cold Fusion**，可以按两个正交维度清晰归类：
- **横轴：How to integrate（在哪个层级融合）**
  - **Output**：在两个模型的最终输出层结合；
  - **Hidden**：在两个模型的隐藏层（或送入额外融合网络）结合。
- **纵轴：When to integrate（在什么时候融合）**
  - **After Training**：LM 和 LAS 先各自独立训练完毕，再结合起来；
  - **Before Training**：LM 先独立训练好，但在 LAS **尚未训练（从头训练）** 时就接入一起训练。

| 何时融合 \ 在哪融合 | **Output（输出层）** | **Hidden（隐层/融合网络）** |
| :--- | :---: | :---: |
| **After Training（各自训完再融合）** | **Shallow Fusion** | **Deep Fusion** |
| **Before Training（LAS 训练前即接入）** | — | **Cold Fusion** |

![How to use LM to improve LAS：三大融合方式二维分类矩阵](slides/slide_15_las_lm_fusion_matrix.webp)

---

### 5.2 Shallow Fusion（浅层融合）— Kannan et al., ICASSP 2018

- **前提**：LAS（Decoder）和外部 LM **都已经各自独立训练完毕**（参数完全冻结）。
- **融合机制**：在解码的每一步（例如初始步输入 `<EOS>` / 起始符，LAS 结合声学上下文 $c^0$ 和解码器隐状态 $z^0 \rightarrow z^1$）：
  - LAS 输出词表大小 $V$ 的概率分布 $P_{\text{LAS}}(y)$；
  - LM 输出词表大小 $V$ 的概率分布 $P_{\text{LM}}(y)$；
  - 直接在输出端做**对数概率线性加权相加**（等价于概率加权相乘 $P_{\text{LAS}}(y)\cdot P_{\text{LM}}(y)^\lambda$）：
    $$\text{Score}(y) = \log P_{\text{LAS}}(y) + \lambda \log P_{\text{LM}}(y)$$
- **超参数 $\lambda$**：用于权衡「更相信 LAS 还是更相信 LM」，必须作为超参数在**验证集（dev set）**上调节。
- **自回归解码**：结合贪心解码（取 `max`，如先选出 token `c`，再把 `c` 同时喂给下一步的 LM 和 LAS，算出下一个 token `a`）或 **Beam Search** 逐步展开直到句子结束。
- **特点**：实现最简单、零重训成本、**随时可自由替换 LM**（且不限 LM 类型，N-gram 或 Neural LM 皆可）。

![Shallow Fusion 架构与自回归解码流程（Kannan et al. ICASSP 2018）](slides/slide_16_shallow_fusion.webp)

---

### 5.3 Deep Fusion（深层融合）— Gulcehre et al., arXiv 2015

#### 5.3.1 标准版 Deep Fusion：融合隐层状态

- **前提**：LM 和 LAS 同样**都已经各自独立训练好**。
- **融合机制**：不在最终概率端机械相加，而是**分别拉出 LM 的隐层输出（hidden state）与 LAS Decoder 的隐层输出**，共同输入到一个**新增的融合神经网络（Network，图中灰色方块）**中，由该网络综合两路隐表征后预测最终词表分布并取 `max`。
- **训练代价**：需要**额外准备成对训练数据**来专门训练这个新增的融合 Network（原有 LM 和 LAS 参数通常固定或微调）。

#### 5.3.2 核心痛点：无法自由更换 LM（领域自适应与个性化场景）

为什么工程上常常需要**随时抽换 LM**？老师举了一个极为贴切的中文同音词例子：
> 在台湾国语/普通话中，**「城市（city）」**与**「程式（programming）」**的发音完全一模一样！  
> 当一个人说「我喜欢 chéngshì」时，对声学模型 LAS 而言，`城市` 和 `程式` 的概率几乎不分伯仲，必须靠语言模型裁决：
> - 面向普通大众的通用 LM $\rightarrow$ `城市` 概率更高；
> - 面向电机/计算机学院同学的领域 LM $\rightarrow$ `程式` 概率更高。  
> 因此，**通过切换不同领域或个人定制的 LM，可以低成本实现语音识别的领域自适应与个性化（Personalization）**。

但在标准 Deep Fusion 中，**一旦更换 LM，就必须重新训练（Re-train）灰色融合 Network**！原因是：**两个独立训练的不同 LM，其隐层向量的同一个维度所代表的语义毫无对应关系（隐空间未对齐）**，融合网络无法直接看懂新 LM 的隐状态。

![Shallow Fusion 与标准 Deep Fusion 对比：更换 LM 需重训融合网络](slides/slide_17_deep_fusion_retrain.webp)

#### 5.3.3 改进版 Deep Fusion：接入 LM 的 Before SoftMax（Logits）实现「热插拔」

为了解决换 LM 必须重训的痛点，有一个非常巧妙的架构改进：**不要取 LM 的隐层状态，而是让 LM 一直算到最后一层 SoftMax 之前（Before SoftMax），取出维度等于词表大小 $V$ 的向量（logits）送入灰色融合 Network**。

- **为什么这样就可以任意替换 LM（Can swap LM）？**  
  因为到了词表层（Size $V$），**向量的每一个维度都固定对应词表中的同一个 token**！无论你换哪个 LM，第 $k$ 维永远代表同一个词/字，语义天然对齐，因此融合 Network 无需（或不一定需要）重训就能直接兼容新 LM。
- **工程权衡（Trade-off）**：
  - **劣势**：如果建模单位是 **Word（词）**，词表 $V$ 往往高达数万甚至数十万，直接把 Size $V$ 向量喂给融合 Network 会导致参数量与计算量过大；但如果建模单位是 **Character（字符）或较小 Subword**，词表 $V$ 很小，该方法非常实用。
  - **意外红利**：因为不再依赖神经网络特有的 hidden layer，**传统统计 N-gram LM 也能对词表中每个 token 输出一个分数向量（Size $V$）**，所以这种改进版 Deep Fusion 甚至可以把传统 N-gram LM 直接接进神经网络融合器里！

![Deep Fusion 改进版：接入 LM 的 Before SoftMax 向量以支持热替换 LM](slides/slide_18_deep_fusion_swap_lm.webp)

---

### 5.4 Cold Fusion（冷融合）— Sriram et al., INTERSPEECH 2018

- **核心差异（融合时机）**：架构图看似与改进版 Deep Fusion（接入 Before SoftMax）几乎完全一致，但本质区别在于 **When to integrate**：
  - **LM 已经预先训练好（LM is already trained）**；
  - **LAS 尚未训练，参数随机初始化（LAS is trained from scratch）**；
  - 先把训好的 LM 与空白 LAS 通过融合 Network 接在一起，再**端到端从头联合训练 LAS 与融合 Network**。

- **两大核心优缺点**：
  1. **显著加快 LAS 训练收敛速度（LAS converges faster during training）**：  
     由于外部 LM 已经精通「词与词之间的语言规律」，LAS 在训练时无需分心去学语言模型本来就能解决的语法/搭配问题，只需**专注于学习「声音到文字」的声学映射**，大幅减轻训练负担、加速收敛。
     > **课堂作业花絮**：老师顺带提到端到端 LAS 训练非常耗费算力——本课程作业为了让学生能在 Google Colab 上 **1.5 小时内** 跑出结果，助教反复调试后不得不把作业「阉割」成「单说话人 + 输出注音符号」的简化版，由此可见加速 LAS 收敛在工程上的巨大价值。
  2. **强耦合，更换 LM 必须重训整个 LAS（LAS has to be trained again if you have a new LM）**：  
     因为 LAS「一出生」就和这个特定 LM 绑定在一起训练（老师形象地比喻它们是「好兄弟、好伙伴」），LAS 自身并没有学全语言建模能力。一旦拔掉原 LM 换上新 LM，LAS 会「孤掌难鸣」导致识别性能直接崩溃，**这次是真的完全无法随便换 LM，必须从头重训整个 LAS**。

- **课堂 Q&A（44:25）**：  
  - **同学提问**：Cold Fusion 这一页的图，跟前一页 Deep Fusion（Before SoftMax 版）看起来一模一样，是不是直接 copy 过来的？两者到底有什么不同？  
  - **老师解答**：坦率承认「图确实是直接 copy 过来的」，并再次强调核心区别在于**训练阶段不同**：**Deep Fusion 是 LM 和 LAS 都已经各自训练完毕后，再接起来只训中间的融合 Network**；而 **Cold Fusion 是 LM 已训好、但 LAS 还没训，两者接在一起后从头训练 LAS 与融合 Network**。

![Cold Fusion 架构与优缺点分析（Sriram et al. INTERSPEECH 2018）](slides/slide_19_cold_fusion.webp)

---

## 六、全讲总结与三大融合方式全景对比

![Concluding Remarks：Shallow / Deep / Cold Fusion 二维总结表](slides/slide_20_concluding_remarks.webp)

| 对比维度 | **Shallow Fusion**（浅层融合） | **Deep Fusion**（深层融合） | **Cold Fusion**（冷融合） |
| :--- | :--- | :--- | :--- |
| **代表文献** | Kannan et al., ICASSP 2018 | Gulcehre et al., arXiv 2015 | Sriram et al., INTERSPEECH 2018 |
| **融合时机** | After Training（LM 与 LAS 均已训好） | After Training（LM 与 LAS 均已训好） | Before Training（LM 已训好，LAS 从头训） |
| **融合位置** | 输出概率层（$\log P_{\text{LAS}} + \lambda \log P_{\text{LM}}$） | 隐层（或 LM Before SoftMax）+ 融合 Network | 隐层 + LM Before SoftMax + 融合 Network |
| **额外训练成本** | **无**（仅需在 dev set 调超参 $\lambda$） | **中等**（需额外标注数据训灰色融合 Network） | **高**（需端到端从头训练 LAS + 融合 Network） |
| **对 LAS 训练速度的影响** | 无影响（训练后才接入） | 无影响（训练后才接入） | **显著加速 LAS 收敛**（LAS 专注声学映射） |
| **支持热替换领域/个人 LM** | **完美支持**（零重训成本） | 隐层版**不支持**（需重训融合层）；Before SoftMax 版**支持** | **不支持**（强耦合，换 LM 必须重训整个 LAS） |
| **是否兼容传统 N-gram LM** | **兼容** | 隐层版不兼容；Before SoftMax 版**兼容** | 理论上可接入 logits，但通常配神经 LM |

---

## 七、核心直觉与工程经验

1. **端到端≠抛弃外部先验**：只要任务存在「成对标注数据稀缺、纯文本数据海量」的不对称性（ASR、MT、摘要皆如此），外部 LM 就能提供极高性价比的性能增益。
2. **选型决策树（Shallow vs Deep vs Cold）**：
   - **需要快速上线、多领域动态切换或用户个性化热词/LM**：首选 **Shallow Fusion**（最稳妥、无重训负担、易于维护），或在词表较小时考虑 **Before SoftMax 版 Deep Fusion**；
   - **目标领域固定、算力充足、希望极致压榨端到端声学模型收敛速度与协同上限**：可考虑 **Cold Fusion**，但务必提前评估未来更换 LM 带来的全量重训代价。
3. **词表粒度决定架构可行性**：Before SoftMax 融合方案（Size $V$ logits 输入融合网络）在 **Character / BPE / Subword** 等中小词表上极具优势（既对齐语义可换 LM，又兼容 N-gram），但在超大 Word 词表上会产生严重的维度与参数瓶颈。
4. **$\lambda$ 调优与「内部语言模型」直觉**：端到端 LAS 自身已经用训练转写文本隐式学到了一个「内部语言模型（Internal LM）」，因此 Shallow Fusion 中 $\log P_{\text{LAS}}(y) + \lambda \log P_{\text{LM}}(y)$ 的权重 $\lambda$ 不可随意拍脑袋设定——**$\lambda$ 过小则外部文本红利吃不到，$\lambda$ 过大则语言先验压过声学证据导致「脑补幻觉」**，必须在目标领域的 dev set 上细致搜索。
5. **警惕过度设计，先打牢基线（AWD-LSTM 启示）**：从 NTM-LM 到 AWD-LSTM 的历史经验反复提醒工程实践者——**在引入极其复杂的定制架构之前，先把标准 LSTM（或现代 Transformer）的优化器、学习率调度和正则化做到位，往往事半功倍**。
6. **技术迁移的通用思维**：Continuous LM 把推荐系统的矩阵分解迁移到语言模型，直接把「人工启发式平滑」变成了「表征学习自动平滑」，这体现了跨域类比（把共现统计表视作评分矩阵）在机器学习研究中的强大威力。

---

## 八、公式与数字核对 / 口播勘误

1. **语音词量计算核对**：
   - 幻灯片与口播：$12{,}500\text{ hours} \times 60\text{ min/hour} \times 130\text{ words/min} = 97{,}500{,}000 \approx \mathbf{1\text{ 亿词}}$，计算准确无误。
   - 《哈利·波特》全套 7 册英文总词数约 108.4 万词，幻灯片取整「约 100 万个词」量级准确；1 亿 / 100 万 = 100 倍，BERT 30 亿+ 词约为 1 亿词的 30 倍以上，比例核对无误。
2. **Bengio et al. (JMLR 2003) 算力口播勘误**：
   - 老师在 30:05 凭记忆口播称该论文用了「30 张 GPU 训练了三周还没训完」。
   - **史实核对**：2003 年尚无 CUDA/GPU 深度学习训练生态，原论文（Bengio et al., 2003, *A Neural Probabilistic Language Model*, JMLR）实际使用的是 **40 台 CPU 机器（40-processor cluster，Pentium III / Athlon 等）并行训练约三周**，在 APNews 语料上跑了若干 epoch 后因时间限制停止。老师的核心意思（当时算力极其受限、今天随手可复现）完全正确，仅将 CPU 集群误记为 GPU。
3. **Continuous LM 矩阵分解口误与下标说明**：
   - 老师在 19:08 讲解 $n_{12} = v^1 \cdot h^2$ 时，先口误说成「这些 vector 的和」，随后立刻自行纠正为「不是 vector 的和，是 vector 的 **inner product（内积）**」。
   - 幻灯片 `slide_07` 中，矩阵纵轴（Vocabulary）编号为 $i$（$v^1$=`ran`, $v^2$=`jumped`），横轴（History）编号为 $j$（$h^1$=`dog`, $h^2$=`cat`），因此第 $i$ 行第 $j$ 列元素记为 $n_{ij} \approx v^i \cdot h^j$（如 $n_{11}$ 为 `dog ran`，$n_{22}$ 为 `cat jumped`，$n_{12} = v^1 \cdot h^2$ 为 `cat ran`，$n_{21} = v^2 \cdot h^1$ 为 `dog jumped`），与损失函数 $L = \sum_{(i,j)} (v^i \cdot h^j - n_{ij})^2$ 完全自洽。
4. **Shallow Fusion 起始符标注说明**：
   - 幻灯片 `slide_16` 中 LM 第一步输入标注为 `<EOS>`，这在许多 seq2seq / LM 实现（尤其是 Google 早期代码库）中是常见惯例——将 `<EOS>` 同时复用为句首起始符（等同于 `<BOS>` / `<SOS>`）。
