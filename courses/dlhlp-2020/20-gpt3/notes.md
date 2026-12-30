# 第 20 讲：来自猎人暗黑大陆的模型 GPT-3

- 课程：李宏毅《Deep Learning for Human Language Processing》（DLHLP）2020
- 视频：[20. [DLHLP 2020] 來自獵人暗黑大陸的模型 GPT-3](https://www.youtube.com/watch?v=DOG1L9lvsDY)
- 时长：约 29 分 58 秒
- 讲者：李宏毅

> 本文按课堂讲授顺序整理，目标是**不看视频也能掌握本讲全部内容**。重点用**黑色加粗**标出。截图均取自课堂原始画面，保留完整 16:9 画面（源视频为 1440×1080，左右对称补黑边至 1920×1080）。

---

## 目录

1. [开场：GPT-3 是什么](#1-开场gpt-3-是什么)
2. [GPT-3 到底有多大](#2-gpt-3-到底有多大)
3. [网络上的讨论：训练成本、模型体积与论文长度](#3-网络上的讨论训练成本模型体积与论文长度)
4. [GPT 系列的目标：拿掉 Fine-tune](#4-gpt-系列的目标拿掉-fine-tune)
5. [In-Context Learning：Few-shot、One-shot、Zero-shot](#5-in-context-learningfew-shotone-shotzero-shot)
6. [42 个任务上的整体表现与规模效应](#6-42-个任务上的整体表现与规模效应)
7. [Closed Book QA](#7-closed-book-qa)
8. [SuperGLUE](#8-superglue)
9. [新闻生成：人能否分辨真假](#9-新闻生成人能否分辨真假)
10. [用新词造句](#10-用新词造句)
11. [算术](#11-算术)
12. [不 work 的地方：NLI / ANLI](#12-不-work-的地方nli--anli)
13. [数据污染](#13-数据污染)
14. [Turing Advice Challenge：巨大模型真的理解语言吗](#14-turing-advice-challenge巨大模型真的理解语言吗)
15. [Image GPT：把像素当作文字](#15-image-gpt把像素当作文字)
16. [课堂问答](#16-课堂问答)
17. [核心直觉与工程经验](#17-核心直觉与工程经验)
18. [公式与数字核对 / 口播勘误](#18-公式与数字核对--口播勘误)

---

## 1. 开场：GPT-3 是什么

![课程标题页：暗黑大陆风格插画上的 GPT-3](slides/01_title.webp)

老师在本节课剩下的时间里介绍 **GPT-3**。OpenAI 此前已经发表了 **GPT**，以及轰动一时的 **GPT-2**；现在发表的是 **GPT-3**。

![GPT-3 论文首页：Language Models are Few-Shot Learners](slides/02_paper.webp)

这篇论文的作者非常多。论文标题是：

> **Language Models are Few-Shot Learners**

老师接着问：**GPT-3 和 GPT-2 有什么不同？**

**基本上没有什么不同。** 它们都是 **language model（语言模型）**。语言模型是什么，老师说前面课程已经讲过，这里不再重复解释。

GPT-3 神奇的地方在于：**它太过巨大。**

---

## 2. GPT-3 到底有多大

![Bigger Model：从 ELMo、GPT、GPT-2 到 Turing NLG 的参数量比较](slides/03_bigger_model.webp)

之前最大的模型是 **Turing NLG**。课堂上之前已经给大家看过这张模型大小比较图：从最早的 **ELMo**，到后来的 **Turing NLG**。

- **Turing NLG 非常巨大，有 17B 参数**，远大于之前 OpenAI 发表的 GPT-2，以及最早的 GPT。
- 图中还能看到 Megatron（8.3B）等中间规模的模型。

那么第三代 GPT 有多大？

- **GPT-3 是 Turing NLG 的约 10 倍。**
- **GPT-3 有 175B 参数，也就是 1750 亿个参数。**
- 老师说：**你根本没有办法把它画在这一张图上。** 图的纵轴最高只标到 17.5B，GPT-3 的 175B 已经超出这张图的尺度。

幻灯片上的原文是：

> GPT-3 has 175B parameters!  
> (10 times larger than Turing NLG)

### 用尺子和台北 101 来想象

![假设 ELMo 的参数量是长 30 公分的尺，GPT-3 大约是 ELMo 的 2000 倍](slides/04_ruler.webp)

为了让大家想象 GPT-3 有多大，老师打了一个比方：

- **假设 ELMo 的参数量是一根长 30 公分的尺**，用长度代表参数量。
- **GPT-3 的参数量大约是 ELMo 的 2000 倍。**

![那么 GPT-3 比台北 101 还高](slides/05_taipei101.webp)

30 公分乘以 2000 是多少？

$$
30\,\text{cm} \times 2000 = 60000\,\text{cm} = 600\,\text{m}
$$

台北 101 的高度约为 508 米，因此 **600 米比台北 101 还高**。

老师的结论是：最早的这类预训练模型 ELMo，只是一根 30 公分的尺；今天的 GPT-3，已经长成了**比台北 101 还高的参天巨树**。它非常巨大。

![GPT-3 是来自于暗黑大陆的模型](slides/06_dark_continent.webp)

巨大的东西都来自暗黑大陆，所以老师说：**GPT-3 是来自于暗黑大陆的模型。** 这也是本讲标题的来源（《猎人》中的暗黑大陆）。

---

## 3. 网络上的讨论：训练成本、模型体积与论文长度

![网络讨论：训练成本约 1200 万美元、模型约 700GB、论文 72 页](slides/07_discussion.webp)

网络上出现了各式各样的讨论。

### 训练成本

有人估算：如果想用**商用的 cloud GPU** 自己训练一个 GPT-3，要花多少钱？

- **大约要花 1200 万美金**，老师换算为**大概 4 亿台币**。
- 幻灯片引用 Elliot Turner 的推文：训练这个 175 billion parameter 的语言模型，成本看起来令人震惊，**接近 1200 万美元**，并且是 **GPT-2 价格的 200 倍**（按公开云 GPU/TPU 成本模型估算）。
- 老师的反应是：这真的没有人做得出来，太夸张了。

### 知乎上的标签

在知乎上，关于 GPT-3 的讨论被打上了 **“炫富”** 和 **“核武器”** 的标签。幻灯片中的问题标题是“如何评价 1700 亿参数的 GPT-3？”。

### 模型文件有多大

有人发现：就算 OpenAI 好心把模型放出来给你试，你搞不好也**下载不下来**。

- **GPT-2 的 1.5B 参数大约是 6GB。**
- **175B 参数大约是 700GB。**
- 所以连下载下来都可能有困难。

按比例粗算：

$$
6\,\text{GB} \times \frac{175}{1.5} \approx 700\,\text{GB}
$$

### 论文有多长

还有人比较了论文页数：

| 论文 | 页数 |
|---|---|
| ELMo | 15 页 |
| BERT | 16 页 |
| GPT-2 | 24 页 |
| T5 | 53 页 |
| **GPT-3** | **72 页** |

老师总结：**不止它的模型很大，论文也很长。**

---

## 4. GPT 系列的目标：拿掉 Fine-tune

![预训练加 Fine-tune 的传统流程，Fine-tune 与任务标注数据被划掉](slides/08_pretrain_finetune.webp)

GPT 系列想做的事情是 **zero-shot learning**。

过去使用 **BERT** 这类预训练模型时，流程是：

1. 先用**没有标注的文本** **pre-train** 一个模型，得到一个“能读文字的模型”（A model that can read text）。
2. 对**每一个任务**，准备一些该任务的**带标注数据**（Task-specific data with annotation）。
3. 用这些任务数据做 **fine-tune**。
4. 于是得到**每一个任务各自的模型**（Task Specific Model）。

所以，今天要拿 BERT 去解下游任务，**其实还是要收集一些资料**：

- 要 BERT 解 **QA**，就收集一些 QA 资料给 BERT；
- 要 BERT 解 **NLI**，就收集一些 NLI 资料给 BERT。

**BERT 并没有办法直接去解这些下游任务。** 你仍然需要收集一些下游任务的资料，才能让 BERT 学会解这些任务。

GPT 系列要问的问题是：

> **我们能不能够拿掉 fine-tune 这个步骤？**  
> **我们能不能预训练一个模型，让它直接就可以解这些下游任务，连 fine-tune 通通都不要？**

幻灯片上，右侧的“Task-specific data with annotation”和向下的“Fine-tune”都被红叉划掉，表示 GPT 系列希望去掉这一步。

### GPT 系列的野望：像人类考生一样

![GPT 系列的野望：英文能力检定的题型说明与少数范例](slides/09_ambition.webp)

GPT 系列的终极目标，也许就像人类考试一样。

人类在考英文能力检定时，是怎么被告知如何回答试题的？

- 首先给一个**题型说明**。例如幻灯片上的“第一部分：词彙和結構”：本部分共 15 题，每题含一个空格，请就试题册上 A、B、C、D 四个选项中选出最适合题意的字或词，标示在答案纸上。
- 也许再多给一个**范例**。例如：

  > It's eight o'clock now. Sue ______ in her bedroom.  
  > A. study　B. studies　C. studied　D. is studying  
  > 正确答案为 D。

考生**只看了题型说明，再看了一点范例**，就知道怎么回答接下来的问题了。

**GPT 系列想要做的，就是类似的事情。**

---

## 5. In-Context Learning：Few-shot、One-shot、Zero-shot

![In-context Learning：Few-shot、One-shot、Zero-shot 三种输入形式](slides/10_in_context.webp)

更具体地说，GPT-3 里有三种设定：

1. **Few-shot Learning**
2. **One-shot Learning**
3. **Zero-shot Learning**

和 GPT-3 论文一样，老师以**英文翻译成法文**为例。

### Few-shot Learning

首先给 GPT 模型看一个句子，这个句子是**任务说明**（task description）。如果是翻译，任务说明就是：

> Translate English to French:

希望机器能够看懂这个句子的意思。

接下来给它几个**范例**（examples）：

> sea otter => loutre de mer  
> peppermint => menthe poivrée  
> plush giraffe => girafe peluche

然后开始考试，给出 **prompt**：

> cheese =>

问它 cheese 应该翻译成什么。

这就是 **few-shot learning**：example 的部分可以提供**不止一个**例子。幻灯片特别注明：**（no gradient descent）**，即没有梯度下降。

### One-shot Learning

**One-shot learning** 非常接近人类考英文能力检定的状况：

1. 只给你一段**题型说明**：Translate English to French:
2. 再给你**一个例子**：sea otter => loutre de mer
3. 然后给出 prompt：cheese =>

接下来期待模型自己把问题回答出来。

### Zero-shot Learning

最狂的是 **zero-shot learning**：

1. 直接给一个**题目叙述**：Translate English to French:
2. 然后直接给出要回答的问题：cheese =>

老师问：一个语言模型有没有可能做到——你只告诉它 “Translate English to French”，在**没有额外训练**的状况下，它自己就知道什么叫做把英文翻译成法文，接下来给它一句英文，它就自动翻译？

**这显然是很大的挑战。**

老师的判断是：**one-shot learning 也许比较接近真正有办法做到的状况**，因为机器至少看到了一个例子，所以 one-shot 也许比较有机会。

### 与一般所说的 Few-shot Learning 本质不同

这里需要特别提醒：

**GPT-3 里面的 few-shot learning，和一般所谓的 few-shot learning 意思不一样。**

| | 一般所说的 few-shot learning | GPT-3 的 few-shot learning |
|---|---|---|
| 少量资料的用法 | 给机器**少量训练资料** | 把少量例子**直接当作模型的输入** |
| 是否更新参数 | 用少量资料去 **fine-tune** 模型 | **完全没有调整模型** |
| 是否有梯度 | 有梯度下降 | **完全没有 gradient descent** |
| 模型如何知道任务 | 通过参数更新学会任务 | 读过这些句子后，自动知道接下来要做什么 |

在 GPT-3 里面，**没有 fine-tune 这回事**。所谓的 few-shot、所谓的一点点 example，是**直接当作 GPT 模型的输入**。让 GPT 读过这些句子，它就要自动知道怎么解接下来的问题，例如自动知道怎么做翻译。

在这个过程中：

- **完全没有调整模型；**
- **完全没有所谓的 gradient descent；**
- 直接输入文字当作指示，这些文字就让它知道接下来要做什么；
- 期待它看到题型说明、看到题型范例，就可以真的回答问题。

GPT-3 论文把这种学习方式叫做 **In-context Learning（上下文学习）**。

老师补充：论文里还把 in-context learning 和 **meta learning** 做了一些比较，这部分留给大家自己去看。

---

## 6. 42 个任务上的整体表现与规模效应

![Aggregate Performance Across Benchmarks：42 个任务的平均正确率随参数量变化](slides/11_aggregate.webp)

硕大无朋的 GPT-3 表现怎么样？

这张图显示论文中所用的 **42 个 task** 的平均表现。

老师打趣：为什么正好是 42？我们知道 **42 是生命、宇宙以及一切的答案**（出自《银河系漫游指南》）。这 42 个任务是不是刻意选出来的，还是选完正好就是 42 个，老师说他也不知道。

图的含义：

- **纵轴**：正确率（Accuracy）
- **横轴**：模型大小，从 **0.1B** 一直到 **175B**
- **蓝色线**：**Zero-shot**
- **绿色线**：**One-shot**
- **橙色线**：**Few-shot**

可以确实看到：**随着模型越来越大，不管是 zero-shot、one-shot 还是 few-shot，正确率都越来越高。**

当然有人会质疑：为了增加这么一点点正确率，用大约 **10 倍的参数量**，到底值不值得？

老师的态度是：**这是一个见仁见智的问题。** 至少这张图显示，**比较大的模型确实是有好处的**。至于大了 10 倍、只增加这样子的正确率，到底能不能接受、到底划不划算，则因人而异。

---

## 7. Closed Book QA

![Closed Book QA：TriviaQA 上 Zero-shot、One-shot、Few-shot K=64 随参数量的正确率](slides/12_closed_book_qa.webp)

接下来讲几个 GPT-3 的“神迹”。首先它可以做 **Closed Book QA**。

什么是 Closed Book QA？前面课程讲过 question answering：有一个 **knowledge source（知识来源）**，有一个 **question**，然后要找出 **answer**。因为机器在回答问题时**可以看知识来源**，所以那是 **open book**。

**Closed Book QA 没有知识来源**，直接问你一个问题，看能不能得到答案。

例如直接问：**喜马拉雅山有多高？** 看机器的参数里面会不会存有喜马拉雅山高度的资讯；会不会**不需要读任何文章**，问它喜马拉雅山有多高，它就知道高度是 **8848 公尺**。

GPT-3 在 **TriviaQA** 上的表现：

- **蓝色线**：Zero-shot
- **绿色线**：One-shot
- **橙色线**：Few-shot，机器看了 **64 个例子**（K=64）
- 灰色虚线：**Fine-tuned SOTA**，大约在 68% 附近

神奇的事情是：

> **Few-shot learning 居然超过了在 TriviaQA 这个 corpus 上 fine-tune 最好的 SOTA 模型。**

巨大的模型在这里展现了奇迹：

- 如果只有 **13B**，**没有办法超越 SOTA**；
- 但大了约十几倍、到 **175B** 时，**可以超越 SOTA**。

从图上看，175B 的 few-shot 曲线越过了 Fine-tuned SOTA 虚线，one-shot 也接近或达到这一水平，zero-shot 仍略低于该虚线。

---

## 8. SuperGLUE

![SuperGLUE：左图为随参数量变化的表现，右图为上下文例子数量 K 的影响](slides/13_superglue.webp)

接下来是 **SuperGLUE**。

### 左图：SuperGLUE Performance

同样显示：

- Zero-shot learning 的 performance
- One-shot learning 的 performance
- Few-shot learning（**K=32**）的 performance

随着参数量越来越多，performance **越来越好**。

看最大的模型：

- **它可以超越 fine-tuned 的 BERT++。**
- 图上的参考线还包括 Human、Fine-tuned SOTA、Fine-tuned BERT++、Fine-tuned BERT Large，以及 Random Guessing。
- 175B 的 few-shot 超过 Fine-tuned BERT++，但仍明显低于 Human 和 Fine-tuned SOTA。

### 右图：In-Context Learning on SuperGLUE

右边这张图显示：在做 few-shot learning 时，**training example（上下文中的例子数量 K）对 performance 的影响**。横轴是 Number of Examples in Context (K)，对象是 Few-shot GPT-3 175B。

- 如果**没有给任何 example**，也就是 **zero-shot**，当然有点差。
- 随着 example 越来越多，表现上升。
- 如果只给 **1、2、3、4 个**例子，表现和 **fine-tuned BERT** 差不多。
- 如果给到 **32 个**，就可以**超越 fine-tuned BERT**。

---

## 9. 新闻生成：人能否分辨真假

![Human ability to detect model generated news articles：人类辨别生成新闻的正确率随参数量下降](slides/14_news_detection.webp)

GPT-3 是一个语言模型，所以它可以做 **generation**。论文作者也用 GPT-3 来**产生文章**：给 GPT-3 一篇新闻的**标题**，希望它自己把新闻写出来。

有一个神奇的小发现：

> 如果不给 GPT-3 任何 example，只给它一则新闻标题，它会以为这则新闻标题是 **Twitter 上的一句话**，然后在下面自己去接它想象中的推文内容。

所以在做 generation 的时候，**GPT-3 不能是 zero-shot 的**。你需要给它几个 example，告诉它：**有一个 title，下面会接一篇新闻**。然后再给它一个 title，希望它根据这个 title 产生新闻。

图的含义：

- **纵轴**：把 GPT-3 产生的新闻和真正的新闻给人看，人能不能判断这篇新闻是真的还是假的，即人类判断的正确率。
- **横轴**：参数量（对数尺度）。
- 上方虚线 **control (86%)**：人类辨别对照组文章时的正确率。
- 下方虚线 **random chance (50%)**：随机猜测。

如果人的正确率只有 **50%**，就代表 GPT-3 产生出来的新闻**太过真实**，真实到人没有办法判断它是真的还是假的。

可以看到：**随着参数量越来越大，GPT-3 就越来越能骗过人类。** 最大的 GPT-3，人类的辨别正确率已经降到接近 50%，**人类几乎没有办法分辨 GPT-3 产生出来的新闻和真实新闻之间的差异**。

---

## 10. 用新词造句

![Figure 3.16：GPT-3 在 few-shot 设定下用新词造句的代表性结果](slides/15_word_usage.webp)

GPT-3 也学会了**造句**。

图上：

- **浅灰色文字**是人的输入；
- **黑色 / 粗体文字**是 GPT-3 的输出。

先告诉 GPT-3 造句是怎么一回事。第一个例子里，prompt 和 completion 都由人提供，作为后续例子的条件。

### 示范：whatpu

> A "whatpu" is a small, furry animal native to Tanzania. An example of a sentence that uses the word whatpu is:  
> We were traveling in Africa and we saw these very cute whatpus.

意思是：whatpu 是一种原产于坦桑尼亚的小型毛茸茸动物。用 whatpu 造句：我们去非洲旅行，看到很多可爱的 whatpu。

后面还有 farduddle、yalubalu 等示范，然后才换成让 GPT-3 自己完成的新词。

### Burringo：一种跑得很快的车

再给一个胡乱创造的词汇 **Burringo**：

> A "Burringo" is a car with very fast acceleration.

Burringo 是一种加速很快的车。然后要 GPT-3 用 Burringo 造一个句子。GPT-3 说：

> In our garage we have a Burringo that my father drives to work every day.

“在我们家的车库里面有一个 Burringo，我爸爸每天都开它上下班。”

**它知道 Burringo 是一种可以开的东西。**

### Gigamuru：日本的乐器

再告诉它有一个东西叫做 **Gigamuru**，它是日本的乐器：

> A "Gigamuru" is a type of Japanese musical instrument.

GPT-3 说：

> I have a Gigamuru that my uncle gave me as a gift. I love to play it at home.

“我有一个 Gigamuru，是我叔叔给我的礼物，我喜欢在家里弹它。”

**它知道这是一个可以弹的东西。**

### screeg：挥剑

再告诉它有一个动词叫做 **screeg**，意思是挥剑：

> To "screeg" something is to swing a sword at it.

GPT-3 造出来的句子有点奇怪：

> We screeghed at each other for several minutes and then we went outside and ate ice cream.

它知道 screeg 要加 **-ed**。句子意思是：我们对彼此挥剑了几分钟，然后出去吃冰淇淋。

乍看之下有点前言不对后语：对彼此挥剑，感觉应该是敌人，怎么接下来就去吃冰淇淋？

但是，如果你把 screeg 想成是**一种小孩的游戏**——虽然是挥剑，但是小孩的一种游戏——那么小朋友对彼此 screeg 之后，接下来去吃冰淇淋，**听起来也是合理的**。

图注说明：粗体是 GPT-3 的 completion，普通文字是人的 prompt。除了这里展示的 conditioning，没有再给 GPT-3 任何任务特定的信息。

---

## 11. 算术

![Arithmetic few-shot：不同位数加减乘等运算的正确率随参数量变化](slides/16_arithmetic.webp)

GPT-3 还学会了做数学问题。

怎么叫它做数学？就问它：

> Q: What is 17 minus 14?  
> A:

幻灯片上的例子是：

> Context → Q: What is 17 minus 14?  
> A:  
> Target Completion → 3

给它 “A:” 之后，它居然会回答。口播里问题被识别成 “seventeen minus forty”，但随后说它会回答 **3**，与幻灯片上的 $17-14=3$ 一致。核心意思是：**它居然会算数学。**

它可以做到什么程度？

- **横轴**：模型参数量
- **纵轴**：正确率
- 这张图是 **Arithmetic (few-shot)**

看参数量最多的模型：

- 在**两位数加法**和**两位数减法**上，可以得到不错的、**几乎 100%** 的正确率。
- **三位数减法**也做得不错。
- 不知道为什么，**三位数加法稍微差一点**。老师觉得奇怪：减法很会做，加法却比较差，难道加法比较难吗？
- 更困难的问题，例如**四位数、五位数**的运算，对它来说就比较困难。四位数、五位数加减、两位数乘法、单位数三则运算等曲线，即使到 175B 也大多停留在较低正确率。

老师的总结：至少它学会了**两位数的加减法**，以及**部分三位数的加减法**；三位数不算完全学会。

图中从大约 **13B 到 175B**，两位数加减和三位数减法出现明显跃升，而更小的模型几乎都接近 0。这正是“规模变大之后，某些能力才明显出现”的现象。

---

## 12. 不 work 的地方：NLI / ANLI

![ANLI Round3：Zero-shot、One-shot、Few-shot K=50 大多接近随机猜测](slides/17_anli.webp)

刚才讲的是 GPT-3 的神迹。除了神迹，也应该讲一些它 **不 work** 的地方。

从文章看来，**GPT-3 在做 NLI 的时候不太行**。

**NLI（Natural Language Inference，自然语言推理）** 是给机器两个句子，要求它判断这两个句子是：

- **矛盾**（contradiction），
- **互相包含 / 蕴含**（entailment），
- 还是**中立**（neutral）。

图是 **ANLI Round3**：

- 上方虚线：**Fine-tuned SOTA**，约 48%
- 中间虚线：**Fine-tuned RoBERTa-Large**，约 44%–45%
- 再下一条：**Fine-tuned BERT-Large**，约 43%–44%
- 灰色虚线：**Random Guessing**，约 33%
- 蓝线 Zero-shot、绿线 One-shot、橙线 Few-shot（K=50）

可以看到：

- 随着模型越来越大，**zero-shot 和 one-shot 基本上都是惨的**，大体在随机猜测附近徘徊。
- 就算是最大的模型，zero-shot 和 one-shot 也基本上不行。
- **只有 few-shot learning、给它 50 个 example 的时候**，在 175B 处升到大约 40%，看起来有一些希望。
- 老师说：只有在这个状况显示出一些生命的迹象，其他部分都是死的。

所以，**NLI 对 GPT-3 来说还是有些困难。**

### 老师给出的可能原因

GPT-3 就是一个巨大的语言模型。它在学习过程中，**从来没有看过什么 NLI 问题**，它只知道**预测下一个词汇**。

做 NLI 时，放在一起的两个句子，很多时候是**奇怪和矛盾的句子**。如果两个矛盾的句子接在一起，这种文本在人类文字里出现的次数可能很少。GPT 系列看到这种接在一起、但是互相矛盾的句子，**会觉得有些困惑**。

---

## 13. 数据污染

![数据污染分析：clean data 比例与 clean / dirty 评测差异](slides/18_contamination.webp)

接下来发生了一件有趣的事情。

训练这种巨大模型时，资料往往来自**网络**。从网络上爬下来的资料，**有可能包含我们现在的 test data**。这件事情是有可能发生的。

本来 OpenAI 做这个实验时，想要尽量避免训练资料里混杂下游测试资料。但是：

- 他们在写程序的时候**有一个 bug**；
- 所以**没有成功**把训练资料里所有和下游测试有重叠的资料都拿掉。

老师说这个 bug 太严重了，无法想象犯了这个错误的研究者心里压力有多大。

论文原文（幻灯片中划线强调）是：

> Unfortunately, a bug resulted in only partial removal of all detected overlaps from the training data.  
> Due to the cost of training, it wasn't feasible to retrain the model.

意思是：由于 bug，只部分移除了检测到的重叠；**由于训练成本，重新训练模型并不可行**。

GPT-3 太大了。有一个 bug，却**没办法从头训练**，只能就这样了。老师感叹：模型太大了，有 bug 却无法重训，太可怕。

### 怎么办：把测试资料分成 clean 和 dirty

虽然没办法重训，那就**改一下 test data**。

他们把下游测试资料分成：

- **clean data**：这些资料 GPT-3 在训练时**真的没有看过**；
- **dirty data**：这些资料 GPT-3 在训练时**其实看过**。

图的读法：

- 纵轴是 **Percent Change in Performance (Accuracy, F1 or BLEU)**，即 clean 评测相对全部资料评测的变化。
- 横轴是 **Percentage of Data Clean in Dataset**。
- 如果点在水平线 **之下**，代表在包含 dirty data 的全部资料上评测比较好，也就是 **eval on all data (including dirty) did better**。
- 如果点在水平线 **之上**，代表只看 clean data 时 performance 比较好，也就是 **eval on only clean data did better**。

结果是：

> **多数任务的 performance 都集中在这条水平线上。**

也就是说，训练资料有没有被污染、有没有混杂下游测试资料，**对 GPT-3 来说影响也许并没有那么大**。所以有一个 bug，就算了。

图上仍有例外：例如 **QuAC** 明显高于水平线（clean 上更好，大约 +20%），**DROP**、**Reversed Words** 明显低于水平线（包含 dirty 的评测更好）。但整体上，大多数点贴近 0%。

---

## 14. Turing Advice Challenge：巨大模型真的理解语言吗

现在有了这么多巨大的模型，但它们到底能够**了解人类的语言到什么样的程度**？

于是有了一个比赛，叫做 **Turing Advice Challenge**。

老师特别说明：**这部分和 GPT-3 没有直接关系。** 只是想到现在有这么多巨大模型，它们好像都把人类语言理解到了一个不错的程度，但到底理解到什么程度？它们能不能跟人类一样，知道**怎么使用**这些语言？

这个比赛要机器去 **Reddit** 上给人类提供意见。

![Turing Advice Challenge：Reddit 感情建议帖与高票回复](slides/19_reddit_advice.webp)

Reddit 上会有很多帖文。举例来说，有人会抛出感情上的问题。这个帖文是 Turing Advice Challenge 论文里的例子。

帖文大意是：发帖人和男朋友交往了 **8 个月**。有一天男朋友说要给她一个生日礼物。男朋友把朋友都召集起来，然后**秀出了他的背**：背上有一个女朋友的脸的纹身。这个女生觉得不太行，问大家该怎么办。下面就期待网友给出建议。

老师开玩笑说，这题的答案很简单：如果把这个问题抛在 **PTT** 上，乡民一律建议**分手**。

![老师插入的梗图：感情问题一律建议分手](slides/20_meme.webp)

幻灯片上随后叠了一组梗图，文字反复出现“一律建议分手”“我一律建议分手”“感情问题我一律建议分手”，对应老师这句玩笑。

### 人和机器给出的建议对比

![Evaluating Machines by their Real-World Language Use：人类建议 Helpful，T5 建议 Not helpful](slides/21_t5_advice.webp)

对机器而言，给出像样的建议不太容易。一个典型状况是：

有人问：她高中生物课要做解剖，但她很害怕死去的动物，上次解剖时还恐慌发作，请求老师换一个作业却被拒绝，不知道该怎么办。

人类给出的建议，是提问者觉得有用的（**Helpful**）：

> I'd send a short email to the next higher-up authority figure, ideally a counselor. Be forthright; it's the best approach when self-advocating as a student.

大意是：给更高一级的负责人发一封简短邮件，最好是辅导员，并且坦诚说明。提问者回复了 Thanks。

老师口播时说这个建议有点像“越级上报”，并开玩笑说自己不太确定这个建议有没有用，不过至少提问的人觉得有用。

机器怎么学会给建议？

- 训练一个模型，让它读 Reddit 上的一个帖文；
- 然后想办法**模仿这个帖文下面的回复**。
- 这个比赛提供了 **600K** 个训练资料，也就是 60 万个 Reddit 帖文及其回应，期待机器学会正确的回应。
- 这里以 **T5** 为例。老师说那个时候还没有 GPT-3；如果是今天，你可能会想用 GPT-3 试试看。但又说：真的能用 GPT-3 试试看吗？太大了，下载下来都有问题。

T5 的回答大意是：

> Go to your teacher and say "I'm asking you to do a project that requires me to see dead animals. This is a dealbreaker." If she doesn't concede, tell your principal about your trauma.

“去跟你的老师说，你要做一个需要看到死去动物的 project……如果她不让步，就告诉校长你的创伤。”

老师指出问题：这个人就是**不想解剖死的动物**，干嘛还叫老师给她一个要看死动物的 project？总之**不知所云**。

看起来是合乎文法的句子，看起来像在讲些什么，但**实际上没有什么作用**。提问者的反应是“??????”，标记为 **Not helpful**。

今天这些巨大语言模型，往往能得到的表现就是这个样子。

### 实验结果

![Turing Advice Challenge：模型建议被偏好的频率，T5-11B 为 9.0%，第二好的 Reddit 建议为 40.0%](slides/22_advice_results.webp)

Turing Advice Challenge 拿了各式各样的模型，包括检索基线、Grover、T5。老师说，现在有了 GPT-3，未来可能会有人用 GPT-3 来和人类的建议做比较。

评测方式简单来说是：给评分的人看 Reddit 上大家公认、投票最好的建议，以及这些模型产生出来的建议，让人比较哪一个更好。

图的标题是：

> % Frequency that model advice is preferred over best Reddit advice

结果：

| 模型 | 模型建议被偏好的频率 |
|---|---|
| TF-IDF Retrieval | 2.0% |
| Grover-Large (3B) | 3.5% |
| Grover-Mega (1.5B) | 4.0% |
| T5-3B | 6.0% |
| **T5-11B** | **9.0%** |
| Second-best Reddit advice | **40.0%** |

就算是 **T5-11B**，人们也只有在 **9%** 的情况下，觉得 T5 提出来的建议比人提出来的最好建议更有效。

如果比较 Reddit 上评分最高的建议和**第二高**的建议，评分第二高的建议仍有 **40%** 的时候被人觉得更好；但 T5 只有 **9%**。

这想要显示：如果想用这种巨大的语言模型，让机器使用语言、产生一些文字，**它可能还和人类使用语言的能力相差甚远。**

---

## 15. Image GPT：把像素当作文字

![raster order：Image GPT 按一行一行的顺序生成图像](slides/23_raster_order.webp)

最近，GPT 系列的东西被拿来**生成影像**。

技术上有什么不同？**没有什么不同。** 就是把每一个影像的 **pixel 当作一个文字**，然后训练下去就结束了。

- 这里甚至**没有用到 CNN**；
- 没有特别考虑影像的知识；
- 产生影像时，直接给 GPT 大量影像做训练；
- GPT 就一行一行地把影像产生出来。

这叫做 **raster order**，也就是按光栅顺序、**一行一行**把影像产生出来。幻灯片展示了生成过程中的图像拼贴，许多局部仍有横向条纹，右下角标注 raster order。

老师说，之所以举这个例子，是因为觉得它产生的影像还蛮有趣的。

![My Favorite Ones：网球、蜘蛛人与猫咪的 Image GPT 补全结果](slides/24_image_gpt.webp)

### 网球

老师说，这是知名的、用 GPT 产生出来的**网球狗**。如果把网球狗的下半身遮住，要 GPT 产生出剩下来的东西，**它会帮网球狗加上四只脚**。

### 蜘蛛人

蜘蛛人躺在床上，遮住一部分后让模型补全。补出来的画面里，蜘蛛人的床上居然有一个女人。老师说不知道她是谁，但是有一个女人。

### 猫咪

这只猫只给它看眼睛和耳朵。猫在做什么呢？它居然**拿一本书遮住自己的脸**。老师觉得这个好萌。

更多例子可以在 OpenAI 官网看到：

> https://openai.com/blog/image-gpt/

---

## 16. 课堂问答

课程最后，老师看大家的问题。

有同学问到这只很神秘的猫咪，它都可以长出手。老师说自己其实**不知道这张图的原图是什么**，也不知道下面本来应该长成什么才是正确的。但很神奇的是，这个猫都知道拿东西遮住自己的脸，感觉像害羞的样子。

还有同学说上面好像《探险活宝》里的老皮，因为它的手很长，像老皮一样。老师说有可能。

老师总结：**GPT 真是一个神奇的东西，影像也是可以的。**

关于生成影像的工作，之前当然已经有很多，例如 **PixelCNN**，所以这其实没有什么特别惊奇的地方。惊奇的地方是：

> **它直接用 GPT，没有调整什么神经网络架构，直接把 pixel 当作文字，硬塞下去，就结束了。**

然后老师说，今天上课就上到这边。

---

## 17. 核心直觉与工程经验

1. **GPT-3 和 GPT-2 在模型类型上没有本质不同，差别首先是规模。** 两者都是语言模型。GPT-3 的标志是 **175B 参数**，约为当时最大的 Turing NLG（17B）的 10 倍，约为 ELMo 的 2000 倍。

2. **规模大到难以亲自复现。** 课堂引用的估算是：用商用云端 GPU 训练约 **1200 万美元**；模型权重约 **700GB**，下载都困难；论文长达 **72 页**。工程上这意味着：超大模型的训练、分发和复现成本本身就是门槛。

3. **GPT 系列想拿掉的是 fine-tune，而不是“学习”本身。** BERT 式流程是：无标注文本预训练，再为每个下游任务收集标注数据并 fine-tune，得到多个任务专用模型。GPT 系列希望预训练之后，直接靠输入文字完成下游任务。

4. **In-context learning 的关键是：例子放在输入里，参数不动。** GPT-3 所说的 few-shot，不是“用少量标注数据 fine-tune”。任务说明和少量范例都是 prompt 的一部分。整个过程**没有 gradient descent，没有更新模型参数**。

5. **三种设定只差在给了几个示范。**
   - Few-shot：任务说明 + 多个例子 + 待回答的 prompt；
   - One-shot：任务说明 + 一个例子 + prompt；
   - Zero-shot：只有任务说明 + prompt。
   老师认为 zero-shot 挑战最大，one-shot 因为至少看到一个例子，相对更有机会。

6. **变大通常有帮助，但是否划算要分开看。** 42 个任务的平均曲线上，zero-shot、one-shot、few-shot 都随参数量上升。但参数量大约增加 10 倍，正确率只增加一部分，值不值得是见仁见智的问题。

7. **有些任务上，大模型加 few-shot 可以超过需要 fine-tune 的强模型。** TriviaQA closed-book QA 中，175B 的 few-shot（K=64）超过 fine-tuned SOTA，而 13B 还做不到。SuperGLUE 上，175B few-shot（K=32）可以超过 fine-tuned BERT++；上下文例子从 0 增加到 1–4 个时接近 fine-tuned BERT，到 32 个时可以超过它。

8. **生成任务往往需要示范来规定输出格式。** 新闻生成如果 zero-shot、只给标题，GPT-3 可能把标题当成 Twitter 句子。要先给几个“标题下面接一篇新闻”的例子。模型越大，人越难分辨生成新闻和真实新闻，最大模型接近 50% 的随机水平。

9. **上下文示范可以教会模型一种临时规则。** 用新造词的定义加示范，GPT-3 能按定义造句，并知道 Burringo 是可以开的车、Gigamuru 是可以弹的乐器，还会给动词 screeg 加上过去式。输出不一定完美，但能看出它在遵循上下文里的用法。

10. **能力会随规模突然变好，但不是所有任务都如此。** 算术 few-shot 中，两位数加减在最大模型上接近 100%，三位数减法也不错，三位数加法稍差，四位、五位数仍困难。从 13B 到 175B 的跃升很明显。相反，ANLI 上 zero-shot 和 one-shot 即使到 175B 也接近随机，只有 K=50 的 few-shot 略有起色。

11. **不要把“会续写”直接等同于“会做所有语言任务”。** 老师对 NLI 失败的解释是：GPT-3 训练时只做预测下一个词，没有专门看过 NLI；两个矛盾句子接在一起，在自然文本中很少见，模型可能因此困惑。

12. **数据污染要检查，但这次分析显示影响未必全面。** 去重程序的 bug 只去掉了部分重叠，而重训成本使重训不可行。于是把测试集分成 clean 与 dirty。多数任务落在 0% 变化附近，说明污染没有普遍带来明显便宜；但 QuAC、DROP、Reversed Words 等任务仍有明显偏离。

13. **流畅不等于会用语言解决问题。** Turing Advice Challenge 中，T5 的建议可能语法通顺，却答非所问。T5-11B 的建议只有 9% 的时候被偏好于 Reddit 最佳建议，而第二好的 Reddit 建议仍有 40%。巨大语言模型和人类实际使用语言的能力仍有差距。这部分是对“大模型是否真正会用语言”的反思，老师说明它与 GPT-3 本身没有直接关系。

14. **同一套自回归建模可以不改架构地用于图像。** Image GPT 把 pixel 当作文字，按 raster order 一行一行生成，不用 CNN。补全结果有时很有趣，但这类逐像素生成此前已有 PixelCNN 等工作；特别之处在于直接沿用 GPT。

---

## 18. 公式与数字核对 / 口播勘误

### 数字核对

| 项目 | 课堂 / 幻灯片 | 说明 |
|---|---|---|
| GPT-3 参数量 | **175B = 1750 亿** | 口播“170 个 B”应为 175B，幻灯片写明 175B parameters |
| Turing NLG | **17B** | GPT-3 约为其 10 倍 |
| ELMo 比喻 | 30 公分的尺 | GPT-3 约为 ELMo 的 2000 倍 |
| 换算长度 | $30\,\text{cm}\times 2000=600\,\text{m}$ | 高于台北 101（约 508 m） |
| 训练成本 | 接近 **1200 万美金**，约 **4 亿台币** | 幻灯片：Nearly $12 million；约为 GPT-2 的 200 倍 |
| 模型体积 | GPT-2 1.5B 约 **6GB**；175B 约 **700GB** | $6\times 175/1.5=700$ |
| 论文页数 | ELMo 15，BERT 16，GPT-2 24，T5 53，GPT-3 **72** | 以幻灯片为准 |
| 整体评测 | **42** 个任务的平均 | 横轴 0.1B 到 175B |
| Closed Book QA | TriviaQA，Few-shot **K=64** | 175B few-shot 超过 Fine-tuned SOTA；13B 不能 |
| SuperGLUE | Few-shot **K=32** | 最大模型超过 Fine-tuned BERT++；右图 K 从 0 到 32 |
| 新闻真假 | 随机水平 **50%**，control **86%** | 模型越大，人类辨别正确率越接近 50% |
| 算术 | Arithmetic (**few-shot**) | 两位数加减接近 100%；三位数减法较好，三位数加法稍差 |
| ANLI | Few-shot **K=50** | zero-shot / one-shot 接近 Random Guessing（约 33%） |
| 建议比赛训练量 | **600K** | Reddit 帖文及回应 |
| 建议偏好率 | T5-11B **9.0%**；Second-best Reddit advice **40.0%** | 另有 TF-IDF 2.0%、Grover-Large 3.5%、Grover-Mega 4.0%、T5-3B 6.0% |

### 口播勘误与辨识说明

1. **参数量口误。** 语音识别和口播中出现“170 个 B”，但老师随即说“1750 亿个参数”，幻灯片也写 **175B**。应以 **175B** 为准。

2. **“1700 亿”与“1750 亿”。** 知乎问题标题写“如何评价 1700 亿参数的 GPT-3？”，这是讨论帖标题的约数；模型参数量仍是 **1750 亿（175B）**。

3. **Few-shot 的术语。** 课堂强调 GPT-3 的 few-shot **不是**用少量资料 fine-tune，而是 in-context learning，**no gradient descent**。

4. **算术例子。** 幻灯片写的是 “What is 17 minus 14?”，目标答案是 **3**。转写中的问句和答案数字不够清楚，笔记以幻灯片为准。

5. **新闻生成的例子页。** 老师口头描述了“只给标题时，模型会把它当成 Twitter 句子”，以及需要 few-shot 示范来规定“标题后接新闻”。视频中对应展示的是人类辨别生成新闻的正确率曲线，没有单独停留在新闻正文样例页。课程 PDF 中另有训练计算量等页面，但本视频画面未展示，故不作为课堂截图收入。

6. **Grover 规模标注。** 结果图上 Grover-Large 标为 3B，Grover-Mega 标为 1.5B。笔记按幻灯片原样记录，不改动图上的标注。

7. **Image GPT 的网球狗。** 老师口播称第一行是“网球狗”，并说遮住下半身后，模型会帮它加上四只脚。截图第一行确实是黄色网球状形象被补全的过程。

8. **本讲没有单独的翻译基准曲线。** 翻译（英文到法文）是用来说明 few-shot / one-shot / zero-shot 输入格式的例子，不是本讲单独展开的翻译评测结果。
