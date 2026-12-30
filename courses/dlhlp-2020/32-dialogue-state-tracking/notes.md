# 第 32 讲 Dialogue State Tracking (as Question Answering)

- 课程：李宏毅《[DLHLP 2020] Deep Learning for Human Language Processing》
- 讲者：Hung-yi Lee 李宏毅
- 视频：https://www.youtube.com/watch?v=tRDF_w700Uw
- 时长：42:51
- 本讲定位：这是本课程的最后一讲。老师说明，这一讲**不是回顾对话状态追踪的全部历史**，而是说明：**今天的 Dialogue State Tracking（DST）往往被看成一个 Question Answering（QA）问题**。

![课程标题页 Dialogue State Tracking as Question Answering](slides/slide_01.webp)

## 目录

1. 为什么讲 DST：任务导向对话中的位置，以及 DSTC 的名字由来
2. 为什么需要 DST：把冗长对话摘要成状态表
3. 状态的组成：key、value、domain、slot
4. DST 的形式化定义
5. 常用语料：MultiWOZ、WOZ、SGD、CrossWOZ
6. 挑战一：value 几乎无穷
7. 把 DST 看成 QA
8. 挑战二：新服务与零样本迁移
9. TRADE：可迁移的对话状态生成器
10. 用描述文本得到 slot / service 的 embedding
11. Slot Carryover Prediction
12. DSTQA：key 之间并不独立
13. SimpleTOD：直接用语言模型生成状态
14. 参考文献与全课回顾
15. 核心直觉与工程经验
16. 公式与数字核对 / 口播勘误

---

## 1. 为什么讲 DST

### 1.1 任务导向对话的模块化流程

在介绍各种 NLP 任务时，课程已经提过 **task-oriented dialogue（任务导向对话）**。它本质上也是：**输入目前对话已经说过的多个句子，机器给出一个回复**。

![任务导向对话的模块流程](slides/slide_02.webp)

一般会把任务导向对话拆成几个模块：

| 模块 | 作用 |
|---|---|
| **ASR** | 把用户语音变成文字，得到 User Input |
| **NLU** | 过去的 state tracker 里往往有一个 NLU，state tracker 根据 NLU 的输出决定 state |
| **State Tracker** | 根据目前对话已经说过的内容，以及 Dialogue History，产生现在的对话 **state** |
| **Policy** | 根据 state 决定 action |
| **NLG** | 把 action 转成人能看懂的文字，得到 System Output |
| **TTS** | 把系统文字合成为语音 |

图中用红框标出了 State Tracker 及其输出的 **state**。老师特别指出：今天 DST 的研究已经走向**拿掉 NLU，做 end-to-end，直接根据文字产生 state**。本讲要讲的，就是 state tracker 如何根据现在的对话内容产生对话状态。

从输入输出看，任务导向对话属于：**Input: several sequences, Output: a sequence**。

任务导向对话本身很广，每个模块都可以单独讲一堂课。本讲选择 DST，有两个理由。

### 1.2 DST 是任务导向对话的关键技术：DSTC 的故事

**Dialogue State Tracking** 常缩写为 **DST**。它有多关键，可以从一个比赛的名字看出来。

![DST 是任务导向对话的核心，DSTC 在 2017 年前指 Dialog State Tracking Challenge](slides/slide_03.webp)

- 有一个与对话有关、每年举办的比赛叫 **DSTC**。
- 现在 DSTC 是 **Dialog System Technology Challenge** 的缩写。幻灯片上的第九届写作 “The Ninth Dialog System Technology Challenge”。
- **2017 年以前，DSTC 是 Dialog State Tracking Challenge 的缩写。** 后来觉得只做 dialogue state tracking 太局限，才改成 Dialog System Technology。
- 由此可见 DST 在整个对话系统里扮演的重要角色。

另一个、也是更主要的理由是：**今天的 DST 被看作一个 QA 问题**。课程已经花了很多时间讲 QA，所以应当接着讲 DST。

老师还强调这门课的期待：不要只记住“语音有哪些任务、NLP 有哪些任务、每个任务用什么技术”，而要**融会贯通**。不同任务往往有共同的问题、共同的解法。知道哪些任务有相同的问题和相同的解法，才算真正了解这门学问。**把 DST 看成 QA，就是这种融会贯通的例子。**

---

## 2. 为什么需要 DST：状态是对话的摘要

### 2.1 一段很长的订房、订餐、叫车对话

先看为什么需要做 DST。下面是一则很长的对话。老师开玩笑说，如果拿给机器看，它可能会说“请在 20 个字之内给我”，因为不想看这么长的东西。

![一段跨旅馆、餐厅与计程车的长对话](slides/slide_04.webp)

对话原文如下（加粗处是幻灯片标出的关键信息）：

- User: I will be traveling to Cambridge and cannot wait to try the restaurants, but could you help me with finding a hotel?
- Agent: Would you prefer a guesthouse? The Acorn guest house is in the north and moderately priced. 4 starts with free internet and parking.
- User: I would prefer a **hotel type hotel**, it just needs to be in the **moderate price range** and does not need to have free parking, but **needs wifi**.
- Agent: Sure! I found **Ashley hotel**. It is located at 74 Chesterton road. Would that work for you?
- User: Yes, that sounds like a good place. I appreciate the information.
- Agent: You are welcome. Would you like a room, or perhaps I could help you with something else?
- User: Yes, can you tell me the star rating of that hotel?
- Agent: It has 2 stars.
- User: Thanks, I also need a restaurant in the **centre** that serves **European food**. It needs to be in the **same price range as hotel**.
- Agent: How about the **Galleria**?
- User: **Sounds good**. I would like to make a reservation for **Friday** at **17:15** for **4 people**.
- Agent: Okay I was able to make a reservation and your reference number is DWMSURSO.
- User: Could you also book me a taxi that **arrives at the restaurant by the time of my reservation**?
- Agent: Where will you be departing from?
- User: **From the hotel**. I would like to get a contact number for the taxi also, just in case something changes.
- Agent: I was able to book that taxi for you. ... contact number is 07236475648. That will be a yellow Honda. Can I assist you with anything else today?
- User: No, that will be all. Thank you, goodbye.

### 2.2 DST 把对话摘要成一张表

**DST 做的就是摘要。** 它把一段很冗长的对话写成类似报表的形式，做成表格，让人一目了然。

![DST 把长对话摘要成状态表](slides/slide_05.webp)

即使不看冗长对话，只看这张状态表，也能知道对话里发生了什么：

| key | value |
|---|---|
| hotel type | hotel |
| hotel price range | moderate |
| hotel internet | yes |
| hotel name | Ashley hotel |
| restaurant area | centre |
| restaurant food | European |
| restaurant price range | moderate |
| restaurant name | Galleria |
| restaurant book day | Friday |
| restaurant book time | 17:15 |
| restaurant book people | 4 |
| taxi departure | Ashley hotel |
| taxi destination | Galleria |
| taxi arrive by | 17:15 |

例如，已经知道顾客想订的 hotel name 是 Ashley hotel，想吃 European 的食物，想要中等价位的餐厅。这些信息都已经包含在 DST 的输出里。

因此：

- **state 就是对整个对话到目前为止的摘要。**
- **真正好的 state，可以让我们把对话内容丢掉，直接根据 state 做决策。**
- 对后端的 policy 来说，只要看 DST 给出的 state，就知道接下来该做什么。
- 如果有一个好的 dialogue state tracker，在比较简单的任务导向对话里，后面的 policy 甚至**不需要训练**，直接根据清楚的 state 写规则，也可能做出正确决策。

这再次说明 **DST 是很关键的技术**。

---

## 3. 状态的组成：key、value、domain、slot

### 3.1 状态是一组 key-value pair

![状态是一组 key-value，value 从预定义选项中选择](slides/slide_06.webp)

**Dialogue state 是一组 (key, value)。**

例如：

- key = **hotel price range**
- value = **moderate**

意思是：使用者要订的旅馆价位是中等。

关于 key 和 value，老师给出两条设计原则：

1. **Key: Defined before developing your system.** key 通常在设计对话系统时就已经预先定义好。开发之前就要决定：做 DST 时要追踪哪些 key，例如 hotel 的 price、type、internet、name 等。系统关注的就是这些事先设定好的 key。
2. **Value: choose from a set of predefined options.** value 的可选范围也常常事先设定好。机器要做的，是根据对话内容，从提供的选项里选出正确的一个。

以 price range 为例，选项可以是：

| 选项 | 含义 |
|---|---|
| moderate | 中等价位 |
| cheap | 便宜 |
| expensive | 昂贵 |
| don’t care | 顾客不在意价钱。老师举例：他太有钱了，不在意价钱多少 |
| null | 到目前为止，对话还没有提到 price range |

机器需要从这些设定好的选项中，选出一个正确选项来代表现在的对话内容。

不过，**有时 value 的可选范围非常大**。例如：

- **restaurant book people**：订餐厅的人数，可能所有正整数都要算进去。
- **计程车几点到**：所有可能的时间都要包含在 value 的选项里。

这会引出后面的“无穷 value”挑战。

### 3.2 为什么把 key 再拆成 domain 和 slot

![key 可以再分成 domain 与 slot](slides/slide_07.webp)

今天往往会把 key 再细分，分成表示 **domain** 的部分和表示 **slot** 的部分。

例如 **hotel price range**：

- **hotel** 是 domain
- **price range** 是 slot

为什么不能直接把 “hotel price range” 合起来当作一个 key？完全可以。之所以再拆，是因为**现在的对话系统 key 越来越多**：

- 早年整个对话可能只有五六个 key，不必特别分成 domain 和 slot。
- 现在比较复杂的对话系统，可能有**四五十个 key**。

**domain 和 slot 用来告诉我们：key 和 key 之间有什么关系。**

### 3.3 domain 与 slot 怎么区分

![相同 slot 往往有相同的 value 选项](slides/slide_08.webp)

老师说，这里**没有一个非常严谨的定义**，规定什么该算 domain、什么该算 slot。“你高兴怎么分就怎么分”，它只是一种说明 key 与 key 之间关系的方式。

但一般而言，**slot 和 value 的选项有关**：

> **如果两个 key 有相同的 slot 名字，它们通常有相同的 value 选项。**

例子：

- **hotel price range** 和 **restaurant price range** 是不同的 key。一个问要订的旅馆价格，一个问要订的餐厅价格。老师说，这像一个很好的旅行社，既帮你订旅馆，也帮你订餐厅。
- 但只要 slot 是 **price range**，可选 value 就是一样的：贵、中间、便宜、don’t care。
- 它们仍是不同的 key，所以用 **domain 名字** 表示：虽然都是 price range，但是不同东西的 price range。幻灯片在两者之间标了 **Same options**。

另一个方向：

- **hotel internet** 和 **hotel price range** 的 slot 名字不同，代表这两个 key 可选的 value 不一样。
- internet 可能是有或没有；如果分得细一点，还可能有快和慢。
- 但它们又有关系：都是 hotel 的某个部分。所以用 **domain name = hotel** 表示 hotel internet 与 hotel price range 之间的关系。

---

## 4. DST 的形式化定义

![DST 的形式化定义：给定对话句子，为每个 key 选出正确 value](slides/slide_09.webp)

介绍完什么是 dialogue state 之后，DST 这个问题可以写成：

**输入**是一大堆句子，也就是人与机器到目前为止的对话：

$$
S_1,\ U_1,\ S_2,\ U_2,\ \ldots,\ S_T,\ U_T
$$

其中：

- **$S$ 代表机器（agent）说的话**
- **$U$ 代表人（user）说的话**

老师假设由机器开场。例如客服系统里，人打电话进来，机器总会先说“喂”。于是机器说一句 $S_1$，人回一句 $U_1$，例如“我想定个旅馆”；机器再说 $S_2$，例如“好的，你想定什么样的旅馆”；人再回复。进行到第 $T$ 轮时，机器说了第 $T$ 句 $S_T$，使用者回复了第 $T$ 句 $U_T$。

**事先定义好一组 key。** 幻灯片写明：**Key $k$ include domain and slot**。这里只画了 3 个 key：$k_1, k_2, k_3$。比较好的系统可以到四五十个 key。

每个 key 有一组事先定义好的可选 value：

$$
k_1:\ \{v_1^1, v_2^1, \ldots, v_{n_1}^1\}
$$

$$
k_2:\ \{v_1^2, v_2^2, \ldots, v_{n_2}^2\}
$$

$$
k_3:\ \{v_1^3, v_2^3, \ldots, v_{n_3}^3\}
$$

**要做的事情：为每一个 key 选择一个正确的 value。** 幻灯片写的是：**Select the correct value for each key**。

根据什么选？**根据对话到目前为止讲过的内容。** 图中的例子是：

- $k_1$ 选它的第 2 个 value $v_2^1$
- $k_2$ 选它的第 1 个 value $v_1^2$
- $k_3$ 选它的最后一个 value $v_{n_3}^3$

所以 DST 可以概括为：

> **给定一段对话句子和一组预先定义的 key，为每个 key 从它的候选 value 中选出正确的 value。**

如果把每个 key 的候选 value 看成类别，这就是一个分类问题。但当候选 value 几乎无穷时，分类就不合适了，后面会改成 QA。

---

## 5. 常用语料

### 5.1 MultiWOZ 2.0

![MultiWOZ 2.0 的 domain、slot 与各领域对话数量](slides/slide_10.webp)

一个最知名的 DST 语料是 **MultiWOZ**。大家通常指的是 **MultiWOZ 2.0**（Budzianowski, et al., EMNLP’18）。其实也有 1.0，但通常说 MultiWOZ 指的是 2.0。

MultiWOZ 是 **multi-domain** 的。幻灯片注明：**There are 7 domains actually.** 表中只列了 5 个：Hotel、Train、Attraction、Restaurant、Taxi。老师记得另外两个是 **hospital** 和 **police**。因为这两个 domain 的资料比较少，很多人做实验时直接把它们拿掉。

各 domain 的 slots：

| Domain | Slots |
|---|---|
| Hotel | price, type, parking, stay, day, people, area, stars, internet, name |
| Train | destination, departure, day, arrive by, leave at, people |
| Attraction | area, name, type |
| Restaurant | food, price, area, name, time, day, people |
| Taxi | destination, departure, arrive by, leave by |

把 domain 和 slot 组合起来，就得到一大堆 key。

各 domain 的对话数量：

| 划分 | Hotel | Train | Attraction | Restaurant | Taxi |
|---|---:|---:|---:|---:|---:|
| Train | 3381 | 3103 | 2717 | 3813 | 1654 |
| Valid | 416 | 484 | 401 | 438 | 207 |
| Test | 394 | 494 | 395 | 437 | 195 |

### 5.2 WOZ 是什么

![绿野仙踪海报，用来解释 WOZ 的名字](slides/slide_11.webp)

**WOZ** 是 **Wizard of Oz** 的缩写。Wizard of Oz 就是童话《绿野仙踪》。

老师讲了这个故事：小女孩陶乐斯（Dorothy）漂流到欧兹国，想回家。好心的女巫告诉她，去城堡找欧兹国的巫师，巫师会告诉她答案。路上她遇到几个同伴：

- 稻草人觉得自己没有脑，想请巫师给一个脑。
- 铁皮人说自己没有心，想请巫师给一颗心。老师插话说，他应该去找达摩祖师，达摩祖师会告诉他心不可得，他就马上开悟。
- 狮子想要勇气。

他们到了城堡，见到巫师。巫师看起来很厉害，结果什么都不会。陶乐斯发现，王座后面有一个老头在操控，巫师只是投影。她把老头揪出来，故事结束。

![Wizard of Oz 方法：人在背后操作，使用者以为在和系统交互](slides/slide_12.webp)

在计算机科学里，**WOZ 指一种测试系统的方法，或一种收集资料的方法**。幻灯片写作：**One way of system test / data collection**，并把背后由人操作的系统称为 **Artificial AI (AAI)**。

**作为系统测试。** 老师举了一篇 80 年代的 IBM 论文。当时 IBM 想知道：如果做一个语音辨识系统，用语音作为电脑输入，人会不会喜欢、会不会用。但那时没有好的语音辨识系统。于是他们做一个假的语音辨识系统：

- 告诉使用者：你在测试一个语音辨识系统，对着机器讲话，内容会以文字显示在屏幕上。
- 其实没有真正的语音辨识。声音传给背后的人，由那个人打字，再显示到屏幕上。
- 使用者以为这是人工智能的语音辨识，实际上是人在操作，所以叫 Artificial AI。

为什么要这样“骗”使用者？因为要先测试：**如果真有这个系统，人到底会不会想用。** 搞不好人根本不想要语音辨识。还没有系统时，先用 WOZ 做市场调查：喜欢，再真正开发；不喜欢，反正也还没真正开发。

老师顺带说，现在很多 AI 公司也用类似手段。例如号称自动帮你写 app 的 AI，据说背后是印度工程师，不是真的 AI。

**作为资料收集。** MultiWOZ 这类语料就是用 WOZ 方法收集的：找两个工读生，一个扮演人，去跟“系统”订票；另一个扮演机器，假装自己是机器。两人对话，就能收集到人与机器对话的资料。

### 5.3 Schema-Guided Dialogue（SGD）

![SGD 与其他对话数据集的规模对比](slides/slide_13.webp)

另一个知名语料是 **Schema-Guided Dialogue（SGD）**（Rastogi, et al., AAAI’20）。它比 MultiWOZ 更新。

| Metric | DSTC2 | WOZ2.0 | FRAMES | M2M | MultiWOZ | SGD |
|---|---:|---:|---:|---:|---:|---:|
| No. of domains | 1 | 1 | 3 | 2 | 7 | **16** |
| No. of dialogues | 1,612 | 600 | 1,369 | 1,500 | 8,438 | **16,142** |
| Total no. of turns | 23,354 | 4,472 | 19,986 | 14,796 | 113,556 | **329,964** |
| Avg. turns per dialogue | 14.49 | 7.45 | 14.60 | 9.86 | 13.46 | **20.44** |
| Avg. tokens per turn | 8.54 | 11.24 | 12.60 | 8.24 | **13.13** | 9.75 |
| Total unique tokens | 986 | 2,142 | 12,043 | 1,008 | 23,689 | **30,352** |
| No. of slots | 8 | 4 | 61 | 13 | 24 | **214** |
| No. of slot values | 212 | 99 | 3,871 | 138 | 4,510 | **14,139** |

老师对比说：MultiWOZ 有 **7 个 domain、24 个 slot**；SGD 有 **16 个 domain、214 个 slot**。SGD 自豪的地方是 **slot 很多、对话很多**，是一个非常丰富的语料。

![SGD 的生成流程：simulator、template、human](slides/slide_14.webp)

SGD 的生成有一点 artificial，但也不完全是 artificial。流程分三步：

1. **simulator**：先用模拟器和一些规则，产生最基本的对话。这时还不是完整句子，而是一些 **action**。例如：
   - REQUEST(location)
   - REQUEST(cuisine)
   - INFORM(location="los angeles")
   - INFORM(date="2019-03-02")
   - INFORM(cuisine="greek")
   - OFFER(restaurant="Opa")
2. **template**：再用模板把这些 action 转成句子。例如 “Which city are you in? What kind of food?”，以及 “I want to eat in LA. I want to go there tomorrow. I want to eat greek food.”，还有 “Opa is a nice restaurant.”
3. **human**：第三步才找人，把这些句子改写成比较活泼、比较复杂的自然语言。例如 “Where are you located and what is your preferred food?”、“I am looking for a greek restaurant in LA for tomorrow.”、“How does Opa sound?”

前两步不需要人，写一些规则即可。第三步才需要人。

这种做法有人能接受，有人不能接受。不能接受的人会觉得：这是假的语料，对话是假的；人和人、人和机器之间的对话更复杂，很多情况是 simulator 模拟不到的。SGD 论文在 conclusion 里花了很多篇幅，试图说明这样做问题不大，希望大家接受。

### 5.4 CrossWOZ：中文跨领域语料

![CrossWOZ 与其他数据集的对比及中文对话例子](slides/slide_15.webp)

还有一个语料是 **CrossWOZ**（Zhu, et al., TACL’20）。它特别的地方是**中文**。多数这类语料是英文，要做中文系统不好弄。CrossWOZ 是中文的，可以用来训练中文的 dialogue state tracker。

| 项目 | DSTC2 | WOZ 2.0 | Frames | KVRET | M2M | MultiWOZ | Schema | CrossWOZ |
|---|---|---|---|---|---|---|---|---|
| 目标类型 | Single-domain goal | Single-domain goal | Single-domain goal | Single-domain goal | Multi-domain goal | Multi-domain goal | Multi-domain goal | Multi-domain goal |
| Language | EN | EN | EN | EN | EN | EN | EN | **CN** |
| Speakers | H2M | H2H | H2H | H2H | M2M | H2H | M2M | H2H |
| # Domains | 1 | 1 | 1 | 3 | 2 | 7 | 16 | **5** |
| # Dialogues | 1,612 | 600 | 1,369 | 2,425 | 1,500 | 8,438 | 16,142 | **5,012** |
| # Turns | 23,354 | 4,472 | 19,986 | 12,732 | 14,796 | 115,424 | 329,964 | **84,692** |
| Avg. domains | 1 | 1 | 1 | 1 | 1 | 1.80 | 1.84 | **3.24** |
| Avg. turns | 14.5 | 7.5 | 14.6 | 5.3 | 9.9 | 13.7 | 20.4 | **16.9** |
| # Slots |  |  |  |  |  |  |  | **72** |
| # Values |  |  |  |  |  |  |  | **7,871** |

CrossWOZ 的平均 domain 数是 **3.24**，高于 MultiWOZ 的 1.80 和 Schema 的 1.84，说明一段对话里跨的领域更多。

幻灯片上的中文例子：

- usr: 你好，可以帮我推荐一个评分是4.5分以上的景点吗？
- sys: 天安门城楼，簋街小吃和北京欢乐谷都是很不错的去处。
- usr: 我喜欢北京欢乐谷，你知道这个景点周边的酒店都是什么吗？
- sys: 那可多了，有A酒店，B酒店，C酒店。
- usr: 太好了，我正打算在景点附近找个酒店住宿呢，知道哪家评分是4分以上，提供叫醒服务的不？

对应英文大意分别是：推荐评分 4.5 以上的景点；天安门、簋街和北京欢乐谷不错；喜欢北京欢乐谷，周边有哪些酒店；有很多酒店；打算在景点附近住，哪家评分 4 分以上并提供叫醒服务。

---

## 6. 挑战一：value 几乎无穷

DST 有两个特别有挑战性的问题。第一个是：**可选的 value 可能非常多，甚至无穷无尽。**

![挑战：部分 slot 的 value 几乎无穷，答案可以是对话历史中的一段 span](slides/slide_16.webp)

例子：

- **离开时间**：时间很多。有的语料或系统确实会穷举所有时间，例如每 10 分钟当作一个可能的 value，要求从中选出合理的一个。时间也许还有办法穷举。
- **电话号码**：电话号码那么多，不可能把所有电话号码都穷举出来。

过去 value 不多时，可以把 DST 当作**分类问题**：从数个类别中选择一个正确的。但如果某个 slot 是 phone number，它的 value 也就是类别几乎无穷，就要换一种方法。

人们想到的办法是：**把 DST 看作 QA。**

---

## 7. 把 DST 看成 QA

课程讲 QA 时见过这样的结构：有一个 knowledge source，有一个问题，经过一系列 attention，找出 answer。答案可以有不同形态：一个词汇、knowledge source 里的一段，或自由形式的答案。

对应到 DST：

| QA | DST |
|---|---|
| Knowledge source / 文章 | **Dialogue History**：$S_1, U_1, S_2, U_2, \ldots, S_T, U_T$ |
| Question | **What is the [SLOT NAME]?** 例如 **What is the phone number?** |
| Answer | 该 slot 的 value，可以是对话历史中的一段 **span** |

也就是说：

1. 把 knowledge source 换成 dialogue。一段对话是系统与人的一系列句子，合起来就是 QA 模型要读的文章、要读的 context。
2. 问题是：现在想知道某一个 slot 的 value 是什么。把 QA 的 question 改成“这个 slot 应该有什么样的 value”。
3. 想知道 phone number 应该填什么，就把问题写成 **What is the phone number?**，期待 QA 模型回答出正确答案。

对 phone number 这种无法穷举的东西，answer module 可以从 dialogue history 里选出提到电话号码的那一段。系统问“你电话几号”，顾客念出一段号码，例如 123456789。答案模块把对应 phone number 的部分截取出来，就像抽取式 QA 从文章里截取一段 span，于是得到 phone number 的 value。

**把 DST 看成 QA，就有机会处理具有无穷多种可能 value 的问题。**

图中的模块关系是：

- Dialogue History 进入 **Module for Source**
- 问题 “What is the [SLOT NAME]?” 进入 **Module for Question**
- 两者之间做 **Attention**
- **Module for Answer** 输出 answer，并注明它可以是 **Span in dialogue history**

---

## 8. 挑战二：新服务

![挑战：新服务没有训练资料，但可以把问题从 train 的 destination 改成 taxi 的 destination](slides/slide_17.webp)

把 DST 当作 QA 还有一个好处：**加入新的 key、给系统加新的 service 时更简便。**

老师讲了一个情景。假设一家做对话的公司已经有订餐厅、订旅馆、订火车的系统，这些都有训练资料，可以训练出能追踪这些 key 的模型。老板突然说：接到紧急任务，明天之内要做一个可以订计程车的系统。客户明天就要。老板还说：你们不是有很多 AI 吗，不需要收集资料，AI 自己会学；订计程车和订火车、订飞机差不多，明天就做出来。

如果把 DST 表述成 QA，也许就有机会：

- 原来问火车的 destination 这个 key 时，问题是：**What is the destination of train?**
- 现在要加一个能订计程车的新服务，直接把输入的问题改成：**What is the destination of taxi?**

QA 模型如果够聪明、读得懂这些文字，会知道 destination 不管是订火车还是订计程车，都是差不多的东西，都是要找一个地名。这样也许就能很快加入新服务。老师开玩笑说，做成了，老板以后会对你更加予取予求。

幻灯片把 Hotel、Train、Attraction、Restaurant 标为 **Having training data**，把 Taxi 标为 **New service**。Taxi 的 slots 是 destination、departure、arrive by、leave by，其中 destination、departure 等在 Train 里出现过。

---

## 9. TRADE：可迁移的对话状态生成器

![TRADE 的结构：utterance encoder、slot gate 与 state generator](slides/slide_18.webp)

把 DST 看作 QA 或 reading comprehension 的模型里，老师认为最早、最知名的是 **TRADE**。名字也有巧思，是 **TRAnsferable Dialogue statE generator** 的缩写（Wu, et al., ACL’19）。

可以类比刚才的 QA：左边是输入的文章，右边可以看作问题。但 **TRADE 并不是输入一句完整的自然语言问题**。幻灯片注明：**Do not need a complete question.**

### 9.1 对话历史的编码

左边输入 dialogue history，也就是 utterances。图中的例子是：

- Bot: Which area are you looking for the hotel?
- User: There is one at east town called Ashley Hotel.

当时 BERT 还不流行，所以用 **bidirectional LSTM** 做编码。图中这一部分标为 **(a) Utterance Encoder**。

### 9.2 问题如何表示

TRADE 里的问题不是用自然语言表示，而是利用 key 分成 domain 和 slot 这一点：

- 每个 **domain** 是一个词汇，对应一个 embedding。这个 embedding 可以跟着整个模型一起训练，也可以用预训练 embedding，例如 GloVe。
- 每个 **slot** 也是一个词汇，对应一个 embedding。
- 把 **domain 的 embedding 和 slot 的 embedding 加起来**，当作问题，输入 state generator。

图中例子是 **Ex: hotel** 与 **Ex: name**，domain 集合写作 $j = \{1, \ldots, J\}$，并列出 Domains：Hotel, Train, Attraction, Restaurant, Taxi；Slots：Price, Area, Day, Departure, name, LeaveAt, food, etc.

### 9.3 生成答案：slot gate 与 pointer

State generator 是一个 RNN。它拿到问题 embedding 之后，决定如何产生答案，并对 dialogue history 的 embedding 做 attention。

做完 attention 后，要决定如何运用这些信息。图中有一个 **(c) Slot Gate $G_j$**，根据 context vector $c_{j0}$ 决定答案是什么形态。三个选项是：

| Slot gate | 含义 |
|---|---|
| **PTR** | pointer，要从对话里抽取一段当作答案 |
| **DON'T CARE** | 使用者不在乎 |
| **NONE** | 这段对话里还没有提到这个 key |

如果不是直接输出 don't care 或 none，模型还可以产生 word distribution，并产生一整个 word sequence，作为要填到这个 key 的 value。图中 **(b) State Generator** 把来自历史的分布 $P_j^{\text{history}}$ 与解码分布 $P_j^{\text{final}}$ 结合起来，示意为：

$$
(1 - p_j^{\text{gen}}) \times P_j^{\text{history}}
\qquad
p_j^{\text{gen}} \times P_j^{\text{vocab}}
$$

解码隐状态记为 $h_{j0}^{\text{dec}}$。例子里，问题对应 hotel 的 name，生成的 value 是 **Ashley**。

老师的口述对应关系是：PTR 表示从对话中抽取一段；don't care 表示使用者不在乎；none 表示目前还没提到这个 key。

### 9.4 slot embedding 的相似度

![TRADE 学到的 slot embedding 相似度热图](slides/slide_19.webp)

这张图来自 TRADE 论文，展示 slot embedding。图中有很多 slot name，颜色代表 slot 与 slot 之间的相似度。

每个 slot 都有一个模型学出来的 embedding。把这些 embedding 两两计算相似度，可以看意思相近的 slot 是否被模型自动给了比较相近的 embedding。

看起来确实有这样的倾向：

- **price range** 和 **stars** 的 embedding 比较接近。price range 指要订的餐厅或旅馆的价钱，有高、中、低等价位；stars 指旅馆等级，有一星到五星。所以它们是比较相近的 slot。
- **day** 和 **time** 的 embedding 也比较接近。

这说明模型通过这些 embedding，了解了一些每个 slot 的意思。图中 slot 包括 parking、internet、food、name、type、area、pricerange、stars、stay、people、day、time、destination、departure、arriveby、leaveat。

### 9.5 零样本实验

![TRADE 的 zero-shot 结果，Taxi 明显好于其他未见 domain](slides/slide_20.webp)

TRADE 做了一件很特别的事：**zero-shot learning**。

这里的 zero-shot 是指：一共有 **5 个 domain**，训练时只看得到其中 **4 个**，测试在**没有看过的 domain** 上。完全没看过的 domain 里，可能有全新的 slot name，机器可能很难正确做 DST。

但 **Taxi** 这个 domain 做得还可以，正确率有六十几 percent。

评估 DST 有两种方法，老师只做了简单说明：

- **Joint**：所有 key 的 value 都答对，才算对。
- **Slot**：看平均，部分 key 答对也计入。细节需要自己查文件。

| Domain | Trained Single Joint | Trained Single Slot | Zero-Shot Joint | Zero-Shot Slot |
|---|---:|---:|---:|---:|
| Hotel | 55.52 | 92.66 | 13.70 | 65.32 |
| Train | 77.71 | 95.30 | 22.37 | 49.31 |
| Attraction | 71.64 | 88.97 | 19.87 | 55.53 |
| Restaurant | 65.35 | 93.28 | 11.52 | 53.43 |
| Taxi | 76.13 | 89.53 | **60.58** | **73.92** |

Taxi 的 zero-shot joint accuracy 是 **60.58**，slot accuracy 是 **73.92**，明显高于其他四个 domain 的 zero-shot joint：Hotel 13.70、Train 22.37、Attraction 19.87、Restaurant 11.52。

为什么 Taxi 有机会？因为 Taxi 的 slot name 有 **destination、departure、arrive by、leave by**，这些 slot name 在 **Train** 里出现过。模型用其他 domain 的资料学习时，学会了怎么订火车票，怎么从对话中抽出使用者要搭的火车的目的地、出发地、出发时间、抵达时间。这等于也学会了怎么帮使用者订计程车，怎么抽出计程车的 destination、departure 等。

**把 DST formulate 成 QA，就有机会做到 zero-shot transfer。** 只看过其中四个 domain、从来没看过 Taxi，TRADE 仍能在 Taxi 上得到一定程度的正确答案。

---

## 10. 用描述文本得到 embedding

![用预训练模型编码 service 与 slot 的文字描述](slides/slide_21.webp)

如果 slot 或 domain 还有一段描述，就可以把这段描述丢进预训练模型，例如 **BERT**，产生 embedding。

前面讲 TRADE 时，是把每个 slot name、每个 domain name 直接变成一个 embedding。有些语料不只告诉你系统里有哪些 domain、哪些 slot。这里的 **service** 意思比较接近前面说的 domain。它还会用一句简短的话，描述这些 slot 或 service 有什么特质。

幻灯片例子来自 SGD（Rastogi, et al., AAAI’20）：

- service_name: **"Payment"**
- description: **"Digital wallet to make and request payments"**
- slot name: **"account_type"**，categorical: True，description: "Source of money to make payment"，possible_values: ["in-app balance", "debit card", "bank"]
- slot name: **"amount"**，categorical: False，description: "Amount of money to transfer or request"
- slot name: **"contact_name"**，categorical: False，description: **"Name of contact for transaction"**

可以把描述句子丢进 BERT 之类的 encoder，抽出 embedding，再把这个 embedding 交给 dialogue state tracker，让它根据 embedding 找出正确答案。

如果预训练模型能理解这段描述，zero-shot 就有机会做得更好：**机器从来没看过某个 slot，但这个 slot 有一段描述，说明它在做什么。通过好的预训练模型，也有机会为从来没看过的 slot 找出正确 value。**

---

## 11. Slot Carryover Prediction

![Slot Carryover Prediction：先判断是否同上](slides/slide_22.webp)

接下来老师很快带过几种变形。

做 DST 时，**每一次使用者讲完、轮到系统讲话之前，都要做一次 tracking**。tracking 的结果交给后面的模块，决定接下来要做什么。

会发现：**每一次 tracking 的结果，有很大一部分是重复的。**

例如，前一个 step 已经知道 area 是 east。接下来除非使用者改变主意，说要改订别的地方的旅馆，否则 area 还是 east。star 本来是四星，除非使用者改变主意，而这种几率没有那么高，所以同一段对话下一次 tracking 时，star 可能还是四星。

因此，每一次都把每一个 key 当作问题，丢给模型去产生答案，有点太劳师动众。

这个模型（Gao, et al., SIGDIAL’19，*Dialog State Tracking: A Neural Reading Comprehension Approach*）加入了 **carryover prediction**：

- 把问题丢进来后，有一个分类器决定 **是否同上**。
- 例如把 star 当作问题，问现在使用者要订的旅馆是几星。模型可以不直接回答“四星”，而是回答“同上”。
- 于是就知道：之前追踪出来是四星，现在也还是四星。
- **只有判断结果不是“同上”时，才动用整个 QA 模型**，决定应该是哪一个值，或者是 yes、no、don’t care，还是从文章里选一个 span。

图中结构从下到上是：

- Word Embedding Layer：$p_1, p_2, p_3, \ldots, p_L$
- Context Encoding Layer (RNN)
- Contextual Representation：$d_1, d_2, d_3, \ldots, d_L$
- Prediction Layer：
  - **Slot Span Prediction (Attention + Softmax)**，输出 Start 和 End
  - **Slot Type Prediction (Dense + Softmax)**，输出 (Yes, No, Dont Care, Span)

右侧红框是 **Slot Carryover Prediction (Dense + Sigmoid)**，输入包括 Question Vector $q_i$ 和 Dialog Embedding Vector，输出 **binary vector over M slots**。旁边的中文标注是 **“是否同上？”**。

对话例子：

- User: I need to book a hotel in the east that has 4 stars.
- 此时状态：area=east，stars=4（All other slots are NULL）
- Agent: I can help you with that. What is your price range?
- User: That doesn't matter if it has free wifi and parking.
- 此时状态：parking=yes，internet=yes，price=dontcare，**stars=4**，**area=east**

后一轮里，stars 和 area 没有被重新说出，但它们沿用上一轮的值。这正是 carryover 要捕捉的现象。

---

## 12. DSTQA：key 之间并不独立

![DSTQA：用动态知识图谱考虑 domain-slot 之间的关系](slides/slide_23.webp)

还有一个模型直接叫 **DSTQA**（Zhou, et al., NeurIPS Workshop’19），名字就表明它把 DST 当作 QA 来做。论文里很多模块前面已经看过，老师不再重复。

比较特别的地方是：**这些 domain 的 key 并不全部彼此无关。**

前面的模型是分别把每一个 key 当作问题，分别去问 QA 模型。但所有问题之间并不是完全没有关联。**一个问题的答案，也许会影响另一个问题的答案。**

幻灯片写的是：

> The (domain, slot) pairs are not independent. If a user booked a restaurant, then the destination of the taxi is likely to be that restaurant.

老师的例子是：一个人订了旅馆。agent 是全方位的，除了订旅馆还可以订计程车。如果订的旅馆是某家饭店，计程车的目的地也可能就是那家饭店。**不同 key 的 value 可能有关系。知道某一个 key 的 value，就可能知道另一个 key 的 value。**

因此 DSTQA 特别加了一个模块，考虑 key 与 key 之间的关系。图右下角是 **dynamically-evolving graph**，其中有：

- **(domain, slot) node**
- **value node**
- **message passing**
- **element-wise addition**
- **bilinear distance function**

左侧做 question type 与 span prediction，输出 not mentioned、don’t care、span，以及 span start and end probability distributions。中间是 dialogue context，包含 word embedding、char embedding、handcrafted features，经过 Bidirectional GRU 和 bidirectional attention。右侧做 question type 与 value prediction，输出 value probability distribution。老师说这个关系模块不细讲。

---

## 13. SimpleTOD：直接用语言模型生成状态

![SimpleTOD 把上下文、belief state、数据库结果、action 和回复串成一条序列](slides/slide_24.webp)

前面说可以把 DST 看作 QA。老师说，其实还可以做得更直接：**把整段序列丢进语言模型，让它直接生成。**

例如拿一个 **GPT-2**，把 dialogue 读进去，直接产生 DST 的结果，把状态当作一段文字输出来。

在 **SimpleTOD** 里（TOD 是 **task-oriented dialogue** 的缩写；Hosseini-Asl, et al., arXiv’20），做法更完整：

1. 产生 state 之后，根据 state 搜寻资料。
2. 根据这些资料决定 action。
3. 再把 action 转成 response。

这一切都通过 **fine-tune 一个 GPT-2** 完成。这个巨大的语言模型要知道：给了对话之后要产生 state；给了 state 之后会看到搜寻结果；看到搜寻结果后要产生 action；产生 action 之后再产生 response。

图中是一个 **causal language model**，由 GPT-2 fine-tune 而来。输入包括 dialogue context 中的 user input、system response，以及 **db search results**。生成的输出依次是 **belief state**、**actions**、**delexicalized response**。

各部分的序列格式：

| 部分 | 格式 |
|---|---|
| Context | [context] [user] user input [system] system response … [user] user input [endofcontext] |
| Belief State | [belief] domain slot_name value, domain slot_name value, … [endofbelief] |
| DB Search | [db] #_matches, booking_status [endofdb] |
| Action | [action] domain action_type slot_name, domain action_type slot_name, … [endofaction] |
| Response | [response] system delexicalized response [endofresponse] |

### 13.1 MultiWOZ 2.1 上的结果

![SimpleTOD 在 MultiWOZ 2.1 上的 joint accuracy 最高](slides/slide_25.webp)

神奇的地方是：在 **MultiWOZ 2.1** 的 DST 上，**SimpleTOD 的表现居然最好**。老师说这是很新的论文，大约一两个月前放在 arXiv 上。它的 accuracy 比刚才看到的 TRADE、DSTQA 等都更好。它是直接 end-to-end，没有想太多。

| Model | Decoder | Context Encoder | Extra Supervision | Joint Accuracy |
|---|---|---|---|---:|
| TRADE | Generative + Classifier | Bidirectional | - | 45.6 |
| DSTQA | Classifier | Bidirectional | knowledge graph | 51.17 |
| DST-Picklist | Classifier | Bidirectional | - | 53.3 |
| SST | Generative | Bidirectional | schema graph | 55.23 |
| SimpleTOD (ours) | Generative | Unidirectional | - | **55.72** |

表注：Table 2: Evaluation of Dialogue State Tracking (DST) on MultiWOZ 2.1 using joint accuracy metric.

可以看到：

- SimpleTOD 的 context encoder 是 **unidirectional**，其他列出的模型是 bidirectional。
- SimpleTOD **没有额外监督**，DSTQA 用了 knowledge graph，SST 用了 schema graph。
- SimpleTOD 的 joint accuracy **55.72**，高于 SST 的 55.23、DST-Picklist 的 53.3、DSTQA 的 51.17 和 TRADE 的 45.6。

### 13.2 一个生成例子

![SimpleTOD 根据长对话生成 belief state、action 与 response](slides/slide_26.webp)

老师说，模型读一段很长的对话，长到根本懒得看。然后它可以自己产生 state。

例子中的对话编号是 **Context ('MUL1015', turn 10)**。对话从用户寻找泳池，到推荐 the junction theatre，再到询问地址、订便宜且在市中心、有免费停车的 guesthouse，比较 alexander bed and breakfast 与 el shaddai，预订四人房间，再订 14:45 从 the junction 出发的计程车，最后用户表示不需要其他帮助并道别。

目标状态 Target 是：

> [belief] attraction area south, attraction name the junction, attraction type theatre, hotel area centre, hotel name alexander bed and breakfast, hotel parking yes, hotel pricerange cheap, hotel type guesthouse, taxi departure the junction, taxi destination alexander bed and breakfast, taxi leaveat 14:45 [endofbelief] [action] general bye none [endofaction] [response] it was no trouble at all ! i hope you have a fantastic trip and enjoy your stay ! [endofresponse]

SimpleTOD 的输出是：

> [belief] attraction area south, attraction name alexander bed and breakfast, attraction type theatre, hotel area centre, hotel name alexander bed and breakfast, hotel parking yes, hotel pricerange cheap, hotel type guest-house, taxi departure the junction, taxi destination alexander bed and breakfast, taxi leaveat 14:45 [endofbelief] [action] general bye none [endofaction] [response] thank you for using our service [endofresponse]

老师口述时提到：产生的 key 里，attraction 是 domain，area 是 slot；并读到 attraction area 的 value、attraction name、attraction type、hotel area 是 centre，以及某个时间是 2 点 45 分，也就是 **14:45**。状态就这样自动产生出来。**它并不把问题显式写成 QA，而是直接训练下去，用一个语言模型结束。**

对照 Target 与 SimpleTOD，可以看到大部分 slot 一致，但也有差别：Target 的 attraction name 是 **the junction**，SimpleTOD 写成了 **alexander bed and breakfast**；hotel type 分别是 guesthouse 与 guest-house；回复文字也不同。

---

## 14. 参考文献与全课回顾

老师看时间已经到了中午，说有事的同学可以先离开。本讲内容到此结束，接着是参考文献。他也说这应该是最后一次上课；还有没讲完的内容，之后再找时间录影补给大家。因为是最后一堂课，所以做一个简短回顾。

![本讲参考文献一](slides/slide_27.webp)

- Shuyang Gao, Abhishek Sethi, Sanchit Agarwal, Tagyoung Chung, Dilek Hakkani-Tur, *Dialog State Tracking: A Neural Reading Comprehension Approach*, SIGDIAL, 2019
- Ehsan Hosseini-Asl, Bryan McCann, Chien-Sheng Wu, Semih Yavuz, Richard Socher, *A Simple Language Model for Task-Oriented Dialogue*, arXiv, 2020
- Chien-Sheng Wu, Andrea Madotto, Ehsan Hosseini-Asl, Caiming Xiong, Richard Socher, Pascale Fung, *Transferable Multi-Domain State Generator for Task-Oriented Dialogue Systems*, ACL, 2019
- Li Zhou, Kevin Small, *Multi-domain Dialogue State Tracking as Dynamic Knowledge Graph Enhanced Question Answering*, NeurIPS Workshop, 2019
- Abhinav Rastogi, Xiaoxue Zang, Srinivas Sunkara, Raghav Gupta, Pranav Khaitan, *Towards Scalable Multi-domain Conversational Agents: The Schema-Guided Dialogue Dataset*, AAAI, 2020

![本讲参考文献二](slides/slide_28.webp)

- Qi Zhu, Kaili Huang, Zheng Zhang, Xiaoyan Zhu, Minlie Huang, *CrossWOZ: A Large-Scale Chinese Cross-Domain Task-Oriented Dialogue Dataset*, TACL, 2020
- Paweł Budzianowski, Tsung-Hsien Wen, Bo-Hsiang Tseng, Iñigo Casanueva, Stefan Ultes, Osman Ramadan, Milica Gašić, *MultiWOZ -- A Large-Scale Multi-Domain Wizard-of-Oz Dataset for Task-Oriented Dialogue Modelling*, EMNLP, 2018

### 14.1 六种模型

![全课回顾：文字与语音处理可以看成六种模型](slides/slide_29.webp)

第一堂课开场就说过：**不要把文字和语音处理想得太复杂。文字与语音处理，也就是人类语言处理，合起来就是 6 种模型。**

| 输入 | 输出 | 课程中的应用 |
|---|---|---|
| 语音 | 文字 | **语音辨识 ASR** |
| 语音 | 语音 | **voice conversion** 与 **source separation** |
| 语音 | 类别 | **speaker verification** |
| 文字 | 语音 | **TTS**；助教讲了 vocoder，说明怎样合成高品质的声音 |
| 文字 | 文字 | 无监督的文字转换，课程称为 text style transfer，但它不一定真的是 style，还可以有更多应用 |
| 文字 | 类别 | 用 **BERT**、它的相关模型或 **Multi-BERT** 编码输入文字 |

语音理论上也可以用类似的自监督方式处理，助教讲了 **Audio BERT**。

### 14.2 NLP 任务的输入输出分类

![自然语言处理问题按输入与输出分成的类别](slides/slide_30.webp)

自然语言处理的问题，按输入是一个序列还是多个序列、输出是什么类型，可以分成这些类别：

| 输出类型 | One Sequence | Multiple Sequences |
|---|---|---|
| One Class | Sentiment Classification, Stance Detection, Veracity Prediction, Intent Classification, Dialogue Policy | NLI, Search Engine, Relation Extraction |
| Class for each Token | POS tagging, Word segmentation, Extractive Summarization, Slotting Filling, NER |  |
| Copy from Input |  | Extractive QA |
| General Sequence | Abstractive Summarization, Translation, Grammar Correction, NLG | General QA, Chatbot, **State Tracker**, Task Oriented Dialogue |
| Other? | Parsing, Coreference Resolution |  |

有一些比较有趣的问题似乎不在这些类别里，例如 **parsing**、**coreference resolution**，课程已经特别拿出来讲过。关于产生 sequence，助教讲了当时最新的序列生成方向。课程也讲了 QA、可控的 chatbot，以及 DST。

老师最后感谢大家在已经放暑假时还来听课。

---

## 15. 核心直觉与工程经验

1. **状态是给决策用的摘要，不是对话的复述。** 好的 state 应当让 policy 不必再回头读完整历史。状态越完整、越稳定，后面的策略越简单，简单场景甚至可以手写规则。

2. **先定义 ontology，再训练 tracker。** key 在开发系统前就要定好；value 若能枚举，也预先给出选项。不要把 “用户没提到” 和 “用户不在乎” 混成一类：前者是 **null**，后者是 **don’t care**。

3. **domain 与 slot 的拆分是为了共享。** 相同 slot 往往共享 value 选项，也共享语义。这正是跨 domain 迁移的基础。拆分没有唯一标准，但要让“哪些 key 彼此相关”变得可见。

4. **候选值少时，DST 是分类；候选值几乎无穷时，DST 更像抽取式 QA。** 电话号码、具体时间、专有名称不适合做成固定类别。让模型从对话历史中指出一段 span，才能覆盖训练时没见过的 value。

5. **问题不一定要写成完整句子。** TRADE 用 domain embedding 与 slot embedding 相加来表示问题。关键不是问句的表面形式，而是让模型知道“现在要填的是哪一个 key”。

6. **答案形态要先判断。** 在抽取 span 之前，先判断 PTR / don’t care / none，可以避免模型在“没提到”或“不在乎”时硬从对话里抄一段文字。

7. **新服务优先复用已见过的 slot 语义。** Taxi 的 zero-shot 明显好于其他未见 domain，是因为 destination、departure、arrive by、leave by 在 Train 中出现过。设计新服务时，slot 命名若能与旧服务对齐，迁移会容易很多。

8. **只有名字不够时，用描述。** 如果 schema 提供了 service 或 slot 的文字描述，用 BERT 等预训练模型编码这段描述，比只使用一个孤立的名字更有机会处理未见过的 slot。

9. **相邻轮次的状态高度重复，不要每轮都从头回答所有问题。** Slot carryover 先判断“是否同上”。只有状态发生变化时，才重新做完整的 QA。这既符合对话的惯性，也减少不必要的预测。

10. **不要假设各个 key 独立。** 订了某家餐厅，计程车目的地很可能就是那家餐厅；订了某家旅馆，出发地也可能是那家旅馆。DSTQA 用动态图和 message passing 利用这种关系。工程上，跨 domain 的指代和共享实体是常见错误来源。

11. **也可以完全不设计 QA 头。** SimpleTOD 把 context、belief state、数据库结果、action、response 写成带特殊标记的一条序列，用 GPT-2 直接生成。在 MultiWOZ 2.1 上，这种简单的生成式做法 joint accuracy 达到 55.72，超过当时的 TRADE 和 DSTQA。统一的序列格式，本身就是一种很强的建模方式。

12. **评估要分清 joint 和 slot。** joint accuracy 要求一轮里所有 key 都对，所以数字会明显低于 slot accuracy。比较论文时，必须确认用的是哪一种指标、哪一个数据版本。本讲 TRADE 的 zero-shot 表同时给了 Joint 和 Slot，SimpleTOD 的比较表用的是 MultiWOZ 2.1 的 joint accuracy。

13. **数据怎么来的，决定它能代表什么。** WOZ 由人扮演系统来收集；SGD 先由 simulator 产生 action，再用 template 变成句子，最后由人改写。后者规模大、slot 多，但也有人质疑它和真实人机对话的差距。选语料时要看语言、domain 数、是否跨领域，以及收集方式。

14. **不同任务可以共用同一种解法。** 本讲的主线就是：QA 的“读文章、看问题、找答案”可以直接搬到 DST。课程最后也回到这一点：文字和语音任务表面上很多，底层模型类型和问题结构却常常相同。

---

## 16. 公式与数字核对 / 口播勘误

1. **对话轮次符号。** 幻灯片写明 $S$ 是 agent，$U$ 是 user。输入序列是 $S_1, U_1, S_2, U_2, \ldots, S_T, U_T$。

2. **候选 value 的下标。** 幻灯片写作 $k_1: \{v_1^1, v_2^1, \ldots, v_{n_1}^1\}$，上标表示属于哪一个 key，下标表示该 key 的第几个候选。图中圈出的选择是 $v_2^1$、$v_1^2$、$v_{n_3}^3$。

3. **MultiWOZ 的 domain 数。** 幻灯片写 “There are 7 domains actually.”，表中只列出 Hotel、Train、Attraction、Restaurant、Taxi 五个。老师口述另外两个记得是 hospital 和 police，并说因为资料少，很多人会拿掉。

4. **MultiWOZ 对话数。** 以幻灯片表格为准：Train 为 3381、3103、2717、3813、1654；Valid 为 416、484、401、438、207；Test 为 394、494、395、437、195。

5. **SGD 对比。** MultiWOZ 为 7 domains、24 slots；SGD 为 16 domains、214 slots。SGD 的 dialogues 为 16,142，turns 为 329,964，slot values 为 14,139。

6. **CrossWOZ。** 语言为 CN，5 domains，5,012 dialogues，84,692 turns，平均 3.24 个 domain，72 slots，7,871 values。

7. **TRADE zero-shot。** Taxi 的 Zero-Shot Joint 为 **60.58**，Zero-Shot Slot 为 **73.92**。老师说“六十几 percent”，与 joint 的 60.58 相符。其他 domain 的 Zero-Shot Joint 都在 11.52 到 22.37 之间。

8. **SimpleTOD。** 比较的是 **MultiWOZ 2.1** 的 **joint accuracy**。SimpleTOD 为 **55.72**，SST 55.23，DST-Picklist 53.3，DSTQA 51.17，TRADE 45.6。

9. **SimpleTOD 例子中的 attraction name。** 老师口述时把 attraction name 说成 the junction。幻灯片上的 Target 确实是 attraction name the junction，但 SimpleTOD 输出的是 attraction name alexander bed and breakfast。笔记按幻灯片区分了目标与模型输出。

10. **时间 14:45。** 老师口述“2 点 45 分”，对应状态里的 taxi leaveat 14:45。

11. **SUMBT 与 DS-DST。** 本讲实际讲授的模型是 TRADE、基于描述的 embedding、Slot Carryover Prediction、DSTQA 和 SimpleTOD。课堂上没有展开 SUMBT 或 DS-DST，因此笔记不把它们写成老师讲过的内容。

12. **Slot gate 的三个标签。** 以 TRADE 幻灯片为准，是 **PTR、DON'T CARE、NONE**。

13. **Carryover 的输出。** 幻灯片右侧写的是 binary vector over M slots，并用中文标注“是否同上？”。

14. **课程回顾的六种模型。** 按输入输出组合：语音到文字、语音到语音、语音到类别、文字到语音、文字到文字、文字到类别。NLP 分类表中，State Tracker 和 Task Oriented Dialogue 位于 Multiple Sequences、General Sequence 一格。
