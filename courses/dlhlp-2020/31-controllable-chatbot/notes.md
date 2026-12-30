# 李宏毅 DLHLP 2020 第 31 讲：Chatbot — Controllable Response Generation

- 课程：Deep Learning for Human Language Processing（DLHLP 2020）
- 讲者：Hung-yi Lee 李宏毅
- 视频：https://www.youtube.com/watch?v=mk6v2raVGfk
- 时长：59:49
- 讲义：http://speech.ee.ntu.edu.tw/~tlkagk/courses/DLHLP20/Chatbot%20(v6).pdf

本讲只讨论聊天机器人里的一个主题：**Controllable Response Generation（可控回复生成）**。核心问题是：同一句输入可以对应许多合理回复，普通 seq2seq 容易学成“人格分裂”、前后矛盾，或者动不动就回 “I don’t know”。可控生成的目标，是让模型在众多合理回复里，按我们指定的 **persona（人物设定）、emotion（情绪）或 character（角色）** 挑出符合要求的那一句。

老师把方法分成三条路线：

1. **Approach 1: Directly Fine-tune**：收集某种人设的对话，直接微调；数据很少时用 MAML 学一个容易适应的初始参数。
2. **Approach 2: Control by Condition**：训练时把回复的属性（正负面、说话人、人设描述、control code）作为额外条件喂给 decoder。
3. **Approach 3: Monologues Only**：没有目标角色的对话、只有独白时，用检索、语言模型重打分、伪对话、共享 decoder 的 autoencoder，或 classifier + RL/GAN 来控制输出。最后补充与 classifier 思路相近、但不改语言模型参数的 **PPLM**。

![课程标题页 Chatbot Controllable Response Generation](slides/slide_01.webp)

---

## 1. 为什么普通聊天机器人不够用

### 1.1 概念上很简单：训练一个 seq2seq

从深度学习的角度看，聊天机器人在概念上并不复杂：收集大量人类对话，训练一个 **sequence-to-sequence** 模型。告诉它“人说了这句话，你应该这样回”，期待它学会针对输入给出正确回应。

![seq2seq 聊天机器人：输入 How are you，输出 I am good](slides/slide_02.webp)

理想很简单，实际很困难。其中一个特别突出的难点是：

> **The same input can have different response.**  
> 同一句输入，可以有不同的回复。

每个人有不同的人格特质和人物设定。对同一个人问同一句话，不同的人会给出完全不同的回答。

老师举的例子：问“你要如何贡献社会？”

- **有为青年**：我要好好学习。
- **恶魔猫男**：你对社会贡献的定义是什么？什么叫贡献？什么叫不贡献？社会贡献定义这么简单吗？你说贡献就贡献，你上次看到有人贡献社会是什么时候？就算是我没有任何专长，我也有办法贡献社会了……今天没有任何人受到猫的制裁，谁都不准走。

所以训练资料里，**同一个输入可能同时对应好几个不同的输出**。这在真正训练对话机器人时非常常见。

![同一输入可以有不同回复：有为青年与恶魔猫男，以及 TTS](slides/slide_03.webp)

### 1.2 这个问题不只出现在聊天机器人

如果一个模型的**同一输入可以有多种输出**，就会遇到同样的问题。

- **语音合成 TTS**：输入一段文字，输出一段声音。同一段文字，不同人说出来的声音信号不一样。所以 TTS 也有“同一输入、不同输出”。
- **语音识别**：输入声音、输出文字。声音和文字的对应关系比较明确，通常不会一段声音对应好几种都合理的识别结果。因此语音识别比较不会遇到这一页说的问题。

### 1.3 后果一：回复前后矛盾，像人格分裂

对话数据库往往有成千上万甚至接近上亿句对话。拿去训练之后，你问一句，模型确实能给一个答复。但如果聊多了，会发现它**很容易自相矛盾、前言不对后语**。

文献中的真实例子（Li et al., ACL’16）：

| message | response |
|---|---|
| Where do you live now? | I live in Los Angeles. |
| In which city do you live now? | I live in Madrid. |
| In which country do you live now? | England, you? |
| Where were you born? | I was born in Canada. |
| Where are you from? | England, you? |
| Where did you grow up? | I grew up in Texas. |
| How old are you? | 16 and you? |
| What’s your age? | 18. |
| What is your major? | I’m majoring in psychology |
| What did you study in college? | English lit. |

单看每一个答复都合理：问住哪里，它知道要回答一个地名；问年纪，它知道要回答一个数字。但换一种问法，地名、年龄、专业就变了。对这些在训练资料里都出现过的合理答复，模型并不知道自己需要**保持一个一致的人格**，只知道“有人问住哪里时，这些答复都合理”，于是挑一个它觉得概率最高的。

**直接拿大量人类对话训练 seq2seq，训练出来的聊天机器人很容易人格分裂。**

### 1.4 后果二：回复又短又无聊

另一个问题是：普通方法训练完之后，回答往往**非常简短、非常无聊**。聊天机器人最喜欢的答复是 **“I don’t know”**。

一个可能的原因：同一输入对应各种各样的回复，而 “I don’t know” 往往是其中之一，而且可能是整个语料里出现次数最多的。于是训练完 seq2seq 之后，“I don’t know” 的概率可能最高。问什么它都说不知道。这虽然合理，但非常无聊，不是我们要的。

![不一致的回复，以及聊天机器人常选短而无聊的句子](slides/slide_04.webp)

---

## 2. 可控回复生成想控制什么

我们希望训练时给聊天机器人一个设定，让它的答复更一致：在众多可能的答复里，根据人物设定挑一个合理的。

![用 Persona、Emotion、Character 控制回复](slides/slide_05.webp)

### 2.1 Persona（人物设定）

persona 的中文翻译比较接近**形象、人物设定**。例如告诉模型：

- autumn is my favorite season
- i have a turtle named timothy
- i love to meet new people
- my parents are living in bora bora

给了这些设定之后，期待它在众多可能回复里，挑一个**符合人设**的回复。

### 2.2 Emotion（情绪）

也可以指定情绪：现在要回一句生气的话，或回一句高兴的话。有了这个限制，模型就可以从众多可能回复里选出符合该情绪的一句。

有人会问：机器厉害的地方不就是没有情绪吗？怎么羞辱它都不会生气。但**情绪是人与人沟通的重要手段**。假设未来聊天机器人进入日常生活，例如当小朋友的老师。小朋友有时很顽劣，好好说听不懂，这时机器人如果能表现出生气、加以斥责，小朋友可能就会听话。**让聊天机器人有情绪，也许更能帮助它和人类沟通。**

### 2.3 Character（角色）

还可以让它扮演某些角色、模仿名人，例如想象自己是川普：在众多可能答复里，如果是川普，他会怎么说？

### 2.4 文献例子

**Emotional Chatting Machine**（Zhou et al., AAAI’18）可以让机器选择回复时使用的情绪。

用户：Worst day ever. I arrived late because of the traffic.

| 系统 | 回复 |
|---|---|
| Basic Seq2Seq | You were late. |
| ECM (Like) | I am always here to support you. |
| ECM (Happy) | Keep smiling! Things will get better. |
| ECM (Sad) | It’s depressing. |
| ECM (Disgust) | Sometimes life just sucks. |
| ECM (Angry) | The traffic is too bad! |

普通 seq2seq 只说 “You were late.”，听起来像老板冷漠地斥责你迟到。指定高兴的情绪，它会说 Keep smiling，让你心情好一点；指定愤怒，它会说 The traffic is too bad，帮你出气，表示它也觉得交通很差。

**Characters**（Wang et al., EMNLP’17）让机器模仿不同角色。对话上下文是 “What are you doing?”：

| 角色 | 回复 |
|---|---|
| Twitter bot | i’m just chilling with my dad, i’m just sitting in the kitchen and listening to music |
| Star Wars bot | i’m doing my magic solo. |
| Hillary bot | i’m running for president, i’m going to be talking about some of these things |
| Trump bot | i’m building a wall, right now |
| Kennedy bot | today, i am asking the congress for a new program to make a new effort to increase the tax privileges and to stimulate |

![情绪聊天机器与角色模仿的文献例子](slides/slide_06.webp)

接下来讲三个控制输出的方法。

---

## 3. Approach 1：Directly Fine-tune（直接微调）

这是最直觉的方法，老师只用一页讲完。

假设要用 persona 控制输出，希望给一个人设，它就讲出符合这个人设的话。那就去收集**具有这种人设的人的对话**：找到某个人 A，其人设正是我们要的，把他和别人的对话收集起来，再用这些对话去 **fine-tune** 聊天机器人。

难点在于资料量。聊天机器人通常需要非常大量、来自多种不同人设的对话，先把模型预训练起来，再用少量特定人设的资料微调。但特定人设的对话很难收集到很多。**如果只有非常少量的特定人设资料，直接 fine-tune，模型很容易坏掉、过拟合。**

一个可能的研究方向是 **meta-learning（元学习）**：

- 收集各种不同人设的资料：A 的资料、B 的资料、C 的资料。
- 训练一个聊天机器人，使它**只看少量对话就能快速、有效地微调参数**。
- 也就是学到一组好的**初始参数**：只要看少量特定人设的资料，就可以成功微调。
- 可以用 **MAML** 做这件事。相关内容在机器学习课里讲过，本讲不展开；之后讲到 meta-learning 在人类语言处理上的应用时再详细说明。MAML 参考：https://www.youtube.com/watch?v=EkAqYbpCYAc

幻灯片上的两点：

- **Fine-tuning with limited data is easy to overfit.**
- **MAML: initial parameters only need a few dialogue samples to adapt.**（Lin et al., ACL’19）

![Approach 1 直接微调，以及用 MAML 学容易适应的初始参数](slides/slide_07.webp)

---

## 4. Approach 2：Control by Condition（用条件控制）

### 4.1 为什么要加条件

训练资料里，有人说 “How is today?”，有的人回 “Today is awesome.”，有的人回 “Today is bad.”。如果把这些资料一股脑倒进去训练 seq2seq，训练会非常困难：同一个输入，两个回复都是正确答案。模型不知道该产生哪一个，**可能会产生这两句话的平均**，得到意料之外的东西。

Control by condition 的做法是：**把 response 的特性也标注出来**。这里用简单特性举例：这个回复是正面的，那个回复是负面的。也可以标注更复杂的东西。

标注不一定要请很多人工。可以找现成的 **sentiment classifier（句子正负面分类器）**，把 response 丢进去，就知道它是正面还是负面。前提是这个分类器训练得非常好。

### 4.2 训练：把标注变成 decoder 能吃的条件

普通训练：输入 “How is today?”，让输出 “Today is awesome.” 的概率越大越好。

Control by condition 还会加一个 condition，把这个 response 的标注变成网络可以吃的形式。例如：

- **positive 用 1 表示**
- **negative 用 0 表示**

“Today is awesome” 是正面句子。decoder 产生这个句子时，除了告诉它应该产生这些词，还告诉它要产生的句子的特征：**现在要你产生一个正面的句子**，也就是给 decoder 数字 **1**。在看到 1 的情况下，它应该输出 “Today is awesome.”。

![训练时给 decoder 条件 1，对应正面回复 Today is awesome](slides/slide_08.webp)

另一笔资料是 “Today is bad.”。不是只说“输出 Today is bad 的概率越高越好”，而是说：**在看到数字 0 的情况下**，输出 “Today is bad.” 的概率越高越好。

所以不是告诉模型“看到同一个输入可能有不同输出”——那样 seq2seq 会 confuse——而是告诉它：

- 看到 “How is today?” **且** condition 为 1 时，输出 “Today is awesome.”
- 看到 “How is today?” **且** condition 为 0 时，输出 “Today is bad.”

![训练时给 decoder 条件 0，对应负面回复 Today is bad](slides/slide_09.webp)

用概率写，普通 seq2seq 学的是

$$
P(y \mid x)
$$

加上条件 $c$ 之后，学的是

$$
P(y \mid x, c)
$$

同一个 $x$ 对应不同 $y$ 时，只要 $c$ 不同，目标就不再互相冲突。

### 4.3 测试：条件由使用者决定

训练好之后，真正使用时，你对它说 “I love you”，它怎么回，**取决于你给它什么 condition**。condition 由你决定；给不同的 condition，它就有不同的回复。

文献中的真实例子：有人对你说 “I love you”，你可以有很多种回应，取决于对方是谁。

- condition $= 1.0$（正面）：Response: **I love you, too.**
- condition $= 0.0$（负面）：Response: **I am not ready to start a relationship.**

老师补充：只是还没有准备好跟你发展关系，跟别人是可以的。这就是用 condition 进行 control。

![测试时由使用者决定条件，得到正面或负面回复](slides/slide_10.webp)

### 4.4 Persona-based model（Li et al., ACL’16）

这类研究里最早、非常经典的一篇是 **persona-based model**（2016）。它用 **Twitter** 资料训练，收集了大量对话，并且知道**每一句话是谁说的**。

训练 seq2seq 时，如果知道 response 是某个人说的，除了要求输出尽量接近对话里的 response，还会告诉 decoder：**现在这句话是谁说的**。例如问这个人 “where do you live”，他就按自己的情况回答；换成别人，住的地方不同，答复也不同。

怎么把 Twitter 上的一个人变成 decoder 的输入？**把每一个 Twitter 用户用一个向量表示**。这个向量是**自动学出来的**，不是人工设计的。把这个人的向量作为 decoder 的输入，让 decoder 输出这个人可能会说的话。这样机器就可以模仿不同 Twitter 用户说话。

图中架构：

- Source 侧编码输入，例如 “where do you live”。
- Target 侧逐步生成 “in england . EOS”。
- 说话人向量（图中标为 Rob）在 decoder 的每一步都作为额外输入，和当前词一起进入 decoder。
- 下方两张嵌入可视化：左边是 speaker embeddings，右边是 word embeddings。相近的说话人或相近的词会聚在一起。

![Persona-based model：把说话人向量输入 decoder](slides/slide_11.webp)

论文里的真实例子。问 “Where is your hometown?”：

- **baseline**（普通 seq2seq，没有这种 condition）：I was born in Canada. 问家乡时，模型选了训练资料里最常见的说法。
- 给 10 个不同的 Twitter 用户 ID，persona-based model 会给出不同答复：

| 用户 | 回复 |
|---|---|
| user1 | I’m from England. |
| user2 | I’m from Manchester. |
| user3 | I’m from Liverpool. |
| user4 | England. You? |
| user5 | My hometown. |
| user6 | I’m from Texas. |
| user7 | I’m from LA. |
| user8 | England. |
| user9 | I was born here. |
| user10 | I was born in the us. |

问 “What company do you work for?”：

- baseline：I work for a company. 回答了等于没回答。
- 不同人物则有各种答复：I don’t have a job. / I’m a manager. / I’m working. / I work for a company. / I’m working. / Customer service. / I work in retail. / I work in a cafe. / I work at a gas station. / I don’t know.

作者用 **#** 标出他们认为有问题的答复。

问 “What did you have for dinner?”：

- baseline：I had fish and chips.
- 不同人物：I had spag bol. / Chicken and chips. / Chicken and rice. / Fish and chips. / I had spag bol. / I had Mexican food. / Salad… / I had chicken and chips. / I had spag bol. / Pizza.

给不同人物，回复就不一样。

![Persona-based model 在家乡、晚餐、工作问题上的不同用户回复](slides/slide_12.webp)

### 4.5 CTRL：Conditional Transformer Language Model

前面的例子都是把 condition 编码成某种形式：正面是 1、负面是 0，或者每个 Twitter speaker 是一个向量，再把这个向量当作 decoder 每个 time step 的输入。还有其他方法可以操控 generator 的输出。一个知名方法是 **Conditional Transformer Language Model（CTRL）**（Keskar et al., arXiv’19）。名字的缩写就是 CTRL，对应键盘上的 Control 键。

**CTRL 原文并没有做聊天机器人**，它要控制的是 **language model** 的输出。普通语言模型生成句子时，你没法控制它产生什么样的句子，也没法让它说特定领域的话，或模仿特定风格。CTRL 希望控制语言模型的输出。这种方法也可以用在聊天机器人上。

做法：

- 作者收集了非常大量的文章，来自各种不同 domain，包括 Wikipedia、book review 等。
- 普通语言模型：收集大量 token sequence，学习根据前面已经看到的 token 预测下一个 token。
- CTRL 在每一个 token sequence **前面再加上一个 control code**，告诉模型现在要产生什么样的句子。
- control code 其实就是一个词。如果句子来自书籍这个 domain，就在开头加上 **Books** 这个 token，告诉机器：看到 Books，接下来就应该输出这样的句子。
- 更进一步，有些文章来自网页，带有网址。产生这段文字时，先给它一个网址：看到这样的网址，你就应该输出这样的文字。

幻灯片上的 control code：

| Control Code | Description |
|---|---|
| Wikipedia | English Wikipedia |
| Books | Books from Project Gutenberg |
| Reviews | Amazon Reviews data (McAuley et al., 2015) |
| Links | OpenWebText |
| Translation | WMT translation date |
| News | News articles from CNN/DailyMail, New York Times and Newsroom |
| multilingual | Wikipedias in German, Spanish and French |
| Questions | Questions and answers only, MRQA shared task |
| Explain | Only main post (Fan et al., 2019) |

底部还有：Sub-reddit data (Title, Text and Score/Karma) collected from pushshift.io。Reddit 的各个版也可以当作 domain。

![CTRL 在 token 序列前加上 control code，以及各类 control code](slides/slide_13.webp)

生成例子。普通用法是给语言模型几个词，让它把句子写完。例如给 “A knife”，它自己往下编。CTRL 还会给 control code。

- **Horror** + “A knife”：Horror 是 Reddit 上的一个版。要求写得像 Horror 版网友的文章，于是用 A knife 开头写恐怖故事：刀柄从前部的孔里穿过去，尖叫声、啜泣声，蜘蛛爬到她手臂上……
- **Reviews** + “A knife”：写成一则评论。“A knife is a tool and this one does the job well.” 然后给出 **Rating: 4.0**，并继续写使用体验。
- **Relationships** + “My neighbor is”：写成关系版风格：“My neighbor is a jerk and I don’t know what to do”，后面继续讲邻居。
- **Legal** + “My neighbor is”：写成法律版风格：“My neighbor is threatening to sue me for not letting him use my pool”，后面讲租约、物业管理等。

同一开头，换 control code，输出的文体和内容就不同。

![CTRL 用 Horror、Reviews、Relationships、Legal 控制同一开头的续写](slides/slide_14.webp)

也可以用网址控制输出。对 CTRL 来说，网址就是一段文字。例子里的链接主题是美国总统会见英国首相。有趣的是，**只改链接里的日期，生成内容里的美国总统就会变**：

- https://www.cnn.com/2007/09/20/us-president-meets-british-pm  
  生成内容出现 **George W. Bush** 会见 British Prime Minister Tony Blair。
- 把 2007 改成 2014：https://www.cnn.com/2014/09/20/us-president-meets-british-pm  
  出现 **Barack Obama** 会见 David Cameron。
- 把日期改成 2018：https://www.cnn.com/2018/09/20/us-president-meets-british-pm  
  出现 **Donald Trump** 会见 Theresa May。

它学到了一些社会知识：不同时期的新闻里，美国总统应该是不同的人。

![CTRL 用链接中的日期改变生成新闻里的美国总统](slides/slide_15.webp)

### 4.6 Persona-Chat 语料

在让机器学习控制输出的工作里，一个特别常用、比较知名的语料是 **Persona-Chat**（Zhang et al., ACL’18）。它的目标是训练聊天机器人**根据某种人设，说出符合这个人设的话**。

普通对话语料只给一堆对话。Persona-Chat 除此之外，还告诉你对话者 Persona 1、Persona 2 各自的人设是什么。

这个语料怎么收集？不是先有对话再标注人设，而是**反过来：先设定好两个人的人设**，再找两个人，要求他们根据人设对话。这是 Facebook AI 与 MILA 做的。

例子：

| Persona 1 | Persona 2 |
|---|---|
| I like to ski | I am an artist |
| My wife does not like me anymore | I have four children |
| I have went to Mexico 4 times this year | I recently got a cat |
| I hate Mexican food | I enjoy walking for exercise |
| I like to eat cheetos | I love watching Game of Thrones |

对话：

- PERSON 1: Hi
- PERSON 2: Hello ! How are you today ?
- PERSON 1: I am good thank you , how are you.
- PERSON 2: Great, thanks ! My children and I were just about to watch Game of Thrones.
- PERSON 1: Nice ! How old are your children?
- PERSON 2: I have four that range in age from 10 to 21. You?
- PERSON 1: I do not have children at the moment.
- PERSON 2: That just means you get to keep all the popcorn for yourself.
- PERSON 1: And Cheetos at the moment!
- PERSON 2: Good choice. Do you watch Game of Thrones ?
- PERSON 1: No, I do not have much time for TV.
- PERSON 2: I usually spend my time painting: but, I love the show.

老师的点评：Persona 1 的老婆不再爱他，按理不该说 “I am good”，但他很惨；不过礼貌上别人问你今天过得如何，不管好坏通常都会说 good。Persona 2 一上来就说小孩和要看 Game of Thrones，有点突兀，但他急着显露人设。两人只是在演戏，却会在字里行间尽量根据自己的人设说话。想训练“根据人设说话”的聊天机器人，通常会用 Persona-Chat。

![Persona-Chat：先给定两个人设，再按人设对话](slides/slide_16.webp)

### 4.7 TransferTransfo

一个特别有趣的解法叫 **TransferTransfo**（Wolf et al., NeurIPS workshop’18）。它是 **transfer + transformer** 的缩写，故意不把 transformer 完整写出来，念起来像 transfer 重复两次，有点叠字的感觉。

解法简单直接：**把人设当作句子，直接丢进 GPT 里**。这些人设就是这个巨大语言模型最开始的输入。例如先给人设 “i like to ski”，再给输入 “How are you today?”，期待这个语言模型在用 Persona-Chat 微调之后，得到符合一开始人设的 response。

图中的输入表示：

- 词序列：personality（I like to ski）+ input（Hello ! How are you today ?）+ response（I am good , thank you .）
- **Word Embeddings**
- **Dialog state Embeddings**：区分当前 token 属于 personality、input 还是 response
- **Positional Embeddings**
- 三者相加得到 **Tokens Embeddings**

Persona-Chat 里的人设由多个句子组成，但**人设句子的顺序并不重要**。因此作者会刻意打乱 persona 句子的顺序，用各种不同顺序去训练 GPT，达到类似 **data augmentation（数据增强）** 的效果。

幻灯片要点：

- Order of personality sentences doesn’t matter
- The dataset can be augmented by different orders

图中另一段对话例子：

- Persona：autumn is my favorite season / i have a turtle named timothy / i love to meet new people / my parents are living in bora bora
- Usr：hi , tell me about yourself .
- Sys：i have a pet turtle that i love ! his name is timothy
- Usr：that is cool . i like fantasy videogames . do you play any ?
- Sys：not really . i like hanging out with people in person

![TransferTransfo：把人设、对话输入和回复拼成 GPT 的输入，并用人设句子的不同顺序做数据增强](slides/slide_17.webp)

---

## 5. Approach 3：Monologues Only（只有独白）

### 5.1 问题设定

前面的方法都需要收集一些**带有目标特性的对话**。希望聊天机器人讲话像某种人物设定，就得有这种人物设定的对话。

但很多时候我们**只有 monologue（独白）**，只有某一个角色自己说过的话。例如希望机器人讲话像川普，却收集不到太多川普和别人的对话；网络上却可以收集到很多川普的演讲。也就是有很多他自己讲过的句子，但没有他和别人的对话。目标是：**只靠这些独白，让聊天机器人的输出比较像这个角色说的话。**

图中用《生活大爆炸》的场景说明：同一段对话里，Monica、Sheldon、Trump 会对同一情境给出不同风格的回复。右侧的 Dialogue Generation model 同时使用 open-domain dialogue 训练资料，以及 Monica、Sheldon、Trump 各自的 monologue 训练资料。

![只有独白时，如何让回复像特定角色](slides/slide_18.webp)

### 5.2 三个比较直觉的做法（Wang et al., EMNLP’17）

#### Rank：从独白里挑句子当回复

最直觉的做法：要求聊天机器人回复时**不要自己生成句子，而是一定从 monologue 里选一个句子**来回。

例如要让它讲话像川普，就收集一大堆川普的演讲稿。回话时一定从这些演讲稿里挑一句。使用者可能会觉得有点像川普。

这种方法对**有口头禅的人物**特别有用。例如某个角色不管你说什么，都回同一句口头禅，再配上动作，就很像那个角色。

#### Multiply：用独白训练语言模型，再影响聊天机器人的输出

只有 monologue 时，没法直接拿来训练 seq2seq 聊天机器人，但可以拿这些句子**训练一个 language model**。

聊天机器人是 seq2seq。生成时通常做 **beam search**，选出分数最高的句子。可以在算分数时，不只参考原来 seq2seq 的概率，也参考用 monologue 训练出来的语言模型的概率，用它来调整 seq2seq 会输出的句子。期待最后选出的句子**比较像 monologue 里会出现的句子**。

一种常见的组合方式是把两个分数相乘或加权相加，例如

$$
\mathrm{score}(y \mid x) = \log P_{\mathrm{seq2seq}}(y \mid x) + \lambda \log P_{\mathrm{LM}}(y)
$$

其中 $P_{\mathrm{LM}}$ 来自目标角色的独白。老师口中的 Multiply，就是用独白语言模型的概率去乘、去影响原来的生成分数。

#### Pseudo Data：用反向聊天机器人把独白变成对话

第三招很特别，叫 **pseudo data（伪资料）**。

假设只有川普的讲稿，只知道他会说 “Make America great again” 和 “I want to build a wall.”。

训练一个**反向的聊天机器人**：

- 正向聊天机器人：输入一个句子，输出一个回应。
- 反向聊天机器人：给你一个回应，预测**应该有什么样的输入**。

例如，当回复是 “Make America great again” 时，人家可能跟他说了 “What’s your goal in life?”。当有人说 “I want to build a wall.” 时，也许前面有人问 “What do you want to do?”。

用这个 reverse chatbot，就可以把 **monologue corpus 转变成 dialogue corpus**：

$$
\text{Monologue} \rightarrow \text{Dialogue}
$$

有了伪对话之后，就可以套用 Approach 1 或 Approach 2，训练能吃 persona、能扮演不同角色的模型。

![Rank、Multiply 与 Pseudo Data：从独白构造可控回复](slides/slide_19.webp)

### 5.3 共享 decoder 的 Autoencoder（Luan et al., IJCNLP’17）

还有一个做法：用大量独白训练一个 seq2seq。怎么用独白训练 seq2seq？这个 seq2seq 其实是一个 **autoencoder**：输入一个句子，要求输出一模一样的句子。

同时，另外一边训练一个聊天机器人，它也是 seq2seq，但任务不同：有人说一句话，它要给出一个回复。

- 上面的对话 seq2seq：用大量不同人的对话资料训练。
- 下面的 autoencoder：用**单一角色的 monologue** 训练。

训练时要求：**对话模型的 decoder 和 autoencoder 的 decoder 参数直接绑在一起，使用一模一样的参数**（shared parameters）。

效果是：这个 decoder 在 autoencoder 那边被要求常常输出 monologue 里的句子，所以对话模型在答复时，也倾向于输出比较像 monologue 里的句子。

这和刚才用独白语言模型做 rescoring（Multiply）的方法**异曲同工**。

图中：

- Seq2seq 一侧：DIALOG HISTORY “How can I get rid of this error?” → Source LSTM → Target LSTM → RESPONSE “I’m not sure either.”
- Autoencoder 一侧：OTHER DATA “Reboot the system when an error message pops out.” → Source LSTM → Target LSTM → 重建同一句。
- 两个 Target LSTM 标为 shared parameters，资料来源是 Monologue。

![对话 seq2seq 与独白 autoencoder 共享 decoder 参数](slides/slide_20.webp)

### 5.4 用 Classifier 判断像不像独白，再用 RL 或 GAN 更新

还有一个做法：用 monologue data 训练一个 **classifier**。给它一个句子，它判断这个句子像不像从 monologue 里采样出来的。

独白句子已经有了，再找另外一堆句子当 negative example，就可以训练这个分类器。如果 monologue 是川普演讲，分类器就判断这句话像不像川普会说的话。

然后更新 seq2seq 聊天机器人的参数。更新目标是**骗过这个 classifier**，让它觉得 seq2seq 的输出像 monologue 里的句子。

为什么可能需要 **RL**？因为 seq2seq 的输出是离散的，就像 RL 里的 action 是离散的，所以通常用 RL 算法来调。把 classifier 的输出当作 reward：classifier 认为当前句子越像 monologue，reward 越大。seq2seq 用 RL 去最大化从这个 classifier 得到的 reward。

也可以把它当成 **GAN** 来训练：

- seq2seq 是 generator
- classifier 是 discriminator
- 训练 generator 去骗过 discriminator
- discriminator 也会更新
- 两者迭代更新，彼此越来越强

![用独白训练分类器，再通过 RL 或 GAN 让回复更像独白，并加上额外限制](slides/slide_21.webp)

### 5.5 额外限制：不能为了像独白而无视输入

实际做的时候还有额外限制。

如果只单纯更新 seq2seq 去骗过 classifier，可能出现：不管你说什么，它都说 “Make America great again”。它不管 input，不想做对话了。只要输出一个像 monologue 的句子，就能骗过 classifier。讲来讲去都是 monologue 里的句子，**完全无视输入**。这显然不是我们要的。

解法有很多，老师讲了两个直觉上就能想到的：

1. **Constrain the amount of update**：限制参数更新量越小越好，把“不可以让参数更新太多”当作另一个约束或 reward。这样模型不会为了骗过分类器而把整个生成行为改掉。
2. **Train a model to predict input from response**：另外训练一个模型，要求能根据输出的句子回溯、猜出原来的输入。如果生成的句子和前面的输入前言不对后语，就无法从 response 重建 input。这也可以理解成：产生出来的句子和前面的句子接起来仍然要合理；对另外一个一般的聊天机器人来说，输出这个句子也应该是可能的合理回复。

这个问题很像 **cycle GAN**。刚才说可以把这套训练看成 GAN：seq2seq 是 generator，classifier 是 discriminator。训练 cycle GAN 时会做 **cycle consistency**。这里也可以加上 cycle consistency：再训练一个 reconstruction network，试图从 response 重建原来的输入。如果模型后来只会说 “Make America great again”，它就没办法猜出原来的输入是什么。


### 5.6 具体例子：用正面句子训练乐观聊天机器人

假设 monologue 都是**正面的句子**，就可以让机器学会都说正面的话，变成一个乐观的聊天机器人：你说什么，它都用正面的话回复。

做法：训练一个 **sentiment classifier**。给它一个句子，判断是正面还是负面。独白里已经有很多正面句子，所以可以训练这样一个分类器。负面句子在这个分类器里的分数会比较低。

然后用 RL 训练 seq2seq，要求它调整参数，使输出句子让 sentiment classifier 的分数越高越好，也就是让分类器觉得输出越像正面句子。

图中：输入 “How is today”，模型原本输出 “Today is bad”。如果把 **bad** 改成 **good**，丢进 sentiment classifier 就会得到比较高的分数。图上分类器输出标为 0.1，表示原来的 “Today is bad” 不够正面。

因为下面加了约束，模型不会把整个句子通通改掉，不会为了让分类器认为句子正面，就不管输入什么都说 “wonderful wonderful good good”。它不会只输出正面词汇。因为限制了 seq2seq 不可以改太多，所以它只会把特别影响 sentiment classifier 的词，例如 “bad”，改成正面的词。

![用正面独白和情感分类器，把 Today is bad 调整为更正面的回复](slides/slide_22.webp)

### 5.7 Demo：正面句子（Lee et al., ICASSP 2018）

用正面句子可以训练一个总是讲正面话的乐观聊天机器人。

第一组：

- Human: yeah, i’m just less interested in the how-to and more in the what and why of the things we build
- General Chat-bot: it’s not a good thing .
- Positive Chat-bot: it’s a good one

第二组：

- Human: always learning and self improving is a huge turn on for me so believe me i understand
- General Chat-bot: i'm not sure if i can see you in a relationship
- Positive Chat-bot: i love you so much

普通模型会否定对方，或者给出让人恼火的回复。正面聊天机器人知道要讲正面的话才能得到 reward，于是会顺着赞美。

![正面聊天机器人与普通聊天机器人的回复对比](slides/slide_23.webp)

### 5.8 Demo：模仿《生活大爆炸》角色（Su et al., INTERSPEECH’19）

另一个例子：让聊天机器人说话像《生活大爆炸》里的主要角色。这里**只用这几个角色的 monologue**，也就是把这些角色讲过的台词拿出来训练，让机器人模仿这些角色说过的话，**没有用这些角色之间的对话**。

用刚才加 classifier 的方法训练后，输入 “Do you like him?”：

| 角色 | 回复 |
|---|---|
| General Response | No, just stop. |
| Howard | No, I’m sorry. |
| Leonard | No. |
| Raj | He’s a good kid. |
| Sheldon | He’s a really good friend. |
| Penny | He’s a cool kid. |
| Bernadette | He’s my man. |

普通回复比较生硬否定。不同角色给出不同语气的回答。老师说自己对这部剧没那么熟，不好判断是否完全合理，但训练结果就是这样。

更多例子：https://adelaidehsu.github.io/Personalized-Dialogue-Response-Generation-learned-from-Monologues-demo/

![用角色独白让不同角色对 Do you like him 给出不同回复](slides/slide_24.webp)

---

## 6. Plug & Play Language Models（PPLM）

还有一个可以操控模型产生句子的方法，叫 **Plug & Play Language Models（PPLM）**（Dathathri et al., ICLR’20），曾经非常红。

它和刚才“另外训练一个 classifier 去操控 seq2seq”的想法**在概念和精神上非常类似**，但具体做法不一样。所以放在这里，告诉大家有这样一种控制语言模型输出的方法。

PPLM 和 CTRL 是一体两面：两者都在操控 language model 的输出，但方法截然不同。

- **CTRL**：用 control code 操控语言模型。
- **PPLM**：用一个外部 attribute model 引导生成，不靠在输入前加 control code。

幻灯片上有一个传神的比喻：**GPT-2 像一头硕大的大象**，训练出来的小小 classifier 像一只老鼠。老鼠通过 **gradients** 这根缰绳，操控 GPT-2 这样的庞然大物。

![PPLM：小小的 attribute model 通过梯度引导巨大的 GPT-2](slides/slide_25.webp)

### 6.1 大概念：改 latent，不改语言模型参数

训练一个 **attribute model**。attribute model 其实就是刚才看到的 classifier，用它来操控语言模型的输出。

原来的语言模型如果没有这个 classifier，已经看到 “The chicken tastes” 之后，很可能会输出 **ok**。“The chicken tastes ok” 还可以。

如果要求输出正面的句子，PPLM 会**改变语言模型里面的 latent representation**。老师说明，改变的是 **key 和 value**，也就是 Transformer 里的 latent。期待改变 latent 之后，attribute 的分数变大。如果这个 model 是 sentiment classifier，就是希望输出的句子越正面越好。

更新 latent 之后，原本的 **ok** 可能变成 **delicious**，得到 “The chicken tastes delicious”。

图中的三步：

1. **Step 1**：Forward Pass，得到 Original distribution（“ok”）。
2. **Step 2**：Backward Pass and update latents，再 Recompute with updated latents。Attribute Model $p(a \mid x)$ 给出 Grad（Positive sentiment），沿梯度更新 latents。
3. **Step 3**：Recompute，得到 Updated distribution（“delicious”）。

PPLM 特别的地方：前面控制聊天机器人输出时，如果用 RL 改模型参数，很容易一不小心把整个 model 改坏。**PPLM 完全没有动到 language model 本身的参数，只改 latent representation。** 具体怎么做到，老师留给大家看论文。

![PPLM 三步：前向得到原分布，反向更新 latents，再计算得到正面分布](slides/slide_26.webp)

### 6.2 不能只沿着“更正面”的方向走

图中：

- **红色等高线**表示 $p(a \mid x)$：越往右，产生出来的句子被 sentiment classifier 觉得越正面。图上标了 lower / higher。
- **蓝色区域**是比较符合语言模型 $p(x)$ 的句子，也就是比较通顺、符合文法的句子。蓝色区域之外的句子不合文法。

期待原来的句子被修改之后，**不要完全沿着让句子变正面的等高线方向走**，否则整个句子会坏掉。

这和前面用 RL 让聊天机器人输出正面句子时的道理一样：不可以只用 RL、只考虑 classifier 的输出。只考虑 classifier，模型会为了骗过 classifier 而讲出怪怪的话。

沿着让 attribute 越来越正面的方向走，虽然 sentiment 会更高，但会**偏离蓝色区域**，句子会坏掉。所以要控制一下：句子就算变得比较正面，也**仍然要落在蓝色区域里面**。这就是 PPLM 的精神：在提高属性分数的同时，保持句子仍然像语言模型会生成的、通顺的句子。

![PPLM 在提高属性分数的同时，保持生成结果落在语言模型的高概率区域](slides/slide_27.webp)

---

## 7. Next Step：不只控制机器人说什么，还要影响对方怎么回

下一步的研究是什么？

今天能做的是控制聊天机器人的输出，例如让它总是说正面的话。但这真的是我们要的吗？

例子：有人说 “My boss always asks me to do the dirty work.”（我的老板总是叫我做脏活。）

- **Control the response of chatbot**：一个总是说正面话的机器人回答 “Oh, that’s nice.” 这句本身是正面的，但听起来像在敷衍或嘲讽。
- 所以**总是输出某种类型的句子，并不一定是一件好事**。

应该改变目标。机器人本身说什么、它自己的句子是否正面，并不重要。我们希望：**和机器人对话的人，看到机器人的回复以后，这个人接下来的回复会变得正面。**

另一个例子：

- 人：My boss always asks me to do the dirty work.
- 机器人：**Your boss is bad!**
- 人：**Thank you for listening.**（positive）

机器人这句话本身不是正面的，但我们现在不在意机器人本身的回复是什么样子，只期待它讲出这句话以后，人的回复变得正面。

也就是说，下一步不只是操控聊天机器人，而是**操控聊天机器人去影响人的回复**，让人讲出比较好的句子，让人的生活变得更好。这是下一步聊天机器人的研究重点。相关工作：Shin et al., ICASSP’20，Generating Empathetic Responses by Looking Ahead the User’s Sentiment。

![下一步：从控制聊天机器人的回复，转向控制对话者的回复](slides/slide_28.webp)

---

## 8. Concluding Remarks

本讲讲了三个方法：

1. **Approach 1: Directly Fine-tune**
2. **Approach 2: Control by Condition**
3. **Approach 3: Monologue only**

![总结：直接微调、用条件控制、只有独白](slides/slide_29.webp)

---

## 9. 核心直觉与工程经验

1. **同一输入多种合理输出，是对话生成的结构性困难。** 不同人设、情绪、角色都会给出不同但都合理的回复。直接最大化似然，模型容易在这些答案之间摇摆，表现为前后矛盾，或者退回到高频、安全、无聊的 “I don’t know”。

2. **可控生成的本质，是给“从多个合理答案里选哪一个”提供额外信息。** Persona、emotion、character、正负面标签、说话人 ID、control code，都是这种额外信息。

3. **特定风格的对话往往很少。** 直接 fine-tune 容易过拟合。MAML 的思路不是多收集目标人设的对话，而是先用多种人设学会“怎样用很少的对话就能适应”。

4. **条件要在训练和测试时保持一致。** 训练时把回复的真实属性告诉 decoder；测试时这个属性改由使用者指定。正负面标签可以用现成 sentiment classifier 自动打，但分类器本身必须足够准，否则条件信号是噪声。

5. **说话人向量是学出来的。** Persona-based model 不需要人工描述每个人的性格，只要知道句子是谁说的，就能为每个 speaker 学一个 embedding，并在 decoder 每一步注入。

6. **CTRL 把控制信号变成序列开头的 token。** 领域名、Reddit 版名、甚至网址都可以当 control code。网址里的日期变化能改变生成新闻中的人物，说明 control code 不只是风格标签，也可能携带内容线索。

7. **Persona-Chat 的收集方式是先定人设、再演戏。** 这样人设是已知的，而不是事后猜测。TransferTransfo 把人设文本直接放在 GPT 输入前面；人设句子顺序无关，打乱顺序就是一种数据增强。

8. **没有对话、只有独白时，不要硬把独白当成对话对。** 可以检索独白句子、用独白语言模型重打分、用反向模型补出伪输入、让 autoencoder 和对话 decoder 共享参数，或者训练“像不像这个独白”的分类器。

9. **用分类器当 reward 时，一定要防止模型无视输入。** 只追求“像目标独白”或“足够正面”，模型可能永远输出同一句套话。限制参数更新幅度，或要求能从回复重建输入（cycle consistency），是为了保住回复和输入之间的相关性。

10. **约束更新量还有一个效果：只改关键的词。** 在正面回复的例子里，模型把 “bad” 改成 “good”，而不是把整句换成一串正面词。

11. **PPLM 的工程价值在于不动大模型参数。** 用小的 attribute model 通过梯度改 latent（key/value），降低把预训练语言模型改坏的风险。但属性分数和语言流畅度要同时照顾，不能只沿属性变好的方向走。

12. **回复本身正面，不等于对话效果好。** 对抱怨回 “Oh, that’s nice.” 可能像敷衍。更进一步的目标是让对方在听到回复之后变得更正面，也就是控制 interlocutor 的后续反应，而不只是控制机器人自己的句子属性。

---

## 10. 公式与数字核对 / 口播勘误

1. 本讲幻灯片几乎没有写出完整公式。正文中的 $P(y \mid x)$、$P(y \mid x, c)$ 以及 beam search 的加权分数，是对老师口述机制的形式化写法，不是幻灯片原文。

2. 正负面条件在训练页上写的是 **1: positive、0: negative**；测试页上写的是 **1.0** 和 **0.0**。两者表示同一组条件，只是测试页写成了小数。

3. 口播里“缺霸 / 雀霸 / 缺乏”是语音识别对“聊天机器人 / chatbot”的误识别；“pera”是 persona；“conttrol / CPL”是 CTRL；“memo / me learning”是 MAML / meta-learning；“plan pay / pri play”是 Plug & Play；“sment / ment classifier”是 sentiment classifier。笔记按课程术语还原。

4. 不一致例子来自幻灯片表格：Los Angeles、Madrid、England；出生地 Canada、England、Texas；年龄 16 与 18；专业 psychology 与 English lit.。口播中的地名、专业名称有识别误差，以幻灯片为准。

5. ECM 的情绪标签以幻灯片为准：Like、Happy、Sad、Disgust、Angry。普通 seq2seq 的回复是 “You were late.”

6. CTRL 的日期例子以幻灯片链接为准：2007 对应 George W. Bush 与 Tony Blair；2014 对应 Barack Obama 与 David Cameron；2018 对应 Donald Trump 与 Theresa May。口播把 2014 说成“014”，是口语省略。

7. Persona-based model 图中的说话人标注是 **Rob**，不是口播里一度说的其他名字。老师随后也更正了口误。

8. 《生活大爆炸》demo 的角色回复以完整展开后的幻灯片为准：General “No, just stop.”；Howard “No, I’m sorry.”；Leonard “No.”；Raj “He’s a good kid.”；Sheldon “He’s a really good friend.”；Penny “He’s a cool kid.”；Bernadette “He’s my man.”

9. 正面 demo 以幻灯片为准：普通模型 “it’s not a good thing .” 与 “i'm not sure if i can see you in a relationship”；正面模型 “it’s a good one” 与 “i love you so much”。

10. 开场口播提到今天有两个主题，本视频实际讲完的是 chatbot 的 controllable response generation，并在结尾说明休息后再回来。本笔记只覆盖本视频中的内容。

11. 参考文献（讲义末页）：
    - Yi Luan et al., Multi-Task Learning for Speaker-Role Adaptation in Neural Conversation Models, IJCNLP 2017
    - Thomas Wolf et al., TransferTransfo, NeurIPS Workshop 2018
    - Di Wang et al., Steering Output Style and Topic in Neural Response Generation, EMNLP 2017
    - Zhaojiang Lin et al., Personalizing Dialogue Agents via Meta-Learning, ACL 2019
    - Nitish Shirish Keskar et al., CTRL, arXiv 2019
    - Saizheng Zhang et al., Personalizing Dialogue Agents: I have a dog, do you have pets too?, ACL 2018
    - Feng-Guang Su, Aliyah Hsu, Yi-Lin Tuan and Hung-yi Lee, Personalized Dialogue Response Generation Learned from Monologues, INTERSPEECH 2019
    - Sumanth Dathathri et al., Plug and Play Language Models, ICLR 2020
    - Jamin Shin et al., Generating Empathetic Responses by Looking Ahead the User’s Sentiment, ICASSP 2020
    - Hao Zhou et al., Emotional Chatting Machine, AAAI 2018
    - Jiwei Li et al., A Persona-Based Neural Conversation Model, ACL 2016
