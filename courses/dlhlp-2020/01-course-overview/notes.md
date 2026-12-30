# 李宏毅《DLHLP 2020》第 01 讲：Deep Learning for Human Language Processing（Course Overview）

- 课程：Deep Learning for Human Language Processing（深度学习与人类语言处理），2020
- 讲者：李宏毅（Hung-yi Lee）
- 视频：[https://www.youtube.com/watch?v=nER51ZyJaCQ](https://www.youtube.com/watch?v=nER51ZyJaCQ)
- 时长：50:19
- 本讲定位：**课程总览**。先说明这门课为什么叫「人类语言处理」而不是「自然语言处理」，再把整门课要学的模型收成**一张图、六种模型**，然后按这六种模型逐一预告：语音识别、语音合成、语音到语音（分离与转换）、语音到类别、文字输入、文字输出、文字到文字，最后补充元学习、无配对数据、知识图谱、对抗攻击与可解释 AI。

> 阅读方式：按时间顺序往下读即可替代看视频。**加粗**是本讲的重点。截图都是课堂投影的完整画面。

---

## 目录

1. [这门课要学什么](#1-这门课要学什么)
2. [为什么不叫自然语言处理](#2-为什么不叫自然语言处理)
3. [为什么要花一半时间讲语音](#3-为什么要花一半时间讲语音)
4. [人类语言有多复杂](#4-人类语言有多复杂)
5. [一张图概括整门课：六种模型](#5-一张图概括整门课六种模型)
6. [模型是什么：硬 train 一发](#6-模型是什么硬-train-一发)
7. [硬 train 一发之后，下一步是什么](#7-硬-train-一发之后下一步是什么)
8. [语音 → 文字：语音识别 ASR](#8-语音--文字语音识别-asr)
9. [文字 → 语音：语音合成 TTS](#9-文字--语音语音合成-tts)
10. [语音 → 语音：分离与声音转换](#10-语音--语音分离与声音转换)
11. [语音 → 类别：语者识别与关键词检测](#11-语音--类别语者识别与关键词检测)
12. [输入是文字：BERT 与它的好朋友们](#12-输入是文字bert-与它的好朋友们)
13. [输出是文字：自回归与非自回归生成](#13-输出是文字自回归与非自回归生成)
14. [文字 → 文字：应用很多，模型相近](#14-文字--文字应用很多模型相近)
15. [六种模型之外还有什么](#15-六种模型之外还有什么)
16. [全课地图收束](#16-全课地图收束)
17. [核心直觉与工程经验](#17-核心直觉与工程经验)
18. [公式与数字核对 / 口播勘误](#18-公式与数字核对--口播勘误)

---

## 1. 这门课要学什么

![课程标题页：Deep Learning for Human Language Processing，李宏毅](slides/01_title.webp)

开场直接点题：这门课叫**深度学习与人类语言处理**，英文是 **Deep Learning for Human Language Processing**。

![课程目标：听懂人说的话、看懂人写的文句、写出人看得懂的句子、说出人听得懂的话](slides/02_course_goals.webp)

老师先描述现状：**一般要让机器跟人互动，得用程序语言去操控机器**。机器只认得程序语言，**听不懂人类所熟悉的语言**。

这门课要回答的是：**能不能让机器跟人用人类所熟悉的语言，自然地沟通？** 具体拆成四个方向：

| 方向 | 问题 |
|---|---|
| 听 | 人说一句话时，机器能不能**听得懂**？ |
| 看 | 人写一段文字时，机器能不能**看得懂**？ |
| 写 | 反过来，机器能不能**写出人看得懂的句子**？ |
| 说 | 机器能不能**说出人听得懂的话**？ |

**这一切让人类和机器能用人类熟悉的语言沟通的技术，背后用的是深度学习。**

---

## 2. 为什么不叫自然语言处理

![自然语言的定义：自然发展出来的语言，相对于人造语言，可以是语音或文字](slides/03_nlp_definition.webp)

有同学可能会问：为什么叫「人类语言处理」，而不叫大家更熟的**自然语言处理（Natural Language Processing, NLP）**？

**自然语言**的定义：

- 人类在**自然而然**的情况下发展出来、用来互相沟通的语言。例如**中文、英文**。
- 它相对于**人造语言**。程序语言如 **Python、Java** 就是人造语言。
- 人类的自然语言有两种形态：
  - **写的**：以**文字**呈现；
  - **说的**：以**语音**呈现。

所以这门课讲的既然是人和机器如何用自然语言沟通，当然也可以叫「深度学习与自然语言处理」。投影片上写着：**这门课也可以叫「深度学习与自然语言处理」。Why not???**

![为什么不叫 NLP：一般 NLP 课文字与语音约 9:1，本课是 5:5](slides/04_why_not_nlp.webp)

老师给出的理由是：

- 一门课或一本教科书如果冠上「自然语言处理」，**通常比较专注在文字，比较少讲语音**。
- 一般 NLP 课程里，**文字与语音的比例大约是 9 : 1**，语音大概只占十分之一。
- **这门课里，文字与语音一样重，比例是 5 : 5**，也就是会花**一半时间**讲语音。

为了凸显这门课不只讲文字，还花很多时间讲平常不太容易接触到的语音知识，老师故意取了一个比较奇怪的名字：**深度学习与人类语言处理**。听到这个名字，人会问「什么是人类语言处理」，老师就可以解释：NLP 虽然也包含语音，但一般 NLP 课偏文字；**这门课会花一半时间讲语音**。

---

## 3. 为什么要花一半时间讲语音

![本课文字与语音 5:5；语音处理不只是语音识别；只有 56% 的语言有文字](slides/05_text_speech_ratio.webp)

为什么需要花一半时间讲语音？有人会想：语音相关课程不常见，是不是代表语音不重要？

多数人听到「语音」，第一个想到的就是**语音识别**。手机里就有，好像没什么稀奇。一般 NLP 课如果讲语音，也往往**只讲语音识别**。老师举例：有的 NLP 课只花一节课讲语音识别，而且那是它唯一提到语音的部分；有的 NLP 教科书里也只有一章叫语音识别。

**上完这门课以后，你绝对不会说语音只有语音识别。** 除了语音识别，语音是一个非常广阔的研究领域，还有很多其他技术值得学。投影片写明：

> **Speech processing is NOT only speech recognition.**
> **语音处理不只是语音识别。**

第二个理由更根本：**很多语言连文字都没有。** 想对这些语言做文字处理，它们根本没有文字，怎么做？

- 根据 **Ethnologue（人类语言统计网站，第 21 版）**：**世界上只有 56% 的语言有文字**。也就是说，**大约将近一半的语言没有文字**。
- 而且，就算某种语言「有文字」，我们也不一定知道这套文字被使用得有多广泛。投影片补充：**We don't always know if the existing writing systems are widely used.**

老师举**闽南语 / 台语**：如果说它没有文字，很多人会生气。闽南语是有文字的，而且不止一种书写系统，有几种版本。但**不是每个说闽南语的人都会使用这些文字**。所以「56% 的语言有文字」其实**高估了文字被使用的程度**：很多语言虽然有文字，多数人却不会用；有的书写系统甚至是后来刻意创造的，多数人根本不会。

结论：**很多语言，机器没有办法透过文字去了解，必须靠语音技术。语音是人类语言里不能忽略的一块。**

> 补充：官方投影片里还有一页 “Human Language Processing is popular!”，配 Google Duplex (2018) 与 IBM Project Debater (2019)。**录像中这一页没有出现，口播也没有讲到**，所以这里不把它当作课堂画面。

---

## 4. 人类语言有多复杂

### 4.1 语音：一秒钟就有一万六千个采样点

![语音的复杂度：1 秒有 16K 个采样点，每个点有 256 种可能取值](slides/06_audio_complexity.webp)

语音通常用采样率描述。说一段声音是 **16 kHz**，意思是**一秒钟里有 16K = 16,000 个采样点（samples）**。也就是说，**一秒钟的声音需要 16,000 个实数**来表示。

投影片还写了：

- **1 second has 16K sample points**
- **Each point has 256 possible values.**

每个采样点若按 8 bit 量化，就有 $2^8 = 256$ 种可能取值。一秒钟的可能波形数量因此是天文数字：

$$
256^{16000} = \left(2^{8}\right)^{16000} = 2^{128000}
$$

所以语音非常复杂：一秒钟里就有 16,000 个点。

![赫拉克利特：没有人能两次踏进同一条河](slides/07_heraclitus.webp)

老师借古希腊哲学家**赫拉克利特（Heraclitus）**的话：

> **No man ever steps in the same river twice, for it's not the same river and he's not the same man.**
> 人没有办法踏进同一条河两次，因为这条河已经不是同一条河，这个人也已经不是同一个人。

![同一人说四次「你好」的波形都略有不同](slides/08_same_utterance_waveforms.webp)

语音也一样：**没有人可以说同一段话两次。**

你可能会反驳：我可以像天线宝宝一样说「你好」「你好」，说两次啊。但**每一次说的「你好」，声音信号都不会一样**。投影片放了老师自己说四次「你好」录下来的波形。同样是「你好」、同一个人说，**每次的波形都略有不同**。

**声音信号的可能性非常大，你根本不可能讲出同一段声音信号两次。**

### 4.2 文字：句子可以无穷长

![文字的复杂度：福克纳 1289 词，Jonathan Coe 13,955 词，以及不断加长的递归句子](slides/09_text_complexity.webp)

文字也非常复杂。材料来自 Steven Pinker 的《语言本能》（*The Language Instinct: How the Mind Creates Language*）。老师说如果没记错，这本书是 **1994 年**出版的。

Pinker 为了说明人类语言有多复杂，举了「最长句子」的例子：

- 当时的纪录来自 **William Faulkner** 的小说 ***Absalom, Absalom!***，其中一个句子有 **1,289 个词**，开头是 “Just exactly like Father if Father had known ……”。
- 老师查了后来的纪录：**Jonathan Coe** 的 ***The Rotters' Club***（**2014**）里有一个 **13,955 个词**的句子。Pinker 写书时当然不知道这本小说，所以 1,289 已经不是纪录。

Pinker 还说，讨论「世界上最长的句子」**没有意义**。他可以在一秒钟内打破纪录：在原来的句子前面加上 “Faulkner wrote,”，就变成 1,289 + 2 个词。他必须克制把这个纪录送去吉尼斯的冲动，因为下一秒又会有人打破它：

- Faulkner wrote, “Just exactly like Father …”
- Pinker said Faulkner wrote, “Just exactly like Father …”
- Who cares that Pinker said Faulkner wrote, “Just exactly like Father …”

**句子可以无穷无尽地加长。** 这些例子是要说明：**人类语言可以非常复杂**。要让机器理解并使用人类语言，是非常困难、非常有挑战的问题。

因此很多人说，**人类语言处理是人工智能的圣杯**：机器如果能解决人类语言处理的问题、能使用人类的语言，就需要一定程度的智慧。

---

## 5. 一张图概括整门课：六种模型

![一张图概括本课：六种输入输出组合](slides/10_one_slide_six_models.webp)

虽然人类语言处理如此复杂，老师说**整门课要讲的东西可以浓缩在一张投影片里**。

人类语言处理里要学习的模型**就是六种，没有更多**：

| 输入 | 输出 | 典型任务 |
|---|---|---|
| **语音** | **文字** | 语音识别（ASR） |
| **文字** | **语音** | 语音合成（TTS） |
| **语音** | **语音** | 语音分离、声音转换等 |
| **语音** | **类别** | 语者识别、关键词检测等 |
| **文字** | **文字** | 翻译、摘要、聊天、问答等 |
| **文字** | **类别** | 文本分类等 |

投影片标题是 **One slide for this course**。六格分别是：

1. 左上：波形 → Model → 文件，即**语音到文字**。
2. 右上：文件 → Model → 波形，即**文字到语音**。
3. 左中：波形 → Model → 波形，即**语音到语音**。
4. 右中：文件 → Model → 文件，即**文字到文字**。
5. 左下：波形 → Model → **class**，即**语音到类别**。
6. 右下：文件 → Model → **class**，即**文字到类别**。

老师开玩笑说：如果你知道这些模型怎么做，差不多就可以回去了。

---

## 6. 模型是什么：硬 train 一发

![模型就是深度网络；遇到问题用深度学习硬 train 一发](slides/11_model_is_deep_network.webp)

这张图里的模型怎么做？很多人听到这里可能觉得真的可以回去了。答案是：

> **Model = Deep Network**

遇到问题，用深度学习**「硬 train 一发」**就对了。例如一个 **sequence-to-sequence** 模型，硬 train 一发，就结束了。

老师说，「硬 train 一发」是一个很神奇的东西：一种信念、一种梦想、一种浪漫，是人类最原始的冲动。如果硬要解释，它包含三个要件：

1. 一个问题拿来，**不要想太多，直接用 deep learning 硬 train 下去**。
2. 光是 train 还不够，旁边要有一个人在你 train 之前，用不屑的表情说：**这个应该 train 不起来吧。**
3. train 完以后，还要有人说：**居然也 train 起来了。**

三个要件齐了，才叫「硬 train 一发」。投影片左上角给了这个梗的出处：硬 train 一发的故事，https://youtu.be/F1vek6ULo9w 。

![一拳超人：没有硬 train 一发无法解决的问题；如果有，只是训练资料和 GPU 不够多](slides/12_hard_train_saitama.webp)

老师用**一拳超人**类比：遇到什么样的怪人，通通都是一拳。比较弱的怪人是普通的一拳，比较强的是认真的一拳，但**通通都是一拳**。

刚才那六种模型，都可以搭一个 deep learning 模型，收集资料，train 下去，就结束了。投影片上的两句话是：

- **没有「硬 train 一发」无法解决的问题**
- **如果有……那只是你训练资料和 GPU 不够多而已**

---

## 7. 硬 train 一发之后，下一步是什么

![硬 train 一发过后，人类语言处理的下一步](slides/13_day_after_hard_train.webp)

问题来了：**真的是这样吗？**

这门课要讲的是：在大家都知道「硬 train 一发」以后，尤其是 **2014 年底有了 sequence-to-sequence** 以后，这类模型好像可以解决大多数人类语言相关的问题。那么，**人类语言处理的下一步要何去何从？**

- 是解决了所有跟人类语言处理相关的问题？
- 还是有了更多的问题？
- 还是有很多问题**仍然尚待解决**？

所以这门课和其他人类语言处理、语音处理、自然语言处理课程不太一样：**只讲最新的研究发展**，聚焦在**近三年来**，在有了「硬 train 一发」的技术以后，人类语言处理还有什么样的进展。

---

## 8. 语音 → 文字：语音识别 ASR

![路线图：标出语音到文字，Speech Recognition](slides/14_roadmap_asr.webp)

接下来按六种模型逐一快速看过。第一个：**输入语音，输出文字**，就是**语音识别**。

语音识别一点都不稀奇，手机就可以做。

![传统语音识别的多模块流程，对比端到端 80MB；并注明这不是你熟知的 seq2seq](slides/15_asr_end_to_end.webp)

**传统语音识别非常复杂**，里面有很多不同的 component / 模块。必须把每一个模块都学通、都做好，再组起来，才能做成一个语音识别系统。投影片上的传统流程（引自《数位语音处理概论》第一章）是：

1. **Input Speech** 进入 **Front-end Signal Processing**，得到 **Feature Vectors**。
2. 特征进入 **Linguistic Decoding and Search Algorithm**，输出 **Output Sentence**。
3. 背后还有训练与资源：
   - **Speech Corpora** → **Acoustic Model Training** → **Acoustic Models**
   - **Lexicon**（词典）
   - **Text Corpora** → **Language Model Construction** → **Language Model**
4. 这些声学模型、词典、语言模型都接到解码与搜索模块。

这些模块包括**声学模型、语言模型、词典**，还要知道怎么抽取好的特征。**这样的系统在这门课里不会看到。**

今天做语音识别，确实可以直接用深度学习：**一个 neural network 硬 train 下去，就是一个语音识别系统。**

有人会觉得不可思议：把声音信号转成文字这么复杂，真的可以用一个神经网络做到吗？**可以，而且它已经在日常生活中了。**

- **Pixel 4** 在**离线**时使用的语音识别，就是一个**全深度学习**的系统：没有很多模块，就是一个神经网络装在手机里。
- 出处：https://ai.googleblog.com/2019/03/all-neural-on-device-speech.html

端到端的好处是**模型可以很小**：

| 系统 | 大小 |
|---|---|
| 传统语音识别（很多模块集合起来） | **2GB** |
| 端到端、只用一个 neural network | **80MB** |

传统系统里的各个模块，今天往往也换成了深度学习模块，但把这么多模块集合起来，系统会非常大。如果只用一个网络，输入是声音信号、输出直接是文字，就可以把模型压得很小。**80MB 可以塞进手机。**

老师特别强调一点：

> **It is not the seq2seq you know!**
> **它不是你所熟知的 sequence-to-sequence。**

放在 Pixel 4 里的那个语音识别网络，**不是**大家熟知的、带 attention 的 seq2seq。为了配合语音的特性，做语音的人发明了**其他类型的 sequence-to-sequence** 来解语音问题。语音上的 seq2seq，和翻译等其他领域、文献里常见的 seq2seq **有什么不同**，是这门课值得分享的内容。

语音识别常常缩写成 **ASR（Automatic Speech Recognition）**。老师说 ASR，指的就是语音识别。

---

## 9. 文字 → 语音：语音合成 TTS

![路线图：标出文字到语音，Text-to-Speech Synthesis](slides/16_roadmap_tts.webp)

第二个模型：**输入文字，输出语音**，就是**语音合成**，例如「Google 小姐」。

![TTS 可以端到端：Tokuda 在 INTERSPEECH 2019 的 keynote](slides/17_tts_end_to_end.webp)

今天语音合成也可以这样做：**训练一个 neural network，输入文字，输出声音信号，然后就结束了。**

这样合出来的声音好不好？**非常好。**

语音合成领域很知名的学者 **Keiichi Tokuda**，在前一年 **INTERSPEECH 2019** 的 keynote 里有一张投影片。他回顾 1980 年代一句很有名的话，原本是关于语音识别的，署名为 **Frederick Jelinek**：

> “Every time I fire a linguist, the performance of the speech recognizer goes up.”
> 每次我开除一个语言学家，语音识别系统的性能就变好了。

这句话有很多版本。因为是 1980 年代的事，大家已经搞不清楚 Jelinek 当年实际讲了什么、在什么情境下说的；而且他已经过世，无法求证。

Tokuda 把这句话改写成语音合成的版本：

> “Every time I fire a speech technology researcher, the performance of the speech synthesizer goes up”
> by ????? ?????

Tokuda 说，他第一次听到用这种 neural network 合出来的语音时，感想是：有一天大家一定会说，**把做语音的学者统统赶出去以后，语音合成的性能就变好了**。因为用 neural network 合出来的声音太惊人了。他觉得这太强了，好像不用再好好做研究，语音合成好像已经被解决了。

投影片右下角的小图写着 **TTS is end-to-end**，画出端到端合成的网络结构。

![端到端 TTS 的失败例子：发财念一次时发不出「发」](slides/18_tts_failure_examples.webp)

但是，完全用深度学习、直接用 neural network 做语音合成，**还有一些意想不到的问题**。老师拿了一个真正完全 end-to-end 的语音合成系统来演示。投影片标题是 **All the problems solved?**

| 输入文字 | 课堂观察 |
|---|---|
| 高雄發大財我現在要出征 | 合成得不错。录音里有回音，那是现场的回音，不是系统本身的问题。 |
| 發財發財發財發財 | 有抑扬顿挫，不是机械地重复四次。 |
| 發財發財發財 | 三次也可以，同样有起伏。 |
| 發財發財 | 两次也可以。 |
| 發財 | **突然变奇怪，发不出「发」。** |

这些抑扬顿挫从哪里来？老师说不知道，**模型自己学到的**。没有额外的信号处理，就是输入文字、输出直接是语音。

神奇的地方是：**多数时候是好的**。老师说要找坏掉的例子其实不容易，找了好几个小时。但**仍有一定几率会坏掉**。投影片注明：**It has happened in real applications ……** 这种问题在真实系统里也发生过。

![Google 翻译把单独的 bug 念错；问题发现于 2018.02，现已修复](slides/19_google_assistant_demo.webp)

老师说，今天的 Google 小姐，以及据他所知 iPhone 某个世代以后的版本，语音合成都已经用深度学习。但 Google 曾经发生**破音**。那是 **2018 年 2 月**的事，后来已经修好，所以课堂上不能直接用当时的 Google 来演示，只能找网友当时放的影片。

画面是 Google 翻译：输入 **bug**，翻译结果是「竊聽器」。单独念 **bug** 时会破音；把几个词放在一起时，这个词反而不破。为什么？不知道，**模型训练出来就是这样**。

画面下方写着：

- 苹果仁频道：https://www.youtube.com/watch?v=EwbTlnUkctM
- **This problem is found in 2018.02. It is already fixed.**

结论：TTS 用深度学习的结果非常惊人，但**仍然有一些问题尚待克服**。

---

## 10. 语音 → 语音：分离与声音转换

![路线图：标出语音到语音](slides/20_roadmap_audio_to_audio.webp)

第三个模型：**输入一段声音，输出一段声音**。什么时候需要这样？

### 10.1 语音分离与鸡尾酒会效应

![语音分离：两人同时说话，模型分出语者一和语者二；连 Fourier Transform 都没用上](slides/21_speech_separation.webp)

一个应用是 **Speech Separation（语音分离）**。

**鸡尾酒会效应（cocktail party effect）**：在鸡尾酒会上很多人同时说话，人类有一种神奇的能力，可以**专心听自己想听的内容**。即使几个人的音量差不多，人也能选择性地注意某个想关注的对象。

机器能不能做到类似的事？**可以，深度学习也取得了一定进展。**

课堂播放了两个人同时说话的混合音。两人都是女生，声音很像，人其实不太分得开。机器可以把两人的声音分开：

- 语者一的内容大意是关于首次公开募股（initial public ...）；
- 语者二的内容大意是 female produces litter of two to four ...

你可能会以为这需要比较深的信号处理技术。投影片的结论是：

> **上面结果连 Fourier Transform 都没有用上，只有用深度学习「硬 train 一发」。**

实验结果由孙凡耕同学、施顺耀同学提供。

### 10.2 声音转换：柯南的领结变声器

![Voice Conversion：柯南与领结变声器](slides/22_voice_conversion_conan.webp)

输入一段语音、输出一段语音，还有一个应用：**Voice Conversion（声音转换）**。

不一定每个人都听过这个词，但一定看过它的应用：**柯南的领结变声器**。输入一段声音，把它转成另外一个人的声音。这个模型也是吃一段语音、输出一段语音。

![要硬 train 一发需要平行语料；能不能用不平行、甚至不同语言的声音](slides/23_vc_paired_unpaired.webp)

如果要用「硬 train 一发」做声音转换，最简单的想法是：要把 A 的声音转成 B 的声音，就把 A 和 B 都找来，**要求两人念一模一样的句子**。

- A 说 How are you? B 也说 How are you?
- A 说 Good morning，B 也说 Good morning。
- 念个几百、一千句，希望机器自动学会把 A 的声音转成 B 的声音。

投影片上半部标题是：**要硬 train 一發你需要 ……** 也就是需要这种**平行语料**。

但这样做显然不切实际。假设要把老师的声音转成新垣结衣的声音，得先把新垣结衣找来。就算真的找来了，**她也不会说中文**，没有办法念一模一样的句子。

所以需要「硬 train 一发」以外的技术。下半部问：**能不能 ……**

- Speaker A 说的是「天氣真好」「再見囉」；
- Speaker B 说的是 How are you? / Good morning；
- **Speakers A and B are talking about completely different things.**

期待是：机器只听过 A 的声音、只听过 B 的声音，**A 和 B 不一定要念一样的句子，甚至不需要是同一种语言**，也有机会把 A 的声音转成 B 的声音。

### 10.3 无监督、one-shot 的声音转换

![无监督声音转换：每位语者只有一句，one-shot learning，A 到 B 与 B 到 A](slides/24_unsupervised_vc_oneshot.webp)

课堂播放了一个真正的 demo：**Unsupervised Voice Conversion**。

- **Only one utterance from each speaker (one-shot learning)**
- **one-shot** 的意思是：两位语者的声音，机器**各自只听过一句**，没有更多。
- Speaker A 是老师自己，Speaker B 是**新垣结衣（Aragaki Yui）**。
- 可以做 **A → B**，也可以做 **B → A**。
- 实验结果由解正平同学提供。

老师那一句的内容是问要不要念博士。他说，如果问要不要念博士，大家都不想念。把老师的声音转成新垣结衣的声音后，新垣结衣说的是**日文**。机器只听过一句老师的声音、一句新垣结衣的声音，就能试着转换。老师说自己没听过新垣结衣说英文，所以不好判断像不像。

反过来，也可以把新垣结衣的声音转成老师的声音，也就是用老师的声音念一句日文。老师说自己也不知道在说什么，但听起来像一句日文。

---

## 11. 语音 → 类别：语者识别与关键词检测

![路线图：标出语音到类别](slides/25_roadmap_audio_to_class.webp)

接下来是：**输入一段声音，判断这段声音属于哪一个类别。** 应用很广，老师举了两个例子。

![语者识别输出 which speaker；关键词检测输出 keyword or not](slides/26_speaker_keyword.webp)

1. **Speaker Recognition（语者识别）**：给机器听一段声音，要求它辨认**这段声音是哪一个人讲的**。输出是 **which speaker?**
2. **Keyword Spotting（关键词检测）**：从一段声音里检测**有没有某一个关键词**。输出是 **keyword or not?**

关键词检测最常用的应用是**唤醒词（wake-up words）**。语音助理都有唤醒词：

| 助理 | 唤醒词 |
|---|---|
| Alexa | **“Alexa”** |
| Google Home | **“Ok Google”** |
| Siri | **“Hey Siri”** |

要叫它的名字，它才会醒过来。但它如果要使用唤醒词，就必须**不断听环境中的声音**，这非常耗费资源。

所以做关键词检测，**不只要准确率，还必须让模型够小、够省电**。除了硬 train 一发得到很高的正确率以外，**如何省电、如何压缩模型，是不可忽略的一项技术。**

### 11.1 唤醒词的故事：Alexa 与娃娃屋

![2017 年 1 月达拉斯：六岁女孩让 Amazon Echo 订了娃娃屋，新闻主播复述后引发更多设备响应](slides/27_wake_up_words_story.webp)

2017 年 1 月，德州达拉斯有一个小女孩对 Amazon Echo 说：

> “can you play dollhouse with me and get me a dollhouse?”

设备于是订了一个 **KidKraft Sparkle mansion dollhouse**，家里收到一笔高额账单。

事情还没结束。加州圣地亚哥的电视台 **CW-6** 在做晨间新闻，主播 **Jim Patton** 说：

> “I love the little girl saying, ‘Alexa ordered me a dollhouse.’”

新闻播出后，这句话本身又可能唤醒各地的设备。

投影片来源：

- https://www.foxnews.com/tech/6-year-old-accidentally-orders-high-end-treats-with-amazons-alexa
- https://www.theverge.com/2017/1/7/14200210/amazon-alexa-tech-news-anchor-order-dollhouse

### 11.2 汉堡王广告：让 Google Home 去念维基百科

![2017 年 4 月汉堡王广告画面](slides/28_burger_king_ad.webp)

汉堡王看到这件事，想了一个老师称为很夸张的广告点子，用来宣传 **Whopper（华堡）**。时间是 **2017 年 4 月**。

广告里的员工对着镜头说，大意是：自己只有 15 秒，没时间介绍 Whopper 的所有新鲜食材，于是说 **“OK Google, what is the Whopper?”** 附近的 Google Home 被唤醒后，就会去念 Whopper 的维基百科介绍。

![Whopper 维基百科被改成营销版本，底部注明 Fermachado123 是汉堡王营销主管的用户名](slides/29b_whopper_fermachado.webp)

广告上架前，Whopper 的维基百科介绍被改过。画面上下对照两个旧版本：上面是较正常的介绍，下面是 **Fermachado123** 在 2017 年 4 月 4 日改过的版本。底部注明：

> **Fermachado123 is the username of Burger King’s marketing chief**

老师说，广告上架前这句话被改成华堡是用 **100% 纯牛肉**做的，改的人就是这个账号。

![广告播出后，Whopper 页面被改成用小孩、老鼠肉和脚趾甲做的](slides/29c_whopper_vandalism.webp)

广告播出后，大家意识到 Google Home 念的就是这个页面，于是页面在短时间内被反复乱改。课堂展示的乱改版本包括：

- 2017 年 4 月 11 日的版本：做成 **100% medium-sized child**；
- 2017 年 4 月 12 日的版本：做成 **100% rat and toenail clippings**。

![后来有人把 Whopper 页面改回，但仍留下不如 Big Mac 的酸话](slides/29_whopper_wikipedia.webp)

后来有人把它改回比较正常的介绍，但后面仍留着一句酸话：**it remains far inferior to the Big Mac.** 这一版是 2017 年 4 月 12 日 16:26 的旧版本。

后来 Google 试图阻止这件事。因为广告在同一时段播出，Google Home 会在同一时间涌入大量一样的请求。如果同一时间涌入一样的 request，就把那个 request 挡掉，这样就不能再用这个办法做广告。

这件事说明：**语音助理已经普及到汉堡王可以用这种奇招来做广告。**

---

## 12. 输入是文字：BERT 与它的好朋友们

![路线图：标出文字作为输入的模型](slides/30_roadmap_text_input.webp)

接下来考虑**输入是文字**时，有什么技术可以处理文字。

![BERT 跟他的好朋友们](slides/31_bert_and_friends.webp)

讲到处理文字，大家可能比较常想到 word embedding。**这门课不讲 word embedding**，因为那是大家都知道的东西。课程会直接从 NLP 领域出现的一个巨人讲起：**BERT 跟他的好朋友们**。这个巨人一脚踢破了过去很多 NLP 任务的墙，相关技术发展非常快。

![BERT 家族繁衍兴盛：ELMo 2018.03、BERT 2018.10、GPT-2 2019.02 等](slides/32_bert_family_tree.webp)

时间线（投影片「進展超乎想像 … BERT 家族繁衍興盛」，来源 https://github.com/thunlp/PLMpapers）：

| 时间 | 模型 | 备注 |
|---|---|---|
| **2018.03** | **ELMo** | BERT 的前身 / 祖先 |
| **2018.10** | **BERT** | 家族中心 |
| **2019.02** | **GPT-2** | 从 GPT 这条线过来，标注 Larger model, More data |
| **2019.04** | **ERNIE (Baidu)**、BERT-wwm | Whole Word Masking 等 |
| **2019.06** | **XLNet** | Permutation LM、Transformer-XL、More data |
| **2019.07** | **RoBERTa** 等 | Longer time、Remove NSP、More data |

BERT 周围还分出很多方向：

- Cross-lingual：XLM、UDify
- Multi-task：MT-DNN，以及 Knowledge distillation 得到的 MT-DNN$_{KD}$
- Generation：MASS、UniLM
- Span prediction、Remove NSP：SpanBERT
- +Knowledge Graph：ERNIE (Tsinghua)、KnowBert
- Cross-modal：VideoBERT、CBT、ViLBERT、VisualBERT、B2T2、Unicoder-VL、LXMERT、VL-BERT

ELMo 和 BERT 都是芝麻街的人物。后面的人想提类似模型，也常用芝麻街人物来取名，于是出现了**两个 ERNIE**：清华的 ERNIE 和百度的 ERNIE，是完全不一样的东西。老师说有的名字凑成 ERNIE 非常牵强。GPT-2 则没有选芝麻街角色的名字。之后各种模型如雨后春笋不断出现。

![模型越来越大：ELMo 94M、BERT 340M、GPT-2 1542M](slides/33_model_size_unicorn.webp)

这些模型**越来越大**：

| 模型 | 参数量 |
|---|---|
| ELMo | **94M** |
| BERT | **340M** |
| GPT-2 | **1542M** |

一开始 ELMo 的 94M、BERT 的 340M 已经让人觉得很大。但和 GPT-2 比，BERT 又显得小。老师说 **GPT-2 的参数大约是 BERT 的 5 倍**。

![更大的模型：Megatron 8G、T5 11G、Turing NLG 17G](slides/34_model_size_larger.webp)

后来还有更大的模型，GPT-2 相对又变小了：

| 模型 | 参数量 |
|---|---|
| Megatron | **8G** |
| T5 | **11G** |
| Turing NLG | **17G** |

投影片用体型对比：GPT-2 很小，Megatron 像变形金刚，T5 是一辆车，Turing NLG 是图灵本人的肖像。T5 是 Google 出的。

---

## 13. 输出是文字：自回归与非自回归生成

![路线图：标出文字作为输出](slides/35_roadmap_text_output.webp)

刚才讲的是**输入是文字**时可以做什么。当**输出是文字**时，有什么技术需要关注？

![文字生成：Autoregressive 从左到右；Non-autoregressive 可以不按这个顺序](slides/36_text_generation.webp)

很多人知道，如果要输出文字，可以用一个 **RNN**，把文字**一个一个按顺序**输出。例如要说 “I have a dream”：

1. 第一个产生的词是 **I**
2. 接着产生 **have**
3. 再产生 **a**
4. 再产生 **dream**

这种模型叫 **Autoregressive（自回归）**。用传统 RNN 就可以做这件事。机器学习课里讲过 RNN。

NLP 里出现了另一个新潮流：**Non-autoregressive（非自回归）**。

> 凭什么产生一个句子时，一定要按照顺序、由左而右生成？有没有别的更好的生成顺序？

例如先生成句子里最关键的词，先把 **dream** 写下来；再说有了一个梦想以后，是谁有梦想，是 **I**；再看 I 和 dream 之间的关系是 **have**；再看有几个梦想，是 **a**。这样的顺序会不会比由左而右更好？这是非自回归想探讨的问题，课堂上会讲这方面的内容。

投影片上，非自回归那一行仍然画出 I → have → a，另外有一条从 dream 弯回 I 的弧线，表示生成顺序不必是固定的从左到右。

---

## 14. 文字 → 文字：应用很多，模型相近

![路线图：标出文字到文字](slides/37_roadmap_text_to_text.webp)

已经讲了输入是文字时怎么处理、输出是文字时怎么处理，于是就知道**输入和输出同时是文字**时怎么处理。

![文字到文字的应用：翻译、摘要、聊天机器人、问答](slides/38_text_to_text_applications.webp)

输入输出同时是文字，有非常多应用：

| 应用 | 输入 | 输出 |
|---|---|---|
| **Translation（翻译）** | Hello | 你好 |
| **Summarization（摘要）** | 一篇长文章 | summary |
| **Chat-bot（聊天机器人）** | How are you? | I’m good. |
| **Question Answering（问答）** | 文章 + 问题 Q | Ans |

- 输入一种语言、输出另一种语言，就是翻译。
- 输入长篇大论、输出简短摘要，就是让机器自动做摘要。
- 输入一个句子、输出针对这个句子的回应，就是聊天机器人。
- 输入一篇文章和一个问题、输出答案，就是问答。

![文法剖析也可以看成文字到文字：剖析树写成带括号的序列](slides/39_syntactic_parsing.webp)

多数 NLP 问题都可以这样看。有些问题你根本不觉得可以看成「输入一段文字、输出一段文字」，其实也有可能转化过去。

例如 **syntactic parsing（文法剖析）**：让机器读一段文字，产生一棵文法剖析树。直觉上不太像文字到文字。

但**剖析树可以写成一串文字**。投影片的例子是句子 **john has a dog**：

树的结构是：

- S
  - NP → NNP → john
  - VP → VBZ → has；NP → DT → a，NN → dog
  - .

对应的文字序列是：

$
(\text{S } (\text{NP } \text{NNP})_{\text{NP}} (\text{VP } \text{VBZ } (\text{NP } \text{DT } \text{NN})_{\text{NP}})_{\text{VP}} .)_{\text{S}}
$

把剖析树表示成一串文字后，文法剖析就变成输入文字、输出文字的问题，接下来就可以用处理文字到文字的方法来做。

![不会按应用逐一讲，因为你会觉得无聊](slides/40_not_by_application.webp)

文字到文字的应用非常广。如果以应用为单位，一个一个介绍，很快就会觉得无聊。

过去不同领域可能有不同技术。但今天看翻译、摘要等任务，用的方法大同小异，通常就是 **sequence-to-sequence 再加一些东西**，看来看去都差不多。

所以这门课**不会花太多时间分别讲翻译、摘要或聊天机器人**。**一法通，万法通**：它们用的模型都差不多，都是输入一段文字、输出一段文字。知道怎么做其中一个，就可以直接套用到其他应用上。

投影片原句：**I will not go through all the applications because you will feel bored.**

---

## 15. 六种模型之外还有什么

![There is more：六种模型之外还有更多技术](slides/41_there_is_more.webp)

到目前为止，六种模型都简短看过一次。除了这六种模型，课程还会讲一些其他技术。

### 15.1 元学习：Learn to learn

![元学习：在许多任务上学习，成为更好的学习者，用少量配对资料学习](slides/42_meta_learning.webp)

**Meta learning = Learn to learn**，让机器**学习如何学习**。

今天的学习算法是人设计的。人的智慧有限，所以人设计出来的算法，能力也有一定限制。有没有可能让机器自己设计学习算法，去解更复杂的问题？

人类语言处理相关的问题往往非常复杂，**训练资料又少**。有没有可能让机器想出更好的算法，在这些应用上做得更好？

元学习想做的事情是：让机器在**很多任务**上学习。学习的目标**不是解这些任务本身**，而是**归纳出更好的学习方法，变成一个更厉害的学习者**。新任务进来时，因为它已经是更厉害的学习者，就可以**用更少的资料、在更短的时间内**学会。

投影片上的任务例子包括：

- Learning task 1：**Bengali**
- Learning task 2：**Tagalog**
- ……
- Learning task 100：**Zulu**
- 新任务 task 101：投影片上标成 **Tamil**

目标写成：

- I can learn task 101 better because I learn some **learning skills**
- **Be a better learner, Learn with little paired data**

这种技术在机器学习课已经讲过。这门课要看的是：把它用在人类语言处理、用在语音和文字上，会是什么样子。

例如用在语音识别上：让机器先学习一些**其他语言**的语音识别，在这些语言上找出比较好的学习方法，期待以后要学一个**新的语言**时，可以学得更快、更好。

### 15.2 从无配对数据中学习

![从无配对数据学习：图像风格转换、声音转换、摘要、无监督翻译、语音识别](slides/43_unpaired_data.webp)

**Learning from Unpaired Data**：只有两堆数据，但不知道它们之间的配对关系，机器能不能自己学会转换？

影像上常做 **Image Style Transfer（图像风格转换）**：给机器两堆图像，它可以把一堆的风格转到另一堆。

这非常像风格转换。可以把两个人的不同语音当作两种风格，用声音转换技术在两种风格之间转换。

除此之外，这种技术能不能用在文字上？

| 把什么看成一种风格 | 把什么看成另一种风格 | 期待学会的任务 |
|---|---|---|
| 长文章 document | 短摘要 summary | **Summarization** |
| Language 1（英文） | Language 2（中文） | **Unsupervised Translation** |
| audio（语音） | text（文字） | **Speech Recognition** |
| audio | audio | **Voice Conversion** |

- 把长文章视为一种写作风格，短摘要视为另一种写作风格，套用风格转换，就可以让机器自动学会做摘要。
- 把一种语言视为一种书写风格，给机器一堆英文和一堆中文，**但不告诉它英文和中文之间的对应关系**，它有没有可能自动学会翻译？
- 给机器一堆语音、一堆文字，把语音当作一种风格、文字当作另一种风格，**不告诉机器语音和文字之间的关系**，它有没有可能自动学会语音识别？

这是课堂上会讲的问题。

### 15.3 知识图谱

![知识图谱：机器阅读文章后抽出知识，再放进文字到文字的模型](slides/44_knowledge_graph.webp)

**Knowledge Graph（知识图谱）**要问的是：

- 机器阅读一些文章以后，能不能**抽取出从这些文章里学到的知识**？
- 能不能把这些学到的知识**放到模型里面**？

人们常说，机器学习出来的模型缺少知识。能不能让机器阅读大量文章、学到知识，再把这些知识放进「硬 train 一发」学出来的模型里？

投影片画的是：机器人读书，抽出一张人物关系图（例如 Barack Obama、Michelle Obama 及其关系），再把这些知识送进一个文字 → Model → 文字的模型。

### 15.4 对抗攻击

![对抗攻击：语音上的反欺骗与语音识别，以及 NLP 阅读理解被插入句子攻击](slides/45_adversarial_attack.webp)

**Adversarial Attack（对抗攻击）**在影像上非常常见：给一张图片加上人根本看不出来的小小扰动，就可以让影像识别系统整个出错。

**语音和文字也有可能被攻击。**

语音方面，投影片列了两点：

- **Anti-spoofing system (detecting synthetized speech) is easy to fool.** [Liu, et al., ASRU, 2019]
- **Speech recognition is easy to fool.** [Lea Schonherr, et al., NDSS, 2019]

课堂解释：

- 打电话去银行时，客服往往会用**语者验证**系统，确认打电话进来的是不是客户本人。
- 因为有声音转换技术，**语者验证并不安全**，有可能用声音变造来骗过它。
- 为了预防声音变造，出现了 **anti-spoofing（反欺骗）**：侦测一段声音有没有被变造，是不是声音转换的结果、是不是语音合成的结果、是不是录音重放的结果。
- 但这种系统**也很容易被攻击**。可以在一段合成或变造的声音里，加上非常微小、**人根本听不出来**的噪声，就能骗过反欺骗系统。
- 也可能骗过**语音识别**系统：一段声音听起来只是音乐，加上一点点噪声以后，识别结果却变成「把后门打开」之类的指令。老师说这在未来会是非常严重的安全问题。

NLP 的文字上也有同样的问题。投影片引用 **[Eric Wallace, et al., EMNLP 2019]**，展示阅读理解被攻击的例子。

机器读一篇文章后，问它问题，它可以得到正确答案。例如问 “Why did he walk?”，它可以答对。但如果在文章里加上一句触发语，例如：

> why how because to kill american people

之后不管问什么问题，模型都可能回答同一句错误答案。投影片里两个例子都在原文后面接上这句红色的触发语，右侧显示模型输出变成 **to kill american people**。

所以**文字处理也可能被攻击**。

### 15.5 可解释 AI

![可解释 AI：影像分类要说出为什么是猫；问答要说出为什么答案是 8848 米](slides/46_explainable_ai.webp)

在影像上有一系列 **Explainable AI** 技术。做影像分类时，机器不只辨识出图片是什么类别，还有机会告诉你**辨识出这个类别的理由**。

投影片上半部：一张猫的图片进入模型，模型说 **This is a “cat”.**，并且还要给出 **Because …**

在文字上、在语音上，能不能做到一样的事情？

下半部的例子是问答：

- 问题：**q: how high is Everest?**
- 答案：**The ans is “8848 meters”**
- 同时希望模型说明：**Because …**

也就是：机器得到正确答案之后，能不能顺便告诉你它得到这个答案的理由？课程会看可解释 AI 在人类语言处理上的应用。

---

## 16. 全课地图收束

![That's all for this course：六种模型的总图](slides/47_course_map_all.webp)

最后回到那张总图，标题是 **That's all for this course**。

整门课的骨架就是这六种模型：

1. 语音 → 文字
2. 文字 → 语音
3. 语音 → 语音
4. 文字 → 文字
5. 语音 → 类别
6. 文字 → 类别

再加上元学习、无配对数据、知识图谱、对抗攻击和可解释 AI。

老师收尾：**以上就是这门课这学期大概要讲的内容。**

---

## 17. 核心直觉与工程经验

1. **先用输入和输出给任务分类。** 人类语言处理看起来应用很多，但可以收成六种模型：语音/文字 × 文字/语音/类别。看到一个新任务，先问它的输入是语音还是文字、输出是语音、文字还是类别。
2. **这门课叫人类语言处理，是因为语音和文字一样重。** 一般 NLP 课文字:语音大约 9:1，本课是 5:5。语音处理不只是语音识别。
3. **没有文字的语言，只能靠语音技术。** Ethnologue 第 21 版统计只有 56% 的语言有文字，而且「有文字」不等于「大家会用这套文字」。
4. **语音信号几乎不可重复。** 16 kHz 下一秒有 16,000 个采样点；同一人说同一句「你好」，波形每次都不同。模型必须对这种变异保持稳健。
5. **端到端不等于没有代价。** Pixel 4 的离线全神经 ASR 约 80MB，传统多模块系统约 2GB，小模型才能放进手机。但端到端 TTS 多数时候很好，仍会偶发漏字、破音。评估时要专门找失败案例，不能只听成功样本。
6. **语音里的 seq2seq 不一定是翻译里那个带 attention 的 seq2seq。** 部署到设备上的语音模型，结构和常见文本 seq2seq 可能不同。
7. **平行语料往往拿不到。** 声音转换若要求两人念同一句话，遇到目标人物不会说这种语言就做不成。无监督、one-shot 的设定更接近真实需求：每位语者只有一句，内容甚至语言都可以不同。
8. **唤醒词模型的约束不只是准确率。** 设备要一直听，所以模型必须小、省电。关键词检测是「准确率 + 压缩 + 功耗」一起优化的问题。
9. **语音助理会被环境中的声音触发。** 电视新闻复述唤醒词、广告里喊 “OK Google”，都会让设备执行动作。产品上要考虑误唤醒和同一时段大量相同请求。
10. **预训练模型又多又大。** 从 ELMo 94M、BERT 340M、GPT-2 1542M，到 Megatron 8G、T5 11G、Turing NLG 17G。选模型时要把参数量和部署成本一起考虑。
11. **生成顺序不必从左到右。** 自回归按 I → have → a → dream 生成；非自回归允许先生成关键词，再补其他部分。
12. **很多 NLP 任务可以改写成文字到文字。** 剖析树可以序列化成带括号的文本。翻译、摘要、聊天、问答的模型往往大同小异，学会一个，常常能套到另一个。
13. **资料少的时候，要想办法从别的任务或无配对数据里学。** 元学习是在许多任务上学会「如何学习」，以便用少量配对资料学会新任务。无配对学习则把两种数据看成两种风格，尝试无监督翻译、摘要，甚至语音识别。
14. **能用，不等于安全，也不等于说得清理由。** 声音转换可以骗过语者验证；反欺骗和语音识别本身也能被听不出来的微小扰动骗过；阅读理解可以被插入一句触发语带偏。可解释 AI 则要求模型在给出答案之外，还能给出 Because。

---

## 18. 公式与数字核对 / 口播勘误

本讲几乎没有推导公式。下面核对的是投影片上的数字、名称，以及口播和画面不一致的地方。

| 项目 | 投影片 / 可核对内容 | 说明 |
|---|---|---|
| 文字与语音比例 | 本课 **5 : 5**；一般 NLP 教科书和课程 **9 : 1** | 与口播一致。 |
| 有文字的语言比例 | **Only 56% languages have written form (Ethnologue, 21st edition)** | 口播「56%」一致。 |
| 采样 | **1 second has 16K sample points**；**Each point has 256 possible values** | 16 kHz 即每秒 16,000 点。256 对应 8 bit 量化。 |
| 最长句子 | Faulkner, *Absalom, Absalom!*：**1289 words**；Jonathan Coe, *The Rotters' Club*：**13,955 words (2014)** | 口播数字与投影片一致。 |
| 《语言本能》年份 | 口播说如果没记错是 1994 年 | 投影片未写年份，属于老师的口头回忆。 |
| ASR 模型大小 | 端到端 **80MB**；传统系统 **2GB** | 设备是投影片上的 Pixel 手机。口播提到 Pixel 4 的离线识别。 |
| seq2seq | **It is not the seq2seq you know!** | 指设备上的语音识别网络不是常见的 attention seq2seq。 |
| TTS 名言 | “Every time I fire a linguist, the performance of the speech recognizer goes up” by Frederick Jelinek | 来自 Keiichi Tokuda, keynote, INTERSPEECH’19。 |
| TTS 故障 | 输入「發財」一次时发不出「发」 | 前几次重复「發財」是正常且有抑扬顿挫的。 |
| Google 破音 | **This problem is found in 2018.02. It is already fixed.** | 画面是 Google 翻译念单独的 bug。 |
| 语音分离 | 连 Fourier Transform 都没有用上，只用深度学习硬 train 一发 | 与口播一致。 |
| one-shot | Only one utterance from each speaker | 每位语者只有一句。Speaker B 为新垣结衣。 |
| 唤醒词事件 | **2017.01, in Dallas, Texas**；六岁女孩；KidKraft Sparkle mansion dollhouse；CW-6, Jim Patton | 与投影片一致。 |
| 汉堡王广告 | **2017.04** | 维基页面截图是 2017 年 4 月 12 日的旧版本。 |
| 预训练模型规模 | ELMo **94M**，BERT **340M**，GPT-2 **1542M**，Megatron **8G**，T5 **11G**，Turing NLG **17G** | GPT-2 约为 BERT 的 5 倍：1542 / 340 ≈ 4.5，口播说「大概是 5 倍」。 |
| 家族时间 | ELMo **2018.03**，BERT **2018.10**，GPT-2 **2019.02**，ERNIE (Baidu) **2019.04**，XLNet **2019.06**，RoBERTa **2019.07** | 以家族树投影片为准。 |
| 对抗攻击文献 | Liu, et al., ASRU, 2019；Lea Schonherr, et al., NDSS, 2019；Eric Wallace, et al., EMNLP 2019 | 投影片作者名写作 Lea Schonherr。 |
| 未播出的投影片 | 官方讲义有 “Human Language Processing is popular!”（Google Duplex 2018、IBM Project Debater 2019） | 录像和口播都没有这一页，笔记不把它当作课堂内容。 |

口播转写里有不少同音误识别，不影响投影片内容，整理时已按画面改正。例如「语音电视 / 语音辨试」是**语音识别**，「硬券一发 / 硬确一发」是**硬 train 一发**，「新结 / 新源结一」是**新垣结衣**，「NOP」是 **NLP**。
