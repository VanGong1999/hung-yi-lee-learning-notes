# 李宏毅《DLHLP 2020》第 13 讲：Speech Synthesis (1/2) — Tacotron 完整学习笔记

> **课程信息**：台湾大学《Deep Learning for Human Language Processing (DLHLP 2020)》第 13 讲
> **视频标题**：[DLHLP 2020] Speech Synthesis (1/2) - Tacotron
> **主讲人**：李宏毅（Hung-yi Lee）
> **视频链接**：https://www.youtube.com/watch?v=DMxKeHW8KdM
> **视频时长**：48:35

![封面：Speech Synthesis](slides/01_title_speech_synthesis.webp)

---

## 目录

1. [课程定位与本讲大纲](#1-课程定位与本讲大纲)
2. [End-to-End 之前的语音合成发展脉络](#2-end-to-end-之前的语音合成发展脉络)
   - 2.1 [早期硬件与计算机语音合成：VODER (1939) 与 IBM 704 (1961)](#21-早期硬件与计算机语音合成voder-1939-与-ibm-704-1961)
   - 2.2 [拼接式语音合成（Concatenative Approach）](#22-拼接式语音合成concatenative-approach)
   - 2.3 [参数化统计语音合成（Parametric Approach / HTS）](#23-参数化统计语音合成parametric-approach--hts)
   - 2.4 [深度学习模块化过渡：Deep Voice（两栖类时代）](#24-深度学习模块化过渡deep-voice两栖类时代)
3. [Tacotron：真正的 End-to-End 语音合成](#3-tacotron真正的-end-to-end-语音合成)
   - 3.1 [论文背景、命名彩蛋与先驱工作对比](#31-论文背景命名彩蛋与先驱工作对比)
   - 3.2 [Two-Stage 管线与 Tacotron 整体架构](#32-two-stage-管线与-tacotron-整体架构)
   - 3.3 [Encoder：隐式承担 Grapheme-to-Phoneme 与 CBHG 结构](#33-encoder隐式承担-grapheme-to-phoneme-与-cbhg-结构)
   - 3.4 [Attention：隐式建模 Duration 与单调对齐（Monotonic Alignment）](#34-attention隐式建模-duration-与单调对齐monotonic-alignment)
   - 3.5 [Decoder：Reduction Factor、Pre-net Dropout 与 Stop Token](#35-decoderreduction-factorpre-net-dropout-与-stop-token)
   - 3.6 [Post-processing、双 Loss 训练与 Vocoder（Griffin-Lim vs WaveNet）](#36-post-processing双-loss-训练与-vocodergriffin-lim-vs-wavenet)
4. [Tacotron 评测结果与关键消融实验（MOS）](#4-tacotron-评测结果与关键消融实验mos)
   - 4.1 [评测指标 MOS（Mean Opinion Score）与 v1/v2 对比](#41-评测指标-mosmean-opinion-score与-v1v2-对比)
   - 4.2 [Vocoder 决定性作用与训练数据分布匹配实验](#42-vocoder-决定性作用与训练数据分布匹配实验)
5. [工程实践重磅技巧：Inference 阶段必须保留 Pre-net Dropout](#5-工程实践重磅技巧inference-阶段必须保留-pre-net-dropout)
6. [实战案例：用 Tacotron 做闽南语（台语）语音合成](#6-实战案例用-tacotron-做闽南语台语语音合成)
7. [核心直觉与工程经验](#7-核心直觉与工程经验)
8. [公式与数字核对 / 口播与 PPT 勘误](#8-公式与数字核对--口播与-ppt-勘误)

---

## 1. 课程定位与本讲大纲

在《DLHLP 2020》前面的课程中，我们已经学过了人类语言处理的两大类任务：

- **输入声音、输出文字**：**语音辨识（Automatic Speech Recognition, ASR）**（第 2–8 讲）。
- **输入声音、输出声音**：**语音转换（Voice Conversion）**与**语音分离（Speech Separation）**（第 9–12 讲）。

从本讲开始，课程进入第三大核心任务——**语音合成（Speech Synthesis）**，即 **Text-to-Speech（TTS）**：**输入一段文字，输出对应的自然语音波形**。

![课程地图：Text-to-Speech TTS 定位](slides/02_course_map_tts.webp)

整个语音合成模块（共两讲，本讲为第 1/2 讲）的大纲分为四个部分：

1. **TTS before End-to-end**：在“End-to-End 一发入魂（硬 train 一发）”时代到来之前，人们如何一步步实现语音合成（早期电路、拼接法、参数法、模块化深度学习）。
2. **Tacotron: End-to-end TTS**：深入剖析端到端神经语音合成的里程碑模型 **Tacotron** 与 **Tacotron 2** 的完整架构、训练细节、评测数据与推理技巧。
3. **Beyond Tacotron**（下一讲预告）：后 End-to-End 时代针对自回归慢、注意力不稳定等痛点的演进（如 FastSpeech 等）。
4. **Controllable TTS**（下一讲预告）：如何控制 TTS 合成特定说话人、情感、韵律与风格的声音。

![本讲大纲 Outline](slides/03_outline.webp)

---

## 2. End-to-End 之前的语音合成发展脉络

如今深度学习几乎把所有语音任务都变成了 **End-to-End（端到端，李老师戏称“硬 train 一发”）**，但在端到端神经 TTS 诞生之前，语音合成走过了长达数十年的演进历程。理解这段历史，才能真正看懂 **Tacotron 到底省掉了哪些复杂模块、又隐式接管了哪些核心物理与语言学问题**。

### 2.1 早期硬件与计算机语音合成：VODER (1939) 与 IBM 704 (1961)

早在 18 世纪就有人用机械装置尝试模拟人类发声，而目前可考且留有影像资料的最早电子语音合成演示，是 **1939 年纽约世界博览会（New York World's Fair）**上展示的 **VODER（Voice Operating Demonstrator）**。

- **工作原理**：VODER 内部没有任何留声机唱片或预录语音，而是纯粹利用电话工程中的**电子电路（滤波器与声带振动模拟电路）**来发声。
- **操作方式**：操作员像弹**电子琴**一样，用双手按压琴键、并用脚踏板控制音高（pitch），实时“演奏”出不同音素和语调。
- **课堂演示内容**：视频中主持人让操作员分别用无感情的平调说 *"She saw me"*，再通过重音和语调变化分别回答 *"Who saw you?"*（重读 **She**）和 *"Whom did she see?"*（重读 **me**），展示了纯靠声学参数操控即可表达语用重音。

![VODER 1939 电子琴式语音合成器](slides/04_voder_1939.webp)

进入电子计算机时代后，最具代表性的早期里程碑出现在 **1961 年的贝尔实验室（Bell Labs）**：**John Larry Kelly Jr.**（与 Carol Lochbaum 等人合作）使用一台 **IBM 704** 大型机实现了计算机语音合成，这也是**人类历史上最早让计算机“唱歌”的演示**。

- **课堂演示内容**：IBM 计算机先朗读了亚历山大·贝尔发明电话时的名言 *"Mr. Watson, come here, I want you"*、莎士比亚《哈姆雷特》独白 *"To be, or not to be, that is the question..."*，随后用机械感十足的音高与节奏唱出了经典歌曲 ***Daisy Bell***（*"Daisy, Daisy, give me your answer do..."*）。
- **科幻彩蛋与延伸**：
  - 著名科幻电影《**2001 太空漫游（2001: A Space Odyssey）**》中的人工智能电脑 **HAL 9000**（中文译作“哈尔”），其名字正是将 **IBM** 三个字母各向前减一位（$I \to H,\; B \to A,\; M \to L$）致敬而来；电影中 HAL 被人类拔掉记忆模块临死前唱出的最后一首歌，正是它学会的第一首歌 *Daisy Bell*，直接致敬了 1961 年 IBM 贝尔实验室的这段演示。
  - 李老师还幽默点评道：**今天的神经 TTS 合成的声音已经太像真人、缺乏“机器感”了**，甚至可能让人产生恐怖谷效应；未来说不定会催生“复古语音合成（Retro TTS）”，用 Voice Conversion 故意把完美人声转回机械音。此外，老师顺带回忆了在硅谷计算机历史博物馆看到老工程师现场演示 IBM 打卡大型机的经历，调侃 50 年后自己可能也要去科工馆捧着一张带风扇的 **RTX 2080 Ti** 给年轻人展示“远古人类居然用手写 `import tensorflow` 而非用自然语言写程序”（笑称“虽然现在教授已经都在用自然语言写程序了”）。

![IBM computer 1960s 贝尔实验室语音合成演示](slides/05_ibm_1960s.webp)

### 2.2 拼接式语音合成（Concatenative Approach）

在深度学习普及之前，**绝大多数商用语音合成系统（如早期导航、电话语音客服、离线手机 TTS）最常用的主流技术是拼接式方法（Concatenative Approach / Unit Selection）**。

![Concatenative Approach 拼接式语音合成原理](slides/06_concatenative_approach.webp)

- **核心思想**：极其直观——预先录制并建立一个**极其庞大的语音片段数据库（Large Speech Database）**，里面切分保存了大量不同音素、音节或词语的真实录音片段。当需要合成句子（例如“你好吗”）时，直接去数据库里挑出一个“你”、一个“好”、一个“吗”，按顺序拼接在一起输出。
- **为什么并不像听起来那么简单？** 直接把孤立的语音片段硬拼在一起，会在拼接边界处出现明显的**音高跳变、音色断层、停顿生硬与不自然感**（就像网络上把政客讲话剪辑成鬼畜视频那样）。因此，拼接式 TTS 的核心研究问题转化为一个**动态规划 / 路径搜索优化问题**，需要在庞大的候选库中最小化两项代价之和：
  1. **目标代价（Target Cost，$C_t$）**：选出来的候选录音片段 $u_i$ 与当前目标上下文 $t_i$（所需音素、重音、时长、前后协同发音环境）的匹配程度。
  2. **拼接代价（Concatenation Cost，$C_c$）**：相邻两个被选出的片段 $u_{i-1}$ 和 $u_i$ 接在一起时，在声学特征（频谱包络、基频 $F_0$、能量）上的平滑过渡程度。

  形式化地，对于长度为 $N$ 的目标单元序列 $(t_1, \dots, t_N)$，系统在数据库中搜索最优片段序列 $\hat{u}_{1:N}$：

  $$\hat{u}_{1:N} = \arg\min_{u_{1:N}} \left[ \sum_{i=1}^{N} C_t(t_i, u_i) + \sum_{i=2}^{N} C_c(u_{i-1}, u_i) \right]$$

- **拼接式方法的优点与三大核心局限**：
  - **优点**：因为底层全部是**真人原始录音片段**，只要数据库够大、拼接得好，听感非常清晰真实（在后面的 MOS 评测中，拼接式甚至在很长时间内都高于早期的参数化方法和第一代 Tacotron）。
  - **局限 1（无法任意合成新音色与丰富表现力）**：数据库中必须事先录好目标说话人的素材；要男声就得录男声库，要女声就得录女声库；想要丰富的抑扬顿挫与情感变化，就必须穷举录制海量语料。
  - **局限 2（本地存储占用极大）**：推理时必须把整个庞大的语音素材库保存在终端设备里。例如手机离线 TTS 若采用拼接式，本地就必须塞进一个体积惊人的音频数据库。
  - **局限 3（边界伪影难以根除）**：一旦遇到库中覆盖不足的上下文组合，拼接缝隙的突兀感依然不可避免。

### 2.3 参数化统计语音合成（Parametric Approach / HTS）

进入机器学习时代后，研究者开始思考：**能否不再存储海量原始录音，而是用机器学习模型把声音的规律学进参数里，直接“生成”声音？** 这一系列方法称为**统计参数语音合成（Statistical Parametric Speech Synthesis, SPSS / Parametric Approach）**。

![Parametric Approach 参数化语音合成系统 HTS 架构](slides/07_parametric_approach_hts.webp)

- **代表系统**：最早基于 **HMM（隐马尔可夫模型）**，后来演进到结合 **DNN**，其中最著名的开源代表是日本名古屋工业大学主导的 **HTS（HMM/DNN-based Speech Synthesis System）**。
- **典型管线（见上图）**：
  - **训练阶段（Training part）**：从语音库提取**激励参数（Excitation parameters，如基频 $F_0$）**与**频谱参数（Spectral parameters）**，同时对文本做复杂语言学分析提取上下文标签（Context labels），训练**上下文相关的 HMM 及状态时长模型（Context-dependent HMMs & State duration models）**。
  - **合成阶段（Synthesis part）**：输入文本经语言学分析得到标签序列，通过参数生成模块（Parameter generation from HMMs）生成声学参数轨迹，最后送入**声码器（Synthesis filter / Vocoder）**合成波形。
- **直觉剖析：为什么直接用 HMM 生成声音远远没有想象中简单？**
  - 初学者常以为：“HMM 本身就是生成模型，每个状态（state）对应一个高斯分布 $\mathcal{N}(\mu_s, \Sigma_s)$，那合成时直接从每个状态取概率最大的样本不就行了吗？”
  - **致命问题（阶跃常量 / 过度平滑）**：一个固定高斯分布概率密度最大的点，永远是它的**均值 $\mu_s$**！如果在一个 HMM 状态持续的多个时间帧内，每帧都输出概率最大的特征向量，就会导致**连续很长一段声音完全是一模一样的常量向量（flat step function）**，听起来极其呆板怪异。
  - 因此传统参数法必须引入动态特征（$\Delta$ 一阶差分、$\Delta^2$ 二阶差分）与**最大似然参数生成（MLPG）**等极其复杂的数学与工程处理，才能把阶跃轨迹变成平滑的声学曲线。整体系统既繁琐，生成的声音也常带有明显的“闷糊感（muffled / buzzy）”，在 MOS 听感上长期输给拼接式方法。

### 2.4 深度学习模块化过渡：Deep Voice（两栖类时代）

在真正迈入“一个网络从文字直接到声谱”的 End-to-End 时代之前，百度于 **ICML 2017** 提出的 **Deep Voice**（Arik et al., 2017）是最接近端到端的过渡形态。李老师用了一个非常形象的比喻：**如果说 End-to-End 是陆生生物，传统方法是海洋生物，那么第一代 Deep Voice 就像“两栖类”——它已经爬上了深度学习的陆地，把管线里的每一个模块全部换成了神经网络，但这些模块仍然是分开独立训练再串联起来的**（直到 **Deep Voice 3** [Ping et al., ICLR 2018] 才真正变为端到端架构）。

![Deep Voice 模块化深度学习 TTS 架构](slides/08_deep_voice.webp)

Deep Voice 将文字到声音拆解为 **4 个由深度学习驱动的独立模块**（以输入单词 `CAT` 为例）：

1. **字素到音素转换（Grapheme-to-Phoneme, G2P）**：
   - 英语等文字的拼写与发音并非一一对应。例如字母 `C` 在不同词里可能发 `/k/`、`/s/`、与 `H` 组合发 `/tʃ/` 甚至不发音。
   - G2P 神经网络读取字符序列 `C A T`，预测其对应的标准音素（Phoneme）序列 `K AE T`。
2. **时长预测（Duration Prediction）**：
   - 输入音素序列 `K AE T`，由神经网络预测每个音素应该持续发声多久，例如：`K` 发 `0.1s`、`AE` 发 `0.5s`、`T` 发 `0.1s`。
3. **基频预测（Fundamental Frequency Prediction, $F_0$）**：
   - **基频 $F_0$** 在听觉上对应**音高（Pitch）**，物理上对应**人类声带振动的频率**。
   - 并非所有音素都需要声带振动：清辅音（Unvoiced，如 `K`、`T`）发声时声带不振动，预测输出标记为 `X`（无基频）；元音/浊音（Voiced，如 `AE`）需要声带振动，预测出具体频率如 `100Hz`。因此输出为 `X, 100Hz, X`。
4. **音频合成（Audio Synthesis / Neural Vocoder）**：
   - 将上述三路信息——**音素序列 + 每个音素的 Duration + 每个音素的 $F_0$**——汇总输入给最后一个神经网络模块（基于 WaveNet 变体），最终直接吐出语音波形（Audio）。

> **关键过渡洞察**：Deep Voice 让我们看清了 TTS 必须解决的三个核心子问题——**① 怎么读（G2P）**、**② 每个音读多长（Duration）**、**③ 声学特征与波形生成（Acoustic & Vocoder）**。接下来的 Tacotron 正是用一套统一的 Seq2Seq + Attention 架构，把前两步全部隐式吸收进端到端学习之中。

---

## 3. Tacotron：真正的 End-to-End 语音合成

### 3.1 论文背景、命名彩蛋与先驱工作对比

**Tacotron** 是 Google 提出的一系列具有划时代意义的端到端神经语音合成模型，课堂重点覆盖了它的两个核心版本：

- **Tacotron（v1）**：Yuxuan Wang（王宇轩）等，*Tacotron: Towards End-to-End Speech Synthesis*，发表于 **INTERSPEECH 2017**。
- **Tacotron 2（v2）**：Jonathan Shen 等，*Natural TTS Synthesis by Conditioning WaveNet on Mel Spectrogram Predictions*，发表于 **ICASSP 2018**。

![Tacotron 论文作者列表与命名彩蛋](slides/09_tacotron_paper.webp)

**课堂趣闻（命名由来与论文脚注彩蛋）**：
- **为什么叫 Tacotron？** `Taco` 是墨西哥卷饼，`-tron` 纯粹是为了增加“科技感”（类似 Perceptron、Transformer 等后缀）。李老师听过第一作者王宇轩的学术报告，他透露这个模型最初原本想叫 **Talkotron**（取自说话 `Talk` + `-tron`），后来大家觉得叫 **Tacotron** 更有梗、更有记忆点，于是定名 Tacotron。
- **作者脚注彩蛋**：在论文第一页底部的脚注里，作者们极其认真地标注了各自的饮食偏好：
  - `* These authors really like tacos.`（标星号的作者真的很爱吃墨西哥卷饼）
  - `† These authors would prefer sushi.`（标十字号如 Ron J. Weiss、Samy Bengio 等作者更喜欢吃寿司）

**在 Tacotron 之前，已有部分向 End-to-End 迈进的先驱工作，三者对比一目了然**：

![Before Tacotron 先驱工作对比](slides/10_before_tacotron.webp)

| 模型 / 论文 | 输入（Input） | 输出（Output） | 端到端程度评析 |
| :--- | :--- | :--- | :--- |
| **First Step Towards End-to-end Parametric TTS Synthesis** [Wang et al., INTERSPEECH'16] | **Phoneme（音素）** | 供 **STRAIGHT** 声码器使用的声学特征 | 仍需前端 G2P 把文字转音素，输出需专用传统声码器 STRAIGHT |
| **Char2wav** [Sotelo et al., ICLR workshop'17] | **Character（字符）** | 供 **SampleRNN** 声码器使用的声学特征 | 输入已直接是字符，但仍绑定特定神经声码器特征 |
| **Tacotron** [Wang et al., INTERSPEECH'17] | **Character（字符 + 标点）** | **(Linear / Mel) Spectrogram（声谱图）** | **最“狂”的端到端设计**：输入直接丢原始字符不做前端处理；输出声谱图与最终波形只差**相位（Phase）**信息，甚至无需机器学习声码器，单靠纯规则算法 **Griffin-Lim** 就能还原出可听语音 |

### 3.2 Two-Stage 管线与 Tacotron 整体架构

**从本质上讲，Tacotron 的整体框架非常简单：就是经典的 Sequence-to-Sequence（Seq2Seq）+ Attention，再加一个 Post-processing（后处理）网络和 Vocoder（声码器）。**

现代神经 TTS 通常遵循 **Two-Stage（两阶段）管线**：
1. **Stage 1（声学模型，Text $\to$ Spectrogram）**：输入原始文本字符序列 $X = (x_1, \dots, x_L)$，通过 **Encoder + Attention + Decoder + Post-net** 生成声学特征（Mel-spectrogram / Linear-spectrogram）$Y = (y_1, \dots, y_T)$。
2. **Stage 2（声码器 Vocoder，Spectrogram $\to$ Waveform）**：将声谱图还原为一维时域语音波形。由于声谱图（Magnitude Spectrogram）只包含振幅谱、丢失了相位信息，Vocoder 的任务就是补全相位并重建高保真波形（Tacotron v1 用 **Griffin-Lim**，Tacotron 2 用 **WaveNet**）。

![Tacotron 整体架构图](slides/11_tacotron_overview.webp)

从整体架构图可以看到，Tacotron 包含四个紧密相连的核心模块：
1. **Encoder**：输入字符序列（如 `h e l l o !`），经 **Input Embeddings $\to$ Pre-net $\to$ CBHG**，将每个字符转化为富含上下文发音信息的隐层向量。
2. **Attention**：连接 Encoder 与 Decoder，自动计算当前解码时间步应该关注输入文本中的哪几个字符（注意图中标注：**Attention is applied to all decoder output / layers**）。
3. **Decoder**：自回归 RNN 解码器，从 `<BOS>`（零向量）开始，经 **Pre-net $\to$ 多层 RNN**，在每个解码步一次生成若干帧 Mel-spectrogram，并预测是否停止。
4. **Post-processing（CBHG）+ Vocoder**：对 Decoder 产生的整段声谱图做全局非因果修正（并转换为线性谱或精修梅尔谱），最后送入 **Vocoder** 生成最终音频波形。

下面我们逐一拆解每一个模块的设计动机与数学细节。

### 3.3 Encoder：隐式承担 Grapheme-to-Phoneme 与 CBHG 结构

**核心角色**：Encoder 接收原始字符序列（包括**字母和标点符号**），输出等长的隐层表征序列 $H = (h_1, \dots, h_L)$。它在功能上**隐式扮演了传统 TTS 中 Grapheme-to-Phoneme（G2P）模块的角色**——告诉后续的 Attention 和 Decoder：“结合上下文，这个字母此时到底该怎么发音”。

- **标点符号作为输入的重要性**：直接把逗号 `,`、感叹号 `!`、问号 `?` 等标点符号一起送入 Encoder，可以让模型自己学会：**看到逗号要适当停顿，看到感叹号要表现出惊叹的语气，看到问号语调要上扬**。

![Encoder 内部结构：CBHG 与 Tacotron 2 演进对比](slides/12_encoder_cbhg_v1_v2.webp)

#### Tacotron v1 的 Encoder 结构
1. **Input Embeddings**：将离散字符映射为连续的字符嵌入向量（Character Embedding）。
2. **Pre-net**：几层带非线性激活的**全连接层（Fully Connected Network）**，并在其中加入 **Dropout**（起瓶颈压缩与正则化作用）。
3. **CBHG 模块**：名字来源于其内部的四个核心组件——**C**onv1D **B**ank + **H**ighway Network + Bidirectional **G**RU：
   - **Conv1D Bank + Stacking**：使用一组不同感受野（kernel size $k = 1, 2, \dots, K$，论文中 Encoder 侧 $K=16$）的一维卷积核并行提取不同尺度（类似 $n$-gram）的局部上下文特征，然后将所有通道拼接（stack）起来。
   - **Max-pooling along time**：沿时间维度做最大池化（步长为 1 保持序列长度不变），对相邻帧特征起**局部平滑（smoothing）**与抗局部移位作用。
   - **Conv1D Projections**：再接若干 1D 卷积层将通道维度投影回与输入一致。
   - **Residual Connection**：将原始输入与卷积输出做残差相加，利于深层梯度回传。
   - **Highway Layers**：多层高速网络（带门控机制的残差前馈层），进一步提取高阶特征：
     $$y = H(x) \odot T(x) + x \odot (1 - T(x))$$
     其中 $T(x)$ 为 transform gate，$\odot$ 表示逐元素乘积。
   - **Bidirectional GRU**：双向循环神经网络，融合每个字符的**前文与后文全局上下文**，输出最终的 Encoder 隐状态序列 $h_1, \dots, h_L$。

#### Tacotron 2 的化繁为简
听完 CBHG 你可能会疑惑：“这个 CBHG 这么复杂，真的非用不可吗？”
**答案是：并非必须！** 在 **Tacotron 2（v2）** 中，原作者默默删掉了整个 CBHG，Encoder 被大幅简化为极其清爽的三步：

$$\text{Input Text} \longrightarrow \text{Character Embedding} \longrightarrow \text{3 Conv Layers} \longrightarrow \text{Bidirectional LSTM}$$

三层普通 1D 卷积（捕捉局部 $n$-gram 上下文）加一层双向 LSTM（捕捉全局上下文），效果反而更好、结构更易复现。因此工程上无需过度迷信 CBHG 的复杂设计，抓住“**局部卷积 + 双向序列建模 $\to$ 隐式 G2P**”这一本质即可。

### 3.4 Attention：隐式建模 Duration 与单调对齐（Monotonic Alignment）

Attention 模块在 TTS 中起到**桥梁**作用，更关键的是，它在功能上**隐式扮演了传统 TTS 中 Duration Prediction（时长预测）模块的角色**。

![Attention 单调对齐与好坏对比](slides/13_attention_monotonic_alignment.webp)

#### 核心特性：语音与文本的严格单调对齐
与机器翻译（中英互译时语序可能大范围倒装）不同，**语音合成（TTS）和语音辨识（ASR）有一个极强的共同结构先验：输出音频与输入文本之间是严格单调对齐（Monotonic Alignment）的**——从左到右念文字，声音也按完全一致的先后顺序展开。

#### 如何看懂 Attention 矩阵（Alignment Plot）？
在课堂展示的 Attention 权重热力图中：
- **纵轴（Encoder steps，$i = 1 \dots L$）**：输入文本的字符/Embedding 序列位置。
- **横轴（Decoder steps，$t = 1 \dots T'$）**：解码器生成声谱图的时间步。
- **颜色亮度（$\alpha_{t, i} \in [0, 1]$）**：解码第 $t$ 步时，对第 $i$ 个输入字符分配的注意力权重。

在解码第 $t$ 步时，Attention 根据解码器当前状态与 Encoder 输出 $h_i$ 计算上下文向量（Context Vector）$c_t$：

$$c_t = \sum_{i=1}^{L} \alpha_{t, i} h_i, \qquad \sum_{i=1}^{L} \alpha_{t, i} = 1$$

- **如何体现 Duration？** 观察左图中的黄色箭头与两条白色竖线：纵轴上第 $\sim 45$ 个字符对应横轴上第 $\sim 50$ 到 $\sim 56$ 个解码步——**横轴跨越的步数越宽，说明这个字符的发音时长越长**。Attention 自动学会了每个字符要念多久！
- **工程调参的黄金晴雨表**：
  - **好的对齐（左图，蓝色大拇指）**：呈现一条**清晰、锐利、从左上到右下连续推进的对角斜线**，峰值权重接近 $0.8 \sim 1.0$。这通常意味着合成语音清晰流畅、不漏字不重复。
  - **坏的对齐（右图，红色倒拇指）**：斜线**模糊、发散、断裂或停滞**（最大权重仅 $\sim 0.20$）。这几乎必然意味着模型训练出了问题，合成出来的音频会出现**鬼畜重复、吞字漏词、胡言乱语或中途崩坏**。

> **补充背景（Tacotron 2 的 Location-Sensitive Attention）**：为了强化这种单调性、避免纯内容注意力（Content-based Attention）在长句或重复词语处“迷路”，**Tacotron 2** 采用了 **Location-Sensitive Attention（位置敏感注意力）**，将前一步及历史累积的注意力权重 $f_{t,i}$ 通过卷积特征注入打分函数：
> $$e_{t,i} = v^\top \tanh\left(W s_t + V h_i + U f_{t,i} + b\right), \qquad \alpha_{t,i} = \frac{\exp(e_{t,i})}{\sum_{k=1}^{L} \exp(e_{t,k})}$$
> 从而让模型显式知道“刚才念到哪里了、下一步应该往右推进”。

### 3.5 Decoder：Reduction Factor、Pre-net Dropout 与 Stop Token

Decoder 是一个自回归（Autoregressive）的 RNN 解码器，负责根据 Attention 给出的上下文向量 $c_t$ 和上一步生成的声谱图，逐步吐出目标 **Mel-spectrogram（梅尔声谱图）**。

![Decoder 细节：Reduction Factor、Pre-net Dropout 与 Stop Token](slides/14_decoder_prenet_stop_token.webp)

与常见的文本 Seq2Seq 解码器相比，Tacotron 的 Decoder 有 **4 个极其关键的独特设计**：

#### 1. 起始输入：Zero Vector（全零向量）
在解码的第 $0$ 步（`<BOS>`），由于还没有历史声学帧，直接输入一个**全零向量（zero vector）**进入 Pre-net，再送入底层 Attention RNN 去计算第一步的 Attention 上下文向量，进而驱动上层 Decoder RNN 产生第一批声谱图帧。

#### 2. 一次输出多帧：Reduction Factor $r$
这是 **Tacotron v1** 最具代表性的设计之一：**Decoder 每个时间步不是只输出 1 帧向量，而是一次性输出 $r$ 帧连续的 Mel-spectrogram 向量**（在 v1 中 $r$ 通常设为 $3$ 或 $5$，图中示例为 $r=3$）。

- **为什么要引入 $r$？（极长序列瓶颈）**
  - 与 ASR 或机器翻译不同（ASR 一句话输出不过十几二十个词，Decoder 只需走十几二十步），**语音声学特征序列极其漫长**！
  - 在常规声谱图提取中，**每一帧 Mel-spectrogram 向量仅代表约 $0.01\text{ s}$（$10\text{ ms}$）的声音**。这意味着**仅仅合成 1 秒钟的语音，就需要连续生成 $100$ 个向量**；一句话 5–10 秒就需要 $500 \sim 1000$ 帧！
  - RNN 顺序生成上百上千步时有两个致命痛点：① **极易出错崩坏（梯度衰减与误差累积）**，Attention 极难对齐；② **推理极其低效**，因为自回归生成必须严格串行，步数越长耗时越久。
- **引入 $r$ 的效果**：若设 $r=3$，Decoder 所需的解码步数直接降为原来的 $\frac{1}{3}$；若设 $r=5$，步数降为 $\frac{1}{5}$。这大幅降低了计算量、加快了收敛速度，也让 Attention 对齐容易得多。
- **自回归反馈方式**：当第 $t$ 步一次输出 $r$ 个向量 $(y_{t,1}, \dots, y_{t,r})$ 时，下一步该喂什么进 Pre-net？Tacotron v1 采用了极其简洁的设计——**只取这一步输出的最后一个向量 $y_{t,r}$（例如第 3 帧）**作为第 $t+1$ 步的输入，如此循环往复直至整句结束。
- **v2 的反转趣事**：尽管 $r > 1$ 是 Tacotron v1 非常自豪的核心设计，但在 **Tacotron 2** 中，作者配合更强的结构与 Location-Sensitive Attention，直接把 **$r$ 设回了 $1$**（每步只预测 1 帧），也依然能稳定训练并达到更高音质！

#### 3. Teacher Forcing、Exposure Bias 与 Pre-net Dropout
- **训练-测试不匹配（Exposure Bias）**：训练 Decoder 时，与 ASR 一样采用 **Teacher Forcing**——每一步喂给 Pre-net 的是**真实标注（Ground Truth）的上一帧声谱图**，而非模型自己上一步生成的帧。但测试推理时没有标准答案，只能喂模型自己预测的带误差的帧，由此产生训练与测试的分布偏差（Exposure Bias）。
- **Pre-net Dropout 的奇效**：Tacotron 在 Decoder 的 **Pre-net** 中加入了高比例的 **Dropout**（原论文为 $0.5$）。即使训练时喂的是精确的 Ground Truth，经过 Pre-net 的随机丢弃后，传给 RNN 的特征已经被加了显著扰动——**这在效果上扮演了类似 Scheduled Sampling 的角色**，强迫 Decoder 在训练时就学会容忍不完美的输入，提前模拟测试时 RNN 可能出错的情况（更惊人的是，它在**测试阶段也必须保持开启**，详见第 5 节！）。

#### 4. 连续输出的终止判定：Stop Token（二分类器 `End?`）
- **为什么不能用离散 `<EOS>` Token？** 在文本生成或 ASR 中，输出是离散词表上的概率分布，只要词表里加一个特殊符号 `<EOS>`，解码到它就停。但在 TTS 中，**Decoder 输出的是连续的实数向量（Continuous Vector）**，没有“词表”，无法直接输出一个离散的 `<EOS>`。
- **解决方案**：在每个解码时间步，额外外挂一个**二分类器（Binary Classifier，图中绿色的 `End?` 模块）**。它接收 Decoder RNN 的隐层状态（以及拼接的上下文向量），经线性层 + Sigmoid 输出一个标量停止概率 $p_{\text{stop}}^{(t)} \in (0, 1)$：

  $$p_{\text{stop}}^{(t)} = \sigma\left(w_{\text{stop}}^\top s_t + b_{\text{stop}}\right)$$

  - 当 $p_{\text{stop}}^{(t)} \le 0.5$（图中标为 `N`）：继续解码下一步；
  - 当 $p_{\text{stop}}^{(t)} > 0.5$（图中标为 `Y`）：立即终止解码，整段语音生成完毕。

### 3.6 Post-processing、双 Loss 训练与 Vocoder（Griffin-Lim vs WaveNet）

Decoder 生成完一整段 Mel-spectrogram 后，还没有结束——后面紧跟着 **Post-processing（后处理网络 / Post-net）** 和 **Vocoder（声码器）**。

![Post-processing、双 Loss 与 Vocoder](slides/15_post_processing_vocoder.webp)

#### 1. 为什么需要非因果的 Post-processing 网络？
- **Decoder 的因果性局限（Causal）**：RNN 解码器是严格**按时间顺序从左到右**逐帧生成的。在生成第 $t$ 帧时，它**只能看到已经生成的历史帧 $1 \dots t-1$，完全看不到未来帧 $t+1 \dots T$**。哪怕生成到后面才发现前面某几帧的韵律或频谱细节不够协调，也已经“覆水难收”，没有机会回头修改。
- **Post-net 的全局修正机会（Non-causal）**：后处理网络（Tacotron v1 中是一个 **CBHG**，Tacotron 2 中是**多层 1D 卷积网络**）是非因果的——它**一口气看完整句所有的 Mel-spectrogram 帧**，同时利用前文和后文信息，对整段声谱图进行全局精修，输出最终的精修声谱图（v1 中将梅尔谱转换为高维 **Linear-spectrogram** 供 Griffin-Lim 使用；v2 中输出残差精修后的 **Mel-spectrogram** 供 WaveNet 使用）。

#### 2. 双 Loss（Two Losses）联合训练
无论是 Tacotron v1 还是 Tacotron 2，都同时保留了**两个声谱重构损失（Two Losses）**（外加 Stop Token 的二元交叉熵损失）：
- **Loss 1（Decoder 侧损失 $\mathcal{L}_{\text{dec}}$）**：约束 RNN Decoder 直接输出的 Mel-spectrogram $\hat{Y}_{\text{dec}}$ 尽可能逼近真实标签 $Y_{\text{mel}}$（如 L1 / L2 损失）。
- **Loss 2（Post-net 侧损失 $\mathcal{L}_{\text{post}}$）**：约束经过非因果 Post-net 修正后的最终声谱图 $\hat{Y}_{\text{post}}$ 尽可能逼近真实目标声谱图 $Y_{\text{target}}$（梅尔谱或线性谱）。

整体训练目标可写为：

$$\mathcal{L}_{\text{total}} = \underbrace{\|\hat{Y}_{\text{dec}} - Y_{\text{mel}}\|_p}_{\mathcal{L}_{\text{dec}}} + \underbrace{\|\hat{Y}_{\text{post}} - Y_{\text{target}}\|_p}_{\mathcal{L}_{\text{post}}} + \mathcal{L}_{\text{BCE}}\left(p_{\text{stop}}, y_{\text{stop}}\right)$$

（注：Tacotron v1 采用 L1 Loss；Tacotron 2 对解码器前后均采用 MSE 即 L2 Loss；实际推理时，**真正送入 Vocoder 合成声音的是 Post-net 的输出 $\hat{Y}_{\text{post}}$**。）

#### 3. Vocoder（声码器）：通常独立训练
拿到 Mel-spectrogram 或 Linear-spectrogram 后，人类依然无法直接“听”，必须通过 **Vocoder** 将声谱图还原为时域语音波形。在 Tacotron 体系中，**Vocoder 通常是独立于声学模型单独构建或单独训练的，不与前面的 Seq2Seq 做联合端到端训练**。
- **Tacotron v1**：使用 **Griffin-Lim** 算法——一种**纯规则驱动（Rule-based）、无需训练**的迭代相位估计算法，直接从线性振幅谱迭代恢复相位并做逆短时傅里叶变换（ISTFT）还原波形。优点是简单免训练，缺点是听感带有明显金属感与不自然感。
- **Tacotron 2**：将 Vocoder 升级为基于神经网络的 **WaveNet**（由数据训练出来的自回归神经声码器），音质迎来质的飞跃（WaveNet 的详细原理将在后续课程展开）。

---

## 4. Tacotron 评测结果与关键消融实验（MOS）

### 4.1 评测指标 MOS（Mean Opinion Score）与 v1/v2 对比

语音合成好不好听，很难仅靠冷冰冰的 L1/L2 误差衡量，学术界和工业界最通用的黄金标准是主观听感评分——**MOS（Mean Opinion Score，平均意见分）**。

- **MOS 怎么测？** 没有任何神秘之处：找一批人类评测员（李老师笑称“找一群工读生”），让他们盲听不同系统合成出来的音频，按自然度给出 **1 到 5 分**的打分（1 分极差，5 分媲美完美真人），最后统计所有打分的**均值与 95% 置信区间**。

![Tacotron v1 与 v2 的 MOS 评测对比](slides/16_mos_v1_v2.webp)

#### Tacotron v1 评测结果（Wang et al., INTERSPEECH 2017）

| 系统（System） | Mean Opinion Score (MOS) |
| :--- | :---: |
| Parametric（传统参数法） | $3.69 \pm 0.109$ |
| **Tacotron（v1，配 Griffin-Lim）** | **$3.82 \pm 0.085$** |
| Concatenative（传统拼接法） | $4.09 \pm 0.119$ |

- **结论**：第一代 Tacotron 已经**击败了传统的机器学习/深度学习参数法（3.82 vs 3.69）**，但**还赢不过拼接式方法（4.09）**——直接把真人录音片段拼起来，当时人类听起来还是更自然。

#### Tacotron 2 评测结果（Shen et al., ICASSP 2018）

| 系统（System） | MOS |
| :--- | :---: |
| Parametric | $3.492 \pm 0.096$ |
| Tacotron (Griffin-Lim) | $4.001 \pm 0.087$ |
| Concatenative | $4.166 \pm 0.091$ |
| WaveNet (Linguistic) | $4.341 \pm 0.051$ |
| **Tacotron 2 (this paper)** | **$4.526 \pm 0.066$** |
| Ground truth（真人原始录音） | $4.582 \pm 0.053$ |

> 注：不同论文的 MOS 是由不同批评测员独立打分的，绝对分值不能跨表直接比较，应看同一批次内的相对排名（例如 v1 的 Tacotron 在 v2 论文重测中为 4.001，Concatenative 为 4.166）。另外，表中的 **WaveNet (Linguistic)** 并非纯端到端，需要给 WaveNet 输入极其复杂的人工语言学特征，MOS 为 4.341。

- **震撼结论**：**Tacotron 2 以 $4.526 \pm 0.066$ 的超高分，不仅全面碾压了拼接式方法（4.166）和带复杂语言学特征的 WaveNet（4.341），甚至已经极其逼近真人原始录音 Ground truth（$4.582 \pm 0.053$）**！

### 4.2 Vocoder 决定性作用与训练数据分布匹配实验

既然 Tacotron v1 和 Tacotron 2 本质上都是 **Seq2Seq + Attention**，为什么 v2 的听感会发生如此翻天覆地的暴涨？论文中的两组消融实验揭示了真相！

![Griffin-Lim vs WaveNet 与训练数据匹配消融实验](slides/17_mos_vocoder_mismatch.webp)

#### 消融实验 1：WaveNet 远强于 Griffin-Lim（Vocoder 才是胜负手）

| 系统配置（System） | MOS |
| :--- | :---: |
| Tacotron 2 (Linear + G-L) | $3.944 \pm 0.091$ |
| Tacotron 2 (Linear + WaveNet) | $4.510 \pm 0.054$ |
| **Tacotron 2 (Mel + WaveNet)** | **$4.526 \pm 0.066$** |

- **惊人发现**：同样是 **Tacotron 2** 产生的声谱图，如果后面接的是规则算法 **Griffin-Lim（G-L）**，MOS 只有 **$3.944$**（甚至还比不上拼接式）；但**只要把 Griffin-Lim 换成神经网络声码器 WaveNet，分数立刻从 $3.944$ 暴增到 $4.510$**！而把 WaveNet 的输入从高维 Linear 谱换成紧凑的 **Mel 谱**，分数还微升至 **$4.526$**（且计算更省）。
- **核心结论**：**WaveNet is much better than Griffin-Lim**——Tacotron 2 实现“逼近真人”的最大功臣之一，是将声码器从规则法升级为了可学习的神经声码器。

#### 消融实验 2：WaveNet 应该用“真实声谱”还是“Tacotron 预测声谱”来训练？

因为 WaveNet 是数据驱动的神经网络，训练它需要成对的 `（声谱图，真实波形）` 数据。那么训练 WaveNet 时，输入的声谱图应该用**真实录音提取的 Ground-truth 声谱图**，还是用 **Tacotron 自己预测（Predicted）出来的声谱图**？

| WaveNet 训练数据（Training） \ 合成测试输入（Synthesis） | Predicted（Tacotron 预测谱） | Ground truth（真实提取谱） |
| :--- | :---: | :---: |
| **Predicted（用 Tacotron 预测谱训练 WaveNet）** | **$4.526 \pm 0.066$** | $4.449 \pm 0.060$ |
| **Ground truth（用真实声谱训练 WaveNet）** | $4.362 \pm 0.066$ | $4.522 \pm 0.055$ |

- **关键工程洞察**：
  - 如果你用**真实录音的 Ground-truth 声谱图**去训练 WaveNet，但在实际 TTS 推理时喂给它 **Tacotron 预测出来的声谱图**，MOS 会从 $4.526$ 明显掉到 **$4.362$**！
  - 反过来，如果你在训练 WaveNet 时就**专门使用 Tacotron 预测出的声谱图（Teacher-forced Predicted Spectrogram）**作为输入条件，测试时同样接 Tacotron 预测谱，分数就能达到最高的 **$4.526$**（而如果拿这个 WaveNet 去测 Ground-truth 谱，反而会降到 $4.449$）。
  - **原因分析**：虽然人眼看 Tacotron 生成的声谱图和真实声谱图几乎分辨不出差别，但两者之间依然存在**细微的分布差异（如预测谱略微平滑、缺乏某些高频细纹）**。让 WaveNet 在训练期就“见识并适应”Tacotron 生成谱的独特瑕疵，才能在推理期彻底消除 **Train-Test Mismatch**，榨干最终音质！

---

## 5. 工程实践重磅技巧：Inference 阶段必须保留 Pre-net Dropout

这是本讲最反直觉、也最具实操价值的“避坑指南”——李老师在课堂上特地“**重要的事情说三遍**”：

> **Tacotron 在 Inference（测试推理）阶段必须加 Dropout！**
> **Tacotron 在 Inference（测试推理）阶段必须加 Dropout！**
> **Tacotron 在 Inference（测试推理）阶段必须加 Dropout！**

![Inference 阶段必须保留 Pre-net Dropout](slides/18_tip_inference_dropout.webp)

#### 为什么这件事极其反直觉？
在所有常规深度学习课程中，老师都会反复强调：**Dropout 只在 Training 阶段开启（防过拟合、增强鲁棒性），到了 Testing / Inference 阶段一定要关闭 Dropout**；正常情况下谁在测试时开 Dropout 是要被“斥责”的。

但唯独在 **Tacotron 的 Decoder Pre-net** 中，情况彻底反了过来（课堂播放了杜清同学提供的真实对比实验音频，使用 Griffin-Lim 声码器）：
- **开启 Pre-net Dropout（with dropout）**：能够流畅、清晰地读出完整英文句子（虽带有 Griffin-Lim 特有的轻微机械感，但发音语义完全正常）。
- **关闭 Pre-net Dropout（without dropout）**：同一句话、同一个模型，一关掉 Pre-net Dropout，合成出来的声音立刻彻底崩坏，变成**类似“机关枪扫射 / 电脑死机卡顿”一样的诡异循环杂音**！

#### 深层直觉解释（类比 GPT-2 文本生成中的退化循环）
为什么测试时反而需要 Dropout 注入随机性？李老师给出了一个非常精妙的跨领域类比——**自然语言生成（NLG / GPT-2）中的 Greedy Decoding 死循环现象**：
- 在用 **GPT-2** 等自回归语言模型生成文章时，如果每一步都采取贪心解码（永远只选概率最大的那个词），模型极容易陷入**无穷死循环（Repetition Loop）**，像卡碟一样不断跳针重复同一句话。
- 在 NLG 中，因为模型输出的是**离散词表上的概率分布**，我们可以通过**采样（Sampling / Top-k / Top-p）**主动引入随机性，偶尔不选概率最大的词，从而打破死循环，生成自然流畅的文本。
- **回到 Tacotron**：Tacotron 的 Decoder 输出的是**连续的确定性实数向量（Mel-spectrogram），而不是一个可供采样的概率分布**！因此无法在输出端做 Sampling。
- **解决办法**：**在 Decoder 的 Pre-net 处保留 Dropout（通常 $p = 0.5$）**！这相当于在自回归反馈回路中人为注入了受控的随机扰动，既防止模型过度依赖上一帧的确定性轨迹而掉入“机关枪”重复陷阱，也让合成语音在自然度上更灵动（顺带也带来一个副产品：同一句话多次推理会带有极其细微的自然韵律变化）。

---

## 6. 实战案例：用 Tacotron 做闽南语（台语）语音合成

课程最后，李老师展示了一个非常接地气的端到端落地案例——**用 Tacotron 实现闽南语（台语）语音合成**（由实验室张凯为同学提供实验结果）。

![用 Tacotron 做闽南语语音合成](slides/19_taiwanese_tts_tacotron.webp)

#### 系统搭建管线（两段式组合）
1. **数据来源**：使用公开的台语语音语料库 **「台湾媠声 2.0（Suisiann Dataset）」**（`https://suisiann-dataset.ithuan.tw/`，“媠声”在台语中意为美好的声音）。该语料库提供了成对的 **「台罗拼音（台湾闽南语罗马字拼音方案） $\leftrightarrow$ 台语语音波形」**。
2. **模型训练（台罗拼音 $\to$ 台语语音）**：直接拿「台罗拼音 $\leftrightarrow$ 音频」成对数据，**硬 train 一发 Tacotron**，输入台罗拼音即可直接输出自然流畅的台语语音。
3. **前端文本转换（中文 $\to$ 台罗拼音）**：实际使用中，普通用户想输入的是汉字/中文，并不知道对应的台罗拼音怎么拼。因此前置接入开源工具 **「台湾语言工具」**（`https://i3thuan5.github.io/tai5-uan5_gian5-gi2_kang1-ku7/index.html`），扮演类似“翻译（Translation）”的角色，先把中文转为台罗拼音，再喂给 Tacotron。

#### 课堂趣味“台语听力测验”演示
老师现场播放了两段由该系统合成的台语音频（当时正值 2020 年新冠疫情期间）：
1. **第一句（防疫宣导）**：“最近肺炎真严重，要记得戴口罩、勤洗手，有病就看医生。”——听感已经相当清晰自然。
2. **第二句（经典梗）**：“没有一拳无法解决的问题；如果有，那就是两拳。”（呼应《一拳超人》名台词）——生动展示了仅靠公开语料与 Tacotron 即可快速构建低资源方言 TTS 系统。

---

## 7. 核心直觉与工程经验

1. **端到端 TTS 并没有消灭传统子任务，而是把它们“隐式化”了**：
   - 传统管线（如 Deep Voice）显式拆分为 `G2P` + `Duration Prediction` + `F0 Prediction` + `Audio Synthesis`。
   - Tacotron 用统一架构一一对应接管：**Encoder（Conv + BiRNN）隐式做 G2P**，**Attention 隐式做 Duration 建模**，**Decoder + Post-net 联合生成包含韵律与基频在内的声谱图**，最后由 **Vocoder** 还原波形。
2. **标点符号千万别清洗掉**：
   - 与许多 NLP 分类任务不同，在 TTS 中**逗号、句号、问号、感叹号是至关重要的韵律与停顿信号**，直接作为 Encoder 字符输入即可让模型自动学会停顿和语调起伏。
3. **调试 Tacotron 的第一要务是盯紧 Attention Alignment 热力图**：
   - 训练中不要只看 Loss 曲线，务必定期可视化 Attention 矩阵。只要矩阵出现**清晰锐利的单调对角线**，模型基本就收敛对了方向；若出现模糊、断层或水平拖尾，应优先排查文本清洗、学习率、Reduction Factor $r$ 或切换 Location-Sensitive Attention。
4. **Vocoder 与训练分布匹配决定最终音质上限**：
   - 声学模型输出声谱图后，从 **Griffin-Lim（3.944）** 换成神经声码器 **WaveNet（4.526）** 带来超 0.5 分的 MOS 质变。
   - **千万不要直接用纯 Ground-truth 声谱图训完 Vocoder 就直接去接 Tacotron 推理**（会掉 0.16 分）；最佳实践是用 **Tacotron 预测出的声谱图（Teacher-forced Predicted Mel）**去训练或微调神经 Vocoder，彻底抹平两阶段之间的分布偏差。
5. **Inference 阶段死守 Pre-net Dropout**：
   - 部署 Tacotron 时，务必在代码里显式覆盖 `model.eval()` 对 Pre-net 的默认行为，**强制保持 Decoder Pre-net 的 Dropout 开启**，否则自回归解码极易退化为“机关枪”式无限重复杂音。
6. **高性价比架构裁剪原则**：
   - 工程复现不必死磕 Tacotron v1 繁琐的 CBHG，直接采用 **Tacotron 2 的简洁 Encoder（3 层 Conv1D + BiLSTM）+ 5 层 Conv1D Post-net**，更易调参且效果更强；如果显存或训练算力紧张、对齐困难，可适当调大 **Reduction Factor $r$（如 $r=2$ 或 $3$）**来成倍缩短解码步数、加速对齐收敛。

---

## 8. 公式与数字核对 / 口播与 PPT 勘误

### 关键数字与配置核对表

| 核对项 | 准确数值 / 事实 | 来源 |
| :--- | :--- | :--- |
| VODER 展示年份与地点 | 1939 年，纽约世界博览会（New York World's Fair） | PPT #04 & 口播 |
| IBM 贝尔实验室语音合成年份 | 1961 年，John Larry Kelly Jr.，歌曲 *Daisy Bell* | PPT #05 & 口播 |
| 声谱图单帧典型时长 | 约 $0.01\text{ s}$（$10\text{ ms}$），1 秒语音约需 $100$ 帧 | 口播 27:30 |
| Reduction Factor $r$ | Tacotron v1 常用 $r=3$ 或 $5$；Tacotron 2 设 $r=1$ | PPT #14 & 口播 27:10 / 30:00 |
| Tacotron v1 MOS（INTERSPEECH'17） | Parametric $3.69 \pm 0.109$；Tacotron $3.82 \pm 0.085$；Concatenative $4.09 \pm 0.119$ | PPT #16 |
| Tacotron 2 MOS（ICASSP'18） | Parametric $3.492$；Tacotron(G-L) $4.001$；Concatenative $4.166$；WaveNet(Linguistic) $4.341$；**Tacotron 2 $4.526 \pm 0.066$**；Ground truth $4.582 \pm 0.053$ | PPT #16 |
| Tacotron 2 Vocoder 消融 MOS | Linear+G-L $3.944 \pm 0.091$；Linear+WaveNet $4.510 \pm 0.054$；Mel+WaveNet $4.526 \pm 0.066$ | PPT #17 |
| WaveNet 训练匹配消融 MOS | Pred$\to$Pred $4.526$；GT$\to$Pred $4.362$；Pred$\to$GT $4.449$；GT$\to$GT $4.522$ | PPT #17 |
| 闽南语 TTS 开源资源 | 台湾语言工具（`i3thuan5.github.io`）、台湾媠声 2.0（`suisiann-dataset.ithuan.tw`） | PPT #19 |

### 口播与 PPT 勘误

1. **口播轻微口误（17:48）**：老师在介绍 Tacotron 两个版本发表会议时，口误连说了两次“第一个版本”（“第一个版本发表在 17 年的 INTERSPEECH，呃第一个版本发表在 18 年的 ICASSP”），实际应为：**第一版（Tacotron）发表于 INTERSPEECH 2017（Wang et al.），第二版（Tacotron 2）发表于 ICASSP 2018（Shen et al.）**。
2. **口播轻微口误（33:16）**：老师在解释 Stop Token 阈值时先口误说“小于 0.5 就结束”，随即当场自行纠正为“**小于 0.5 就是不结束，大于 0.5 就代表结束**”。
3. **PPT 拼写笔误汇总**：
   - Slide 13（Attention）：`The output audio and input text much be monotonic aligned.` $\to$ `much` 应为 **`must`**。
   - Slide 14（Decoder）：`acts like schedule sampling` $\to$ 标准术语为 **`scheduled sampling`**。
   - Slide 15（Post processing）：`Two loses` $\to$ 应为 **`Two losses`**；`Wavnet in v2` $\to$ 标准拼写为 **`WaveNet`**。
4. **“媠声”读音说明（46:35）**：老师在介绍台语语料库「台湾媠声 2.0」时，提到“媠”字国语不知怎么念，台语读作 `suí-siann`（音近“水声”），意为“美好的声音”。
