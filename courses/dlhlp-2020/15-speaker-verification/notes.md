# [DLHLP 2020] 第 15 讲：Speaker Verification（语者验证）完整学习笔记

> **视频来源**：[DLHLP 2020 — Speaker Verification](https://www.youtube.com/watch?v=z3yvxvyP-lE)（李宏毅 / Hung-yi Lee，时长 36:08）  
> **致谢说明**：本讲部分投影片素材来自**袁培杰**（Some slides are from 袁培傑）。  
> **笔记定位**：逐段完整还原课堂讲授的全部知识点、推导直觉、数值案例、模型演进脉络、文献出处与课堂问答，重点以**加粗**标出，配齐全部 21 张 1920×1080 完整原画面 PPT 截图，可直接替代观看视频复习。

![第15讲封面：Speaker Verification（李宏毅，部分投影片来自袁培杰）](slides/slide_01_title.webp)

---

## 目录

1. [课程定位与「语音 → 类别」相关任务](#1-课程定位与语音--类别相关任务)
2. [任务介绍：三大语者相关任务与 EER 评估指标](#2-任务介绍三大语者相关任务与-eer-评估指标)
   - [2.1 Speaker Recognition / Identification（语者识别）](#21-speaker-recognition--identification语者识别)
   - [2.2 Speaker Verification（语者验证）](#22-speaker-verification语者验证)
   - [2.3 核心评估指标：Equal Error Rate（EER，等错误率）](#23-核心评估指标equal-error-rateeer等错误率)
   - [2.4 Speaker Diarization（语者分段标记）](#24-speaker-diarization语者分段标记)
3. [Speaker Embedding 三阶段框架与数据规模](#3-speaker-embedding-三阶段框架与数据规模)
   - [3.1 从双音频打分拆解为「抽特征 + 算相似度」](#31-从双音频打分拆解为抽特征--算相似度)
   - [3.2 Development / Enrollment / Evaluation 三阶段与开集约束](#32-development--enrollment--evaluation-三阶段与开集约束)
   - [3.3 与 Metric-based Meta Learning 的等价视角](#33-与-metric-based-meta-learning-的等价视角)
   - [3.4 实战数据量级与常用基准语料库](#34-实战数据量级与常用基准语料库)
4. [Speaker Embedding 提取模型演进：i-vector → d-vector → x-vector → Attention / NetVLAD](#4-speaker-embedding-提取模型演进i-vector--d-vector--x-vector--attention--netvlad)
   - [4.1 i-vector：传统声学统计的最后堡垒](#41-i-vector传统声学统计的最后堡垒)
   - [4.2 d-vector：深度学习切入的早期尝试](#42-d-vector深度学习切入的早期尝试)
   - [4.3 x-vector：整句级统计池化真正超越 i-vector](#43-x-vector整句级统计池化真正超越-i-vector)
   - [4.4 进阶句级聚合：Attention Mechanism 与 NetVLAD](#44-进阶句级聚合attention-mechanism-与-netvlad)
5. [End-to-End Speaker Verification 与文本无关对抗解耦](#5-end-to-end-speaker-verification-与文本无关对抗解耦)
   - [5.1 为什么要做 End-to-End 联合学习？](#51-为什么要做-end-to-end-联合学习)
   - [5.2 训练样本构造（正负样本与 GE2E）](#52-训练样本构造正负样本与-ge2e)
   - [5.3 End-to-End 模型内部架构与相似度层设计](#53-end-to-end-模型内部架构与相似度层设计)
   - [5.4 Text-dependent vs. Text-independent（文本相关与文本无关）](#54-text-dependent-vs-text-independent文本相关与文本无关)
   - [5.5 Text-independent 的对抗解耦训练（Fool Discriminator）](#55-text-independent-的对抗解耦训练fool-discriminator)
6. [课堂 Q&A 实录](#6-课堂-qa-实录)
7. [核心直觉与工程经验](#7-核心直觉与工程经验)
8. [公式与数字核对 / 口播勘误](#8-公式与数字核对--口播勘误)

---

## 1. 课程定位与「语音 → 类别」相关任务

在 DLHLP 2020 的整体课程地图（`One slide for this course`）中，前面已经依次讲完了三大类语音任务：
- **输入语音 → 输出文字**：语音识别（ASR）
- **输入文字 → 输出语音**：语音合成（TTS）
- **输入语音 → 输出语音**：语音转换（VC）、语音分离（SS）等

从本讲开始，课程进入左下角红框标注的新象限：**输入一段语音信号，输出一个类别（class）或其他非序列标量结果**。

![课程总览地图：红框标注本讲所属的「输入语音 → 输出类别」任务象限](slides/slide_02_course_map.webp)

属于「输入语音 → 输出类别」的典型任务非常多，课堂列举了四个代表性例子：

1. **Emotion Recognition（情绪识别）**：输入一段语音，判断说话人此刻的情绪状态（例如 `happy?` 还是 `sad?`）。
2. **Sound Event Detection（声音事件侦测）**：输入一段环境声音信号，让模型猜测画面外正在发生什么事件（例如是否有人**开门 `Door Opening?`**、摔东西、打果汁等）。
   - **实用价值**：可以构建**无摄像头的安保系统**——在不安装监视器、不拍摄画面的前提下，仅凭听声音就能判断有没有人闯入，同时**最大程度保护使用者的隐私**。
3. **Autism Recognition（自闭症识别）**：与医疗健康相关的任务——训练模型听一个小孩讲几句话，判断该儿童是否患有自闭症（`autism?`）。老师特别强调这是学术界真实有人在做的研究方向。
4. **Keyword Spotting（关键词侦测）**：输入一段语音，输出二分类结果（`Yes / No`），判断预设的特定关键词（`Keyword Exist?`）是否出现在声音信号中（典型应用如智能音箱的唤醒词检测）。

尽管上述任务各自有不同的研究分支，但**在模型架构层面讲来讲去大同小异，本质上都是分类问题**。因此本讲不再面面俱到，而是**只聚焦于一个最具代表性的任务——Speaker Verification（语者验证）**。更重要的是，**Speaker Verification 中使用的核心概念与网络架构可以广泛迁移到其他任务**（例如 Keyword Spotting 中就大量复用 Speaker Verification 的模型设计）。

![相关任务总览：Emotion Recognition、Sound Event Detection、Autism Recognition 与 Keyword Spotting](slides/slide_03_related_tasks.webp)

---

## 2. 任务介绍：三大语者相关任务与 EER 评估指标

与「语者（Speaker）」直接相关的语音任务主要有三个：**Speaker Recognition / Identification（语者识别）**、**Speaker Verification（语者验证）** 与 **Speaker Diarization（语者分段标记）**。三者的定义和难度截然不同，必须清晰区分。

### 2.1 Speaker Recognition / Identification（语者识别）

- **中文译名**：语者识别 / 说话人识别。
- **任务目标**：给定**一段语音**，判断它**是谁说的**。
- **问题本质**：非常标准的**多类别分类问题（Multi-class classification problem）**，属于**闭集（Closed-set）**设定。
- **标准做法**：
  1. 事先收集所有目标语者的训练语音（例如语者 A 的一堆语音、语者 B 的一堆语音、语者 C 的一堆语音……）。
  2. 训练一个多分类模型；推理时输入一段未知语音，模型输出它属于每个已知语者的置信度/分数（例如 PPT 示意中：A 为 `0.2`、B 为 `0.6`、C 为 `0.1`）。
  3. 选取置信度最高的类别作为最终预测结果（上例输出 **B**）。

由于这就是最常规的多分类范式，大家完全能直观想象怎么做，因此本讲不单独展开 Speaker Recognition，仅将其作为后续提取 Speaker Embedding 时的辅助训练任务。

![Speaker Recognition / Identification：标准多类别分类问题示意图](slides/slide_04_speaker_recognition.webp)

---

### 2.2 Speaker Verification（语者验证）

- **中文译名**：语者验证 / 说话人确认。
- **任务目标**：判断**两段语音是否为同一人所说**。
- **模型输入与输出**：
  - **输入**：两段声音信号——分别是 **Enrollment（注册语音）** 与 **Evaluation（评估/测试语音）**。
  - **输出**：一个**标量（scalar）**，直观上代表**两段声音信号的相似度分数**。
  - **决策规则**：将输出的标量与一个**人工事先设定的阈值（threshold）**比较：
    - 若 $\text{scalar} > \text{threshold}$ → 判定为 **Same（同一人所说）**；
    - 若 $\text{scalar} < \text{threshold}$ → 判定为 **Different（不同人所说）**。
- **典型现实应用：银行客服**
  - 许多银行的电话客服都已经部署了 Speaker Verification 系统。
  - **注册（Enrollment）**：第一次致电客服时，客服询问是否开通语者验证功能；同意后要求你朗读几句话，系统将这几句话的声音特征以某种形式保存在银行客服端。
  - **验证（Evaluation）**：下次再致电客服时，系统将你当下的声音与注册时留存的声音比对相似度。若超过阈值，即认定为**本尊**，直接放行、无需繁琐的额外身份核验；若低于阈值，则转入**人工介入**做进一步验证。
- **阈值（threshold）的工程含义**：
  - 阈值通常由**系统部署者人为决定**，直接代表系统的**严苛程度**。
  - **阈值设得越高**：要求两段声音非常像才会判定为同一人（更安全，但本尊更容易被误拒）。
  - **阈值设得越低**：两段声音没那么像也会被判定为同一人（更宽松，但冒充者更容易通过）。

![Speaker Verification：Enrollment 与 Evaluation 双输入、标量打分与阈值决策流程](slides/slide_05_speaker_verification.webp)

---

### 2.3 核心评估指标：Equal Error Rate（EER，等错误率）

因为阈值（threshold）是人工随意设定的，**不同阈值下同一个模型会表现出完全不同的行为**，我们该如何公平地评判两个 Speaker Verification 系统的好坏？业界与学术界最核心的指标就是 **Equal Error Rate（EER，等错误率）**。

#### 1. 两类错误的严格定义

在语者验证这个二元判定问题中（设「同一语者 Same」为正类 Positive，「不同语者 Different」为负类 Negative），存在两种互斥的错误：

1. **False Negative (FN) Rate（漏报率 / 误拒率，也常称 FRR）**：
   - **含义**：**同一语者被判断成不同语者**（本尊被拒之门外）。
   - **公式**：
     $$\text{FNR} = \frac{\text{FN}}{\text{TP} + \text{FN}}$$
2. **False Positive (FP) Rate（误报率 / 误受率，也常称 FAR）**：
   - **含义**：**不同语者被判断成同一语者**（冒充者混了进去）。
   - **公式**：
     $$\text{FPR} = \frac{\text{FP}}{\text{FP} + \text{TN}}$$

#### 2. 穷举阈值绘制 Trade-off 曲线（PPT 完整数值演示）

假设测试集中有 **100 对同一语者语音（$\text{TP}+\text{FN}=100$）** 与 **100 对不同语者语音（$\text{FP}+\text{TN}=100$）**，模型输出的相似度标量范围在 $[0.0, 1.0]$ 之间。我们将阈值从 `1.0` 逐步降到 `0.0`，观察混淆矩阵与两类错误率的变化：

| 阈值（threshold） | TP | FN | FP | TN | **FNR（同人判不同）** | **FPR（不同人判同人）** | 系统行为直觉 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.0** | 0 | 100 | 0 | 100 | **1.00 (100%)** | **0.00 (0%)** | 极端严苛：无论输入什么都判「不同人」，绝不放过冒充者，但本尊 100% 被拒 |
| **0.8** | 30 | 70 | 23 | 77 | **0.70 (70%)** | **0.23 (23%)** | 较严苛：FNR 仍高，FPR 较低 |
| **0.6** | 50 | 50 | 34 | 67* | **0.50 (50%)** | **0.34 (34%)** | 折中偏严：两类错误开始接近（*注：原 PPT 此处 `34+67=101`，详见文末核对） |
| **0.4** | 78 | 22 | 52 | 48 | **0.22 (22%)** | **0.52 (52%)** | 折中偏松：FPR 反超 FNR，已越过交叉点 |
| **0.2** | 84 | 16 | 76 | 24 | **0.16 (16%)** | **0.76 (76%)** | 较宽松：本尊大多通过，但大量冒充者也被放行 |
| **0.0** | 100 | 0 | 100 | 0 | **0.00 (0%)** | **1.00 (100%)** | 极端宽松：无论输入什么都判「同一人」，本尊零误拒，但冒充者 100% 通过 |

#### 3. 「黄金交叉」与 EER 的计算

- 以 **False Positive Rate（FPR）为横轴**、**False Negative Rate（FNR）为纵轴**，把上述所有阈值对应的 $(\text{FPR}, \text{FNR})$ 坐标点连成一条从左上角 $(0, 1)$ 滑向右下角 $(1, 0)$ 的蓝色曲线。
- 随着 threshold 降低，**FNR 单调下降，FPR 单调上升，二者互为消长（trade-off）**。
- 画出代表 $\text{FNR} = \text{FPR}$ 的橙色 45° 对角线（$y = x$），**蓝色错误率曲线与橙色对角线的交点（「黄金交叉」）**，对应的错误率即为 **Equal Error Rate（EER）**：
  $$\text{EER} = \text{FNR}(\tau^*) = \text{FPR}(\tau^*)$$
- 在本例中，在 `threshold = 0.6` 处的点 $(0.34, 0.50)$ 与 `threshold = 0.4` 处的点 $(0.52, 0.22)$ 之间做线性插值，求得交点坐标约为 $0.4026$，即 PPT 标注的 **$\text{EER} = 0.40$**。
- **工程使用 vs. 论文评测的区分**：
  - **实际部署时**：开发者仍根据业务风险（例如银行高安全 vs. 手机便捷解锁）自行设定实际运行的 threshold，不一定要用 EER 对应的阈值。
  - **论文与系统评比时**：为了消除不同系统阈值选择不同带来的不可比性，统一把每个系统调到 $\text{FNR}=\text{FPR}$ 处，**只汇报和比较 EER——EER 越低，系统越强**。

![Equal Error Rate (EER)：6 组阈值混淆矩阵、FN/FP 定义与曲线黄金交叉求 EER = 0.40](slides/slide_06_eer.webp)

---

### 2.4 Speaker Diarization（语者分段标记）

第三个与语者密切相关的任务叫做 **Speaker Diarization**。

- **词源趣谈**：李老师查过词典，英语词典里其实找不到名词 `diarization`，说明它并非日常常用词；但能查到其动词形式 **`diarize`**——意思是 *“to write down your future arrangements, meetings, etc. in a diary”*（把日程、会议等记录在日记里）。
- **中文译名辨析**：有人将其翻译为「语者分群」，但李老师指出它不只是分群，因此采用更贴合实际步骤的译法——**语者分段标记**。
- **任务目标**：给一段较长的语音（例如**会议录音**或**电话录音**），判断**「谁在何时说话」**。

![Task Introduction 总览：三大语者任务定义对比与 diarize 词典释义](slides/slide_07_task_intro_diarize.webp)

- **标准两步流程**：
  1. **Step 1: Segmentation（分段）**：将一整段长音频切分成若干片段（每一段可能是一句话、一个段落，或对应一次语者切换边界）。
  2. **Step 2: Clustering（分群 / 标记）**：判断哪些片段来自同一人并贴上编号标签。例如在 PPT 示意中：第 1 段标为 `no. 1`；第 2 段听起来和 1 号不像，标为 `no. 2`；第 3 段比对后发现和第 1 段很像，标回 `no. 1`；第 4 段和 1 号、2 号都不像，标为 `no. 3`。
- **两种难易设定（The number of speakers can be known or unknown）**：
  - **语者人数已知（Known）**：例如银行客服电话录音，固定只有 2 个人（客服 vs. 客户），只需把音频分成两类即可，相对容易。
  - **语者人数未知（Unknown）**：例如多人圆桌会议录音，事先不知道有多少人发言，系统必须自己决定聚成几类，难度高得多。
- **与前两者的关系**：Speaker Diarization 在内部同样需要借助 Speaker Recognition / Verification 的相关技术来比对片段相似度，而且还要额外解决 Segmentation（切分边界）问题，工程链条更长。本讲接下来将完全聚焦于 **Speaker Verification**。

![Speaker Diarization：会议与电话录音的 Segmentation 与 Clustering 两步示意图](slides/slide_08_speaker_diarization.webp)

---

## 3. Speaker Embedding 三阶段框架与数据规模

### 3.1 从双音频打分拆解为「抽特征 + 算相似度」

在传统（两阶段）的 Speaker Verification 系统中，并不会直接训练一个黑盒模型同时吞进两段音频吐出标量，而是将任务拆解为非常清晰的两个模块：

1. **Some Method（特征提取器）**：输入**单段声音信号**，输出一个固定维度的向量，即课程中反复提到的 **Speaker Embedding（语者嵌入向量）**。
   - **核心要求**：该方法必须**滤掉语音中的文字内容（content）**，只把与**语者身份特征（speaker identity）**相关的信息抽取出来。
2. **Calculate Similarity（相似度计算）**：对两段语音各自抽出的 Speaker Embedding 计算相似度，得到最终标量分数，再与 threshold 比较判定 Same / Different。

![Speaker Embedding 核心思路：将双音频打分拆解为抽取 Speaker Embedding 加计算向量相似度](slides/slide_09_speaker_embedding_idea.webp)

---

### 3.2 Development / Enrollment / Evaluation 三阶段与开集约束

一套标准的 Speaker Verification 系统在生命周期上严格划分为**三个阶段（Stages）**：

1. **Stage 1: Development（开发 / 训练阶段）**：
   - 收集一个包含大量不同语者（如 A, B, C...）多句语音的语料库（corpus）。
   - 用这些数据训练出能够提取 Speaker Embedding 的模型（`Some Method`）。
2. **Stage 2: Enrollment（注册阶段）**：
   - 对应银行客服场景中「用户首次开通功能并朗读几句话」的过程。
   - 将用户的注册语音送入 Stage 1 训练好的模型，产出代表该用户的 Speaker Embedding 并存档。
   - **多句注册语音怎么处理（Having multiple enrollment utterances?）**：实战中用户注册时通常会念好几句话，**最常见且简单的做法是分别抽出每一句的 Speaker Embedding，然后直接取平均（average）**，得到一个综合的注册向量。
3. **Stage 3: Evaluation（评估 / 验证阶段）**：
   - 用户再次来电时，将其当前语音送入同一个模型抽出 Speaker Embedding，与 Stage 2 存档的注册向量计算相似度（scalar），过阈值做出判定。

> **最关键的开集（Open-set）约束**：  
> **The speakers in stages 2 and 3 are not seen in stage 1.**  
> 也就是说，**第二阶段（注册）和第三阶段（评估）中出现的语者，在第一阶段（训练模型时）是从未见过的**！你绝对不能把待验证的测试用户放进 Stage 1 的训练集里。这正是 Speaker Verification（开集验证）与 Speaker Recognition（闭集分类）的本质区别。

![Speaker Verification 三阶段标准框架：Development、Enrollment、Evaluation 与开集约束](slides/slide_10_framework.webp)

---

### 3.3 与 Metric-based Meta Learning 的等价视角

李老师特别点出一个跨领域的重要洞见：**整套 Speaker Verification 的三阶段思想，本质上就是 Metric-based Meta Learning（基于度量的元学习）**。
- 在 Meta Learning 课程（`https://youtu.be/yyKaACh_j3M`）中讲到的 Few-shot 图像匹配任务（如动漫人物头像：Training Tasks 训练特征提取网络判断两张图是否为同一角色，Testing Tasks 在从未见过的新角色上做 Train/Test 比对），与 Speaker Verification 在 Stage 1 训练、Stage 2/3 对未见语者做注册与验证的范式**完全一致**。

![Metric-based Meta Learning 与 Speaker Verification 的等价类比](slides/slide_11_meta_learning.webp)

---

### 3.4 实战数据量级与常用基准语料库

在进入具体模型之前，老师先给出一组关键的工程数量级概念：**在 Stage 1（Development）训练一个好用的 Speaker Verification 模型，到底需要多少数据？**

| 数据集名称 | 出处论文 | 句子总数（Utterances） | 语者总数（Speakers） | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| **Google's Dataset (private)** | `Wan, et al., ICASSP'18` | **36M（3,600 万句）** | **18,000** | 私有数据集（PPT 划掉）；比全台湾每人讲一句话还多，且 Google 实际内部用量通常远超论文披露规模 |
| **VoxCeleb** | `Nagrani, et al., INTERSPEECH'17` | **0.15M（15 万句）** | **1,251** | 最知名的公开 Benchmark 第一版 |
| **VoxCeleb2** | `Chung, et al., INTERSPEECH'18` | **1.12M（112 万句）** | **6,112** | 公开 Benchmark 第二版，规模跃升至百万句、超 6000 语者 |

- **工程认知**：想做出大家觉得效果「OK」的 Speaker Verification 系统，**数据规模通常需要达到百万句、数千名语者以上的量级**；普通研究者没有 Google 的私有数据，通常直接使用开源的 **VoxCeleb / VoxCeleb2** 进行实验与评测。

![Stage 1 常用训练语料规模对比：Google 私有数据集与 VoxCeleb、VoxCeleb2](slides/slide_12_datasets.webp)

---

## 4. Speaker Embedding 提取模型演进：i-vector → d-vector → x-vector → Attention / NetVLAD

这一部分的核心问题是：**如何设计 `Some Method`，把一段任意长度的语音信号变成一个固定维度的 Speaker Embedding 向量？**

### 4.1 i-vector：传统声学统计的最后堡垒

- **命名含义**：**`"i" means "identity"`**（身份向量）。
- **核心特性**：无论输入语音有多长——5 秒、10 秒还是 15 秒——**最终都抽取出固定维度（典型为 400 维）的向量**，代表这段语音的语者特征。
- **完整提取流水线（结合 PPT 示意图）**：
  1. `Speech`（原始语音）→ 提取逐帧声学特征 **`Feature Vectors`（33 维）**。
  2. 基于事先在大量通用语音上训练好的 **UBM（Universal Background Model，通用背景模型）**，对当前语音做 **MAP adapted GMM（最大后验自适应高斯混合模型，512 个高斯分量）**。
  3. 将 512 个高斯分量的均值向量 $\mu_1, \mu_2, \dots, \mu_M$ 拼接起来，得到极高维的 **`Supervector`（$33 \times 512 = 16,896$ 维）**。
  4. 通过因子分析/低维子空间投影，将超高维 Supervector 压缩为低维紧凑的 **`i-Vector`（$w$，400 维）**。
- **历史地位评价**：李老师高度评价道，**i-vector 是一个极其强大的传统方法，甚至可以说是整个语音领域最后一个被 Deep Learning 打败的方法**。2016–2017 年间语音识别（ASR）早已全面被深度学习统治，但 Speaker Verification 领域依然长期由 i-vector 称霸，直到近年才逐渐被新一代深度学习方法（如 x-vector）取代。

![i-vector 完整提取流程：Speech 到 33 维特征、UBM 与 MAP-GMM (512)、Supervector (33×512) 到 400 维 i-Vector](slides/slide_13_ivector.webp)

---

### 4.2 d-vector：深度学习切入的早期尝试

- **出处**：`Variani, et al., ICASSP'14`。
- **命名含义**：**`"d"` 即 `"deep learning"` 的缩写**，是最早用深度学习抽取 Speaker Embedding 的代表方法之一。

#### 1. 训练阶段：借壳「语者识别（Speaker Recognition）」

虽然我们的终极目标是做开集的 Speaker Verification，但在训练 d-vector 提取器时，**我们实际上是把 DNN 当作一个闭集的 Speaker Recognition（多分类）模型来训练**：
- 因为 Stage 1 训练集中每句话都有语者标签，所以输入一段语音，让 DNN 预测 **`Which Speaker?`**。
- **为什么要截一小段（`audio segment`）而不是喂整句？** 因为这里用的是普通全连接 **DNN**（没用 RNN），**只能接受固定长度的输入**，所以必须从整句（`whole utterance`）中切出一小段固定长度的音频送入 DNN。
- **为什么取「最后一个隐藏层（last hidden layer）」而不是最终输出层？**
  - **输出层（output layer）的缺陷**：其维度严格绑定于训练集的语者总数（例如训练集有 5,000 个语者，输出就是 5,000 维），既过于庞大，又无法自由调整。
  - **最后一个隐藏层的优势**：维度完全由工程师自由指定（例如 128、512、1024 维），不受训练语者人数限制；且因为 DNN 为了分对语者，最后一个隐藏层必然浓缩了极强的语者判别特征。

![d-vector 训练阶段：截取固定长度 audio segment 输入 DNN 训练 Speaker Recognition 分类模型](slides/slide_14_dvector_train.webp)

#### 2. 推理 / 特征提取阶段：滑动切段 + 简单平均

单看一小段音频的信息太局部，实际验证需要把**一整句话**变成一个向量。d-vector 的做法非常直接：
1. 将 `whole utterance` 切成许许多多固定长度的小段（**小段之间可以有重叠**，没有关系）。
2. 把每个小段分别送入训练好的 DNN，取出最后一个隐藏层的黄色向量。
3. 将整句话所有小段对应的隐藏层向量**全部取平均（average）**，所得向量即为代表整句的 **d-vector**。

#### 3. 性能评价（学术黑话解密）

- 李老师直言：**最早的 d-vector 论文其实并没有真正打败 i-vector**！论文里写的是 **`d-vector and i-vector are only comparable`**——在学术论文语境里，「comparable（差不多）」往往意味着**其实稍微略逊一筹**。
- 当时的卖点仅仅是「2014 年大家对深度学习还不熟，用 Deep Learning 居然能做到和强大的 i-vector 差不多，非常潮」。

![d-vector 推理提取阶段：整句切段过 DNN 后取平均得到 d-vector，性能仅与 i-vector 相当](slides/slide_15_dvector_extract.webp)

---

### 4.3 x-vector：整句级统计池化真正超越 i-vector

- **出处**：`Snyder, et al., ICASSP'18`。
- **命名趣谈**：老师坦率调侃自己也不知道 `"x"` 具体代表什么（欢迎知道的同学告诉他），推测可能只是前人已经叫了 `i-vector`、`d-vector`，作者干脆另起一个字母叫 `x-vector`。
- **历史意义**：**x-vector 的性能真正超越了 i-vector**，成为深度学习时代语者验证的经典里程碑。

#### 核心改进：训练与测试对齐——从「片段级训练」升级为「整句级训练」

对比 d-vector 的根本缺陷：
- **d-vector**：训练时是**每一小段独立去预测语者**，推理时才把整句各小段的向量硬平均起来（训练目标与推理聚合割裂）。
- **x-vector**：既然最终任务是看**一整句话**抽语者特征，那就**在训练阶段直接输入一整句话，把整句信息聚合起来再做 Speaker Recognition**！

#### 架构与 Statistical Pooling（统计池化）详解

1. **段/帧级特征提取**：与 d-vector 类似，整句语音切成多个片段分别通过底层 DNN，产出长度为 $T$ 的向量序列 $\{\mathbf{h}_1, \mathbf{h}_2, \dots, \mathbf{h}_T\}$。
2. **Statistical Pooling（统计池化层）**：将变长序列聚合为一个定长向量——在原始 x-vector 论文中，分别计算这组向量的**均值（mean）**与**方差/标准差（variance）**，然后将两者**拼接（concatenate）**在一起：
   $$\boldsymbol{\mu} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{h}_t, \qquad \boldsymbol{\sigma}^2 = \frac{1}{T}\sum_{t=1}^{T}(\mathbf{h}_t - \boldsymbol{\mu})^2, \qquad \mathbf{z}_{\text{pool}} = [\boldsymbol{\mu};\, \boldsymbol{\sigma}^2]$$
   （注：这样无论输入句子多长，$T$ 无论多大，$\mathbf{z}_{\text{pool}}$ 的维度都是固定的两倍帧特征维度。）
3. **句级 DNN 与分类输出**：将拼接后的 `[mean; variance]` 向量再送入后续的句级 DNN，最后经过 `output layer` 预测 **`Which Speaker?`**。
4. **提取 x-vector**：训练完成后，取句级 DNN 的隐藏层（图中绿色向量）输出，即为 **x-vector**。

- **补充变体**：同学可能会问「为什么不用 **LSTM** 直接把这串向量读完？」老师肯定道：**完全可以，而且如今确实有很多人选择用 LSTM 来聚合这串向量**。

![x-vector 完整架构：整句输入经底层 DNN、Statistical Pooling（mean 与 variance）与句级 DNN 训练分类并提取 x-vector](slides/slide_16_xvector.webp)

---

### 4.4 进阶句级聚合：Attention Mechanism 与 NetVLAD

从 d-vector 的「直接平均（average）」到 x-vector 的「均值+方差统计池化（statistical pooling）」，研究者进一步思考：**能不能用更聪明的方式把变长的音频片段聚合成一个定长向量？** 课堂重点介绍了两种进阶聚合机制：

1. **Attention Mechanism（注意力机制池化）** `Chowdhury, et al., ICASSP'18`：
   - **直觉**：句子中不同时间片段包含的语者辨识度不同（有些片段信息丰富，有些只是停顿或模糊音），等权平均并不合理。
   - **做法**：如图上半部分所示，将底层网络的最后一层输出 $h_1, h_2, \dots, h_T$ 分为两路——`Part a` 作为内容特征向量，`Part b` 用于学习每个时间步的**注意力权重** $\alpha_1, \alpha_2, \dots, \alpha_T$，最终做**加权求和（weighted sum）**产出句级向量（图中标注为 `d-vector` $\omega$）：
     $$\boldsymbol{\omega} = \sum_{t=1}^{T} \alpha_t \mathbf{h}_t^{(a)}$$
2. **NetVLAD** `Xie, et al., ICASSP'19`：
   - **全称**：`VLAD = Vector of Locally Aggregated Descriptors`（局部聚合描述子向量）。
   - **来源与直觉**：这是一个**从计算机视觉（影像）领域借用过来的方法**。在一段很长的声音信号中，并非处处都是语者的有效发声——里面可能夹杂着大量**杂讯（noise）**或**静音（silence）**。NetVLAD 通过 Shared CNN 提取声谱图局部特征，再映射到多个可学习聚类中心计算局部残差并拼接降维，力图**只聚焦提取真正有用的声学部分**，产出固定长度的语者向量。

> **阶段总结**：从 i-vector、d-vector、x-vector 到 Attention 与 NetVLAD，尽管池化和网络花样随时代不断演进，但它们的**核心套路完全相同**：**都是先拿 Speaker Recognition（分类任务）把模型训好 → 抽出 Speaker Embedding → 再拿去做 Speaker Verification**。

![进阶句级聚合方法：Attention Mechanism（Chowdhury et al., ICASSP'18）与 NetVLAD（Xie et al., ICASSP'19）](slides/slide_17_attention_netvlad.webp)

---

## 5. End-to-End Speaker Verification 与文本无关对抗解耦

### 5.1 为什么要做 End-to-End 联合学习？

在前一章的两阶段范式中，抽出 Speaker Embedding 后还需要人为选定一个相似度计算公式：
- **最常见做法**：对两个 Speaker Embedding 做归一化（normalization），然后计算 **Cosine Similarity（余弦相似度）**。
- **灵魂拷问**：如果别人问你「为什么用 Cosine Similarity，而不是欧氏距离或其他度量？」，其实很难给出绝对令人信服的理论回答（换成别的公式别人照样会问同样的问题）。
- **End-to-End 的核心动机**：**Can we jointly learn speaker embedding and similarity computation?** 能否把「抽取 Speaker Embedding」与「计算相似度」这两件事**放进同一个模型里端到端联合训练**，让特征空间和相似度打分器彼此配合得更好？

---

### 5.2 训练样本构造（正负样本与 GE2E）

要端到端训练一个直接输出相似度分数的模型，必须改变训练数据的组织方式。我们手上原本的数据是「一堆语者，每人说过一堆话」。假设系统预设每个语者在注册时提供 **$K$ 句注册语音（$K$ Enrollment Utterances）**：

1. **Positive Examples（正样本构造）**：
   - 随机挑选一个语者 $\text{spk } i$；
   - 从其语料中抽出 **$K$ 句话**作为注册语音，再抽出**同一语者 $\text{spk } i$ 的另外 1 句话**作为测试语音；
   - **训练目标**：因为是同一人所说，希望模型输出的相似度标量**越大越好**。

![End-to-End 正样本构造：从同一语者 spk i 抽取 K 句注册语音加 1 句评估语音](slides/slide_18_e2e_pos.webp)

2. **Negative Examples（负样本构造）**：
   - 挑选语者 $\text{spk } i$ 的 **$K$ 句话**作为注册语音；
   - 另外挑选**另一个不同语者 $\text{spk } j$（$j \neq i$）的 1 句话**作为测试语音；
   - **训练目标**：因为是不同人所说，希望模型输出的相似度标量**越小越好**。

- **进阶方法提示**：上述只是其中一种最直观的端到端采样方式。老师特别指出，目前学术界与工业界更常用的端到端训练范式是 **Generalized End-to-End（GE2E）** `Wan, et al., ICASSP'18`（同时在一个 batch 中高效构建多语者质心与正负对比损失），具体细节留给同学按文献自行研读。

![End-to-End 负样本构造与 GE2E（Generalized End-to-End, Wan et al., ICASSP'18）延伸指引](slides/slide_19_e2e_neg_ge2e.webp)

---

### 5.3 End-to-End 模型内部架构与相似度层设计

端到端模型 `Heigold, et al., ICASSP'16` 的内部结构**完全仿照传统两阶段 Speaker Verification 系统来设计**：

1. **共享参数的编码网络（Network）**：
   - $K$ 句 `Enrollment Utterance 1 ... K` 分别通过同一个 `Network`，各自产出蓝色向量（即 Speaker Embedding），随后对这 $K$ 个蓝向量**取平均（average）**，得到语者注册中心向量 $\mathbf{e}_{\text{enroll}}$。
   - 待测的 `Evaluation Utterance` 通过**同一个 `Network`**，产出橙红色向量 $\mathbf{e}_{\text{eval}}$。
2. **可学习的相似度模块（Similarity）**：
   - 将 $\mathbf{e}_{\text{enroll}}$ 与 $\mathbf{e}_{\text{eval}}$ 送入 `Similarity` 模块输出最终标量 `score`。
   - **文献中最常见的 `Similarity` 设计**：并不是复杂的大网络，而是先计算两向量的 **Cosine Similarity**，再做一层可学习的线性缩放与平移（乘以权重 $w$、加上偏置 $b$）：
     $$\text{score} = w \cdot \cos(\mathbf{e}_{\text{enroll}}, \mathbf{e}_{\text{eval}}) + b$$
   - 当然，也可以直接用一个小型神经网络来充当 `Similarity` 模块。
3. **端到端联合反传**：
   - 若为同一语者（Same Speaker），优化目标把 `score` 推高；若为不同语者（Different Speakers，如图中向下橙色箭头所示），优化目标把 `score` 压低。
   - **与两阶段法的本质区别**：架构长得几乎一模一样，但**抽 Embedding 的 `Network` 与算相似度的 `Similarity` 被包在同一个计算图里 jointly 端到端联合训练**，不再拆成彼此孤立的两个阶段。

![End-to-End 模型完整架构（Heigold et al., ICASSP'16）与 Text-dependent vs. Text-independent 概念引入](slides/slide_20_e2e_arch.webp)

---

### 5.4 Text-dependent vs. Text-independent（文本相关与文本无关）

在 Speaker Verification 实际应用中，按注册与测试时所说的内容是否受限，分为两大类：

- **Text-dependent（文本相关）**：
  - 事先规定好用户在注册（Enrollment）与评估（Evaluation）时必须说**特定的同一句口令**。
  - **课堂趣例**：就像《阿里巴巴与四十大盗》里的「**芝麻开门 / 芝麻关门**」——老师幽默吐槽，强盗们只做了固定口令（相当于只做了关键词匹配），**却没有加 Speaker Verification**，结果随便一个阿里巴巴念出同样的话就能闯进山洞！
- **Text-independent（文本无关）**：
  - 注册时让语者**随便讲**，验证时也让语者**随便讲**，两段话的文字内容完全不同。
  - **核心挑战**：网络必须真正做到**无视句子里的文字内容**，只纯粹抽取语者的声纹身份特征。

---

### 5.5 Text-independent 的对抗解耦训练（Fool Discriminator）

为了强制模型在 **Text-independent** 场景下把文字内容彻底滤除，可以引入**对抗训练（Adversarial Training）** `Yun, et al., INTERSPEECH'19`：

1. **外接文字判别器（Discriminator）**：
   - 从 `Network` 抽出的 Speaker Embedding 向量分出一条支路，送入一个 **`Discriminator`**。
   - `Discriminator` 的任务有点像**语音识别（ASR）**：试图根据这个 Speaker Embedding 反向预测出原始语音对应的 **text（文字内容）**。
2. **对抗博弈目标（Fool discriminator）**：
   - **Discriminator 的目标**：尽可能从 Embedding 里猜出文字内容。
   - **Speaker Embedding Network 的目标**：一方面继续优化端到端语者验证分数，另一方面**千方百计去骗过 Discriminator（Fool discriminator）**，让它完全猜不出原句说了什么字。
3. **解耦效果与跨课联系**：
   - 一旦 `Network` 产出的向量成功骗过了 `Discriminator`，就意味着该向量已经把**文字内容资讯彻底过滤干净，只保留纯粹的语者身份资讯**，且整个系统（含 `Similarity` 部分）依然可以**端到端联合训练**。
   - 李老师顺势点出：**这与此前 Voice Conversion（语音转换）课程中剥离内容与语者特征所用的对抗思想完全是大同小异**——核心套路一脉相承。

![Text-independent 对抗解耦架构（Yun et al., INTERSPEECH'19）：外接 Discriminator 预测 text，编码网络 Fool discriminator 滤除文字信息](slides/slide_21_text_independent_adv.webp)

---

## 6. 课堂 Q&A 实录

在课程结束前的线上提问环节，同学提出了一个非常关键的问题：

- **学生提问**：**Equal Error Rate（EER）的意义到底是什么？**
- **李宏毅老师回答要点**：
  1. 做 Speaker Verification 时必然同时存在两种错误：**「明明是同一个人却判成不同人」** 与 **「明明是不同人却判成同一个人」**。
  2. 这两种错误的大小是**互为消长（trade-off）**的，具体数值取决于你把 **threshold（阈值）** 设得多高。
  3. 因此，**你不能拿两个系统在各自不同 threshold 下的错误率直接比较**（否则只要把阈值调极端，就能把其中一种错误刷到 0%）。
  4. 所以在真正评测比较不同系统时，业界统一的做法是：**对每个系统都把 threshold 调整到「两种错误率完全相等」的位置**，看这个相等的错误率是多少，并只汇报这一个值（EER）来公平评判系统好坏。

---

## 7. 核心直觉与工程经验

1. **闭集识别 vs. 开集验证的本质分水岭**：
   - Speaker Recognition 是闭集多分类；Speaker Verification 是**开集度量问题（Stage 2/3 的语者绝不能出现在 Stage 1）**。工程上最容易犯的数据泄露错误，就是不小心把评测语者的部分音频混入了开发集（Stage 1）。
2. **数据规模决定效果下限**：
   - 语者验证极度依赖**语者多样性（Speaker Diversity）**。从 VoxCeleb（1,251 人 / 15 万句）到 VoxCeleb2（6,112 人 / 112 万句）再到 Google 私有库（18,000 人 / 3,600 万句），要让开集泛化能力达标，训练语者数通常要达到数千人、句数达百万级。
3. **为什么要抽「倒数第二层（Last Hidden Layer）」而非输出层？**：
   - 在用分类任务（Speaker Recognition）预训练 Embedding 提取器时，最后一层输出维度锁死在训练语者数 $N$ 上（$N$ 可达数千上万且随数据集变动），而倒数第二层隐藏层的维度（128/512/1024）既紧凑又可自由设计，是天然的通用表示瓶颈。
4. **训练-推理一致性（d-vector → x-vector → End-to-End）的演进主线**：
   - **第一跃迁（d-vector → x-vector）**：把「先分小段独立训、测试再平均」升级为「**训练时就通过 Statistical Pooling（mean + variance）聚合整句**」，消除了片段级训练与整句级推理的鸿沟，从而真正打败了统治多年的 i-vector。
   - **第二跃迁（两阶段 → End-to-End）**：把「先训分类器再人为套 Cosine Similarity」升级为「**模拟真实 $K$ 句注册 + 1 句测试的 Episode，联合优化网络与带 $(w, b)$ 的相似度层**」，消除了分类目标与验证目标之间的错配。
5. **去噪、聚焦与解耦的三大高级武器**：
   - 长语音混杂静音和噪音 → 用 **Attention Pooling** 或 **NetVLAD** 给高信息量片段赋高权重；
   - 文本无关场景担心模型偷懒记住口令内容 → 用 **Domain/Text Adversarial Training（外接文字判别器 + Fool discriminator）** 强制信息解耦；
   - 评测与上线分离 → 论文对比统一看 **EER**，实际业务上线（如银行客服）则根据安全成本与用户体验灵活调节 **threshold**。

---

## 8. 公式与数字核对 / 口播勘误

| 项目 | 课堂 / PPT 原始呈现 | 核对与勘误说明 |
| :--- | :--- | :--- |
| **EER 示例表（`threshold = 0.6`）** | PPT 表格中写 `TP=50, FN=50, FP=34, TN=67` | **PPT 数字笔误**：其余 5 个阈值均满足 $\text{FP}+\text{TN}=100$，此处 `34 + 67 = 101`（应为 `TN = 66`）；图中对应的横坐标仍按 $\text{FPR} \approx 0.34$ 绘制，不影响线性插值结果 $\text{EER} \approx 0.4026 \approx 0.40$。 |
| **EER 交点核验** | PPT 标注 `EER = 0.40` | 由 $(0.34, 0.50)$ 与 $(0.52, 0.22)$ 两点连线与 $y=x$ 求交：$0.34 + 0.18t = 0.50 - 0.28t \Rightarrow t = 16/46 \approx 0.3478 \Rightarrow x = y \approx 0.4026$，四舍五入精确吻合 **0.40**。 |
| **Slide 21 会议名拼写** | PPT 写 `Yun, et al., INTERSEECH'19` | **PPT 拼写笔误**：漏了字母 `P`，正确会议缩写应为 **`INTERSPEECH'19`**。 |
| **数据集规模数字** | Google: `36M utterances, 18000 speakers`；VoxCeleb: `0.15M, 1251`；VoxCeleb2: `1.12M, 6112` | 已逐字核对 `slide_12_datasets.webp`，完全一致；口播中老师提到 VoxCeleb2 为「上百万个句子、超过 5000 个 speaker」，精确数字为 1.12M 句、6,112 人。 |
| **i-vector 维度参数** | Feature Vectors `33`，MAP-GMM `512`，Supervector `33×512`，i-Vector `400` | 已核对 `slide_13_ivector.webp`，完全一致（$33 \times 512 = 16,896$ 维压缩至 400 维）。 |
| **语音转写术语还原** | 自动转写中出现 `suneven detection`、`keyword partying`、`auism`、`fresh hole`、`maha learning`、`vo lab`、`dalize` 等同音误差 | 已全部对照原 PPT 画面与音频语境精准还原为：**Sound Event Detection**、**Keyword Spotting**、**Autism Recognition**、**threshold**、**Metric-based Meta Learning**、**VoxCeleb**、**diarize**。 |
