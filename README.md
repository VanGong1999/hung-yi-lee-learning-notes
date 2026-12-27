[![李宏毅机器学习笔记](assets/cover.svg)](https://vangong1999.github.io/hung-yi-lee-learning-notes/)

<div align="center">

**[开始阅读](https://vangong1999.github.io/hung-yi-lee-learning-notes/)　 · 　[检索全部课时](https://vangong1999.github.io/hung-yi-lee-learning-notes/lessons/)　 · 　[学习记录](https://vangong1999.github.io/hung-yi-lee-learning-notes/history/)　 · 　[报告勘误](https://github.com/VanGong1999/hung-yi-lee-learning-notes/issues)**

</div>

## 同一个注意力公式，为什么能算得更快？

先在 [Transformer](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/12-transformer/) 里看清查询、键和值怎样组成注意力，再到 [Flash Attention](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/01-flash-attention/) 看一次分块计算如何减少显存读写。走到 [KV Cache](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/02-kv-cache/)，同一个问题变成了「下一个词生成时，哪些结果值得留下？」

这份中文学习笔记把李宏毅老师不同年份的课放在一起。每一节都可以从问题导读开始，跟着课堂截图和公式往下读，遇到不明白的地方，直接回到对应的 YouTube 和台大讲义。

## 从一个问题出发

| 我想弄懂 | 建议的阅读顺序 |
| --- | --- |
| 大语言模型怎么学会对话？ | [生成原理](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-01-Generative-AI-Principles-notes/) → [拆开模型](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-03-Anatomy-of-LLM-notes/) → [训练历程](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-07-LLM-Learning-Process-notes/) |
| 智能体如何从反馈中学习？ | [策略梯度](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/01-policy-gradient/) → [PPO](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/02-ppo/) → [Actor-Critic](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/06-actor-critic/) |
| 为什么生成图片时还要加噪声？ | [去噪直觉](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/01-intro/) → [DDPM](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/03-math-part1/) → [随机采样](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/06-math-part4/) |
| 怎样让模型在有限显存中运行？ | [网络压缩](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/09-network-compression/) → [分块注意力](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/01-flash-attention/) → [缓存复用](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/02-kv-cache/) |

## 课程系列，按需选读

### [01　生成式 AI 与机器学习导论](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/)

先看第 1 至 4 讲，建立使用和评估模型的直觉。再用第 5、6 讲补上训练基础，最后选读语言、图像和语音生成。

<details>
<summary><b>生成式 AI 与机器学习导论</b>　·　11 节</summary>

从模型如何预测下一个词，读到大语言模型的训练、评估与多模态生成。 [台大课程页](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php>) · [在线学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
| 00 | [课程简介](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-00-Intro-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-00-Intro-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=VuQUF1VVX40) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/policy%202025%20fall.pdf>) |
| 01 | [生成式 AI 的原理](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-01-Generative-AI-Principles-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-01-Generative-AI-Principles-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=TigfpYPJk1s) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/LLM.pdf>) |
| 02 | [上下文工程与 AI Agent](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-02-Context-Engineering-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-02-Context-Engineering-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=lVdajtNpaGI) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Agent.pdf>) |
| 03 | [解剖大型语言模型](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-03-Anatomy-of-LLM-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-03-Anatomy-of-LLM-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=8iFvM7WUUs8) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/LLMunderstand.pdf>) |
| 04 | [生成式 AI 评估的陷阱](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-04-Evaluation-Pitfalls-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-04-Evaluation-Pitfalls-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=dWQVY_h0YXU) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Evaluation.pdf>) |
| 05 | [机器学习与深度学习基础](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-05-ML-DL-Fundamentals-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-05-ML-DL-Fundamentals-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=Taj1eHmZyWw) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/BasicML.pdf>) |
| 06 | [训练神经网络的诀窍](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-06-Training-Neural-Nets-Tips-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-06-Training-Neural-Nets-Tips-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=mPWvAN4hzzY) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/TrainingTip.pdf>) |
| 07 | [大型语言模型的学习历程](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-07-LLM-Learning-Process-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-07-LLM-Learning-Process-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=YJoegm7kiUM) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/LLMtraining.pdf>) |
| 08 | [通用模型的终身学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-08-Lifelong-Learning-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-08-Lifelong-Learning-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=EnWz5XuOnIQ) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Post.pdf>) |
| 09 | [影像与声音的生成策略](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-09-Diffusion-and-Autoregressive-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-09-Diffusion-and-Autoregressive-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=ccqCDD9LqCA) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Generation.pdf>) |
| 10 | [语音语言模型发展史](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-10-Speech-LM-History-notes/>) · [Markdown](<courses/generative-ai-ml-2025/GenAI-ML-2025-Lecture-10-Speech-LM-History-notes/notes.md>) | [YouTube](https://www.youtube.com/watch?v=CbIPjrOj2Tc) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/SpeechLLM.pdf>) |

</details>

### [02　机器学习进阶](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/)

第 2 至 5 节关注可靠性，第 6 至 9 节关注学习方式与效率。想读懂语言模型，可以从最后两节开始。

<details>
<summary><b>机器学习进阶</b>　·　13 节</summary>

围绕模型在真实环境里的表现，学习异常检测、可解释性、元学习与生成模型。 [台大课程页](<https://speech.ee.ntu.edu.tw/~hylee/ml/2019-spring.php>) · [在线学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
| 01 | [机器学习的下一步](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/01-overview/>) · [Markdown](<courses/ml-next-step/01-overview/notes.md>) | [YouTube](https://www.youtube.com/watch?v=XnyM3-xtxHs) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/introduction%20%28v8%29.pdf#page=61>) |
| 02 | [异常检测](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/02-anomaly-detection/>) · [Markdown](<courses/ml-next-step/02-anomaly-detection/notes.md>) | [01](https://www.youtube.com/watch?v=gDp2LXGnVLQ) · [02](https://www.youtube.com/watch?v=cYrNjLxkoXs) · [03](https://www.youtube.com/watch?v=ueDlm2FkCnw) · [04](https://www.youtube.com/watch?v=XwkHOUPbc0Q) · [05](https://www.youtube.com/watch?v=Fh1xFBktRLQ) · [06](https://www.youtube.com/watch?v=LmFWzmn2rFY) · [07](https://www.youtube.com/watch?v=6W8FqUGYyDo) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Detection%20%28v9%29.pdf>) |
| 03 | [对抗样本与模型鲁棒性](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/03-attack-ml/>) · [Markdown](<courses/ml-next-step/03-attack-ml/notes.md>) | [01](https://www.youtube.com/watch?v=NI6yb0WgMBM) · [02](https://www.youtube.com/watch?v=zOdg05BwE7I) · [03](https://www.youtube.com/watch?v=F9N5zF7N0qY) · [04](https://www.youtube.com/watch?v=qjnMoWmn1FQ) · [05](https://www.youtube.com/watch?v=2mgLPZJOHNk) · [06](https://www.youtube.com/watch?v=z2nmPDLEXI0) · [07](https://www.youtube.com/watch?v=KH48zq2RfBA) · [08](https://www.youtube.com/watch?v=ah_Ttx6cIVU) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Attack%20%28v8%29.pdf>) |
| 04 | [可解释机器学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/04-explainable-ml/>) · [Markdown](<courses/ml-next-step/04-explainable-ml/notes.md>) | [01](https://www.youtube.com/watch?v=lnjrn3bF9lA) · [02](https://www.youtube.com/watch?v=pNpk6DPYUh8) · [03](https://www.youtube.com/watch?v=K6TpPWLc52c) · [04](https://www.youtube.com/watch?v=yORbWn7UsBs) · [05](https://www.youtube.com/watch?v=1xnhQbAV1m0) · [06](https://www.youtube.com/watch?v=K1mWgthGS-A) · [07](https://www.youtube.com/watch?v=OjqIVSwly4k) · [08](https://www.youtube.com/watch?v=gotiBlOu18I) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/XAI%20%28v7%29.pdf>) |
| 05 | [终身学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/05-lifelong-learning/>) · [Markdown](<courses/ml-next-step/05-lifelong-learning/notes.md>) | [01](https://www.youtube.com/watch?v=7qT5P9KJnWo) · [02](https://www.youtube.com/watch?v=X7aWP6LngEs) · [03](https://www.youtube.com/watch?v=8uo3kJ509hA) · [04](https://www.youtube.com/watch?v=UgLx4rjcCO8) · [05](https://www.youtube.com/watch?v=W37WANBMUTM) · [06](https://www.youtube.com/watch?v=D4aN7urRp3E) · [07](https://www.youtube.com/watch?v=CubL463rhsQ) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Lifelong%20Learning%20%28v9%29.pdf>) |
| 06 | [元学习与 MAML](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/06-meta-maml/>) · [Markdown](<courses/ml-next-step/06-meta-maml/notes.md>) | [01](https://www.youtube.com/watch?v=EkAqYbpCYAc) · [02](https://www.youtube.com/watch?v=9k4ND-xjcgM) · [03](https://www.youtube.com/watch?v=PznN0w7dYc0) · [04](https://www.youtube.com/watch?v=knaAdp5uWRg) · [05](https://www.youtube.com/watch?v=vUwOA3SNb_E) · [06](https://www.youtube.com/watch?v=dV-Crj8hsJM) · [07](https://www.youtube.com/watch?v=mxqzGwP_Qys) · [08](https://www.youtube.com/watch?v=3z997JhL9Oo) · [09](https://www.youtube.com/watch?v=9jJe2AD35P8) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Meta1%20%28v6%29.pdf>) |
| 07 | [元学习的其他方法](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/07-meta-other/>) · [Markdown](<courses/ml-next-step/07-meta-other/notes.md>) | [01](https://www.youtube.com/watch?v=NjZygLDXxjg) · [02](https://www.youtube.com/watch?v=G_xYYq772NQ) · [03](https://www.youtube.com/watch?v=p0Tn8oZWZbQ) · [04](https://www.youtube.com/watch?v=yyKaACh_j3M) · [05](https://www.youtube.com/watch?v=scK2EIT7klw) · [06](https://www.youtube.com/watch?v=semSxPP2Yzg) · [07](https://www.youtube.com/watch?v=ePimv_k-H24) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Meta2%20%28v4%29.pdf>) |
| 08 | [自编码器](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/08-autoencoder/>) · [Markdown](<courses/ml-next-step/08-autoencoder/notes.md>) | [01](https://www.youtube.com/watch?v=6ZWu4L7XOiQ) · [02](https://www.youtube.com/watch?v=hhsfEaVaeQU) · [03](https://www.youtube.com/watch?v=ZRyoCBCFMOs) · [04](https://www.youtube.com/watch?v=DRLsw4CshqU) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Auto%20%28v3%29.pdf>) |
| 09 | [网络压缩](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/09-network-compression/>) · [Markdown](<courses/ml-next-step/09-network-compression/notes.md>) | [01](https://www.youtube.com/watch?v=dPp8rCAnU_A) · [02](https://www.youtube.com/watch?v=7B8Cx7woQk4) · [03](https://www.youtube.com/watch?v=mzZzn8fBvEs) · [04](https://www.youtube.com/watch?v=fMsNf0ufYnY) · [05](https://www.youtube.com/watch?v=L0TOXlNpCJ8) · [06](https://www.youtube.com/watch?v=f0rOMyZSZi4) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Small%20%28v6%29.pdf>) |
| 10 | [生成对抗网络 GAN](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/10-gan/>) · [Markdown](<courses/ml-next-step/10-gan/notes.md>) | [YouTube](https://www.youtube.com/watch?v=ufcKFjdpT98) | [GAN 参考 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/GAN%20%28v2%29.pdf>) · [CGAN 参考 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/CGAN.pdf>) · [CycleGAN 参考 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/CycleGAN.pdf>) |
| 11 | [基于流的生成模型](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/11-flow/>) · [Markdown](<courses/ml-next-step/11-flow/notes.md>) | [YouTube](https://www.youtube.com/watch?v=uXY18nzdSsM) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/FLOW%20%28v7%29.pdf>) |
| 12 | [Transformer](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/12-transformer/>) · [Markdown](<courses/ml-next-step/12-transformer/notes.md>) | [YouTube](https://www.youtube.com/watch?v=ugWDIIOHtPA) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/Transformer%20%28v5%29.pdf>) |
| 13 | [ELMo、BERT 与 GPT](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/13-elmo-bert-gpt/>) · [Markdown](<courses/ml-next-step/13-elmo-bert-gpt/notes.md>) | [YouTube](https://www.youtube.com/watch?v=UYPa347-DdE) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/ML_2019/Lecture/BERT%20%28v3%29.pdf>) |

</details>

### [03　深度强化学习](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/)

先对照第 1 讲的策略与第 3 讲的价值函数，再进入 PPO 和 Actor-Critic。最后两讲讨论反馈稀少和只有示范的情形。

<details>
<summary><b>深度强化学习</b>　·　8 节</summary>

从奖励信号出发，理解策略梯度、PPO、Q-learning 与 Actor-Critic。 [台大课程页](<https://speech.ee.ntu.edu.tw/~hylee/mlds/2018-spring.php>) · [在线学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
| 01 | [策略梯度回顾](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/01-policy-gradient/>) · [Markdown](<courses/drl/01-policy-gradient/notes.md>) | [YouTube](https://www.youtube.com/watch?v=z95ZYgPgXOY) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PPO%20%28v3%29.pdf>) |
| 02 | [近端策略优化 PPO](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/02-ppo/>) · [Markdown](<courses/drl/02-ppo/notes.md>) | [YouTube](https://www.youtube.com/watch?v=OAKAZhFmYoI) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/PPO%20%28v3%29.pdf>) |
| 03 | [Q-learning 基础](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/03-q-learning-basic/>) · [Markdown](<courses/drl/03-q-learning-basic/notes.md>) | [YouTube](https://www.youtube.com/watch?v=o_g9JUMw1Oc) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/QLearning%20%28v2%29.pdf>) |
| 04 | [Q-learning 进阶](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/04-q-learning-advanced/>) · [Markdown](<courses/drl/04-q-learning-advanced/notes.md>) | [YouTube](https://www.youtube.com/watch?v=2-zGCx4iv_k) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/QLearning%20%28v2%29.pdf>) |
| 05 | [连续动作空间](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/05-continuous-action/>) · [Markdown](<courses/drl/05-continuous-action/notes.md>) | [YouTube](https://www.youtube.com/watch?v=tnPVcec22cg) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/QLearning%20%28v2%29.pdf>) |
| 06 | [Actor-Critic](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/06-actor-critic/>) · [Markdown](<courses/drl/06-actor-critic/notes.md>) | [YouTube](https://www.youtube.com/watch?v=j82QLgfhFiY) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/AC.pdf>) |
| 07 | [稀疏奖励](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/07-sparse-reward/>) · [Markdown](<courses/drl/07-sparse-reward/notes.md>) | [YouTube](https://www.youtube.com/watch?v=-5cCWhu0OaM) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/Reward%20%28v3%29.pdf>) |
| 08 | [模仿学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/08-imitation-learning/>) · [Markdown](<courses/drl/08-imitation-learning/notes.md>) | [YouTube](https://www.youtube.com/watch?v=rl_ozvqQUU8) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~tlkagk/courses/MLDS_2018/Lecture/IRL%20%28v2%29.pdf>) |

</details>

### [04　扩散模型](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/)

前两讲可以独立阅读。后四讲需要高斯分布、条件概率和 KL 散度基础，建议配合 DDPM 讲义顺序推导。

<details>
<summary><b>扩散模型</b>　·　6 节</summary>

从一张噪声图像开始，逐步理解文生图系统与 DDPM 的概率推导。 [台大课程页](<https://speech.ee.ntu.edu.tw/~hylee/ml/2023-spring.php>) · [在线学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
| 01 | [扩散模型如何生成图像](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/01-intro/>) · [Markdown](<courses/diffusion/01-intro/notes.md>) | [YouTube](https://www.youtube.com/watch?v=azBugJzmz-o) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DiffusionModel%20%28v2%29.pdf>) |
| 02 | [文生图的共同框架](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/02-common-framework/>) · [Markdown](<courses/diffusion/02-common-framework/notes.md>) | [YouTube](https://www.youtube.com/watch?v=JbfcAaBT66U) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/StableDiffusion%20%28v2%29.pdf>) |
| 03 | [DDPM 的训练与生成](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/03-math-part1/>) · [Markdown](<courses/diffusion/03-math-part1/notes.md>) | [YouTube](https://www.youtube.com/watch?v=ifCDXFdeaaM) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DDPM%20%28v7%29.pdf>) |
| 04 | [最大似然与变分下界](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/04-math-part2/>) · [Markdown](<courses/diffusion/04-math-part2/notes.md>) | [YouTube](https://www.youtube.com/watch?v=73qwu77ZsTM) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DDPM%20%28v7%29.pdf>) |
| 05 | [前向加噪与反向去噪](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/05-math-part3/>) · [Markdown](<courses/diffusion/05-math-part3/notes.md>) | [YouTube](https://www.youtube.com/watch?v=m6QchXTx6wA) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DDPM%20%28v7%29.pdf>) |
| 06 | [采样时为什么还要加噪声](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/06-math-part4/>) · [Markdown](<courses/diffusion/06-math-part4/notes.md>) | [YouTube](https://www.youtube.com/watch?v=67_M2qP5ssY) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2023-course-data/DDPM%20%28v7%29.pdf>) |

</details>

### [05　语言模型推理加速](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/)

先看 Flash Attention 如何减少中间矩阵读写，再看缓存如何复用历史计算。阅读时分别记录计算量、带宽和容量。

<details>
<summary><b>语言模型推理加速</b>　·　2 节</summary>

从 GPU 内存读写到逐词解码，用两讲读懂 Flash Attention 和 KV Cache。 [台大课程页](<https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php>) · [在线学习](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/>)

| 课时 | 介绍与笔记 | 原始视频 | 课件 |
| :--: | :-- | :-- | :-- |
| 01 | [Flash Attention](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/01-flash-attention/>) · [Markdown](<courses/speed-up-llm-generation/01-flash-attention/notes.md>) | [YouTube](https://www.youtube.com/watch?v=vXb2QYOUzl4) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/inference.pdf>) |
| 02 | [KV Cache](<https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/02-kv-cache/>) · [Markdown](<courses/speed-up-llm-generation/02-kv-cache/notes.md>) | [YouTube](https://www.youtube.com/watch?v=fDQaadKysSA) | [讲义 PDF](<https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/inference.pdf>) |

</details>

## 阅读提示

- 按 **/** 搜索术语。课时页可以跳转小节、放大图片、调整字号和切换深色模式。
- [学习记录](https://vangong1999.github.io/hung-yi-lee-learning-notes/history/)保存在当前浏览器。点击「标为已读」记录完成状态，继续阅读可回到上次的位置。
- 共 88 段授课视频、35 份不同的官方 PDF。部分讲次共用一份讲义。GAN 快速复习附三份相关专题讲义。使用打印按钮可以另存当前笔记为 PDF。

## 添加新课

1. 将简体中文笔记放在 `courses/<系列>/<课时>/notes.md`，配图使用同级相对路径。
2. 按 [courses.json](courses.json) 现有条目填写课时、导读、YouTube ID、讲义链接。多段视频按顺序对应正文中的二级标题 `Part 1/N` 或 `第 1 集`。
3. 在仓库根目录运行 `npm ci`、`npm run build` 和 `npm test`，再用 `python3 -m http.server 8080` 本地预览。生成脚本会同步更新网页、课时索引和本 README，修改模板请编辑 [build.mjs](scripts/build.mjs)。
4. 提交源文件和生成的页面。GitHub Pages 通过 `main` 根目录发布，无需部署应用服务器。

## 来源与致谢

感谢 [李宏毅老师](https://speech.ee.ntu.edu.tw/~hylee/) 公开课程。本项目是个人学习整理，与台湾大学及授课团队无官方隶属关系。课件、视频和截图的权利归各自作者所有，笔记如有出入请以原课为准。公式由 [KaTeX](https://katex.org/) 排版，图标来自 [Lucide](https://lucide.dev/)。

[返回 AI Inference 资料库](https://vangong1999.github.io/ai-inference/)
