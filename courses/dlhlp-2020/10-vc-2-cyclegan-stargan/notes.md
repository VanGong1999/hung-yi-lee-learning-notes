# 李宏毅《DLHLP 2020》第 10 讲：Voice Conversion (2/2) - CycleGAN and StarGAN

- 视频：https://www.youtube.com/watch?v=JUWVuF2ucTk
- 时长：24:25
- 讲者：李宏毅（Hung-yi Lee）
- 课程投影片：Voice Conversion (v3).pdf（视频简介中给出，与上一讲共用）
- 本讲主题：**声音转换（Voice Conversion, VC）的第二部分**。上一讲讲的是 **Feature Disentangle（特征解耦）**：把声音里的内容信息和说话人信息拆开，再重新组合。这一讲先补上特征解耦的一个关键问题——**训练时从没真正做过声音转换**——以及对应的 **2nd Stage Training（第二阶段训练）**；然后进入另一条路线：**Direct Transformation（直接转换）**，也就是**不显式拆特征，直接把 A 的声音变成 B 的声音**。直接转换的代表方法是从图像风格转换借来的 **CycleGAN**，以及把它从“一对一”推广到“多对多”的 **StarGAN**。最后老师指出这两条路线并不冲突，可以结合，并顺带提到用 flow-based model 做声音转换的 **Blow**。

> 阅读说明：本讲投影片上**没有写出损失函数公式**，老师是用图和口述讲清楚每个训练目标。下文中的公式是把老师口述的目标写成标准形式，便于对照；凡属补充、投影片或口述没有展开的内容，都会标明“补充”。

---

## 0. 开场：接着上一讲的声音转换

老师开场说：**好，那我们就继续讲 voice conversion。上周我们讲了 feature disentangle 的技术。**

回顾上一讲：做 feature disentangle 时，其实是在训练一个**像 autoencoder 一样的架构**：

- 有一个 **Content Encoder（内容编码器）**，负责取出“说了什么”；
- 可能有一个 **Speaker Encoder（说话人编码器）**，负责取出“谁在说”；
- 有一个 **Decoder（解码器）**，把这两部分信息合起来，把声音信号产生出来。

这一讲要回答的第一个问题是：**像这样用 autoencoder 方式训练的架构，会有什么样的问题？**

---

## 1. 特征解耦的问题：训练时从来没有做过声音转换

![特征解耦的问题：训练时内容与说话人来自同一人，测试时来自不同人，结果品质偏低](slides/01_issues_train_test_mismatch.webp)

老师说，用这种 autoencoder 的训练方法，**产生出来的声音未必都非常理想**。一个可能的原因是：

> **模型在 training 的时候，从来没有考虑过要做 voice conversion 这件事情。**

为什么这么说？想想模型在 training 的时候：

- Content Encoder 和 Speaker Encoder **吃的是同一个 speaker 的信息，甚至吃的是同一个句子的信息**。
- 把同一个句子的内容丢进 Content Encoder，把它的说话人信息丢进 Speaker Encoder，然后用 autoencoder 的方式去 **minimize reconstruction error（最小化重建误差）**。

投影片上半部分 **Training** 画的就是这个情况：说话人 **A** 说 “How are you?”，这句话同时进入 Content Encoder；说话人信息也来自 **A**。图上用虚线标出 **The Same Speakers（同一个说话人）**。Decoder 输出 reconstructed 的声音。旁边还有一个 Discriminator，输出 “Which speakers?”，这是上一讲讲过的对抗训练：让内容表示里不要残留说话人信息。

但是到了 **testing**：

- **模型第一次知道，原来现在我们要做 voice conversion，不是要做 autoencoder。**
- **模型第一次知道，原来 Content Encoder 和 Speaker Encoder 吃的可以是不同 speaker 的来源。**

我们期待：虽然 training 的时候没有做过 voice conversion，但 testing 的时候如果给 Content Encoder 和 Speaker Encoder 不同的 speaker，也许还是可以得到想要的结果。**但是往往事与愿违。** 因为 **training 和 testing 的状况不一样**，testing 时不一定能得到理想的结果。

投影片下半部分 **Testing** 画的是：说话人 **B** 说 “Hello”，进入 Content Encoder；说话人信息来自 **A**。图上标出 **Different Speakers（不同的说话人）**，目标是 “**A is reading the sentence of B**”，也就是让 A 用自己的声音读出 B 说的那句话。右上角用红字标出 **Low Quality（品质偏低）**。

**这就是训练与测试不一致（train/test mismatch）**：训练目标是“重建自己”，测试任务却是“换成另一个人”。

---

## 2. 第二阶段训练：在训练时就把声音转换考虑进来

老师接着问：**所以怎么办呢？** 答案是可以做一个 **second stage training（第二阶段训练）**。

> **这个 second stage training，对得到好的 voice conversion 结果是蛮有帮助、蛮关键的。**

### 2.1 想法：让两个编码器吃不同说话人的句子

一般训练 feature disentangle 的方法，在 training 时从来没有把 voice conversion 考虑进来。能不能在 training 时就把这件事考虑进来？**是有可能的。**

- 可以给 Content Encoder 和 Speaker Encoder **不同的 speaker**。
- 在 training 时，sample 一个句子给 Content Encoder，sample 另一个 speaker 给 Speaker Encoder。
- 这样 Decoder 看到的是**来自不同句子、来自不同 speaker** 的内容和说话人信息，再让它 synthesize 声音出来。

### 2.2 困难：没有正确答案，就没有办法训练

这样做会遇到一个问题。为什么之前都不这样做？

> 如果 Content Encoder 和 Speaker Encoder 的 speaker 是不同的，**Decoder 应该要 synthesize 什么样的声音信号，我们是没有正确答案的。**

老师强调：**没有 ground truth，没有正确答案，你根本就没有办法做训练这件事情。**

之前的 feature disentangle 模型之所以能训练，是因为用了类似 autoencoder 的方法：让 Content Encoder 和 Speaker Encoder 吃**同一个句子**，再叫 Decoder 把**同一个句子**产生回来。这时重建目标是已知的。

但现在，如果让两个编码器吃**不同的句子**，而且这些句子**来自不同的语者**，那么 Decoder 输出的声音信号，**正确答案是什么，你不会知道，那就没办法训练了。**

投影片上，B 说 “Hello” 进入 Content Encoder，说话人信息来自 A，两者是 **Different Speakers**。Decoder 的输出旁边写着 **“No learning target???”**：没有学习目标。

### 2.3 用 Discriminator 代替 ground truth：让输出听起来像真的声音

![第二阶段训练：加入 Discriminator，判断输出是真实声音还是合成声音](slides/02_second_stage_discriminator.webp)

**所以怎么办呢？这边引入了 GAN 的概念。**

再训练一个 **Discriminator（判别器）**。这个 Discriminator 的任务是判断：这句声音信号**听起来像是真正的声音信号，还是 Decoder synthesize 出来的声音信号**。投影片上 Discriminator 的输出写着 **“real or generated?”**。

有了这个 Discriminator 以后，**Decoder 要想办法去骗过这个 Discriminator**。投影片右上角写着 **“Cheat discriminator”**。

老师的解释是：

- 我们不知道现在合成出来的声音信号应该听起来像什么样，它的 ground truth、正确答案应该是什么；
- 但有了 Discriminator 以后，**至少可以确保 Decoder 输出来的声音信号听起来像是真正的声音信号**；
- 它听起来至少可能是**比较清晰的，像是人讲的一个句子**。

也就是说，Discriminator 不能告诉 Decoder “正确的波形是哪一条”，但能告诉它“你现在的输出像不像真人说的话”。这是在**没有配对答案**时，给 Decoder 的一个额外训练准则。投影片左下角把这一块标为 **Extra Criterion for Training（训练的额外准则）**。

### 2.4 再加 Speaker Classifier：让输出听起来像目标说话人

![第二阶段训练：Discriminator 判断真假，Speaker Classifier 判断是哪一个说话人](slides/03_second_stage_speaker_classifier.webp)

老师说，这边还可以再加一个 **Speaker Classifier（说话人分类器）**。

**Speaker Classifier 存在的目的，是判断这段声音信号是不是某一个人讲的。** 投影片上它的输出写着 **“which speaker?”**。

举例：

- Content Encoder 的输入是 B 说的 “Hello”；
- Speaker Encoder 这边告诉 Decoder：我们要合成 **A** 的声音；
- 虽然我们**不知道 A 说 “Hello” 的声音信号长什么样**；
- 但有了 Speaker Classifier 以后，**Decoder 会想办法让 Speaker Classifier 把它合成出来的这段声音，分类成属于 A 这个语者的声音**。

投影片右上角在 “Cheat discriminator” 下面又加了一行 **“Help speaker classifier”**：Decoder 要帮助 Speaker Classifier 做出正确的说话人判断，也就是让输出被认成目标说话人。

所以，虽然不知道 A 说 “Hello” 的声音信号是怎样，**至少可以让这段声音信号听起来像是 A 讲的**。

> **老师的结论：这个方法对于让 voice conversion 系统的品质变好，是蛮有帮助的。**

两个额外准则合在一起，正好补上“没有 ground truth”的缺口：

| 额外准则 | 回答的问题 | 对 Decoder 的要求 |
| --- | --- | --- |
| Discriminator | real or generated? | 输出要像真实的人声，清晰、像人讲的句子 |
| Speaker Classifier | which speaker? | 输出要被判断成目标说话人，例如 A |

### 2.5 训练技巧：第二阶段只训练 Patcher

![第二阶段只训练 Patcher：Patcher 的输出加到 Decoder 的输出上](slides/04_second_stage_patcher.webp)

老师接着讲一个训练上的发现：

> 如果直接 update Decoder 的参数，去骗过 Discriminator、去让 Speaker Classifier 得到正确的分类结果，**其实很容易不小心一训练就坏掉了。**

怎么办？老师说，发现一个**有效的 tip**：加一个 **Patcher**。

Patcher 的意思是“打补丁的东西”：

- 它也是一个 model；
- **它吃的 input 跟 Decoder 一样**：Decoder 吃 Content Encoder 的输出和 Speaker Encoder 的输出，产生一段声音信号；Patcher 也吃同样的输入，也产生一段声音信号；
- **Patcher 产生的这段声音信号，会加到原来 Decoder 的输出上面**，然后再交给 Discriminator 和 Speaker Classifier。

投影片右上角写着：**“Only learn the patcher in the 2nd stage”**，也就是第二阶段**只学习 Patcher**。图上 Patcher 的输出是一段灰色波形，用 “+” 加到 Decoder 输出的绿色波形上。

Patcher 的作用就是**打补丁**：本来 Decoder 输出的结果不太好，所以 Patcher 把一些补丁加到 Decoder 的输出上。期待加上补丁之后：

- 丢给 Discriminator，会让 Discriminator 觉得合成出来的声音听起来是真实的；
- 丢给 Speaker Classifier，会让它知道这段声音应该是 A 的声音。

> **老师的经验：不直接去动 Decoder，而改用另外一个额外的 model，会让训练的结果比较容易成功，也会让训练的结果比较稳定。**

这样做的直觉是：第一阶段已经学好的 Decoder 被固定住，第二阶段只学一个“修正量”。即使对抗训练不稳定，也不会把原来能重建语音的 Decoder 一起训坏。

投影片右上角列出的相关文献是 **[Chou, et al., INTERSPEECH’18]** 和 **[Liu, et al., INTERSPEECH’19]**。

---

## 3. 另一条路线：Direct Transformation（直接转换）

![声音转换的分类：非平行数据下分为特征解耦与直接转换，红框标出 Direct Transformation](slides/05_categories_direct_transformation.webp)

老师说：以上是 feature disentangle 的方法。**接下来要谈下一个方法。**

下一个方法是：**直接把 A 的声音转成 B 的声音。**

- 刚才讲 feature disentangle 时，要把声音信号里跟 speaker 有关、跟 content 有关的信息**解离开来**。
- 现在**不想那么麻烦**：直接训练一个 model，**输入 A 的声音信号，希望直接输出的就是 B 的声音信号**。

怎么做到这件事？**这边直接借用了在影像上非常常被拿来做影像风格转换的 CycleGAN。**

老师特别说明：

- 等一下介绍的内容，**其实跟 CycleGAN 是一模一样的**。
- 如果听过他讲 GAN 的课程，会发现这部分内容和讲 CycleGAN 的内容一模一样，只是讲 CycleGAN 时都拿**影像**作为例子。
- **这边唯一不同的地方，就只是把影像换成声音，然后就结束了。**

投影片 “Categories” 把声音转换的数据条件分成两类：

- **Parallel Data（平行数据）**
- **Unparallel Data（非平行数据）**，再分成：
  - **Feature Disentangle（特征解耦）**
  - **Direct Transformation（直接转换）**，这一项被红框标出，表示接下来要讲它。

投影片右侧对 Direct Transformation 的说明是：

- **Training without parallel data（不需要平行数据就能训练）**
- **Using CycleGAN（使用 CycleGAN）**

旁边画了一个 Voice Conversion 模块：黄色波形进去，绿色波形出来，表示直接从一种声音变到另一种声音。

---

## 4. CycleGAN 做声音转换

### 4.1 两个说话人的非平行录音

![CycleGAN：Speaker X 与 Speaker Y 的声音，两者的句子不必相同](slides/06_cyclegan_two_speakers.webp)

**CycleGAN 是怎么运作的呢？**

假设收集了两个人的声音：老师口播里用了一个课堂玩笑，一个是**新垣结衣**的声音，另外一个是一个**死肥宅**的声音。投影片上对应标成 **Speaker X** 和 **Speaker Y**，旁边分别是蓝色和橙色的特征条。

要注意：这里**不要求** X 和 Y 说过同样的句子。这正是 “Training without parallel data” 的意思。

投影片标注的文献是 **[Kaneko, et al., ICASSP’19]**，即 CycleGAN-VC2。

### 4.2 生成器 $G_{X\to Y}$：把 X 的声音转成 Y 的声音

我们要训练一个 generator，它可以**把 X 的声音转成 Y 的声音**。

- 这个 generator 吃 X 的声音进来；
- 希望通过一连串的转换——老师说，也不知道它具体怎么转换，反正网络自己会做到这件事——得到 Y 的声音；
- 老师还说，也许里面也做了某种特征处理，这不重要，反正它就是可以把 X 的声音转成 Y 的声音。

这个生成器记作 $G_{X\to Y}$。

### 4.3 判别器 $D_Y$：判断输入是不是 Speaker Y 的声音

![CycleGAN：生成器把 Speaker X 的声音变成接近 Speaker Y 的声音，判别器输出一个标量](slides/07_cyclegan_generator_discriminator.webp)

问题是：**我们并不知道 X 的声音转成 Y 的声音，应该听起来像什么样子。** 没有配对的目标，就不能直接算重建误差。

**那怎么办？怎么训练这个 generator 呢？你需要一个 discriminator。**

- **只需要提供给 discriminator 很多 Y 的声音。**
- Discriminator 就会学会鉴别：一段声音信号**是 Y 的声音，还是不是 Y 的声音**。
- 这个 discriminator 以一段声音信号作为输入，**输出一个 scalar（标量）**。这个 scalar 代表：**输入的这段声音信号，听起来像不像是 Y 的声音。**

投影片上这个判别器记作 $D_Y$，输出 scalar，旁边写着 **“Input audio belongs to speaker Y?”**。下方是 Speaker Y 的若干段真实声音，它们和生成器的输出一起交给 $D_Y$。生成器输出上方写着 **“Become similar to speaker Y”**。

**Generator 训练的目标，就是要想办法骗过这个 discriminator。** 如果 generator 成功骗过 discriminator，那就代表 generator 输出的声音信号**听起来像是 Y 的声音**。

把这个对抗目标写成标准形式（补充写法，投影片未列公式）：判别器希望把真实的 Y 判为真、把转换结果判为假；生成器则希望转换结果被判为真。

$$
\mathcal{L}_{\text{adv}}^{Y}(D_Y) = -\mathbb{E}_{y \sim Y}\big[\log D_Y(y)\big] - \mathbb{E}_{x \sim X}\big[\log\big(1 - D_Y(G_{X\to Y}(x))\big)\big]
$$

$$
\mathcal{L}_{\text{adv}}^{Y}(G_{X\to Y}) = -\mathbb{E}_{x \sim X}\big[\log D_Y(G_{X\to Y}(x))\big]
$$

这里 $D_Y(\cdot)$ 输出的就是投影片上的那个 scalar。

### 4.4 只靠对抗训练不够：生成器可能无视输入

![只靠判别器时，生成器可能 ignore input，输出并不符合声音转换的要求](slides/08_cyclegan_ignore_input.webp)

> **但是，如果我们只是 train 一个 generator、train 一个 discriminator，是不够的。**

老师说，讲 CycleGAN 的时候也已经提过类似的问题。问题是：**这个 generator 可能会学到“不要管输入”。**

用课堂上的例子来说：

- 生成器可能不管输入 X 的声音是什么，不管那个死肥宅在说什么；
- 不管他说什么，都合成出新垣结衣最常讲的一句话。
- 老师笑说，自己想了半天也不知道新垣结衣最常讲的话是什么，也许有人比较清楚，可以再告诉他。
- 总之，**这个 generator 可能会完全无视输入讲的话，反正就是输出一段听起来像是目标说话人讲的声音，就结束了。**

投影片上，Speaker X 的输入旁边用红字写着 **“ignore input”**；生成器输出旁边虽然写着 “Become similar to speaker Y”，但右侧用红字写着 **“Not what we want!”**。

原因很直接：判别器只检查“像不像 Y”，**并不检查“说的内容是不是原来那句话”**。所以一个永远输出 Y 最常见的一句话的生成器，也可能骗过判别器。**这不是我们要的声音转换。** 声音转换要求：**说话人变成 Y，但内容保持不变。**

### 4.5 Cycle Consistency：转过去再转回来，要和原来越接近越好

![Cycle consistency：X 经两个生成器转回 X，要求输入与输出越接近越好](slides/09_cycle_consistency.webp)

**那怎么办呢？我们还需要加另外一个 generator。**

- 这个 generator 会**把 Y 的声音转回 X 的声音**，记作 $G_{Y\to X}$。
- 把 X 的声音转成 Y 的声音，再把 Y 的声音转成 X 的声音。
- **要让输入的声音信号和输出的声音信号越接近越好。**

> **这个东西叫做 cycle consistency（循环一致性）。**

投影片上方用红色括号把最初的输入和最后的输出连起来，写着 **“as close as possible (L1 or L2 distance)”**，中间标着 **“Cycle consistency”**。靠近输出的一侧还标了 **“close”**，表示转回来的结果要接近原来的输入。

直觉是：如果 $G_{X\to Y}$ 无视输入、总是输出同一句话，那么 $G_{Y\to X}$ 就无法从这句固定的话里恢复出原来 X 到底说了什么。要让转回来的结果接近原输入，**中间那一步就必须把输入的内容保留下来**。Cycle consistency 因此约束了内容不被丢掉。

写成公式（补充写法）：

$$
\mathcal{L}_{\text{cyc}}^{X\to Y\to X} = \mathbb{E}_{x \sim X}\Big[\big\| G_{Y\to X}\big(G_{X\to Y}(x)\big) - x \big\|_1\Big]
$$

如果用 L2，就把 $\|\cdot\|_1$ 换成 $\|\cdot\|_2^2$。投影片写的是 **L1 or L2 distance**，两种都可以。

### 4.6 怎么衡量两段声音“接近”：声音就是向量序列

老师接着回答一个可能的疑问：**怎么让两段声音信号越接近越好？**

- 对 neural network 来说，**声音信号其实就是一个 vector sequence（向量序列）**。
- 这门课里说“把一段声音信号丢进 network”，实际上做的是：把一段声音信号表示成一个 **acoustic feature sequence（声学特征序列）**，也就是一个 vector sequence，也就是**一个 matrix（矩阵）**，再丢进 network。
- 所以 network **输出一段声音信号，其实就是输出一个 acoustic feature sequence，也就是输出一个 matrix**。

> **要让两个 matrix 越接近越好，其实就是算它们的 L1 或 L2 distance。**

至于这个 matrix、这个 acoustic feature 到底是什么，**可以用各式各样不同的 acoustic feature**。老师提到：**作业里面也有一题，就是问你现在用的程序，它的 acoustic feature 用的是什么。**

工程上这意味着：CycleGAN 比较的不是原始波形本身，而是某种声学特征矩阵。特征选得不同，L1/L2 距离衡量的东西也不同，所以要知道自己的实现用的是哪一种特征。

### 4.7 一个小技巧：Identity 目标，让训练更稳定

老师说，这时候还有一个**小小的 tip**：

- 你想要训练一个把 X 转成 Y 的 generator。
- 训练时，不只要丢给它 X 的声音，让它转成 Y 的声音。
- **还可以再多加一个训练目标：直接给这个 generator Y 的声音，希望它可以合成出一模一样的 Y 的声音。**

为什么？因为这个 generator 的任务是把声音变成 Y 的声音。**如果输入本来就已经是 Y 的声音，吐出来应该是一段一模一样的声音。**

> **这个让你的训练比较稳定一点。**

这就是常说的 **identity loss（恒等损失）**。老师在这里没有使用这个英文名称，也没有在投影片上画出这一项；他讲的是这个训练目标本身。写成公式（补充写法）：

$$
\mathcal{L}_{\text{id}}^{Y} = \mathbb{E}_{y \sim Y}\Big[\big\| G_{X\to Y}(y) - y \big\|_1\Big]
$$

对另一个方向，则是把 X 的声音交给 $G_{Y\to X}$，希望输出仍是原来的 X：

$$
\mathcal{L}_{\text{id}}^{X} = \mathbb{E}_{x \sim X}\Big[\big\| G_{Y\to X}(x) - x \big\|_1\Big]
$$

### 4.8 完整的 CycleGAN 是双向的

![完整的双向 CycleGAN：上下两个循环，分别由 DY 和 DX 判断说话人](slides/10_cyclegan_bidirectional.webp)

老师说：**这个 CycleGAN 还可以是双向的。**

- 投影片**上半部**是把 X 转成 Y，再把 Y 转成 X。中间的 $G_{X\to Y}$ 输出交给 $D_Y$，$D_Y$ 输出 **“scalar: belongs to speaker Y or not”**。上方红色括号写着 **“as close as possible”**。
- 同样地，也可以**先把 Y 的声音转成 X 的声音**。这是下半部：橙色的 $G_{Y\to X}$ 把 Y 转成 X。
- 再加一个 discriminator $D_X$，判断现在这个橙色 generator 输出的声音**像不像是 X 的声音**。图上 $D_X$ 输出 **“scalar: belongs to speaker X or not”**。
- 然后要有另外一个 generator，把 X 的声音转回 Y 的声音，也就是蓝色的 $G_{X\to Y}$。
- **一样要有 cycle consistency 的 loss**：让 Y 的声音变成 X 的声音以后，再通过第二个 generator 从 X 的声音变回 Y 的声音，**输入和输出要越接近越好**。下方红色括号同样写着 **“as close as possible”**。

> **老师说：这个就是完整的 CycleGAN。**

反方向的循环一致性是：

$$
\mathcal{L}_{\text{cyc}}^{Y\to X\to Y} = \mathbb{E}_{y \sim Y}\Big[\big\| G_{X\to Y}\big(G_{Y\to X}(y)\big) - y \big\|_1\Big]
$$

完整的循环一致性把两个方向加起来：

$$
\mathcal{L}_{\text{cyc}} = \mathcal{L}_{\text{cyc}}^{X\to Y\to X} + \mathcal{L}_{\text{cyc}}^{Y\to X\to Y}
$$

把老师讲到的各项合在一起，生成器一侧的总目标可以写成：

$$
\mathcal{L}_{G} = \mathcal{L}_{\text{adv}} + \lambda_{\text{cyc}}\,\mathcal{L}_{\text{cyc}} + \lambda_{\text{id}}\,\mathcal{L}_{\text{id}}
$$

其中对抗项负责“像目标说话人”，循环一致性负责“内容不要丢”，identity 项负责“本来就是目标说话人时不要乱改”。权重 $\lambda_{\text{cyc}}$、$\lambda_{\text{id}}$ 是补充写法里的记号，**课堂上没有给出具体数值**。

---

## 5. StarGAN：CycleGAN 的进阶版，从一对一到多对多

### 5.1 CycleGAN 的限制：N 个说话人需要 $N \times (N-1)$ 个生成器

![StarGAN：四个说话人两两互转；CycleGAN 在 N 个说话人时需要 N 乘以 N-1 个生成器](slides/11_stargan_n_generators.webp)

老师说，接下来要讲的是 **StarGAN**。**这个 StarGAN 是 CycleGAN 的一个进阶版。**

刚才的设定是：有一个 speaker X，有一个 speaker Y，CycleGAN 可以把 X 转成 Y，也可以把 Y 转成 X。这是**一对一（1-to-1）**的转换。

**但是如果我们今天有多个语者，CycleGAN 那个想法就不太适用了。**

- 假设有**四个语者**；
- 显然就要在这些语者**两两之间都做 CycleGAN**，才有办法让这四个语者的声音**互相转换**。

投影片上四个说话人 $s_1, s_2, s_3, s_4$ 之间画满了双向箭头，形成星形连接，这也是 StarGAN 名字的直观来源。

> **在 CycleGAN 里面，假设你有 N 个 speaker，你需要 $N \times (N-1)$ 个 generator，才能够把这 N 个 speaker 的声音互转。**

投影片原文是：

> For CycleGAN: If there are N speakers, you need N x (N-1) generators.

原因是：每一对说话人之间有两个方向，从 $s_i$ 到 $s_j$ 和从 $s_j$ 到 $s_i$ 各需要一个生成器。N 个说话人两两配对有 $\binom{N}{2}$ 对，每对 2 个方向，所以

$$
2 \times \binom{N}{2} = 2 \times \frac{N(N-1)}{2} = N(N-1)
$$

例如 $N = 4$ 时，需要 $4 \times 3 = 12$ 个生成器。说话人一多，模型数量按平方增长。

**所以就有了 CycleGAN 的进阶版，叫做 StarGAN。** 投影片标注 **[Kaneko, et al., INTERSPEECH’19]**，即 StarGAN-VC2。

### 5.2 生成器的改变：一个生成器，靠说话人向量决定转成谁

![StarGAN：生成器同时接收声音和目标说话人向量，判别器同时接收声音和说话人信息](slides/12_stargan_generator_discriminator.webp)

**StarGAN 是怎么运作的呢？我们要改一下 generator 和 discriminator。**

先看 generator：

- 在刚才的 CycleGAN 里，generator **只会做一件事，它只有一个专长、只有一个能力**：把 X 的声音转成 Y 的声音，或者把 Y 的声音转成 X 的声音。
- 在 StarGAN 里，generator 是**多才多艺的**，它可以做各式各样不同的事情：**它可以把输入的声音信号，转成各式各样不同的、你要的语者的声音。**

**怎么告诉 generator，你要产生的是谁的声音呢？**

1. 首先给 generator 一段声音信号，也就是要被转换的那段声音：speaker $s_i$ 的声音。
2. 如果要把 $s_i$ 的声音转成 $s_j$ 的声音，就要告诉 generator：**现在要把输入的声音转成 speaker $s_j$ 的声音。**
3. 所以要给 generator 一个 speaker 的 information。

投影片上半部分：左边是 **audio of speaker $s_i$**，进入 $G$；下方箭头把 **speaker $s_j$** 送进 $G$；右边输出 **audio of speaker $s_j$**。右上角写着：**“Each speaker is represented as a vector.”（每个说话人都表示成一个向量。）**

**怎么把 speaker 的信息给 generator？** 老师说，上一讲讲 feature disentangle 时已经讲过类似的问题。可以有不同做法：

- **One-hot 向量**：每个 speaker 都是一个向量，这个向量只有一维是 1，其他都是 0。如果有 100 个语者，这个向量就是 100 维，再丢给 generator。
- **预训练的 Speaker Encoder**：如果有一个已经 pretrain 好的 speaker encoder，它可以把每个语者的声音特征用一个 **continuous（连续）的向量**表示。这时给 generator 的就不是 one-hot，而是一个连续向量。

> **所以，一个 speaker 要怎么表示，是可以有各式各样不同方法的。**

老师进一步说：如果有一个已经 pretrain 好的 speaker encoder，**甚至可以拿训练时从来没有看过的语者**，它也可以抽出一个向量。把这个向量丢给 generator，**generator 就有可能把输入的声音，转成训练时从来没有看过的语者的声音。**

总之，generator 的改变是：**我们需要告诉它，现在要转出来的声音应该是哪一个 speaker 的声音。**

### 5.3 判别器的改变：也要吃说话人信息

再看 discriminator：

- 原来的 discriminator 吃一段声音信号，判断这段声音**是不是某个人讲的**。
- 原来的 discriminator **也只会做一件事**：只会判断输入的声音是不是某一个特定的人讲的。

在 StarGAN 里，discriminator 的改变是：**它也要吃一个 speaker 的信息。**

- 要告诉 discriminator：现在要鉴别的是，这段声音**是不是某一个语者讲的**。
- 例如现在要鉴别这段声音是不是 speaker $s_i$ 讲的。
- Discriminator 会根据输入的 speaker information，去判断这段声音**听起来像不像是这一个 speaker**。

投影片下半部分：一段声音和 **speaker $s_i$** 一起进入 $D$，输出 **“scalar: belongs to input speaker or not”**。

注意投影片这里的写法：生成器旁边的目标说话人标成 $s_j$，判别器旁边的说话人标成 $s_i$。它们都表示“当前要指定的那个说话人”，只是这一页分别画了生成器和判别器各自的输入。到下一页讲训练流程时，会统一用 $s_k$ 表示来源说话人、用 $s_i$ 表示目标说话人。

### 5.4 StarGAN 的训练：同一个生成器用两次，完成循环

![CycleGAN 与 StarGAN 的训练对照：StarGAN 用同一个生成器先转到目标说话人，再转回来源说话人](slides/13_stargan_vs_cyclegan.webp)

知道 StarGAN 里的 generator 和 discriminator 长什么样以后，就可以看 StarGAN 怎么运作。

> **它的运作方式跟 CycleGAN 基本上就是大同小异。**

老师特别把 CycleGAN 的运作方式放在投影片**上方**，方便比较。上方是 CycleGAN：输入经过 $G_{X\to Y}$ 变成 Y 的声音，再经过 $G_{Y\to X}$ 变回 X 的声音；中间输出交给 $D_Y$，判断是否属于 speaker Y；红色括号要求输入和输出 **as close as possible**。

下方是 StarGAN 的训练过程：

1. **随便 sample 某个 speaker 的声音。** 例如 sample 到 speaker $s_k$ 的声音。
2. **再随便 sample 某一个 speaker。** 例如 sample 到 speaker $s_i$。
3. Generator 就知道：现在要把 speaker $s_k$ 的声音转成 $s_i$ 的声音，于是把 $s_i$ 的声音合成出来。图上第一个 $G$ 的下方输入是 **speaker $s_i$**，左边输入是 **audio of speaker $s_k$**。
4. **Discriminator 判断这段声音是不是 $s_i$ 的声音。** 它怎么知道现在要判断的是 $s_i$，而不是 $s_k$、不是 $s_j$、不是别人？所以要把 **speaker 的信息也丢给 discriminator**。Discriminator 看着这个 speaker 信息，再看着 generator 合成出来的结果，判断这段声音听起来像不像是 $s_i$ 讲的。
5. **接下来把同一个 generator 再拿来用一次，但这次给它不同的 speaker 信息。** 刚才给 generator 的是 $s_i$ 的信息，输入是 $s_k$ 的声音。现在把上一步的输出再送进同一个 $G$，并给它 **$s_k$** 的信息。
6. 因为给的 speaker 信息不同，generator 做的事情也不同：**它会把这段声音转回 $s_k$ 的声音。**
7. **同样要让输入和输出越接近越好。** 输入是 $s_k$ 的声音；先告诉 generator 转成 $s_i$，再告诉它转回 $s_k$；最后的输出要接近原来的 $s_k$。

> **这就是 StarGAN 的训练方式。**

和 CycleGAN 对照：

| | CycleGAN | StarGAN |
| --- | --- | --- |
| 转换范围 | 一对一：X 与 Y 互转 | 多对多：任意 $s_k$ 转到任意 $s_i$ |
| 生成器 | 每个方向一个专用生成器，$G_{X\to Y}$、$G_{Y\to X}$ | **同一个** $G$，由输入的说话人向量决定目标 |
| 判别器 | 每个目标说话人一个判别器，$D_Y$、$D_X$ | **同一个** $D$，额外输入说话人信息 |
| 循环一致性 | 转过去再转回来，输入输出越接近越好 | 同样的循环，只是两次都用同一个 $G$ |
| 多说话人代价 | N 个说话人需要 $N \times (N-1)$ 个生成器 | 一个生成器覆盖所有方向 |

循环一致性写成公式（补充写法）：

$$
\mathcal{L}_{\text{cyc}}^{\text{Star}} = \mathbb{E}_{x_k,\, s_k,\, s_i}\Big[\big\| G\big(G(x_k, s_i),\, s_k\big) - x_k \big\|_1\Big]
$$

其中 $x_k$ 是 speaker $s_k$ 的声音，$G(x_k, s_i)$ 是转成 $s_i$ 的结果，再以 $s_k$ 为条件转回来。

### 5.5 投影片省略的 Classifier

投影片左下角用蓝字写着：**“The classifier is ignored here.”（这里忽略了 classifier。）**

老师对应的说明是：

> 其实在训练 StarGAN 的时候，**你还会再加上一个 classifier**。今天在这个投影片上，我们省略了加 classifier 的这个部分。**你可以自己去读一下原始论文，看看这个 classifier 是怎么被加进去的。**

也就是说，课堂上的图只画出了对抗判别和循环一致性，**没有展开这个 classifier**。

补充（不是课堂上展开的内容，便于对照论文）：StarGAN 系列里这个额外的 classifier 通常叫 **domain classifier（领域分类器）**。它看一段声音，判断这段声音属于哪一个说话人（领域）。训练时有两种用法：

- 对**真实**声音，domain classifier 要能正确分出它属于哪个说话人；
- 对**生成**的声音，generator 要让 domain classifier 把它分到**指定的目标说话人**。

它的作用和前面第二阶段训练里的 Speaker Classifier 很像：对抗判别器主要保证“像真的目标声音”，domain classifier 进一步明确要求“属于指定的那个说话人”。具体损失形式以原始论文为准，课堂上没有给出。

---

## 6. 特征解耦和直接转换，哪一个比较好？两者可以结合

老师说，讲到这边，可能有同学会问：

> 用 StarGAN 这个系列的方法、用直接做 transformation 的方法，和前面做 feature disentangle 的方法，**这两个方法到底谁好、谁不好呢？**

老师的看法是：**其实不一定要把这两个方法直接拿来比较。**

- 比较这两个方法并不太容易。
- 不同的文献用了**不同的 network 架构**，做不同的事情。
- 所以很难把不同的方法做 **side-by-side（并排）** 的比较。

更重要的是：**这两个方法其实也没有冲突。** Feature disentangle 和直接转换的方法，并没有非常大的冲突。**其实可以把这两个方法整合在一起。**

怎么整合？

- 可以把这里的 **generator**，换成 feature disentangle 里看到的那个**由 encoder 和 decoder 组成的 autoencoder**。
- 前面并没有规定 generator 的 network 架构应该长什么样子。
- 所以可以让这个 generator 里面有 encoder，也有 decoder：
  - **encoder** 把 speaker $s_k$ 的声音信号吃进来；
  - **decoder** 吃 encoder 的输出，也吃 speaker 的信息；
  - 然后产生 speaker $s_i$ 的声音信号。

> **所以你完全可以把 feature disentangle 的概念，也放到这个 CycleGAN 里面来。**

老师补充：**在文献上好像还没有看过有人这么做。** 他讲这一段的意思，是想表达：**不见得硬是要比较 feature disentangle 和直接转换这两个方法的差异。** 有机会的话，可以把 feature disentangle 的方法和 CycleGAN、StarGAN 的方法**直接结合起来**。

老师还对学生说：**也许你可以在作业里面试试看，这两个方法结合起来会不会更好，然后再来告诉我结果怎么样。**

从结构上看，这个结合的分工是：

- 特征解耦的 encoder-decoder 提供 generator 的**内部结构**，让内容和说话人在网络内部被分开处理；
- CycleGAN / StarGAN 提供**训练目标**：对抗损失保证像目标说话人，循环一致性保证内容不丢，而且不需要平行数据。

---

## 7. 更进阶的做法：Blow

![Blow：用 flow-based model 做声音转换的结构图](slides/14_blow.webp)

老师说，还有一个**比 StarGAN 更进阶的做法，叫做 Blow**。

**Blow 是什么呢？它是用 flow-based model 来做 voice conversion。**

不过老师说，flow-based model 大家大概已经忘光了，所以**这边不细讲 Blow 这个技术，只是告诉大家有这个技术**。如果想复习 flow-based model，可以看过去机器学习这门课的上课录像。

投影片标注 **[Joan, et al., NeurIPS’19]**，标题是 **“Flow-based model for VC”**。图中是论文的 Figure 1，分成三部分：

- 左边是 **block structure**：输入 $x$ 经过 **Squeeze**，再经过多个 **Step of flow**；说话人信息 $y$ 经过 **Embedding** 后送入各个 flow step。
- 中间是 **Step of flow**：依次是 **Channel mixer**、**ActNorm**、**Coupling network**，以及 **Affine coupling**。
- 右边是 **Coupling network**：包含 **Adapter**、**Hyperconvolution**，以及 **Convolution**、**ReLU**、**Convolution**、**ReLU**。

图注为：

> Figure 1: Blow schema featuring its block structure (left), steps of flow (center), and coupling network with hyperconvolution module (right).

投影片底部给出 flow-based model 的参考链接：https://youtu.be/uXY18nzdSsM

---

## 8. 总结：非平行数据上的两条路线

![总结：非平行数据的声音转换分为直接转换与特征解耦](slides/15_concluding_remarks.webp)

老师总结：**这就是 voice conversion 的部分。**

> **今天在研究上，主要都专注于 unparallel 的 data 来做 voice conversion。**

对于这样的 unparallel data，可以有**两种不同的方式**来做到 voice conversion：

- **Direct Transformation（直接转换）**：本讲的 CycleGAN、StarGAN；
- **Feature Disentangle（特征解耦）**：上一讲的内容，以及本讲开头补充的第二阶段训练。

投影片 “Concluding Remarks” 的结构是：

- Parallel Data
- Unparallel Data
  - Direct Transformation
  - Feature Disentangle

老师最后说，大家有问题可以提出来；如果没有问题，就进入新的篇章，接下来要讲 **speech separation（语音分离）**。随后画面切到 Reference。

---

## 核心直觉与工程经验

- **特征解耦的 autoencoder 训练，从来没有真正练过“转换”。** 训练时 Content Encoder 和 Speaker Encoder 来自同一个说话人、甚至同一个句子，目标只是重建；测试时才第一次把不同说话人的内容和说话人信息拼在一起。**训练和测试不一致，所以转换结果的品质不一定理想。**
- **第二阶段训练的关键，是在训练时就制造“不同说话人”的组合。** 但这时没有 ground truth：不知道 A 说 B 那句话应该是什么声音。没有正确答案，就不能用重建误差来训练。
- **没有 ground truth 时，用判别器和说话人分类器提供间接监督。** Discriminator 要求输出听起来像真实人声、比较清晰；Speaker Classifier 要求输出被认成目标说话人。两者合起来，代替了不存在的配对答案。
- **不要在第二阶段直接改已经学好的 Decoder。** 直接更新 Decoder 去骗判别器、去配合说话人分类器，很容易一训练就坏掉。加一个输入与 Decoder 相同的 **Patcher**，把它的输出加到 Decoder 输出上，并且**第二阶段只训练 Patcher**，训练更容易成功、更稳定。
- **Direct Transformation 不显式拆分内容和说话人**，而是直接学习“从 A 的声音到 B 的声音”的映射。它借用图像风格转换里的 CycleGAN，把图像换成声音即可。
- **只有生成器和判别器不够。** 判别器只问“像不像目标说话人”，生成器可能 **ignore input**，不管原来说了什么，都输出目标说话人的某段声音。投影片把这种情况标成 **“Not what we want!”**。
- **Cycle consistency 用来保住内容。** 再加一个反向生成器，把转换结果转回原说话人，并要求转回来的声音和原输入越接近越好。如果中间丢掉了内容，就转不回原来的话。
- **声音在网络里就是声学特征矩阵。** 比较两段声音是否接近，就是比较两个 acoustic feature matrix 的 **L1 或 L2 distance**。特征可以有很多种，实现时要清楚自己用的是哪一种。
- **Identity 目标是一个稳定训练的小技巧。** 把目标说话人自己的声音交给“转成该说话人”的生成器，希望输出保持不变。老师说这会让训练比较稳定一点。
- **完整的 CycleGAN 是双向的。** 既有 $X \to Y \to X$，也有 $Y \to X \to Y$，并分别用 $D_Y$ 和 $D_X$ 判断输出像不像对应的说话人。
- **CycleGAN 是一对一的。** N 个说话人要两两互转时，需要 **$N \times (N-1)$** 个生成器。4 个说话人就是 12 个。
- **StarGAN 用一个生成器做多对多。** 生成器除了声音，还接收目标说话人的向量；判别器也接收说话人信息，从而判断“像不像这个指定的说话人”。循环时**同一个生成器使用两次**：先按 $s_i$ 转过去，再按 $s_k$ 转回来。
- **说话人向量可以是 one-hot，也可以是预训练 speaker encoder 给出的连续向量。** 如果用预训练的 speaker encoder，甚至可能为训练时没见过的语者抽出向量，从而有机会转换到未见过的说话人。
- **StarGAN 训练时还会加一个 classifier，但课堂上的投影片把它省略了。** 老师让学生自己读原始论文。补充理解：这个 domain classifier 用来判断声音属于哪个说话人，并推动生成结果落到指定说话人。
- **特征解耦和直接转换不必互相排斥。** 不同论文的网络架构不同，很难并排比较谁更好。可以把解耦用的 encoder-decoder 当作 CycleGAN / StarGAN 的 generator，把两种思路结合起来。老师说文献上好像还没看到有人这样做，并鼓励在作业里试。
- **Blow 是用 flow-based model 做声音转换的更进阶方法。** 本讲只点到为止，细节需要回头复习 flow-based model。
- **当前研究主要关注非平行数据。** 非平行条件下，声音转换主要有 Direct Transformation 和 Feature Disentangle 两条路线。

---

## 公式与数字核对 / 口播勘误

- **课程位置**：本讲是 Voice Conversion 的第 2 部分。开场口播“上周讲了 feature disentangle”，对应上一讲 Voice Conversion (1/2)。
- **第二阶段训练的文献**：投影片右上角为 **[Chou, et al., INTERSPEECH’18]** 与 **[Liu, et al., INTERSPEECH’19]**。
- **CycleGAN 的文献**：投影片为 **[Kaneko, et al., ICASSP’19]**，参考文献页对应 *CycleGAN-VC2: Improved CycleGAN-based Non-parallel Voice Conversion*。
- **StarGAN 的文献**：投影片为 **[Kaneko, et al., INTERSPEECH’19]**，参考文献页对应 *StarGAN-VC2: Rethinking Conditional Methods for StarGAN-Based Voice Conversion*。
- **生成器数量**：投影片写 **N x (N-1) generators**。口播“N 乘以 N 减一个 generator”与此一致。$N=4$ 时为 **12**。
- **距离**：投影片写 **as close as possible (L1 or L2 distance)**。口播“L one、L two 的 distance”一致。
- **Identity 技巧**：口播描述了“输入 Y 的声音，希望输出一模一样的 Y 的声音”，但**没有说出 identity loss 这个名称**，投影片上也没有画出这一项。笔记中的 identity 公式是按口述补写的标准形式。
- **损失函数**：本讲投影片没有给出对抗损失、循环一致性损失或 identity 损失的公式。正文公式是把口述目标写成标准 LaTeX，权重数值课堂上没有给出。
- **StarGAN 的 classifier**：投影片写 **“The classifier is ignored here.”** 口播说训练 StarGAN 时还会再加一个 classifier，投影片省略了，可以自己读原始论文。课堂上没有讲 domain classifier 的具体损失。
- **Blow 的文献**：投影片为 **[Joan, et al., NeurIPS’19]**。参考链接为 https://youtu.be/uXY18nzdSsM 。
- **评估指标**：本讲**没有**讲解声音转换的评估指标，例如主观听测或说话人相似度。笔记不把未讲授的指标写成课堂内容。
- **口播例子中的人物**：自动转写把口播写成“新元节”“新人结一”和“死肥仔”。按课堂玩笑的语境，这里指的是**新垣结衣**和**死肥宅**，分别对应投影片上的 Speaker X 与 Speaker Y。投影片本身只写 Speaker X、Speaker Y。
- **自动转写勘误**：
  - “feature disinangle”“fe angle”“fe” 指 **feature disentangle**；
  - “Oto ender”“autoen”“autoto enr” 指 **autoencoder**；
  - “count ender”“con enr”“coning en” 指 **Content Encoder**；
  - “speakker ender”“speakeren” 指 **Speaker Encoder**；
  - “deder”“decodeder” 指 **Decoder**；
  - “sed stage”“sd stage” 指 **second stage**；
  - “gin” 指 **GAN**；“diriminator”“disriminator”“dimin” 指 **discriminator**；
  - “光 true”“光 truth” 指 **ground truth**；
  - “pat”“patature” 指 **Patcher**；
  - “cycle game”“cyclo game”“cyclcle game”“scle again”“so game” 指 **CycleGAN**；
  - “star game”“star again”“s game” 指 **StarGAN**；
  - “歪的声音” 指 **Y 的声音**；
  - “acive feature” 指 **acoustic feature**；
  - “座位里面” 指 **作业里面**；“用的城市” 指 **用的程序**；
  - “one heart” 指 **one-hot**；“pret 好”“pre 好” 指 **pretrain 好**；
  - “low”“flow base” 指 **Blow**、**flow-based**；
  - “unparalleled” 指 **unparallel**；“speechch的separ” 指 **speech separation**；
  - “side by赛” 指 **side-by-side**。
- **画面说明**：本讲视频源为 **1440×1080（4:3）**，没有讲者摄像头小窗。笔记截图保留完整原始画面，左右居中补对称黑边，输出为 **1920×1080**，没有裁切。
