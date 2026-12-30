# 李宏毅《DLHLP 2020》第 06 讲：Speech Recognition (5/7) - Alignment of HMM, CTC and RNN-T (optional)

- 视频：https://www.youtube.com/watch?v=5SSVra6IJY4
- 时长：35:59
- 讲者：李宏毅（Hung-yi Lee）
- 课程投影片：ASR2 (v6).pdf（视频简介中给出，与第 05 讲 HMM 共用同一份投影片）
- 本讲主题：**对齐（Alignment）**。上一讲讲了 HMM，这一讲回到端到端模型，说明 **CTC 和 RNN-T 与 HMM 一样需要“对齐”**：它们都不能直接算出 $P(Y \mid X)$，只能先给定一种对齐 $h$，算出 $P(h \mid X)$，再把所有可能的对齐加起来。本讲只处理四个问题中的第一个——**如何穷举所有可能的对齐**，分别给出 HMM、CTC、RNN-T 的对齐定义、生成规则、Trellis（格子）图上的合法路径，最后用一张类似 HMM 的状态转移图把三者放在同一个视角下比较。
- 说明：视频简介注明“因为录影时忘了关直播，导致背景有很明显的人声杂讯”，所以口播转写里有不少误识别，笔记内容已对照投影片逐项核对。

---

## 1. 回到端到端：LAS 可以直接计算 $P(Y \mid X)$

老师开场说：接下来回到**今日的（端到端）技术**。这些技术其实都在计算**产生一个 token sequence 的几率**。这里的 token 不一定是 HMM 里用的单位，可以是 **phoneme**，也可以是 **word** 等等。

![LAS 直接计算 P(Y|X)：decoder 逐步产生 a、b、EOS 的几率](slides/01_las_direct_probability.webp)

投影片右上角列出语音识别的两个基本问题：

- **Decoding（解码）**：

$$
Y^{*} = \arg\max_{Y} \log P(Y \mid X)
$$

  实际求解时使用 **Beam Search**。

- **Training（训练）**：

$$
\theta^{*} = \arg\max_{\theta} \log P_{\theta}(\hat{Y} \mid X)
$$

  其中 $\hat{Y}$ 是正确的（标注的）token sequence。

左边的问题是 **$P(Y \mid X) = ?$**：给定一段声音讯号 $x^1, x^2, x^3, x^4$，产生 token $a, b$ 的几率是多少？

**LAS 可以直接计算 $P(Y \mid X)$**：

$$
P(Y \mid X) = p(a \mid X)\, p(b \mid a, X) \cdots
$$

老师以 LAS 的 decoder 为例解释：

1. 给 decoder 第一个 context vector $c^0$，它产生一个 probability distribution（大小为 **Size $V$**，即 vocabulary 大小）。先计算在这个 distribution 中产生 $a$ 的几率 $p(a)$。
2. 假设 $a$ 已经被产生出来，再计算下一个 distribution 中产生 $b$ 的几率 $p(b)$。
3. 假设 $a$ 和 $b$ 都已经产生出来，再计算第三个 distribution 中产生 **EOS（句子结束）** 的几率 $p(\text{EOS})$。
4. 把这些几率**全部乘起来**，就是给定这段声音讯号产生 $ab$ 这个 token sequence 的几率。

图中 decoder 的状态依次为 $z^0 \to z^1 \to z^2 \to z^3$，每一步接收 context $c^0, c^1, c^2$，并输出对应的 distribution。

**解码与训练的含义**：

- 解码时，要找一个 $Y$，让 $P(Y \mid X)$ 最大。老师提醒：实际做的时候没有办法真正穷举所有 $Y$，如果只是在每一个 distribution 里挑几率最大的 token，和找出**整个 sequence 几率最大**并不完全是同一件事，所以需要 **Beam Search** 来找出更精准的结果。
- 训练时，假设 $\hat{Y}$ 代表正确的 token sequence，训练就是找一组参数，让给定 $X$ 时正确答案 $\hat{Y}$ 出现的几率越大越好。每一个 time step 都会给一个正确答案，希望 output 的 distribution 与正确答案的 cross entropy 越小越好，这等价于让 $P(\hat{Y} \mid X)$ 越大越好。

**总结 LAS**：它在 model $P(Y \mid X)$；训练时让正确答案的 $P(\hat{Y} \mid X)$ 越大越好；测试时找一个 $Y$ 让 $P(Y \mid X)$ 最大，这就是辨识结果。

---

## 2. CTC 与 RNN-T 需要 Alignment

![CTC、RNN-T 不能直接计算 P(Y|X)，需要先给定 alignment h](slides/02_ctc_rnnt_need_alignment.webp)

接下来进入本讲的关键问题：**CTC 和 RNN-T 是怎么计算 $P(Y \mid X)$ 的？** 老师说，它们**和 HMM 一样需要 alignment**。上一讲花了很多时间讲 HMM，就是为了呼应今天的 CTC、RNN-T 也需要做 alignment。

**对 CTC 和 RNN-T 而言，如果要直接计算“一个 acoustic feature sequence 产生一个 token sequence”的几率，是办不到的。必须先给定一个 alignment，才有办法计算几率。**

以 **CTC** 为例：假设 token 是 $a, b$，acoustic feature 有 4 个。必须在 $a, b$ 中间**插入一些代表空白的 symbol $\phi$（blank）**，或者**把 $a, b$ 做一些重复**，让它的长度变得和 acoustic feature 一样，也就是 4。这样才能计算 CTC 产生这一个 alignment 的几率。

例如 alignment 是 $h = a\phi b\phi \to ab$：

$$
P(h \mid X) = p(a) \cdot p(\phi) \cdot p(b) \cdot p(\phi)
$$

即：CTC model 在第 1 个时间步产生 $a$ 的几率、第 2 个时间步产生 $\phi$ 的几率、第 3 个时间步产生 $b$ 的几率、第 4 个时间步产生 $\phi$ 的几率，全部乘起来，就得到这段 acoustic feature 产生某一个 alignment 的几率。图中 Encoder 输出 $h^1, h^2, h^3, h^4$，每个时间步各接一个输出 distribution。

所以：

- **LAS 直接计算 $P(Y \mid X)$**：$P(Y \mid X) = p(a \mid X)\, p(b \mid a, X) \cdots$
- **CTC 和 RNN-T 需要 alignment**：在 CTC 里，能计算的只有“产生某一种 alignment 的几率”，没有办法直接计算“产生某一个 token sequence 的几率”。

**解法与 HMM 的想法一模一样**：HMM 是把所有可能的 alignment 都加起来，CTC 和 RNN-T 也是一样，把所有可能的 alignment 加起来当作几率：

$$
P(Y \mid X) = \sum_{h \in \operatorname{align}(Y)} P(h \mid X)
$$

也就是：把所有可能的 alignment 通通取出来，计算 acoustic feature 产生每一个 alignment 的几率，再通通加起来，这个总和就是 $X$ 产生 $Y$ 的几率。

解码和训练时做的事情不变：解码时找一个 $Y$ 让 $P(Y \mid X)$ 最大；训练时找一组参数，让正确答案 $\hat{Y}$ 的 $P(\hat{Y} \mid X)$ 最大。只是这里的几率是把所有 alignment 通通加起来的结果。

---

## 3. HMM、CTC、RNN-T 的四个共同问题

![HMM 与 CTC、RNN-T 都把几率写成对所有 alignment 的求和，以及接下来要回答的四个问题](slides/03_hmm_ctc_rnnt_four_questions.webp)

投影片左右对照：

| HMM | CTC, RNN-T |
|---|---|
| $\displaystyle P_{\theta}(X \mid S) = \sum_{h \in \operatorname{align}(S)} P(X \mid h)$ | $\displaystyle P_{\theta}(Y \mid X) = \sum_{h \in \operatorname{align}(Y)} P(h \mid X)$ |

- HMM 是**生成式**的写法：状态序列 $S$ 产生声学特征 $X$ 的几率，对所有 alignment $h$ 求和。
- CTC、RNN-T 是**判别式**的写法：给定 $X$ 产生 token sequence $Y$ 的几率，对所有 alignment $h$ 求和。

围绕这个求和，要回答四个问题：

1. **Enumerate all the possible alignments**：如何穷举所有可能的 alignment？
2. **How to sum over all the alignments**：如何把所有 alignment 的几率加起来？（熟悉 HMM 的话，会想到 forward、$\alpha$、$\beta$；CTC 和 RNN-T 用的是一样的东西。）
3. **Training**：

$$
\theta^{*} = \arg\max_{\theta} \log P_{\theta}(\hat{Y} \mid X), \qquad \frac{\partial P_{\theta}(\hat{Y} \mid X)}{\partial \theta} = ?
$$

   CTC 和 RNN-T 用 gradient descent 训练，所以必须能对这个目标函数算梯度；但这个几率是很多很多 alignment 加起来的结果，要能计算它对参数的偏微分。老师说 HMM 不是用 gradient descent 解的，这里不展开。
4. **Testing (Inference, decoding)**：

$$
Y^{*} = \arg\max_{Y} \log P(Y \mid X)
$$

老师说，这几件事原本打算接着讲，但觉得可能讲不完；后面的部分比较困难，现场听可能很难听懂，可以之后用录影的方式讲，方便回去复习。**本讲接下来只讲第 1 个问题：如何穷举所有可能的 alignment**，会讲 HMM 怎么做，也会讲 CTC 和 RNN-T 怎么做。（求和、训练与解码留到下一堂课。）

**课堂互动**：讲完四个问题后，老师问大家有没有问题要问；没有问题的话就休息 10 分钟。休息后继续上课，进入第 1 个问题。

---

## 4. 三种模型的对齐分别是什么

### 4.1 贯穿全讲的例子

三者要做的 alignment **有一些相似的地方，也有一些不同**。例子中统一假设：

- acoustic feature 有 **6 个**，即 $T = 6$；
- token sequence 是 **c a t**，共 **3 个** token，即 $N = 3$，这里用英文字母（character）作为单位。

老师说明：对 HMM 来说，直接用字母当作 state 比较奇怪，过去做语音识别时很少有人这样用 HMM；但为了让 HMM 与 CTC、RNN-T 容易比较，这里**假设 HMM 的 state 就是 character**。实际操作上比较少这么做。

### 4.2 三种对齐的构造方式

![三种模型如何把 c a t 变成与声音对应的 alignment：HMM 只重复，CTC 可重复也可加 blank，RNN-T 加入 T 个 blank](slides/04_all_alignments_three_models.webp)

投影片右上角有一个 LAS 的对话框“你们在忙什麼 ☺”，表示 **LAS 没有 alignment 的问题**，这是 HMM、CTC、RNN-T 才有的问题。表格左边是 $Y$，右边是 $h \in \operatorname{align}(Y)$。

| 模型 | $Y$ | 构造方式 | 例子 $h \in \operatorname{align}(Y)$ |
|---|---|---|---|
| **HMM** | c a t | **duplicate to length $T$**（只做重复，拉长到 $T$） | $\texttt{ccaaat}$，$\texttt{caaaat}$，… |
| **CTC** | c a t | **duplicate** 或 **add $\phi$**，直到长度变成 $T$ | $\texttt{c}\phi\texttt{aatt}$，$\phi\texttt{ca}\phi\texttt{t}\phi$，… |
| **RNN-T** | c a t | **add $\phi \times T$**（加入 $T$ 个 $\phi$） | $\texttt{c}\phi\phi\phi\texttt{a}\phi\phi\texttt{t}\phi$，$\texttt{c}\phi\phi\texttt{a}\phi\phi\texttt{t}\phi\phi$，… |

**HMM**：把 c、a、t 分别做一些重复，重复到长度和输入 sequence 的长度 $T$ 一样。老师口播的例子是：把 c 重复一次、a 重复两次、t 不重复，得到 $\texttt{ccaaat}$（即 c 出现 2 次、a 出现 3 次、t 出现 1 次）；或者 c 不重复、a 重复三次、t 不重复，得到 $\texttt{caaaat}$。合起来总共 6 个。

**CTC**：有两个选择，一个是 **duplicate**，另一个是**加上 $\phi$**，直到长度变成 $T$。例如在 c 后面插入一个 $\phi$，再把 a、t 各重复一次，得到 $\texttt{c}\phi\texttt{aatt}$。之前讲过 CTC 如何把输出转成辨识结果：**把重复的东西 merge 起来，把 $\phi$ 拿掉**。$\texttt{c}\phi\texttt{aatt}$ 中 a 与 a 合起来是一个 a，t 与 t 合起来是一个 t，$\phi$ 拿掉，就变回 $\texttt{cat}$。所谓 CTC 的 alignment，就是把**所有经过 CTC 的还原规则最终能变成 $\texttt{cat}$ 的 sequence** 全部找出来。例如 $\phi\texttt{ca}\phi\texttt{t}\phi$，把 $\phi$ 通通拿掉就变成 $\texttt{cat}$，这也是一个可能的 alignment。

**RNN-T**：要加上 **$T$ 个 $\phi$**。之前讲过 RNN-T 的运作模式：**每次 decoder 输出 $\phi$，就读下一个 acoustic feature 进来**。所以如果输入有 6 个 acoustic feature，就需要**输出 6 次 $\phi$**，才能把这些 acoustic feature 读完。至于 $\phi$ 插在哪里，由模型自己决定；**决定把 $\phi$ 插在哪里，就是所谓的 alignment**。例如：

- 3 个 $\phi$ 插在 c 和 a 之间，2 个插在 a 和 t 之间，1 个插在 t 后面：$\texttt{c}\phi\phi\phi\texttt{a}\phi\phi\texttt{t}\phi$；
- 2 个插在 c 和 a 之间，2 个插在 a 和 t 之间，2 个插在 t 后面：$\texttt{c}\phi\phi\texttt{a}\phi\phi\texttt{t}\phi\phi$。

只要想办法在 c、a、t 之间（以及前后）插入 6 个 $\phi$，**某一种插入方法就是一个 alignment**。现在要做的就是**穷举所有可能的插入方法**。

---

## 5. HMM：用 Trellis Graph 穷举所有对齐

![HMM 的对齐生成规则与 Trellis Graph 的起点、第一步](slides/05_hmm_alignment_rule_trellis.webp)

### 5.1 生成规则

HMM 要把 $\texttt{cat}$ 做一些重复，让长度变成 $T$。写成更正式的操作：

$$
\begin{aligned}
&\text{For } n = 1 \text{ to } N \\
&\qquad \text{output the } n\text{-th token } t_n \text{ times} \\
&\textbf{constraint: } t_1 + t_2 + \cdots + t_N = T, \quad t_n > 0
\end{aligned}
$$

这里 $N = 3$。对 $n$ 从 1 到 3，把第 $n$ 个 token 重复 $t_n$ 次：c 重复 $t_1$ 次，a 重复 $t_2$ 次，t 重复 $t_3$ 次。限制是：

- 所有 token 重复次数之和 $t_1 + t_2 + \cdots + t_N$ 必须等于 acoustic feature 的长度 $T$；
- 每个 $t_n$ **必须大于 0，不是大于等于 0**，也就是说**每一个 token 都必须至少出现一次**。

### 5.2 Trellis Graph 的结构与走法

上面的操作可以画在下面的表格（**Trellis Graph**）里：

- **横轴**代表 acoustic feature，共 6 个，从 $x^1$ 到 $x^6$；
- **纵轴**是三个 token c、a、t；
- 左上角的**橙色点是起始位置**，从这里开始走，最终要走到右下角的**蓝色终点**。

走法：

- **第一步一定要往右下走**，代表产生一个 c。
- 之后**每一步都有两个选择**：
  - **向右走**：代表 **duplicate**，重复前面已经产生过的 token；
  - **向右下走**：代表 **next token**，产生下一个 token。

![HMM Trellis 上的两条合法路径：ccaaat 与 caattt](slides/06_hmm_trellis_valid_paths.webp)

**例子一（黄色路径）**：第一步向右下产生 c；再向右走，再产生一个 c；再向右走，又产生一个 c；再向右下走，产生 a；再向右走，再产生一个 a；再向右下走，产生 t。得到 $\texttt{ccaaat}$。

**例子二（绿色路径）**：在 c 之后向右下走产生 a；再向右走，重复刚才产生过的东西，产生 a；再向右下走产生 t；再向右走，重复刚才产生过的东西，产生 t；再向右走，再产生 t。得到 $\texttt{caattt}$。

**从起点开始，一直走到结尾蓝色点的一条路径，就是一个合法的 alignment。**

![HMM 中不合法的路径：一路重复 c，停在 c 那一行，走不到终点](slides/07_hmm_trellis_invalid_path.webp)

**不合法的 alignment 走不到终点。** 例如：先向右下产生 c，然后一直向右走，产生 c、c、c、c、c。最后停在 c 那一行的最右端（图中红色哭脸），没有走到右下角的终点；在那里无论向右还是向右下都已经没有路可以走到终点。所以这条路 $\texttt{cccccc}$ 不是一个合理的 alignment——它缺少 a 和 t，违反了 $t_n > 0$。

因此，**从起点开始，把所有能走到右下角终点的合法路径通通走一遍，就穷举了所有可能的 alignment**。老师提到，如果上过“数位语音处理”相关课程，会看过非常类似的 table。

---

## 6. CTC：可重复、可插入 blank 的 Trellis

### 6.1 生成规则

![CTC 的对齐生成规则：开头、每个 token 之后都可以输出若干个 blank](slides/08_ctc_alignment_rule.webp)

CTC 和 HMM 不一样的地方是**多了一个 $\phi$（blank）symbol**，所以既可以 duplicate，也可以插入 $\phi$。$\phi$ 可以插在最开始的地方，也可以插在最终的地方。写成算法：

$$
\begin{aligned}
&\text{output “}\phi\text{” } c_0 \text{ times} \\
&\text{For } n = 1 \text{ to } N \\
&\qquad \text{output the } n\text{-th token } t_n \text{ times} \\
&\qquad \text{output “}\phi\text{” } c_n \text{ times} \\
&\textbf{constraint: } t_1 + t_2 + \cdots + t_N + c_0 + c_1 + \cdots + c_N = T \\
&\qquad t_n > 0, \qquad c_n \ge 0
\end{aligned}
$$

- 先输出 $\phi$ 共 $c_0$ 次：开头也可以放一些 $\phi$。
- 对第 1 到第 $N$ 个 token：每个 token 输出 $t_n$ 次（token 可以被重复），然后可以输出 $\phi$ 共 $c_n$ 次。
- 约束：所有 token 的重复次数加上所有 $\phi$ 的数目，等于 $T$。
- **token 产生的次数一定要大于 0**，每个 token 至少产生一次；**$\phi$ 产生的次数大于等于 0**，$\phi$ 可以有也可以没有。

### 6.2 Trellis 的结构

CTC 的 Trellis 纵轴在 token 之间插入了 $\phi$ 行，顺序为：$\phi$、c、$\phi$、a、$\phi$、t、$\phi$。起点在左上角橙色点，**终点有两个**：右下角 t 那一行的蓝点（以 t 结束），以及最后一行 $\phi$ 的蓝点（以 $\phi$ 结束）。

![CTC：在 token 行上有三种走法，duplicate、insert blank、next token，其中 blank 可以被跳过](slides/09_ctc_token_row_three_moves.webp)

**起始位置有两个可能的走法**：

1. 先产生 $\phi$；
2. 先产生 c。

先看**先产生 c** 的情况。产生 c 以后，接下来有**三个**可能的选择：

- **往右走**：**duplicate**，把刚才已经产生出来的 c 再产生一次；
- **往右下走**：**insert $\phi$**，在 c 后面插入一个 $\phi$。插入几个 $\phi$ 都没有关系，还原成文字时会把 $\phi$ 拿掉，所以插入 $\phi$ 不会影响最终的辨识结果；
- **跨一大步直接到 a 那一行**：**next token**，**跳过 $\phi$ 直接产生下一个 token**（投影片标注 “$\phi$ can be skipped”）。老师把这一步形象地称为“**走马步**”：走一个马步，就把 $\phi$ 的位置跳过去。

![CTC：在 blank 行上不能走马步，否则会跳过 token c](slides/10_ctc_blank_row_cannot_skip.webp)

再看**先产生 $\phi$** 的情况。如果先产生 $\phi$，接下来可以：

- **duplicate $\phi$**：再产生一个 $\phi$；
- **next token**：往右下产生下一个 token，这里是 c；
- **但是不能够走马步**。为什么？因为如果在这里走马步，就会**跳过 c**，没有产生到 c。投影片上用红叉标出：“**cannot skip any token**”。

![CTC：blank 行只有 duplicate 与 next token 两种走法，token 行有 duplicate、insert blank、next token 三种走法](slides/11_ctc_blank_and_token_row_moves.webp)

**CTC 在不同的行上有不同的走法**，这和 HMM 不同（HMM 在表上要么往右走，要么往右下走）：

| 当前所在的行 | 可选择的走法 |
|---|---|
| **对应 $\phi$ 的行**（刚才产生了一个 $\phi$） | 只有两种：**duplicate $\phi$**，或 **next token**（产生下一个 token）。**不能走马步**，否则会漏掉一个 token。 |
| **对应 token 的行**（刚才产生了一个 token） | 有三种：**duplicate** 现在的 token；**insert $\phi$**；或直接**跳到下一个 token**（跳过中间的 $\phi$）。 |

### 6.3 合法路径举例

![CTC 的两条合法路径：黄色 phi c c a phi t，绿色 c a phi t phi phi](slides/12_ctc_example_paths.webp)

**黄色路径**：从起点先产生 $\phi$；往右下产生 c；往右再重复一次 c；走一个马步，跳过 $\phi$ 直接产生 a；再往右下，在 a 后面插入 $\phi$；再往右下产生 t，停在 t 那一行的终点。得到

$$
\phi\,\texttt{c}\,\texttt{c}\,\texttt{a}\,\phi\,\texttt{t}
$$

把这个 alignment 里重复的东西 merge 起来、把 $\phi$ 拿掉，就会变成 $\texttt{cat}$，所以它是 CTC 合法的 alignment。

**绿色路径**：从起点走一个马步直接产生 c；再走一个马步产生 a；往右下在 a 后面插入一个 $\phi$；往右下在 $\phi$ 后面产生 t；再往右下产生 $\phi$；再往右走产生 $\phi$，停在最后一行 $\phi$ 的终点。得到

$$
\texttt{c}\,\texttt{a}\,\phi\,\texttt{t}\,\phi\,\phi
$$

把 $\phi$ 拿掉就是 $\texttt{cat}$，也是合法的 alignment。

![CTC 的另外两条合法路径：黄色 c a t phi phi，绿色 phi c c c c a t](slides/13_ctc_more_example_paths.webp)

起点可以是 $\phi$ 行或 c 行，终点可以是 t 行或最后的 $\phi$ 行，组合起来有很多种。

**黄色路径**：从起点往右下产生 c；走一个马步产生 a；再走一个马步产生 t；然后往右下产生 $\phi$，再往右产生 $\phi$，到达最后一行 $\phi$ 的终点。得到

$$
\texttt{c}\,\texttt{a}\,\texttt{t}\,\phi\,\phi
$$

**绿色路径**：从起点先产生 $\phi$；往右下产生 c；然后连续往右重复产生一大堆 c；再走一个马步产生 a；再走一个马步产生 t，停在 t 那一行的终点。得到

$$
\phi\,\texttt{c}\,\texttt{c}\,\texttt{c}\,\texttt{c}\,\texttt{a}\,\texttt{t}
$$

这也是合理的 alignment。

### 6.4 例外：相邻的两个 token 相同

![CTC 的例外：下一个 token 与当前 token 相同时，不能跳过中间的 blank](slides/14_ctc_repeated_token_exception.webp)

CTC 有一个**例外状况**：如果 token sequence 中**连续两个 token 是一样的**。老师举例：**see**，或者 **NTU**，里面都连续出现两个 e。

投影片把纵轴换成 $\phi$、s、$\phi$、**e**、$\phi$、**e**、$\phi$，并标注：

> Exception: when the next token is the same token

规则：**如果下一个 token 和当前 token 一模一样，就不可以走 next token 这一步（不能走马步）**。

原因：如果直接走马步，就代表连续产生两个一样的 token e、e；但按照 CTC 的处理规则，**重复的东西会被 merge 在一起**，两个 e 会变成一个 e，这样就没有办法产生连续两个 e，只能产生一个 e。所以必须先 **insert $\phi$**，用 $\phi$ 把两个相同的 token 隔开（例如 $\texttt{e}\phi\texttt{e}$），还原时 $\phi$ 被拿掉，两个 e 才不会被合并。

---

## 7. RNN-T：只插入 blank、不重复 token

### 7.1 插入位置与生成规则

![RNN-T 的 blank 插入位置：前三个位置可有可无，最后一个 token 之后至少要有一个 blank](slides/15_rnnt_blank_insertion_rule.webp)

RNN-T 要在 c、a、t 中间插入 **$T$ 个 $\phi$**。左边的示意图中，c、a、t 之间共有 **4 个可能的位置**可以插入 $\phi$：

1. c 之前；
2. c 和 a 中间；
3. a 和 t 中间；
4. t 的后面。

规则：

- **前面三个位置**（c 之前、c 与 a 之间、a 与 t 之间）：**可以插 $\phi$，也可以不插**（“Put some $\phi$ (option)”）。
- **最后 t 后面**：**一定至少要有一个 $\phi$**（“at least once”）。

**为什么最后一定要有一个 $\phi$？** 因为**产生 $\phi$ 代表要看下一个 acoustic feature**。整个运作过程最终结束时，一定是 decoder 输出 $\phi$、表示要看下一个 acoustic feature，却发现**没有下一个 acoustic feature 了**，于是整个 decoding process 结束。所以最终结束时一定至少会有一个 $\phi$。

**为什么中间不一定要有 $\phi$？** RNN-T 和 CTC 不一样的特色是：**给定一个输入，它可以连续产生好几个 token**，直到它输出 $\phi$ 为止；产生 $\phi$ 代表它要看下一个 acoustic feature。所以前面几个可插入的位置，插不插 $\phi$ 都可以，但 t 后面一定要把 $\phi$ 放进去。所有位置放入的 $\phi$ 数目合起来，要**正好是 $T$ 个**。

写成算法：

$$
\begin{aligned}
&\text{output “}\phi\text{” } c_0 \text{ times} \\
&\text{For } n = 1 \text{ to } N \\
&\qquad \text{output the } n\text{-th token } \mathbf{1} \text{ times} \\
&\qquad \text{output “}\phi\text{” } c_n \text{ times} \\
&\textbf{constraint: } c_0 + c_1 + \cdots + c_N = T \\
&\qquad c_N > 0 \\
&\qquad c_n \ge 0 \text{ for } n = 1 \text{ to } N - 1
\end{aligned}
$$

- 先输出 $\phi$ 共 $c_0$ 次。
- 对第 1 到第 $N$ 个 token，**每个 token 只输出 1 次**。这和 HMM、CTC 不一样：HMM 和 CTC 的 token 都可以 duplicate，RNN-T **不能 duplicate**，每个 token 只输出一次。
- 然后放 $\phi$ 共 $c_n$ 次。
- 约束：$c_0$ 到 $c_N$ 全部加起来必须等于 $T$；**最后一次放 $\phi$ 的次数 $c_N > 0$**，至少放一个；前面的 $c_n$（$n = 1$ 到 $N-1$）**大于等于 0**，可以不放。

老师说这个算法有点复杂，看左边的示意图就很清楚了。

### 7.2 RNN-T 的格子图

![RNN-T 的格子图：向右插入 blank，向下输出 token，右下角多出一格强制最后输出 blank](slides/16_rnnt_lattice_moves.webp)

RNN-T 的图和前面 HMM、CTC 的图有点不一样：

- 横轴一样是 acoustic feature $x^1$ 到 $x^6$；
- 纵轴是 c、a、t，前面多了一行（起始行）；
- 起点是左上方的蓝色圆点；
- **最后一行 t 的右边多出一格**，终点（蓝色圆点）在这一格里。

老师解释，右下角多出来的这一格，是为了表示**最后一定要产生 $\phi$**。课堂上投影机投出来后，现场同学看不太清楚这个多出来的角，老师开玩笑说“要有写轮眼才看得到”，并说在影片上其实看得蛮清楚的。

走法：

- **向右走**：代表 **Insert $\phi$**（插入一个 $\phi$，并读入下一个 acoustic feature）；
- **向下走**：代表 **output token**（输出下一个 token，不消耗 acoustic feature）。

**最后终点在右下角尾巴那一格，最后一步会强迫你不得不向右走**，也就是最后一步一定产生 $\phi$。这是特别设计的一个“陷阱”，让路径一定要往右走才能到达终点，从而保证最后输出 $\phi$。

### 7.3 合法路径举例

![RNN-T 的三条合法路径：phi c phi phi a phi t phi phi、c a t 后接六个 blank、以及先读完再输出](slides/17_rnnt_example_paths.webp)

**路径一**：先产生 $\phi$；再产生 c；在 c 后面插一个 $\phi$；再插一个 $\phi$；产生 a；再插一个 $\phi$；产生 t；再产生 $\phi$；再产生 $\phi$。得到

$$
\phi\,\texttt{c}\,\phi\,\phi\,\texttt{a}\,\phi\,\texttt{t}\,\phi\,\phi
$$

RNN-T 实际运作时的过程是：

1. $x^1$ 读进来，模型说“我不想 output 东西”（输出 $\phi$），给我下一个；
2. $x^2$ 读进来，输出 c；接着又说再给我下一个（输出 $\phi$）；
3. $x^3$ 读进来，再说再给我下一个（输出 $\phi$）；
4. $x^4$ 读进来，产生 a；再说再给我下一个（输出 $\phi$）；
5. $x^5$ 读进来，产生 t；再说再给我下一个（输出 $\phi$）；
6. $x^6$ 读进来，再说再给我下一个（输出 $\phi$），没有下一个了，所以整个辨识结束。

把所有 $\phi$ 拿掉，就得到 $\texttt{cat}$。

**路径二（一路向下再一路向右）**：一开始就产生 c、产生 a、产生 t，然后一路向右，输出一连串 $\phi$。意思是：第一个 acoustic feature 进来，模型直接产生 $\texttt{cat}$，**整句话都辨识完了**；接下来每个 acoustic feature 进来都说“给我下一个”，直到所有 acoustic feature 都被读完。老师说这种情况不太可能发生，但**这也是一个合理的 alignment**。

**路径三（先一路向右再输出）**：一开始都向右走，直到最后一个 acoustic feature，再一次输出 $\texttt{cat}$，最后再输出 $\phi$。意思是：看到前面的 acoustic feature 时都说不知道要产生什么，给我下一个、再给我下一个……直到最后一个 acoustic feature 进来，才一次把 $\texttt{cat}$ 全部输出出来，然后再说再给我下一个，没有下一个了，辨识结束。

不同的走法都可以，但**不能走出这个框框之外**。在每一格都可以选择向右走（产生 $\phi$）或向下走（输出 token）。

![RNN-T 的不合法路径：只输出 c 就一路输出 blank 直到结束，没有产生完整的 c a t](slides/18_rnnt_invalid_path.webp)

**不合法的例子**：图中有一条路径从起点沿最上方一路向右输出 $\phi$，到最后一列才向下输出 c，然后再向右输出 $\phi$，走出格子，停在红色哭脸处。老师的解释是：产生 c 以后就产生 $\phi$，代表只产生了 c，接下来就结束了，**没有把 $\texttt{cat}$ 完整地产生出来**，所以不行。

---

## 8. 统一视角：把 HMM、CTC、RNN-T 画成状态转移图

讲完三种模型的对齐之后，老师希望用一张图把这三个技术画在一起，让大家了解它们之间的关联性。

### 8.1 HMM 的状态图

![HMM 的状态转移图：c、a、t 三个状态各有 self-loop，只能向右进入下一个状态](slides/19_unified_graph_hmm.webp)

讲 HMM 时最常见的就是这样的图，google HMM 就会看到它。意思是：用一个有 3 个 state 的 HMM 来产生一串输出。从 Start 进入第一个 state c，可以在 c 这个 state **一直 loop**，一直用 c 产生东西；然后跳到下一个 state a，用 a 产生东西；在 a loop 几次以后再跳到 t，产生东西，最后到 End，把整个句子产生出来。

特点：

- 每个 token state 都有 **self-loop**，对应“重复”；
- 只能从左到右依次进入下一个 state，不能跳过。

### 8.2 CTC 的状态图

![CTC 画成类似 HMM 的图：token 状态之间插入 blank 状态，blank 状态也有 self-loop](slides/20_unified_graph_hmm_ctc.webp)

**CTC 也可以画成很像 HMM 的图**。老师提醒：CTC **不是 generative model**，它不是用这些 token 或 state 去产生 acoustic feature，而是反过来，given acoustic feature 才有这些输出。但仍然可以把这些 state 与 acoustic feature 之间的 **alignment 关系**画成很类似的图。

CTC 的图：

- **起始的地方有两个**：可以从 c 开始，也可以从 $\phi$ 开始；
- **结束的地方也有两个**：可以在 t 结束，也可以在最后的 $\phi$ 结束；
- **上半部的 alignment 和 HMM 一样**：c、a、t 各有 self-loop，并且可以向右进入下一个 token；
- **唯一不同的地方是下面插入了一些新的 state**，这些新的 state 代表 $\phi$，也可以在这些 $\phi$ state 里停留（self-loop）。

所以 CTC 可以：起始时先产生一些 $\phi$，然后产生 c；在 c 这里可以自己 loop，也可以产生下一个 token，也可以产生 $\phi$；可以从 c 直接产生 a，也可以产生几个 $\phi$ 以后再产生 a；a 可以直接产生 t，也可以产生几个 $\phi$ 以后再产生 t。**从左边走到右边的一条路径，就是一个 CTC 的 alignment。**

**HMM 与 CTC 不同的地方，就是 CTC 多了一些新的 state，这些 $\phi$ state 插在原来 HMM 已有的 state 之间。**

### 8.3 RNN-T 的状态图与三者对比

![HMM、CTC、RNN-T 的统一状态图：RNN-T 的 token 状态没有 self-loop，标注 not gen](slides/21_unified_graph_hmm_ctc_rnnt.webp)

RNN-T 的图：

- 起始时可以先产生一些 $\phi$，也可以直接产生 token；
- 和 HMM 一样有上面 c、a、t 这一条；
- **但 HMM 的 token state 有 self-loop，RNN-T 的 token state 没有 self-loop**。投影片在 RNN-T 的 c、a、t 上方标注 “**not gen**”，表示进入这个 token state 后不会在原地重复产生；
- 进入一个 token state 以后，**接下来就得马上出来**，一进去就得马上出来，因为**每个 token 只产生一次**；
- 可以从 c 开始，也可以从 $\phi$ 开始；
- $\phi$ state 里可以不断重复（self-loop）；
- 在一个 token 里，可以产生下一个 token，也可以在后面插入 $\phi$；在 $\phi$ 之后可以重复几次 $\phi$，再产生下一个 token；
- 最后必须经过 t 之后的 $\phi$，再到 End。

RNN-T 表示成类似 HMM 的 graph 就是这个样子。老师说，想用这张图告诉大家 HMM、CTC 和 RNN-T 之间的关联性。

最后老师说“好，那接下来我们就要进入……”，视频在这里结束。

### 8.4 三者对比小结

| 对比项 | HMM | CTC | RNN-T |
|---|---|---|---|
| 对齐的构造 | 只重复 token，拉长到 $T$ | 重复 token 和/或加入 $\phi$，长度正好为 $T$ | 不重复 token，加入正好 $T$ 个 $\phi$ |
| 对齐长度 | $T$ | $T$ | $N + T$（$N$ 个 token + $T$ 个 $\phi$） |
| token 能否重复 | 能，每个 token 至少一次 | 能，每个 token 至少一次 | 不能，每个 token 恰好一次 |
| 是否有 $\phi$ | 没有 | 有，$\phi$ 可有可无 | 有，$\phi$ 总数恰为 $T$，且最后一个 token 之后至少一个 |
| 格子上的移动 | 向右（duplicate）或向右下（next token） | token 行：duplicate / insert $\phi$ / 跳过 $\phi$ 到 next token；$\phi$ 行：duplicate $\phi$ / next token，不能跳过 token | 向右 insert $\phi$，向下 output token |
| 起点 | 必须先产生第一个 token | 可从 $\phi$ 或第一个 token 开始 | 可从 $\phi$ 或第一个 token 开始 |
| 终点 | 最后一个 token 那一行 | 最后一个 token 行或最后的 $\phi$ 行 | 最后一个 token 之后、额外一格中的终点（最后一步必须是 $\phi$） |
| 特殊规则 | 每个 token 至少出现一次 | 相邻 token 相同时不能跳过中间的 $\phi$ | 结尾必须输出 $\phi$ |
| 状态图 | token state 有 self-loop | token state 有 self-loop，另加有 self-loop 的 $\phi$ state | token state 无 self-loop（not gen），$\phi$ state 有 self-loop |

---

## 核心直觉与工程经验

- **对齐是“把短的 token sequence 变成和声学序列对应的长序列”的所有合法方式。** HMM 靠重复，CTC 靠重复加 blank，RNN-T 靠 blank（blank 表示“读下一个 acoustic feature”，输出 token 不消耗时间步）。
- **模型本身只能给 alignment 打分，不能直接给 token sequence 打分。** 所以 $P(Y \mid X)$ 必须写成所有 alignment 的几率之和；LAS 则通过 decoder 的链式分解直接得到 $P(Y \mid X)$，不需要对齐。
- **穷举对齐不必真的列出所有序列**，而是把它们表示成格子图上从起点到终点的所有路径。路径的合法性由图的边界、允许的移动方向和终点位置保证。实现 CTC/RNN-T 的 forward-backward 时，本质上就是在这样的格子上做动态规划。
- **CTC 的“跳过 blank”只在不会漏 token、也不会把相邻相同 token 合并时才允许。** 处理 see、NTU 这类含重复字母的标签时，必须在两个相同 token 之间保留 blank，否则标签会被还原成单个字母。
- **RNN-T 的输出序列长度是 $N + T$**，因为每个 token 输出一次，而每个 acoustic feature 对应一次 blank 输出。格子右下角多出的一格，就是为了强制“最后输出 blank 才结束”。
- **RNN-T 允许一个时间步输出多个 token**，所以存在“第一个 frame 就输出整句”或“最后一个 frame 才输出整句”这类极端但合法的对齐；HMM 和 CTC 每个时间步最多对应一个输出符号。
- **统一状态图的看法**：CTC 是在 HMM 的 token state 之间插入带 self-loop 的 blank state；RNN-T 在此基础上去掉 token state 的 self-loop，因为 token 不重复。
- 本讲为 optional，只完成四个问题中的“穷举对齐”；**对齐求和（forward 变量）、训练梯度与解码**在下一堂课继续。

---

## 公式与数字核对 / 口播勘误

- **例子规模**：投影片与口播一致，$T = 6$ 个 acoustic feature，token sequence 为 $\texttt{cat}$，$N = 3$。
- **HMM 约束**：$t_1 + t_2 + \cdots + t_N = T$，$t_n > 0$。口播强调“大于 0，不是大于等于 0”。
- **CTC 约束**：$t_1 + \cdots + t_N + c_0 + c_1 + \cdots + c_N = T$，$t_n > 0$，$c_n \ge 0$。
- **RNN-T 约束**：$c_0 + c_1 + \cdots + c_N = T$，$c_N > 0$，$c_n \ge 0$（$n = 1$ 到 $N-1$）；每个 token 输出 1 次。
- **HMM 例子**：投影片列出 $\texttt{ccaaat}$、$\texttt{caaaat}$。Trellis 上黄色路径为 $\texttt{ccaaat}$；绿色路径按图中标注依次为 c、a、a、t、t、t，即 $\texttt{caattt}$，口播描述与此一致。
- **CTC 例子**：投影片列出 $\texttt{c}\phi\texttt{aatt}$、$\phi\texttt{ca}\phi\texttt{t}\phi$。路径图中黄色 $\phi\texttt{cca}\phi\texttt{t}$、绿色 $\texttt{ca}\phi\texttt{t}\phi\phi$、黄色 $\texttt{cat}\phi\phi$、绿色 $\phi\texttt{ccccat}$，长度均为 6，按“合并重复、删除 $\phi$”还原后都是 $\texttt{cat}$。
- **RNN-T 例子**：投影片列出 $\texttt{c}\phi\phi\phi\texttt{a}\phi\phi\texttt{t}\phi$、$\texttt{c}\phi\phi\texttt{a}\phi\phi\texttt{t}\phi\phi$，各含 3 个 token 与 6 个 $\phi$。路径图中的 $\phi\texttt{c}\phi\phi\texttt{a}\phi\texttt{t}\phi\phi$ 同样含 6 个 $\phi$。
- **口播勘误（转写与术语）**：自动转写把 CTC 识别成“CDC”、RNN-T 识别成“RNT/RNNT”、HMM 识别成“HN/HNN/HAN”、$\phi$ 识别成“诺/fire/翻/懦”等，笔记均按投影片更正。
- **口播勘误（RNN-T 状态图）**：讲 RNN-T 状态图时，转写出现“但 CTC 呢是没有 self 的”。结合上下文“进去这个 token 的 state 以后，你接下来就得马上出来……因为每个 token 只产生一次”，以及投影片在 RNN-T 的 c、a、t 上方标注 “not gen”，这里指的是 **RNN-T 的 token state 没有 self-loop**，而 HMM（以及 CTC 的 token state）有 self-loop。
- **符号说明**：总览投影片上 HMM 一侧写作 $P_{\theta}(X \mid S)$、$h \in \operatorname{align}(S)$，其中 $S$ 表示与 token sequence 对应的状态序列；CTC、RNN-T 一侧写作 $P_{\theta}(Y \mid X)$、$h \in \operatorname{align}(Y)$。
- **课程安排**：老师说后面“求和、训练、解码”比较困难，可能讲不完，可以之后录影讲解。本视频内容止于三种模型的统一状态图，没有进入对齐求和、训练与解码。
