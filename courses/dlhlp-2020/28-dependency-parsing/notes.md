# 第 28 讲：Deep Learning for Dependency Parsing（依存句法分析）

- 课程：李宏毅《[DLHLP 2020] Deep Learning for Human Language Processing》
- 视频：https://www.youtube.com/watch?v=9erBrs-VIqc
- 时长：21:11
- 本讲定位：在成分句法分析（Constituency Parsing）之后，说明**依存句法分析**要找的是什么结构，以及如何用分类器、图算法和基于转移的神经网络把它做出来。

![课程标题页 Dependency Parsing](slides/slide_01.webp)

## 1. 为什么单独讲 Parsing

老师先回到课程里反复出现的 NLP 任务分类表。多数任务可以按「输入是一个序列还是多个序列」以及「输出是一个类别、每个 token 一个类别、从输入复制，还是生成一般序列」归入几大类。**Parsing 和 Coreference Resolution 被放在 Other**，因为它们的输出结构比这几类更复杂，所以单独拿出来讲。

![NLP 任务分类表中 Parsing 位于 Other](slides/slide_02.webp)

上一讲已经讲过 **Constituency Parsing（成分句法分析）**。它关心的是：**相邻的词能不能拼成一个成分（constituent）**，这些成分再继续拼成更大的成分，最后形成一棵树。

**Dependency Parsing（依存句法分析）关注的点不一样**：它关心的是**两个词之间的关系**，而且**这两个词不一定相邻**。因此依存分析比成分分析更灵活。不相邻的词也可能有非常紧密的句法关系。

例子：**We book her the flight to Taipei**。

- book 订的是什么？是 flight（机票）。
- **book 和 flight 在句子里并不相邻**，中间隔着 her、the，但 flight 正是 book 所作用的对象，二者关系很紧。
- 这正是依存分析想找出来的关系。

当两个词有关联时，用**有方向的箭头**表示：

- **箭头的起点叫 head（中心词 / 支配词）**。
- **箭头指向的词叫 dependent（依存词）**。

词与词之间的关系有很多种。老师直接引用教科书中的 Universal Dependencies 关系表，不逐条展开，并强调：**这些关系正是要用机器学习找出来的东西**。

![成分分析看相邻成分，依存分析连接不相邻的 book 与 flight](slides/slide_03.webp)

![Universal Dependencies 中部分依存关系](slides/slide_04.webp)

表中关系可以按用途分成三组：

| 类别 | 标签 | 含义 |
| --- | --- | --- |
| 小句论元关系 Clausal Argument Relations | NSUBJ | Nominal subject，名词性主语 |
|  | DOBJ | Direct object，直接宾语 |
|  | IOBJ | Indirect object，间接宾语 |
|  | CCOMP | Clausal complement，小句补语 |
|  | XCOMP | Open clausal complement，开放式小句补语 |
| 名词修饰关系 Nominal Modifier Relations | NMOD | Nominal modifier，名词修饰语 |
|  | AMOD | Adjectival modifier，形容词修饰语 |
|  | NUMMOD | Numeric modifier，数量修饰语 |
|  | APPOS | Appositional modifier，同位语 |
|  | DET | Determiner，限定词 |
|  | CASE | Prepositions, postpositions and other case markers，介词、后置词及其他格标记 |
| 其他值得注意的关系 | CONJ | Conjunct，并列成分 |
|  | CC | Coordinating conjunction，并列连词 |

图注为 Figure 15.2，Selected dependency relations from the Universal Dependency set（de Marneffe et al., 2014）。

## 2. 依存分析结果是一棵有向树

更具体地说，**依存句法分析要把一个句子变成一个有向图（directed graph）**：

- **节点（node）对应词**；
- **有向边（edge）对应词与词之间的关系**；
- 箭头有方向，所以是有向图。

例子：**I want to study a PhD**（我想念博士）。

![I want to study a PhD 的依存树](slides/slide_05.webp)

图上的标注是：

- **Directed graph**
- **node → word**
- **edge → relation**

这棵树的边为：

- ROOT → want
- want —nsubj→ I：谁想？是 I。
- want —xcomp→ study：想要做什么？想要 study。
- study —mark→ to
- study —obj→ PhD：念什么？念 PhD。
- PhD —det→ a

老师特别指出，这个图**并不是一般的图，而是一棵树**：

1. **除了 ROOT，每个词都只有一条入边**，也就是只有一个 parent。例如 study 被 want 指向，PhD 被 study 指向。
2. 会有某个词没有被任何其他词指向。它通常是**整句最关键的词**。做法是**额外加入一个节点 ROOT，由 ROOT 指向这个词**。
3. **ROOT 没有入边，它只指向别人**。
4. **一个词可以指向多个不同的词**。例如 want 既指向 I，也指向 study。
5. 因为是树，**每个词都有且只有一条路径可以回溯到 ROOT**，不会有两条不同的回溯路径。

幻灯片右侧的两条规则就是：

- **All the words have one incoming edge, except ROOT.**
- **There is a unique path from each word to ROOT.**

**这棵带标签的依存树，就是机器学习要找出来的目标。**

## 3. 用分类器判断两个词之间有没有依存边

怎么找出依存树？老师说，方法可能比想象中更简单，而且和成分分析的思路平行。

![成分分析的 span 分类与依存分析的词对分类](slides/slide_06.webp)

成分分析时：

- 输入是一段连续文字，也就是一个 **span**；
- 先做 **binary classification**：这段文字是不是 constituent；
- 如果是，再做 **multi-class classification**：它是哪一种 constituent。

依存分析也一样，只是输入从一段 span 变成**两个词**：

- 分类器吃两个输入，称为**左输入**和**右输入**；
- **binary classification** 判断：左边这个词应不应该有一个箭头指向右边这个词，也就是 $w_l \rightarrow w_r$ 是否成立；
- 如果确定左边要指向右边，再把关系类型当作 **multi-class classification**，判断这条边是哪一种 relation。

所以，**依存分析的基本学习问题就是：给定两个词，判断它们之间有没有从左到右的依存边，以及这条边的标签是什么。**

## 4. Graph-based：把所有词对都交给分类器

![Graph-based 对词对做分类，分类次数至多 (N+1) 的平方](slides/slide_07.webp)

训练好这样的分类器之后，得到依存树的做法是：

1. 句子有 $N$ 个词，再额外加入 ROOT，一共 $N+1$ 个 token。
2. **把这些 token 两两丢进分类器**，询问左边的输入应不应该接到右边的输入。
3. 训练时有人工标注的标准答案。例如输入 ROOT 和 want，标准答案是 ROOT 要指向 want，分类器应输出 YES。
4. 再例如把 to 作为左输入、a 作为右输入，to 并不指向 a，分类器应输出 NO。

幻灯片写的是：**Run the classifier at most $(N+1)^2$ times**。

老师随即说明这个次数是高估：

- 一共有 $N+1$ 个 token，两两组合看起来是 $(N+1)^2$；
- **自己和自己不用算**，所以有序且不相同的词对是 $(N+1)N$；
- **还可以更少，因为 ROOT 只能指向别人，不能被别人指向**。不必检查 I 会不会指向 ROOT、want 会不会指向 ROOT，一开始就不需要考虑这些不可能的边；只需要检查 ROOT 能不能指向 I、ROOT 能不能指向 want。

老师的结论是：**把这些 token 两两交给分类器，让它判断要不要连在一起，依存分析看起来就做完了。** 文献上确实是这样做的，对应 Dozat 等人的 ICLR 2017 与 ACL 2018。

### 4.1 Biaffine 打分：两个词该不该连、关系是什么

![Dozat ICLR 2017 的 biaffine 边分数与 ACL 2018 的 Edges、Labels](slides/slide_08.webp)

老师重点看了 ACL 2018 这篇的做法，并对照上方 ICLR 2017 的结构：

1. 先用 **双向 LSTM（BiLSTM）** 抽出每个 token 的表示。当时还没有 BERT，所以用的是 BiLSTM。**老师补充：如果今天自己做，当然会选择用 BERT。**
2. 再把这些表示两两送进分类器，决定两个 token 要不要连在一起；如果要连，关系是什么。
3. 具体计算是：一个 embedding 乘上一个 transform，得到新的表示；另一个 embedding 乘上另一个 transform，得到另一个表示。
4. 然后做**类似 attention 的机制**：把右边的表示乘上一个 transform，再乘上左边的表示，得到一个数值。
5. **这个数值表示这两个 token 应不应该连在一起，也就是二元分类的置信度。**
6. **关系标签的判断也是以此类推**，同样对词对打分，只是输出对应不同的 relation。

上方图（Dozat et al., ICLR 2017）从下到上是：

- Embeddings：$\mathbf{x}_i$，例子里有 root / ROOT，以及 Kim / NNP；
- BiLSTM：$\mathbf{r}_i$；
- MLP 分成两路：依存词表示 $\mathbf{h}_i^{(arc\text{-}dep)}$ 和中心词表示 $\mathbf{h}_i^{(arc\text{-}head)}$；
- 顶部给出边分数矩阵。

幻灯片上的公式是：

$$
\left(H^{(arc\text{-}dep)} \oplus \mathbf{1}\right)
U^{(arc)}
\left(H^{(arc\text{-}head)}\right)^{\top}
=
S^{(arc)}
$$

其中：

- $H^{(arc\text{-}dep)}$ 是各词作为 dependent 时的表示；
- $\oplus \mathbf{1}$ 表示拼接一列 1，用来引入偏置项，这是 biaffine 相对普通双线性打分多出来的部分；
- $U^{(arc)}$ 是可学习的打分参数；
- $H^{(arc\text{-}head)}$ 是各词作为 head 时的表示；
- $S^{(arc)}$ 是所有 head–dependent 词对的边分数。

下方图（Dozat et al., ACL 2018）同样从 Embed、BiLSTM、FC 得到两套表示，再分别得到 **Edges** 分数和 **Labels** 分数。这对应老师说的两件事：**先判断边在不在，再判断边是什么关系。**

## 5. 逐对分类会产生矛盾：一个词可能有两个 head

![两个分类器都判 YES，使 w2 同时被 w1 和 w3 指向](slides/slide_09.webp)

讲到这里会出现一个问题。成分分析里也讲过类似问题：**如果只把整个问题看成彼此独立的分类，可能制造出矛盾的结果，得到的不是合法的树。**

例子：

- 二元分类器说 $w_1$ 要接到 $w_2$，于是在 $w_1$ 和 $w_2$ 之间加一条边；
- 另一个判断把 $w_3$ 作为左输入、$w_2$ 作为右输入，也说 YES，于是 $w_3$ 也接到 $w_2$。

**这就矛盾了。** 依存树要求：**除 ROOT 外，每个节点只能有一条入边，不能有两个输入箭头。** 现在 $w_2$ 同时被 $w_1$ 和 $w_3$ 指向，得到的不是合法的依存树。

**如果只把依存分析看成独立的二元分类，就会遇到这种冲突。**

## 6. 用 Maximum Spanning Tree 选出合法且总分最高的树

![两个词时比较两棵合法树的边分数总和](slides/slide_10.webp)

解决办法是使用**类似 Maximum Spanning Tree（最大生成树）的算法**。

成分分析遇到可能产生不合文法、不合规则的树时，用的是 **CKY parser（chart-based parser）**。依存分析对应的办法，就是 maximum spanning tree。

它的概念是：

1. 分类器给出所有节点两两之间「应该连在一起」的分数。
2. 例子中的分数是：
   - ROOT 连到 $w_2$：0.2
   - ROOT 连到 $w_1$：0.9
   - $w_1$ 连到 $w_2$：0.7
   - $w_2$ 连到 $w_1$：0.3
3. 然后考虑**所有合乎规则的依存树**。
4. ROOT 只能指向 $w_1$ 和 $w_2$ 中的一个。
   - 如果 ROOT 指向 $w_2$，那么 $w_2$ 就要去指向 $w_1$。边分数为 $0.2 + 0.3 = 0.5$。
   - 另一种可能是 ROOT 指向 $w_1$，再由 $w_1$ 指向 $w_2$。边分数为 $0.9 + 0.7 = 1.6$。
5. 比较这两棵树各条边上的分数总和。**下面这棵，也就是 ROOT → $w_1$ → $w_2$，总和更高，幻灯片标为 WIN，它就是依存分析结果。**

这个例子只有两个词，所以可以**穷举所有符合规则的树，看谁的分数最高**。如果节点很多，就用类似 maximum spanning tree 的算法，**找出既符合规则、分数又最高的那棵树**。

**关键不是让每个词对各自做最终决定，而是在所有合法树中，选择边分数总和最大的那一棵。**

## 7. Transition-based：栈、缓冲区和一连串动作

![Transition-based 的栈、词表与动作轨迹](slides/slide_11.webp)

依存分析也可以做 **Transition-based Approach（基于转移的方法）**。成分分析里已经讲过：有一个 stack、一个 buffer，以及可以采取的动作。依存分析也一样：

- 有一个 **stack（栈）**；
- 有一个 **buffer（缓冲区）**；
- 同样有若干可采取的动作。

过程是：

- 栈一开始为空的或只含 ROOT，buffer 一开始放入整个句子；
- **不断决定下一步采取哪一个动作**；
- 执行一连串动作之后，得到一棵解析树。

因为这部分和成分分析差不多，而这门课真正想聚焦的是 learning，老师**不重复展开依存分析里 transition-based 的全部规则**。需要记住的是：**看 stack 的内容，看 buffer 的内容，决定采取哪一个动作。**

幻灯片上的轨迹来自 Figure 15.7，Trace of a transition-based parse。句子是 **book me the morning flight**。表中的 Word List 就是 buffer。

| Step | Stack | Word List | Action | Relation Added |
| --- | --- | --- | --- | --- |
| 0 | [root] | [book, me, the, morning, flight] | SHIFT |  |
| 1 | [root, book] | [me, the, morning, flight] | SHIFT |  |
| 2 | [root, book, me] | [the, morning, flight] | RIGHTARC | (book → me) |
| 3 | [root, book] | [the, morning, flight] | SHIFT |  |
| 4 | [root, book, the] | [morning, flight] | SHIFT |  |
| 5 | [root, book, the, morning] | [flight] | SHIFT |  |
| 6 | [root, book, the, morning, flight] | [] | LEFTARC | (morning ← flight) |
| 7 | [root, book, the, flight] | [] | LEFTARC | (the ← flight) |
| 8 | [root, book, flight] | [] | RIGHTARC | (book → flight) |
| 9 | [root, book] | [] | RIGHTARC | (root → book) |
| 10 | [root] | [] | Done |  |

可以按动作读这张表：

- **SHIFT**：把 buffer 最前面的词移到 stack 顶。
- **RIGHTARC**：栈顶附近的两个词之间建立一条向右的依存边，并移走 dependent。第 2 步加入 book → me。
- **LEFTARC**：建立一条向左的依存边。第 6 步加入 morning ← flight，第 7 步加入 the ← flight。
- 最后 RIGHTARC 加入 book → flight，再加入 root → book，栈回到只剩 root，解析结束。

幻灯片下方写着：**A stack, a buffer, some actions ……** 以及 **We have learned similar approaches when talking about constituency parsing.**

### 7.1 用神经网络决定下一步动作

![Dyer ACL 2015 的 Stack LSTM 与 Chen EMNLP 2014 的神经依存分析器](slides/slide_12.webp)

文献里有很多这样的做法。

上方是 **Dyer et al., ACL 2015**，Transition-Based Dependency Parsing with Stack Long Short-Term Memory：

- 用 LSTM 读 **stack**，图中标为 S；
- 用 LSTM 读 **buffer**，图中标为 B；
- 用 LSTM 读**过去采取过的 action**；
- 三者汇总后做 decision，决定现在采取哪一个动作，例如 REDUCE LEFT(amod) 或 SHIFT。

下方是 **Chen et al., EMNLP 2014**，A Fast and Accurate Dependency Parser using Neural Networks：

- 同样有 stack 和 buffer；
- 网络读入 stack 与 buffer 的信息，包括 **words、POS tags、arc labels**；
- 再决定采取哪一个动作。

老师指出，这些都是比较早期的论文。例如 Chen 等人的想法在 2014 年就已经有了。

## 8. SyntaxNet 动画

![SyntaxNet 标题与 Google 博客链接](slides/slide_13.webp)

用深度学习做 transition-based 依存分析，**最知名的是 SyntaxNet**。它是 Google 在 ACL 2016 发表的工作：Andor et al., *Globally Normalized Transition-Based Neural Networks*。

老师认为它特别出名，最关键的原因之一是：**它是 Google 做的，而且有一篇很好的 blog post，里面有一个很好的动画。** 链接是：

https://ai.googleblog.com/2016/05/announcing-syntaxnet-worlds-most.html

动画的句子是 **I booked a ticket to Google**。画面分成三部分：

- **Configuration** $c_i$：当前的 Stack 和 Buffer；
- **Action** $c_i \xrightarrow{a_i} c_{i+1}$：三个动作 **SHIFT、LEFT_ARC、RIGHT_ARC**；
- **Derivation**：已经走过的配置与动作序列。

![动画开始时 I 与 booked 已在栈中，buffer 为 a ticket to Google](slides/slide_14.webp)

动画一开始，Configuration 显示 **I** 和 **booked** 已经在栈这一侧，Buffer 是 **a ticket to Google**。也就是说，画面记录的推导从「I 和 booked 已经移入栈」之后开始，前面把它们移入栈的 SHIFT 没有写进后面的 Derivation。

接下来按动画逐步看。

![起始配置中三个动作 SHIFT、LEFT_ARC、RIGHT_ARC 已经显示](slides/slide_15.webp)

![LEFT_ARC 建立 booked 指向 I 的 nsubj，随后 SHIFT 把 a 移入栈](slides/slide_16.webp)

1. 执行 **LEFT_ARC**，建立 **booked —nsubj→ I**。I 不再留在栈中等待被连接。
2. 再执行 **SHIFT**，把 buffer 最前面的 **a** 移到栈上。此时栈中是 booked、a，buffer 是 ticket to Google。Derivation 写成 $c_0,a_0 \rightarrow c_1,a_1$。

![SHIFT 把 ticket 移入栈后，LEFT_ARC 建立 ticket 指向 a 的 det](slides/slide_17.webp)

3. 继续 **SHIFT**，把 **ticket** 移入栈。
4. 执行 **LEFT_ARC**，建立 **ticket —det→ a**。a 作为 dependent 被接走。Derivation 到达 $c_3,a_3$。

![RIGHT_ARC 建立 to 指向 Google 的 pobj](slides/slide_18.webp)

5. **SHIFT** 把 **to** 移入栈。
6. **SHIFT** 把 **Google** 移入栈。
7. 执行 **RIGHT_ARC**，建立 **to —pobj→ Google**。Derivation 到达 $c_6,a_6$。

![RIGHT_ARC 继续建立 prep 与 dobj](slides/slide_19.webp)

8. 再执行 **RIGHT_ARC**，建立 **ticket —prep→ to**。
9. 再执行 **RIGHT_ARC**，建立 **booked —dobj→ ticket**。Derivation 最终为：

$$
c_0,a_0 \rightarrow c_1,a_1 \rightarrow c_2,a_2 \rightarrow c_3,a_3 \rightarrow c_4,a_4 \rightarrow c_5,a_5 \rightarrow c_6,a_6 \rightarrow c_7,a_7 \rightarrow c_8,a_8
$$

![动画得到的完整依存树](slides/slide_20.webp)

最终得到的依存关系是：

- booked —nsubj→ I
- booked —dobj→ ticket
- ticket —det→ a
- ticket —prep→ to
- to —pobj→ Google

老师看了两遍动画，并总结：**有 stack，有 buffer，每次决定三个动作 SHIFT、LEFT_ARC、RIGHT_ARC 中的哪一个，最后就产生一棵解析树。如何决定动作？用 RNN / LSTM 把 stack 和 buffer 读过去，决定采取哪一个 action。**

### 8.1 老师对 SyntaxNet 热度的评价

从今天的角度看，这就是**用 deep learning 做 transition-based parsing**。但 blog post 出现在 **2016 年春天**。老师说那是一个混乱的时代：刚有 AlphaGo，很多人只要听到一点和 AI 有关的东西就会大惊小怪。

当时有人看到这个 post，看到里面有 action，就以为它一定是用 reinforcement learning 学出来的，和 AlphaGo 一样，仿佛问题都解决了。老师的判断是：**不是这样，它就是一个 parser，不必这么大惊小怪。**

他还说，**SyntaxNet 到今天甚至已经不是最好的 parser**，后面还有更好的 transition-based 方法。它之所以造成巨大轰动，是因为它出现在 2016 年上半年，紧接在 AlphaGo 之后。

## 9. Stack Pointer

![Stack Pointer Networks 的编码、指针与栈状态](slides/slide_21.webp)

老师最后提到，还有很多其他方法，例如 **Stack Pointer**，但**不再细讲**。本讲对依存分析只是很快地带过，目的是告诉大家如何用深度学习做依存句法分析。

幻灯片给出 **Ma et al., ACL 2018**，*Stack-Pointer Networks for Dependency Parsing*。图中可以看到：

- 句子是 **$ But there were no buyers**；
- 下方绿色状态 $s_1,\ldots,s_6$ 对应这些词；
- 右侧紫色状态 $h_1,h_2,\ldots$ 是逐步产生的指针状态；
- 每个指针状态由当前栈中的表示组合而成，例如 $0+s_1+0$、$0+s_4+s_1$、$0+s_3+s_4$、$s_3+s_2+s_4$；
- 上方的回溯箭头表示指针在句子位置之间移动，部分箭头标有深度 2、3、4；
- 左下虚线框画出最终依存结构。

这一页在课上只作为「后面还有这类方法」的提示，老师没有展开公式。

## 10. 参考文献

课程最后一页列出：

1. Danqi Chen, Christopher D. Manning. *A Fast and Accurate Dependency Parser using Neural Networks*. EMNLP, 2014.
2. Chris Dyer, Miguel Ballesteros, Wang Ling, Austin Matthews, Noah A. Smith. *Transition-Based Dependency Parsing with Stack Long Short-Term Memory*. ACL, 2015.
3. Daniel Andor, Chris Alberti, David Weiss, Aliaksei Severyn, Alessandro Presta, Kuzman Ganchev, Slav Petrov, Michael Collins. *Globally Normalized Transition-Based Neural Networks*. ACL, 2016.
4. Timothy Dozat, Christopher D. Manning. *Deep Biaffine Attention for Neural Dependency Parsing*. ICLR, 2017.
5. Timothy Dozat, Christopher D. Manning. *Simpler but More Accurate Semantic Dependency Parsing*. ACL, 2018.
6. Xuezhe Ma, Zecong Hu, Jingzhou Liu, Nanyun Peng, Graham Neubig, Eduard Hovy. *Stack-Pointer Networks for Dependency Parsing*. ACL, 2018.

## 11. 核心直觉与工程经验

- **成分分析问的是相邻片段能不能组成成分；依存分析问的是任意两个词之间有没有有方向的关系。** 不相邻并不代表没有关系，book 与 flight 就是例子。
- **依存边有方向。** 起点是 head，终点是 dependent。边上的标签说明这是主语、宾语、限定词还是其他关系。
- **合法的依存结构是一棵以 ROOT 为根的树。** 除 ROOT 外每个词恰有一个 head；一个 head 可以有多个 dependent；每个词沿唯一路径回到 ROOT。
- **可以把找树拆成词对分类。** 先判断 $w_l \rightarrow w_r$ 是否存在，再判断关系类型。这和成分分析里「先判断是不是 constituent，再判断是哪一类」是平行的。
- **编码器负责给每个词上下文表示。** 课上的论文用 BiLSTM；老师明确说，今天自己做时会改用 BERT。分类或打分发生在这些表示之上。
- **Biaffine 的作用是给每一对 head 与 dependent 一个分数。** 边是否存在用一套分数，边的标签用另一套分数。不要把逐对最高分直接当成最终树。
- **独立分类会破坏树约束。** 最典型的错误是同一个词得到两个 head。局部判断正确，合在一起仍可能不合法。
- **解码必须在合法树中选总分最高者。** 词很少时可以穷举；词一多，就用 maximum spanning tree 一类算法。成分分析里对应的全局算法是 CKY。
- **Transition-based 方法把建树改写成动作序列。** 状态由 stack 和 buffer 描述，动作包括 SHIFT、LEFT_ARC、RIGHT_ARC。神经网络的任务是根据当前 stack、buffer，以及必要时的历史动作，选择下一步。
- **知名度不等于当前最好效果。** SyntaxNet 的轰动和 2016 年 AlphaGo 之后的舆论环境有关。老师提醒，它后来并不是最好的 parser。
- **分类次数要按约束剪掉不可能的词对。** $(N+1)^2$ 只是上界；去掉自环，再去掉指向 ROOT 的边，实际需要打分的有序词对更少。

## 12. 公式与数字核对 / 口播勘误

1. 口播把 parsing 多次识别成 party、partsing、policycy，把 dependency 识别成 depend 等，均指 **dependency parsing**。NLP 被识别成 NOP。
2. 例子口播为 “We book her the flight to Taipei”。识别文本中的 fight 是 **flight**。
3. head 被识别成 had / ha，dependent 的含义不变：**箭头起点是 head，箭头指向的是 dependent**。
4. 例句 “I want to study a PhD” 中，PhD 被识别成 PD、波班，指博士。
5. 幻灯片写 **at most $(N+1)^2$ times**。老师说明这是高估：去掉自己与自己后是 **$(N+1)N$**；再去掉「其他词指向 ROOT」这些不可能的边后还可以更少。若把后者也去掉，有序词对数量是 $N^2$，这是根据老师给出的两条排除规则推出来的，不是口播直接报出的数字。
6. 二元分类被识别成 finary class、binnderclass，均指 **binary classification**。多分类被识别成 mclass。
7. Maximum Spanning Tree 的四个分数以幻灯片为准：ROOT→$w_1$ 为 0.9，ROOT→$w_2$ 为 0.2，$w_1$→$w_2$ 为 0.7，$w_2$→$w_1$ 为 0.3。两棵合法树的总分分别是 $0.2+0.3=0.5$ 和 $0.9+0.7=1.6$，后者获胜。
8. 老师口中的「类似 maximum spanning tree 的算法」，在有向依存树里通常对应 **maximum spanning arborescence**，常用 **Chu-Liu/Edmonds** 算法求解。课上没有说出 Chu-Liu-Edmonds 这个名字，这里只作为术语对照。
9. 成分分析中用来保证合法树的算法，口播为 CKY。
10. stack 多次被识别成 take、stake、stay、t。结合幻灯片，均指 **stack**。
11. SyntaxNet 被识别成 staxnet、stax、st name。论文是 Andor et al., ACL 2016。
12. Stack Pointer 被识别成 take pointer，对应 Ma et al., ACL 2018。
13. 关系表右下角引用在视频画面中被截到 “de Ma / effe et al., 2014”，完整出处是 **de Marneffe et al., 2014**。
14. SyntaxNet 动画的 Derivation 从 $c_0,a_0$ 记到 $c_8,a_8$。画面开始时 I 与 booked 已在栈侧，因此更早的 SHIFT 没有出现在这条 derivation 里。最终弧为 nsubj、dobj、det、prep、pobj。
15. 本讲没有给出准确率、UAS/LAS 或模型规模等实验数字。
