# Transformer from Scratch: Train a GPT on《红楼梦》 · 从零手搓 Transformer：用《红楼梦》训练 GPT

**[中文](#中文) | [English](#english)**

> 🎬 **视频课 / Video course:** [Bilibili 合集 / playlist](https://space.bilibili.com/1570063857/lists/4675218)

---

<a id="中文"></a>
# 🇨🇳 中文

## 这是什么？

这是配套视频课《从零手搓 Transformer》的示范代码。本课程源自 Andrej Karpathy 的公开课 *Let's build GPT: from scratch, in code, spelled out*：讲解思路沿用了他经典的 Head → MultiHead → Block → GPT 路线，我在此基础上改用中文语料（《红楼梦》），并加入了逐行中文注释和脚注。整个模型只有**一个 Python 文件**，只依赖 `PyTorch`，不调用任何现成的 Transformer / 注意力模块（没有 `nn.Transformer`，没有 HuggingFace）。从"一个字符如何变成一个数字"开始，一直写到模型能续写《红楼梦》的文字。

训练语料是中文古典名著《红楼梦》（约 57 万字，4046 个不同的字符），采用**字符级**建模：每个汉字就是一个 token。这样不需要分词器，你可以把全部注意力放在 Transformer 本身。

模型是 decoder-only 的 GPT 结构，约 **1385 万参数**，在普通显卡甚至 CPU 上都能跑完演示。

## 你会学到什么

| 主题 | 对应位置 |
|---|---|
| 文本怎么变成数字：字符表、编码与解码 | 文件开头的数据预处理：`stoi` / `itos` / `encode` / `decode` |
| 训练集 / 验证集划分，随机取 batch，输入 x 与目标 y 为什么错开一位 | `get_batch` |
| 评估时为什么要 `model.eval()` 和 `@torch.no_grad()` | `estimate_loss` |
| **自注意力**：Query、Key、Value 的含义与形状（B, T, C） | `Head.forward`（脚注①②③） |
| 为什么要除以 √head_size；为什么要用下三角掩码防止"偷看未来" | `Head.forward`（脚注②） |
| **多头注意力**：把 n_embd 拆成多个头并行计算，再拼接、投影回来 | `MultiHeadAttention`（脚注④） |
| 前馈网络、残差连接、LayerNorm 各自的作用 | `FeedFoward`, `Block` |
| `nn.ModuleList` 与 `nn.Sequential` 的区别，什么时候用哪个 | `MultiHeadAttention`, `GPTLanguageModel`（脚注⑤） |
| Embedding 到底是什么、怎么被训练出来 | `token_embedding_table`（脚注⑥） |
| 位置编码：固定式 vs 可学习式 | `position_embedding_table`（脚注⑦） |
| block_size 决定了模型能"记住"多远 | 超参数区（脚注⑧） |
| 交叉熵损失：类别索引如何当作 one-hot 使用 | `GPTLanguageModel.forward`（脚注⑨） |
| 权重初始化为什么用 std=0.02 | `_init_weights` |
| 自回归生成：裁剪上下文 → 取最后一步 → softmax → 采样 → 拼接 | `GPTLanguageModel.generate` |
| 训练循环：前向、清零梯度、反向传播、AdamW 更新 | `main` |

代码末尾有 **9 条脚注**，把每一个容易卡住的概念单独讲了一遍，建议和视频对照着看。

## 项目结构

```
.
├── transformer_from_scratch.py   # 全部代码：数据处理、模型、训练、生成
└── Hong_Lou_Meng.txt             # 训练语料：《红楼梦》全文（UTF-8）
```

## 快速开始

**环境要求**：Python 3.9+

```bash
pip install torch
```

把两个文件放在同一个文件夹里（脚本用相对路径读取语料），然后：

```bash
python transformer_from_scratch.py
```

有 NVIDIA 显卡时会自动使用 GPU，否则回退到 CPU。

**你会看到什么：**

1. 读取语料完成的提示，以及模型参数量（约 13.85 M）
2. 每隔 `eval_interval` 步打印一次训练集和验证集的 loss
3. 训练结束后，从验证集里随机取一段 256 字作为上文，依次打印：
   - `context`：给模型的上文
   - `generate`：模型续写的 500 字
   - `Real next content`：原书接下来真正的 500 字

最后一项是特意设计的：把模型的续写和原文放在一起，你可以直观地看出模型学到了什么、还差什么。

> 💡 **心理预期：** 这是一个 1385 万参数、字符级的小模型，默认只训练 1000 步。它学到的是《红楼梦》的**文风、人名、对话格式和常见词语搭配**，不要指望它写出情节连贯的章节。把 `max_iters` 调大（代码注释里的原始默认值是 5000），续写质量会明显提升。

## 超参数（文件开头）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `batch_size` | 64 | 每次并行处理多少条序列 |
| `block_size` | 256 | 上下文窗口长度：模型一次最多"看"多少个字 |
| `max_iters` | 1000 | 训练步数（教学演示值，原始默认 5000） |
| `eval_interval` | 500 | 每隔多少步评估一次 |
| `eval_iters` | 200 | 每次评估抽多少个 batch 来平均 loss |
| `learning_rate` | 3e-4 | AdamW 学习率 |
| `n_embd` | 384 | 词嵌入向量维度 |
| `n_head` | 6 | 每层注意力的头数（每头 64 维） |
| `n_layer` | 6 | Transformer block 的层数 |
| `dropout` | 0.2 | 训练时随机丢弃的比例，用于抑制过拟合 |

## 设计说明（讲课时会展开）

- **字符级 tokenization**：零依赖、零预处理。代价是词表里有 4046 个字符，词嵌入层和输出层加起来占了全部参数的约五分之一。
- **Pre-LayerNorm + 残差连接**：LayerNorm 放在注意力和前馈网络**之前**，训练更稳定。
- **因果掩码用 `register_buffer` 保存**：下三角矩阵是模型的一部分（会跟着 `.to(device)` 走），但不是可训练参数。
- **每个注意力头是独立的 `Head` 模块**：为了让 Q/K/V 的计算一目了然，而不是追求速度。（想要提速的做法见课后练习。）
- **验证集是书的最后 10%**：按位置切分而不是随机打乱，所以验证集是模型"没见过的后半部分内容"，更接近真实的泛化测试。
- **评估与训练分离**：评估时切换到 `eval` 模式并关闭梯度，评估完再切回 `train` 模式，保证 dropout 行为正确。
- **生成时只保留最近 `block_size` 个 token**：位置编码表只有 `block_size` 行，超出就没有对应的位置向量了。

## 已知限制 & 课后练习

这是教学用的最小实现，有意保留了一些可以改进的地方，欢迎当作练习：

1. **加入温度（temperature）和 top-k 采样**，控制生成文本的随机程度
2. **实现 KV cache**：目前每生成一个字都要把整段上下文重新算一遍
3. **把多头合并成一次矩阵乘法**，替换 `ModuleList` 里的 for 循环，再对比速度
4. **用 `F.scaled_dot_product_attention`**（FlashAttention）替换手写的注意力，验证结果一致
5. **把 ReLU 换成 GELU**，或把可学习位置编码换成正弦位置编码，比较 loss
6. **加入学习率调度与梯度裁剪**，让长时间训练更稳
7. **保存 / 加载模型权重**，让训练可以断点续训
8. **换成 BPE 分词**，对比字符级和子词级在同等参数量下的表现
9. **换一本书**：把 `file_name` 改成任何 UTF-8 文本，词表会自动适配

## 常见问题

**Q：没有显卡能跑吗？**
可以，会自动回退到 CPU，只是会慢一些。想快速体验可以调小 `max_iters`、`n_layer` 或 `block_size`。

**Q：为什么续写的内容读起来像《红楼梦》却不通顺？**
模型是在逐字预测"下一个字最可能是什么"，参数少、训练步数少、没有词级别的先验，所以更容易学到局部的文风而不是长程的逻辑。增加训练步数和模型规模是最直接的改进方向。

**Q：训练集 loss 和验证集 loss 差距变大意味着什么？**
通常是过拟合的信号：模型在开始"背"训练数据。可以加大 dropout、减小模型，或者增加数据。

**Q：能训练英文或其他语言吗？**
可以。脚本直接读取 UTF-8 文本，词表由语料自动生成。

## 致谢与参考

- Vaswani et al., *Attention Is All You Need* (2017)
- Andrej Karpathy 的公开课 *Let's build GPT: from scratch, in code, spelled out* 以及 nanoGPT 项目。本教学版沿用了其经典的 Head → MultiHead → Block → GPT 的讲解思路，在此基础上改用中文语料，加入逐行中文注释、9 条脚注，以及"上文 / 模型续写 / 原文"三段对照的演示输出。

## 关于作者 & 交流

课程内容和代码由我整理并实现，从数据处理、模型结构到训练和生成都是手写。如果你在学习中有问题、发现了 bug，或者想聊聊大模型相关的话题，欢迎联系：

- 📧 Email：`[你的邮箱]`
- 💼 LinkedIn：`[你的 LinkedIn]`
- 🐙 GitHub：`[你的 GitHub 主页]`
- 🎮 同系列项目：[AlphaZero from Scratch](`[AlphaZero 仓库链接]`)：从零手搓 AlphaZero（围棋、MCTS、自对弈）

---

<a id="english"></a>
# 🇬🇧 English

## What is this?

This repository is the companion code for the video course **"Building a Transformer from Scratch."** The course is based on Andrej Karpathy's public lecture *Let's build GPT: from scratch, in code, spelled out*: it follows his well-known Head → MultiHead → Block → GPT progression, and I have adapted it with a Chinese corpus (*Dream of the Red Chamber*) plus line-by-line Chinese comments and footnotes. The whole model lives in **a single Python file** and depends only on `PyTorch`. There is no `nn.Transformer` and no HuggingFace. It starts from "how does a character become a number" and ends with a model that continues passages of *Dream of the Red Chamber* (《红楼梦》).

The training corpus is the Chinese classic novel *Hong Lou Meng* (about 577,000 characters, 4,046 distinct symbols), modelled at the **character level**: every Chinese character is one token. That means no tokenizer is needed, so all your attention goes to the Transformer itself.

The model is a decoder-only GPT with about **13.85 million parameters**, small enough to run the demo on an ordinary GPU, or even a CPU.

## What you will learn

| Topic | Where to look |
|---|---|
| Turning text into numbers: vocabulary, encoding, decoding | Data preprocessing at the top: `stoi` / `itos` / `encode` / `decode` |
| Train/validation split, random batches, why the target y is x shifted by one | `get_batch` |
| Why evaluation needs `model.eval()` and `@torch.no_grad()` | `estimate_loss` |
| **Self-attention:** what Query, Key and Value mean, and their shapes (B, T, C) | `Head.forward` (footnotes ①②③) |
| Why divide by √head_size; why a lower-triangular mask stops the model "peeking at the future" | `Head.forward` (footnote ②) |
| **Multi-head attention:** split n_embd across heads, run them in parallel, concatenate and project back | `MultiHeadAttention` (footnote ④) |
| The roles of the feed-forward network, residual connections and LayerNorm | `FeedFoward`, `Block` |
| `nn.ModuleList` vs `nn.Sequential`, and when to use which | `MultiHeadAttention`, `GPTLanguageModel` (footnote ⑤) |
| What an embedding really is and how it gets trained | `token_embedding_table` (footnote ⑥) |
| Positional encoding: fixed vs learned | `position_embedding_table` (footnote ⑦) |
| How `block_size` limits how far the model can "remember" | Hyperparameters (footnote ⑧) |
| Cross-entropy loss: how a class index acts as a one-hot target | `GPTLanguageModel.forward` (footnote ⑨) |
| Why weights are initialised with std=0.02 | `_init_weights` |
| Autoregressive generation: crop context → take last step → softmax → sample → append | `GPTLanguageModel.generate` |
| The training loop: forward, zero gradients, backward, AdamW step | `main` |

The end of the file holds **9 footnotes**, each one unpacking a concept that people commonly get stuck on. They are best read alongside the videos.

## Project structure

```
.
├── transformer_from_scratch.py   # All the code: data, model, training, generation
└── Hong_Lou_Meng.txt             # Training corpus: full text of the novel (UTF-8)
```

## Quick start

**Requirements:** Python 3.9+

```bash
pip install torch
```

Put both files in the same folder (the script reads the corpus by relative path), then:

```bash
python transformer_from_scratch.py
```

It uses an NVIDIA GPU automatically if one is available, otherwise it falls back to the CPU.

**What you will see:**

1. A message that the corpus has been read, followed by the parameter count (about 13.85 M)
2. Train and validation loss printed every `eval_interval` steps
3. After training, a random 256-character passage from the validation set is used as context, and the script prints:
   - `context`: the prompt given to the model
   - `generate`: 500 characters written by the model
   - `Real next content`: the 500 characters that actually follow in the book

That last block is deliberate: seeing the model's continuation next to the real text shows you at a glance what it has learned and what it hasn't.

> 💡 **Setting expectations:** this is a 13.85 M-parameter, character-level model trained for only 1,000 steps by default. It picks up the novel's **style, character names, dialogue format and common phrasing**, but do not expect a coherent plot. Raise `max_iters` (the original default noted in the code comment is 5,000) and the output improves noticeably.

## Hyperparameters (top of the file)

| Parameter | Default | Meaning |
|---|---|---|
| `batch_size` | 64 | Sequences processed in parallel |
| `block_size` | 256 | Context window: how many characters the model sees at once |
| `max_iters` | 1000 | Training steps (a demo value; original default 5000) |
| `eval_interval` | 500 | Evaluate every this many steps |
| `eval_iters` | 200 | Batches averaged per evaluation |
| `learning_rate` | 3e-4 | AdamW learning rate |
| `n_embd` | 384 | Embedding dimension |
| `n_head` | 6 | Attention heads per layer (64 dimensions each) |
| `n_layer` | 6 | Number of Transformer blocks |
| `dropout` | 0.2 | Fraction randomly dropped in training to curb overfitting |

## Design notes (expanded in the videos)

- **Character-level tokenization:** zero dependencies, zero preprocessing. The cost is a 4,046-symbol vocabulary, so the embedding and output layers together account for about a fifth of all parameters.
- **Pre-LayerNorm + residual connections:** LayerNorm is applied *before* attention and the feed-forward network, which makes training more stable.
- **Causal mask stored with `register_buffer`:** the lower-triangular matrix is part of the model (it follows `.to(device)`) but is not a trainable parameter.
- **Each attention head is its own `Head` module:** chosen so the Q/K/V computation is easy to read rather than fast. (See the exercises for the faster version.)
- **The validation set is the last 10% of the book:** split by position instead of shuffled, so validation text is genuinely unseen later content, a stricter test of generalisation.
- **Evaluation is kept separate from training:** the model switches to `eval` mode with gradients off, then back to `train` mode, so dropout behaves correctly.
- **Generation keeps only the last `block_size` tokens:** the position-embedding table has just `block_size` rows, so longer contexts would have no position vectors.

## Known limitations & exercises

This is a deliberately minimal teaching implementation. The gaps below are good practice problems:

1. **Add temperature and top-k sampling** to control how random the generated text is
2. **Implement a KV cache:** at the moment every new character recomputes the whole context
3. **Fuse the heads into a single matrix multiplication,** replacing the loop over the `ModuleList`, and compare speed
4. **Swap in `F.scaled_dot_product_attention`** (FlashAttention) for the hand-written attention and check the results match
5. **Replace ReLU with GELU,** or learned positions with sinusoidal ones, and compare the loss
6. **Add a learning-rate schedule and gradient clipping** to make long runs more stable
7. **Save / load model weights** so training can resume
8. **Switch to BPE tokenization** and compare character-level against subword-level at equal parameter count
9. **Try another book:** change `file_name` to any UTF-8 text file and the vocabulary adapts automatically

## FAQ

**Can I run it without a GPU?**
Yes, it falls back to the CPU automatically, just more slowly. For a quick taste, reduce `max_iters`, `n_layer` or `block_size`.

**Why does the generated text look like the novel but not make sense?**
The model predicts "the most likely next character" one step at a time. With few parameters, few training steps and no word-level prior, it learns local style much more easily than long-range logic. More training steps and a bigger model are the most direct fixes.

**What does it mean when the train/validation loss gap widens?**
Usually overfitting: the model has begun to memorise the training text. Try more dropout, a smaller model, or more data.

**Can I train on English or another language?**
Yes. The script reads any UTF-8 text and builds the vocabulary from the corpus.

## Acknowledgements & references

- Vaswani et al., *Attention Is All You Need* (2017)
- Andrej Karpathy's public lecture *Let's build GPT: from scratch, in code, spelled out* and the nanoGPT project. This teaching version follows its well-known Head → MultiHead → Block → GPT progression, and builds on it with a Chinese corpus, line-by-line Chinese comments, 9 footnotes, and a three-way "context / model continuation / real text" demo output.

## About the author & getting in touch

The course material was put together and implemented by me, covering data handling, model architecture, training and generation, all written by hand. If you have questions, spot a bug, or want to talk about LLMs, feel free to reach out:

- 📧 Email: `[your email]`
- 💼 LinkedIn: `[your LinkedIn]`
- 🐙 GitHub: `[your GitHub profile]`
- 🎮 Companion project: [AlphaZero from Scratch](`[AlphaZero repo link]`): building AlphaZero by hand (Go, MCTS, self-play)

---

<sub>Educational project. Built with Python and PyTorch. · 教学项目，使用 Python 和 PyTorch 构建。</sub>
