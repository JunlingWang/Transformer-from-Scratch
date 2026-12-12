import torch
import torch.nn as nn
from torch.nn import functional as F
import random
import textwrap


# hyperparameters 超级参数
# hyperparameters 超参数（模型和训练的各项设置）
batch_size = 64 # how many independent sequences will we process in parallel? 每次并行处理多少条独立的序列？
block_size = 256 # what is the maximum context length for predictions? 脚注⑧ / 做预测时最大的上下文长度是多少？见脚注⑧
max_iters = 1000 # 训练循环次数（默认5000）/ Number of training iterations (the default is 5000)
eval_interval = 500 # evaluate interval,训练多少个batch评估一下模型的效果，通过计算loss函数的方式 / Evaluate interval: evaluate the model every this many training batches, by computing the loss
learning_rate = 3e-4 # 学习率 / Learning rate
device = 'cuda' if torch.cuda.is_available() else 'cpu' # 有GPU用GPU，否则用CPU / Use the GPU if available, otherwise the CPU
eval_iters = 200 # evaluate iters,评估效果的过程中（纯推理），抽样多少个测试数据用来计算loss函数 / Evaluate iters: how many batches to sample when computing the loss during evaluation (inference only)
n_embd = 384 # embedding向量的维数 / Dimension of the embedding vectors
n_head = 6 # 多头注意力block里有几个头 / Number of heads in the multi-head attention block
n_layer = 6 # 有几个block（层）/ Number of blocks (layers)
dropout = 0.2 # 训练中，随机20%的节点会设置为0,以减少过拟合增强模型的通用性 / During training, 20% of the nodes are randomly set to 0 to reduce overfitting and improve generalisation
wrap_width = 50 # 打印生成文本时每行的字符数 / Characters per line when printing generated text
# ------------

torch.manual_seed(1337) # 随机种子 / Random seed (for reproducibility)
file_name = "Hong_Lou_Meng.txt" # 训练语料文件名 / File name of the training corpus

# ----数据预处理---------------
# ----Data preprocessing / 数据预处理---------------
# wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
with open(file_name, 'r', encoding='utf-8') as f:
    text = f.read()
    
# here are all the unique characters that occur in this text
# 这里是文本中出现的所有不重复字符
chars = sorted(list(set(text))) # set()创建一个无序无重复的集合，然后转化为一个list，再按字母表排序 / set() creates an unordered collection without duplicates, which is turned into a list and sorted
vocab_size = len(chars) # 一共有多少个字母 / How many distinct characters there are in total (the vocabulary size)

# create a mapping from characters to integers
# 建立字符与整数之间的映射
stoi = { ch:i for i,ch in enumerate(chars) } # 字符到序号（symbol to index）的对应字典 / Dictionary mapping a character to its index (symbol to index)
itos = { i:ch for i,ch in enumerate(chars) } # 序号到字符（index to symbol）的对应字典 / Dictionary mapping an index to its character (index to symbol)
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers / 编码器：输入字符串，输出整数列表
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string / 解码器：输入整数列表，输出字符串

# Train and test splits
# 划分训练集与验证集
data = torch.tensor(encode(text), dtype=torch.long) # 用整数（index）代表每一个字符 / Represent every character by an integer (its index)
n = int(0.9*len(data)) # first 90% will be train, rest val / 前90%作训练集，其余作验证集
train_data = data[:n]
val_data = data[n:]

print(f"File {file_name} has been read and processed.")


#-----定义函数与模型------------
#-----Define functions and the model / 定义函数与模型------------

# data loading
# 数据加载
def get_batch(split):
    # generate a small batch of data of inputs x and targets y
    # 生成一小批数据：输入x和目标y
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,)) # 随机确定每个batch item的起始点 / Randomly pick the starting point of each item in the batch
    x = torch.stack([data[i:i+block_size] for i in ix]) # 读取输入序列并叠起来组成batch / Read the input sequences and stack them into a batch
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # 比x往后移一位并叠起来 / Same as x but shifted one position later, stacked the same way
    x, y = x.to(device), y.to(device)
    return x, y # x，y 存储的数据都是整数，是每个字符的序号（index）/ x and y hold integers, the index of each character

@torch.no_grad() # 不做梯度计算的decorator,作用域为整个函数 / A decorator that disables gradient computation for the whole function
def estimate_loss(model):
    out = {}
    model.eval() # 把模型转化为evaluate模式（默认模式是train）/ Switch the model to evaluate mode (the default mode is train)
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters) # 建立一个初始值为0的容器，用于储存loss值 / Create a container initialised to 0 for storing the loss values
        for k in range(eval_iters):
            X, Y = get_batch(split) # split是一个字符串，用来控制get_batch()函数的行为 / split is a string that controls the behaviour of get_batch()
            logits, loss = model(X, Y) # model的输入值一个是index（以每个字符的序号表示的序列），一个是target / The model takes two inputs: the indices (a sequence of character indices) and the targets
            losses[k] = loss.item()
        out[split] = losses.mean() # out是含有两个元素的字典，一个是train，一个是val，每个元素对应一个loss的平均值 / out is a dictionary with two entries, train and val, each holding an average loss
    model.train() # 再转化为训练模式（如果之前没有转为evaluate模式，则不需要这一步，因为模型建立后默认为训练模式）/ Switch back to train mode (not needed if we had never switched to evaluate mode, since a new model defaults to train mode)
    return out

# 单个自注意力头
# A single self-attention head
class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False) # 输入为n_embd维，输出为head_size维 / Input has n_embd dimensions, output has head_size dimensions
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # 建立下三角mask矩阵，此处定义了self.tril / Build the lower-triangular mask matrix; this defines self.tril
        # register_buffer的作用是使这个矩阵成为模型的一部分（而不仅仅是一个变量），移动到显卡的时候也能随着移动
        # 而且register_buffer是不可训练的，它只是一个常量，在训练中不被优化
        # 此处的register_buffer定义了self.tril作为模型的一个不可训练的结构
        # register_buffer makes this matrix part of the model (not just a variable), so it moves along when the model is moved to the GPU
        # Also, a buffer is not trainable: it is just a constant and is not optimised during training
        # Here register_buffer defines self.tril as a non-trainable structure of the model
        
        self.dropout = nn.Dropout(dropout) # # 训练中，一部分随机节点会设置为0,以减少过拟合增强模型的通用性 / During training, some random nodes are set to 0 to reduce overfitting and improve generalisation

    def forward(self, x):
        # input of size (batch, time-step, channels)
        # output of size (batch, time-step, head size)
        # 输入形状：(batch, 时间步, 通道)
        # 输出形状：(batch, 时间步, head size)
        B,T,C = x.shape # B,T,C 分别代表Batch size, Time steps (sequence length), Channels (or embedding size) / B, T, C stand for Batch size, Time steps (sequence length) and Channels (or embedding size)
        k = self.key(x)   # (B,T,hs) 此处的x是embedding向量格式，脚注① / Here x is in embedding-vector format, see footnote ①
        q = self.query(x) # (B,T,hs)
        # compute attention scores ("affinities")
        # 计算注意力分数（token之间的“亲和度”）
        wei = q @ k.transpose(-2,-1) * k.shape[-1]**-0.5 # (B, T, hs) @ (B, hs, T) -> (B, T, T) 脚注② / See footnote ②
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T) 把未来位置填成负无穷，防止偷看未来 / Fill future positions with -inf so the model cannot peek at the future
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei) # 可调用对象（因为类里面有一个forward()方法）/ A callable object (because the class has a forward() method)
        # perform the weighted aggregation of the values
        # 对value做加权聚合
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs) 脚注③ / See footnote ③
        return out # (B, T, hs)

# 多头注意力：多个注意力头并行计算
# Multi-head attention: several attention heads computed in parallel
class MultiHeadAttention(nn.Module):
    """ multiple heads of self-attention in parallel """

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) # 脚注⑤ / See footnote ⑤
        self.proj = nn.Linear(head_size * num_heads, n_embd) # 把连接起来的“多头”运算结果再投射回词嵌入空间 / Project the concatenated multi-head result back into the embedding space
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # head把n_embd维数据转化成n_head个head_size维，然后再连接成n_embd维（n_embd = n_head X head_size）
        # Each head turns the n_embd-dimensional data into head_size dimensions; the n_head results are then concatenated back into n_embd dimensions (n_embd = n_head x head_size)
        out = torch.cat([h(x) for h in self.heads], dim=-1) 
        out = self.dropout(self.proj(out))
        return out # (B, T, n_embd)

# 前馈网络：先线性变换，再非线性激活
# Feed-forward network: a linear layer followed by a non-linearity
class FeedFoward(nn.Module):
    """ a simple linear layer followed by a non-linearity """

    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x) # (B, T, n_embd)

# Transformer块：先“交流”（注意力），再“计算”（前馈）
# Transformer block: "communication" (attention) followed by "computation" (feed-forward)
class Block(nn.Module): 
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        # n_embd: embedding dimension, n_head: the number of heads we'd like
        # n_embd：词嵌入维度，n_head：我们想要的头的数量
        super().__init__()
        head_size = n_embd // n_head # 把词嵌入向量线性变换为多个head，平行处理注意力 脚注④ / Linearly transform the embedding vector into several heads that process attention in parallel, see footnote ④
        self.sa = MultiHeadAttention(n_head, head_size) # sa = self attention / sa = 自注意力
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x)) # 此处的x为embedding向量格式（残差连接）/ Here x is in embedding-vector format (residual connection)
        x = x + self.ffwd(self.ln2(x))
        return x # (B, T, n_embd)

# GPT语言模型（decoder-only Transformer）
# GPT language model (a decoder-only Transformer)
class GPTLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        # each token directly reads off the logits for the next token from a lookup table
        # 每个token直接从查找表中读出下一个token的logits
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # 脚注⑥ / See footnote ⑥
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # Positional embedding 脚注⑦ / Positional embedding, see footnote ⑦
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)]) # 脚注⑤ / See footnote ⑤
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm / 最后一层的层归一化
        self.lm_head = nn.Linear(n_embd, vocab_size) # 把embedding向量映射回词表大小，得到每个字符的分数 / Maps the embedding vector back to the vocabulary size, giving a score for every character

        # better init, not covered in the original GPT video, but important, will cover in followup video
        # 更好的初始化方式：原版GPT视频里没有讲，但很重要，会在后续视频中讲解
        self.apply(self._init_weights)

    # 权重初始化：线性层和Embedding层都用均值0、标准差0.02的正态分布
    # Weight initialisation: Linear and Embedding layers use a normal distribution with mean 0 and std 0.02
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None): # 此处的idx为token（词典里的序号）格式 / Here idx is in token format (indices into the vocabulary)
        B, T = idx.shape # T = block_size, 在get_batch()函数里，每条序列的长度就是由block_size定的 / T = block_size; in get_batch() the length of each sequence is set by block_size

        # idx and targets are both (B,T) tensor of integers
        # idx和targets都是形状为(B,T)的整数张量
        tok_emb = self.token_embedding_table(idx) # (B,T,C) 时序长度还是block_size (T), token用n_embd (C)维向量表示 / The sequence length is still block_size (T), and each token is represented by an n_embd (C)-dimensional vector
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)
        x = tok_emb + pos_emb # (B,T,C) 词嵌入加位置编码 / Token embedding plus positional embedding
        x = self.blocks(x) # (B,T,C) # 几个block顺序处理，每个里面都包含“多头”注意力 / The blocks process x in sequence, and each one contains multi-head attention
        x = self.ln_f(x) # (B,T,C)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C) # 摊平，flatten / Flatten
            targets = targets.view(B*T) # targets也摊平 / Flatten targets as well
            loss = F.cross_entropy(logits, targets) # logits 和 targets的shape不一样，脚注⑨ / logits and targets have different shapes, see footnote ⑨

        return logits, loss

    # 生成文本
    # Generate text
    def generate(self, token_sequ, max_new_tokens):
        # token_sequ is (B, T) array of indices in the current context
        # token_sequ 是当前上下文中的索引数组，形状为(B, T)
        for _ in range(max_new_tokens):
            # crop token_sequ to the last block_size tokens（不能长于block_size）
            # 把token_sequ裁剪为最后block_size个token（不能长于block_size）
            tokens_input = token_sequ[:, -block_size:] # 逗号隔开各个维度 / Commas separate the dimensions
            # get the predictions
            # 获取预测结果
            logits, loss = self.forward(tokens_input) # logits, (B,T,vocab_size)
            # focus only on the last time step 只取最后一个时间步骤
            # focus only on the last time step / 只关注最后一个时间步
            logits = logits[:, -1, :] # becomes (B, vocab_size) / 变成 (B, vocab_size)
            # apply softmax to get probabilities
            # 用softmax得到概率
            probs = F.softmax(logits, dim=-1) # (B, vocab_size)
            # sample from the distribution
            # 按照这个概率分布抽样
            token_next = torch.multinomial(probs, num_samples=1) # (B, 1) 以分布值为概率随机选择 / Randomly choose, using the distribution values as probabilities
            # append sampled index to the running sequence
            # 把抽到的索引接到当前序列后面
            token_sequ = torch.cat((token_sequ, token_next), dim=1) # (B, T+1)
        new_tokens = token_sequ[:, -max_new_tokens:] # 逗号隔开各个维度 / Commas separate the dimensions
        return new_tokens
    
#---main()函数--------------------------
#---main() function / main()函数--------------------------
    
def main():
    print(f"训练内容：{file_name}")       
    model = GPTLanguageModel() # 实例化一个模型 / Instantiate a model
    model = model.to(device) # 移到GPU， m 和 model 可以混用 / Move it to the GPU; m and model can be used interchangeably
    # print the number of parameters in the model
    # 打印模型的参数数量
    print(sum(p.numel() for p in model.parameters())/1e6, 'M parameters')

    # create a PyTorch optimizer 设定优化器
    # create a PyTorch optimizer / 创建PyTorch优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 训练循环
    # Training loop
    for iter in range(max_iters):

        # every once in a while evaluate the loss on train and val sets
        # 每隔一段时间，在训练集和验证集上评估loss
        if iter % eval_interval == 0 or iter == max_iters - 1:
            losses = estimate_loss(model)
            print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        # sample a batch of data， 根据随机起始点在训练数据中提取一个batch
        # sample a batch of data: take a batch from the training data at random starting points
        xb, yb = get_batch('train') # xb， yb 中的数据时序长度都是block_size，每个token都用一个整数表示 / In both xb and yb the sequence length is block_size, and each token is represented by an integer

        # evaluate the loss
        # 计算loss
        logits, loss = model(xb, yb) # 前馈 / Forward pass
        optimizer.zero_grad(set_to_none=True) # 梯度重置 / Reset the gradients
        loss.backward() # 计算损失函数 / Backpropagate the loss to compute gradients (反向传播，计算梯度)
        optimizer.step() # 优化一步 / Take one optimisation step
        
    print ("Training complete 训练结束，下面开始生成内容：")
    # generate from the model
    # 用模型生成文本
    max_new_tokens = 500
    start_idx = random.randint(0, len(val_data)-block_size) # val_data 是一维tensor / val_data is a 1-D tensor
    
    context = torch.zeros((1, block_size), dtype=torch.long, device=device) #(B, T) T = block_size
    real_next_tokens = torch.zeros((1, max_new_tokens), dtype=torch.long, device=device)
    
    context[0, :] = val_data[start_idx: start_idx+block_size] # context的batch里有多条数据，这里只对第0条赋值，其余仍都是0 / The batch of context holds several rows; only row 0 is assigned here, and the rest stay 0
    context_str = decode(context[0].tolist()) # [0],只取把它吃里的第0条数据， 把context由二阶变为一阶张量 / [0] takes only row 0 of it, turning context from a rank-2 into a rank-1 tensor
    wrapped_context_str = textwrap.fill(context_str, width=wrap_width) # 按wrap_width自动换行，方便阅读 / Wrap lines at wrap_width for readability
    
    real_next_tokens[0, :] = val_data[start_idx+block_size: start_idx+block_size+max_new_tokens] # 截取、赋值 / Slice and assign: the real text that follows the context
    real_next_str = decode(real_next_tokens[0].tolist()) # [0] 把context由二阶变为一阶张量 / [0] turns the tensor from rank 2 into rank 1
    wrapped_real_next_str = textwrap.fill(real_next_str, width=wrap_width)

    generated_tokens = model.generate(context, max_new_tokens)
    generated_str = decode(generated_tokens[0].tolist())
    wrapped_generated_str = textwrap.fill(generated_str, width=wrap_width)

    print("context：")
    print(wrapped_context_str)
    print("generate:")
    print(wrapped_generated_str)
    print("Real next content:")
    print(wrapped_real_next_str)
    #open('more.txt', 'w').write(decode(model.generate(context, max_new_tokens=10000)[0].tolist()))

#------执行---------------
#------Run / 执行---------------
main()

#----------脚注-----------
#----------Footnotes / 脚注-----------
# ① Key的计算结果的形状是(B,T,hs)，也就是说，有BxT个token平行地进行计算，得出BxT个key，而这些计算
#    都是通过同一个key权重矩阵进行计算的， query 和value的情况也是一样
# ① The Key has shape (B,T,hs): B x T tokens are processed in parallel, producing B x T keys, and all
#    of these computations use the same key weight matrix. The same holds for query and value.
# ② @ 是矩阵乘法的意思（对于矩阵中每一对向量都相当于点乘），让key和query的值相乘，最后得出一个TxT矩阵，对于decoder来说，
#    这个矩阵还要逐项乘“下三角矩阵”，以免读取未来信息
# ② @ means matrix multiplication (for every pair of vectors in the matrices it amounts to a dot product). Multiplying key and query
#    yields a T x T matrix. For a decoder, this matrix is further multiplied element-wise by a "lower-triangular matrix"
#    so that no information from the future can be read.
# ③ 此处是注意力机制的精髓部分，wei方阵存储了token之间的注意力信息，v矩阵存储了每个token的内容信息。通过矩阵乘法，
#    这些内容信息根据不同token的注意力不同进行加权相加，为每个token“定制”属于它的输入信息。
# ③ This is the heart of the attention mechanism: the square matrix wei stores the attention between tokens, and the matrix v stores
#    the content of each token. Through matrix multiplication, this content is added up with different weights according to
#    each token's attention, "customising" the input information for every token.
# ④ 一个block含有一层（layer）“多头”注意力机制，模型有多个block前后相接，因此有多层“多头”注意力机制
#    在每一层注意力机制里面，词嵌入向量的维度（n_embd）会被转化为head_size维，分配到n_head个head里面，计算完成的结果
#    会被再次连接，形成一个新的n_embd维向量（n_embd = head_size x n_head）
# ④ One block contains one layer of "multi-head" attention, and the model chains several blocks one after another, so it has
#    several layers of multi-head attention. Inside each attention layer, the embedding dimension (n_embd) is converted to
#    head_size dimensions and distributed over n_head heads; the results are then concatenated again to form a new
#    n_embd-dimensional vector (n_embd = head_size x n_head).
# ⑤ nn.ModuleList与nn.Sequential的区别。ModuleList是一个容器，不自带Forward通路，可以手动定制比较复杂的Forward
#    通路（例如loop、循环网络RNN、平行计算等）；而Sequential自带一个序列式的Forward通路，优点是方便、不需要自己设置，
#    缺点是灵活性差，不能手动设置复杂的Forward结构。Multihead这个类是平行计算，所以用ModuleList，而一个block里面就是
#    简单的序列前馈，用Sequential更简便。
# ⑤ The difference between nn.ModuleList and nn.Sequential. ModuleList is just a container with no built-in forward path, so you can
#    hand-craft complex forward paths (loops, recurrent networks (RNN), parallel computation, and so on). Sequential comes with a
#    built-in sequential forward path, which is convenient and needs no setup, but is inflexible: you cannot build
#    a complex forward structure by hand. The MultiHeadAttention class computes in parallel, so it uses ModuleList, whereas
#    the layers inside a block are a simple sequential feed-forward, for which Sequential is more convenient.
# ⑥ Embedding是如何训练的。
#    Embedding很简单，就是一个随机生成的矩阵。矩阵输入的是一个one-hot向量（代表token的index）,例如，
#    如果一个词在词汇表中的位置是第5个，这个向量的第5个维度是1,其余都是0。矩阵输出的是embedding向量。
#    矩阵的形状是(vocab_size, n_embd)，每一行都是词的embedding。使用的时候，用这个词对应的one-hot向量（假设第n维不为零）
#    乘以这个矩阵，其结果就相当于检出第你行这个embedding向量。
#    实际使用中，nn.Embedding实质上就是一个检索表，但是它可以像函数一样被调用。输入index值（是整数不是向量），输出
#    相应的embedding向量。
#    这个embedding向量被输入进算法进行运算。然后（不管NLP算法是什么）反向传播算法会反馈回embedding向量每个维度应该怎么
#    调整的信息，embedding矩阵根据反馈进行调整即可完成embedding矩阵的训练。此处每个embedding向量的维度，在数学上就
#    相当于dembedding矩阵里的权重。
#    本模型中的embedding（不管是token编码还是位置编码）都是随机生成的，在训练中逐渐获得自己的特性。
# ⑥ How an embedding is trained.
#    An embedding is simple: it is just a randomly generated matrix. Its input is a one-hot vector (representing the token's index). For example,
#    if a word is the 5th entry in the vocabulary, the 5th dimension of the vector is 1 and all the others are 0. Its output is the embedding vector.
#    The matrix has shape (vocab_size, n_embd), and each row is the embedding of one word. In use, multiplying the word's one-hot vector
#    (suppose its n-th dimension is non-zero) by this matrix is equivalent to looking up the n-th row, i.e. that word's embedding vector.
#    In practice, nn.Embedding is essentially a lookup table, but it can be called like a function: you pass in an index (an integer, not a vector)
#    and get back the corresponding embedding vector.
#    This embedding vector is fed into the algorithm for computation. Then (whatever the NLP algorithm is) backpropagation sends back the information
#    on how each dimension of the embedding vector should be adjusted, and the embedding matrix is trained simply by adjusting itself according to this feedback.
#    Mathematically, each dimension of an embedding vector is simply a weight in the embedding matrix.
#    In this model, the embeddings (both token and positional) are generated randomly and gradually acquire their own character during training.
# ⑦ Positional embedding（位置编码）这里采用的是随机生成+训练的方式。Positional embedding有两种方式，一种是固定式，
#    一般通过不同频率的正弦曲线来表示位置。低频信号可以避免重复混淆，高频信号用来保证分辨率。
#    第二种是训练出来的。起始值是随机生成
#    的，然后训练过程中，包括前馈过程中，相同位置的编码总是同一个，这样这个embedding就被训练得越来越与位置相关。虽然
#    这个方法看起来有很多问题（位置编码把token的编码偏移到另一个token怎么办、位置编码会不会收敛为相同的值、位置编码会
#    不会发散以至于完全扰乱token的编码、如何保证token编码处于主导位置而位置编码只是轻微便宜量、模型如何从这个轻微偏移
#    里解码出位置信息），但是在实践中是可行的。
# ⑦ Here positional embedding is done by random initialisation + training. There are two kinds of positional embedding. One is fixed,
#    which generally represents position with sine curves of different frequencies: low-frequency signals avoid repetition and confusion,
#    and high-frequency signals provide resolution.
#    The second kind is learned. The starting values are generated randomly,
#    and during training, including the forward pass, the encoding for the same position is always the same one, so the embedding is trained to become more and more
#    position-related. Although this method seems to have many problems (what if the positional embedding shifts one token's encoding onto another token,
#    could the positional embeddings converge to the same value, could they diverge and completely disturb the token encoding, how do we ensure the token
#    encoding stays dominant and the positional embedding is only a slight offset, and how does the model decode position information from this slight
#    offset), it works in practice.
# ⑧ block size，模型一次能处理的信息。如果一个文本的长度超过了block size，那么文章开头和末尾内容如果其间距超过了
#    block size，模型是没有能力建立两者之间的联系的。所以一个模型能处理多长的文档，很大程度上取决于block size的
#    长度
# ⑧ block size is how much information the model can process at one time. If a text is longer than the block size, then for content at the
#    beginning and at the end that are farther apart than the block size, the model has no ability to relate the two. So how long a document a model
#    can handle depends largely on the length of the block size.
# ⑨ 当logits形如[0.1, 0.3, 0.6], targets形如 2 的时候，也是可以计算cross entropy的，Torch会自动把 2 当作[0, 0, 1]来用
#    最后计算结果为-log(0.6)
# ⑨ When logits look like [0.1, 0.3, 0.6] and the target is 2, cross entropy can still be computed: Torch automatically treats 2 as [0, 0, 1],
#    and the final result is -log(0.6).


