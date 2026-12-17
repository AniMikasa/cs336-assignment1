# STATEMENT
所有代码的实现均已通过`tests/`下的检测程序以及实验进行了正确性检查。代码的基本实现按照 cs336 的要求完全没有使用生成式人工智能，但整个作业一的完成并非是 AI-free 的，在代码的注释、调试以及报告的完成过程中与AI实现了有效的协作以提高效率，详见[AGENTS.md](AGENTS.md)。

最终版代码的 [Github 仓库链接](http://github.com/AniMikasa/cs336-assignment1)，commit id 为`3a11f6569ec4a99d27cd5811be6242e8d2c828a6`

# 0. 探索性任务
在 [BPE 分词器训练](cs336_basics/tokenizer/trainer.py) 中，使用多种数据结构（懒惰删除最大堆，倒排索引等），并设计了增量更新方法对分词器训练进行了加速。

使用 [BF16 混合精度](scripts/train_lm.py#L64) 加速训练，在 B200 上将训练吞吐量提升至 FP32 的 2.32 倍，峰值显存占用降低了 27.1%。

使用 [SwanLab](scripts/train_lm.py#L136) 实时监控训练损失、验证损失、学习率和吞吐量。

使用 [Modal](scripts/sweep_utils.py) 并行开展超参数搜索和消融实验。

研究了在 LLM 基础上加上 Harness 使其成为 Agent 的方法，并在课堂上汇报。

# 1. 理解 Unicode（unicode1，1 分）

## 题目

(a) `chr(0)` 返回哪个 Unicode 字符？用一句话回答。

(b) 该字符的字符串表示（`__repr__()`）与打印出来的结果有何不同？用一句话回答。

(c) 这个字符出现在文本中会怎样？可以在 Python 解释器中尝试以下操作，看看结果是否符合预期。用一句话回答。

```python
>>> chr(0)
>>> print(chr(0))
>>> "this is a test" + chr(0) + "string"
>>> print("this is a test" + chr(0) + "string")
```

## 解答

(a) 返回空字符（NUL），写作 `'\x00'`。

(b) `repr(chr(0))` 返回包含转义序列的字符串 `"'\\x00'"`，而 `print(chr(0))` 输出实际的空字符，在终端中通常不可见。

(c) 空字符 `\x00` 会保留在 Python 字符串中，既不会终止也不会截断字符串，打印时通常看不到它。

# 2. Unicode 编码（unicode2，3 分）

## 题目

(a) 为什么训练分词器时更倾向于使用 UTF-8 编码的字节，而不选 UTF-16 或 UTF-32？可以比较不同输入字符串在这些编码下的输出。用一至两句话回答。

(b) 下面的函数试图将 UTF-8 字节串解码为 Unicode 字符串，但实现有误。它错在哪里？给出一个会导致错误结果的输入字节串，并用一句话解释原因。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])

>>> decode_utf8_bytes_to_str_wrong("hello".encode("utf-8"))
'hello'
```

(c) 给出一个无法解码为任何 Unicode 字符或字符序列的双字节序列，并用一句话解释原因。

## 解答

(a) 对于以 ASCII 字符为主的文本（如英文），UTF-8 更节省空间，使用固定的 256 个单字节词元作为初始词表就可以表示所有 Unicode 字符。UTF-8 还向后兼容 ASCII，无须为本可用更少字节表示的字符固定分配四个字节。

(b) `bytestring = "é".encode("utf-8")`，即 `b'\xc3\xa9'`。字符 `é` 的 UTF-8 编码由两个字节组成，函数却逐字节解码，拆散了多字节序列，因此抛出 `UnicodeDecodeError`。

(c) `b'\xC3\x28'`。起始字节 `0xC3` 后必须跟一个续字节，而 `0x28` 不是合法的续字节，因此会抛出 `UnicodeDecodeError`。

# 3. 训练 BPE 分词器（train_bpe，15 分）

## 题目

编写一个函数，给定输入文本文件的路径，训练字节级 BPE 分词器。函数至少应接受以下参数。

- `input_path: str` 为包含 BPE 训练数据的文本文件路径。
- `vocab_size: int` 为正整数，规定最终词表大小的上限，包括初始字节词表、合并生成的词元和所有特殊词元。
- `special_tokens: list[str]` 为要加入词表的字符串列表。训练时将它们视为不可跨越的边界，合并不能跨过这些字符串，统计合并频次时也不计入它们。

返回训练得到的词表和合并列表。

- `vocab: dict[int, bytes]` 将词元 ID 映射到词元的字节串。
- `merges: list[tuple[bytes, bytes]]` 按创建顺序记录合并操作。每个二元组 `(<token1>, <token2>)` 表示这两个字节串被合并。

实现 `adapters.run_train_bpe`，运行 `uv run pytest tests/test_train_bpe.py`，通过所有测试。

可选优化可能耗时较多。可以用 C++（cppyy 或 nanobind）或 Rust（PyO3）实现训练的关键部分。注意区分需要复制数据的操作和直接读取 Python 内存的操作。请提供构建说明，或确保仅凭 `pyproject.toml` 即可构建。多数正则引擎对 GPT-2 正则表达式支持不佳，即便支持也往往太慢。课程组验证过 Oniguruma 速度尚可且支持负向前瞻，Python 的 `regex` 包甚至可能更快。

## 解答

见 [训练实现](cs336_basics/tokenizer/trainer.py) 和 [预分词实现](cs336_basics/tokenizer/pretokenization.py)。

# 4. 在 TinyStories 上训练 BPE（train_bpe_tinystories，2 分）

## 题目

(a) 在 TinyStories 上训练字节级 BPE 分词器，词表上限为 10,000，务必将特殊词元 `<|endoftext|>` 加入词表。将词表和合并列表序列化到磁盘以供检查。训练用了多少时间和内存？词表中最长的词元是什么？它合理吗？用一至两句话回答。

资源限制为不使用 GPU、耗时不超过 30 分钟、内存不超过 30 GB。

提示：预分词时使用多进程并利用以下两点，有望将训练时间缩短到 2 分钟以内。数据文件用 `<|endoftext|>` 分隔文档，且在应用 BPE 合并之前会对该词元做特殊处理。

(b) 对代码进行性能分析。分词器训练的哪个环节最耗时？用一至两句话回答。

## 解答

(a) 最长的词元是 `" accomplishment"`（含前导空格，共 15 字节）。合理，因为预分词规则允许把空格和后面的英文单词分在一起，BPE 可以将反复出现的这一组合合并为一个词元。

(b) 在 Modal 上使用 10 个 CPU 工作进程并行预分词，训练总耗时为 55.81 秒，主进程和所有工作进程的合计内存采样峰值（PSS）为 1.28 GiB。[分阶段计时结果](artifacts/bpe/tinystories/metrics.json)显示，最耗时的是并行预分词及词频汇总，共用时 45.40 秒，约占训练总耗时的 81.35%。相比之下，查找分块边界和执行 BPE 合并分别耗时 5.04 秒和 4.71 秒。

# 5. 在 OpenWebText 上训练 BPE（train_bpe_expts_owt，2 分）

## 题目

(a) 在 OpenWebText 上训练字节级 BPE 分词器，词表上限为 32,000。将词表和合并列表序列化到磁盘以供检查。词表中最长的词元是什么？它合理吗？用一至两句话回答。

资源限制为不使用 GPU、耗时不超过 12 小时、内存不超过 100 GB。

(b) 比较在 TinyStories 和 OpenWebText 上训练得到的分词器，用一至两句话说明异同。

## 解答

(a) OpenWebText 词表中最长的词元是 `ÃÂ` 连续重复 16 次组成的字符串，共 64 字节。它看起来像网页中的编码乱码，但 BPE 按相邻词元对的出现频率进行合并，因此即使这样的重复序列没有明显语义，也可能被合并成一个词元。

(b) 两个分词器都采用字节级 BPE，并将 `<|endoftext|>` 作为特殊词元。[TinyStories](artifacts/bpe/tinystories/metrics.json) 的词表有 10,000 个词元，最长的是带前导空格的英文单词 `" accomplishment"`，而 [OpenWebText](artifacts/bpe/owt/metrics.json) 的词表有 32,000 个词元，连上述疑似乱码的重复序列也被收录，体现了网页语料中的文本噪声。

**补充：训练时间开销对比**

TinyStories 训练耗时 55.81 秒，OpenWebText 训练耗时 885.95 秒（约 14 分 46 秒）。具体的对比如下：
| 阶段 | TinyStories（10 个 Worker） | OpenWebText（50 个 Worker） |
| --- | ---: | ---: |
| 并行预分词及词频汇总 | 45.40 秒（81.35%） | 85.48 秒（9.65%） |
| BPE 合并 | 4.71 秒（8.44%） | 716.47 秒（80.87%） |

从表中可以发现，对于比较长的文本，无法并行的 Merge 阶段会成为主要的时间开销。

# 6. 实现分词器（tokenizer，15 分）

## 题目

实现 `Tokenizer` 类，根据词表和合并列表将文本编码为整数 ID，并将 ID 解码为文本。支持用户提供的特殊词元，若词表中尚不存在，则追加到词表中。建议采用以下接口。

- `__init__(self, vocab, merges, special_tokens=None)` 根据 `vocab: dict[int, bytes]`、`merges: list[tuple[bytes, bytes]]` 和可选的 `special_tokens: list[str] | None = None` 构造分词器。
- 类方法 `from_files(cls, vocab_filepath, merges_filepath, special_tokens=None)` 从 `vocab_filepath: str` 和 `merges_filepath: str` 读取与 BPE 训练输出格式相同的序列化文件，结合可选的 `special_tokens: list[str] | None = None` 构造并返回 `Tokenizer`。
- `encode(self, text: str) -> list[int]` 将文本编码为词元 ID 序列。
- `encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]` 接受字符串可迭代对象（如 Python 文件句柄），返回按需逐个产生词元 ID 的生成器，以便节省内存，处理无法一次载入的大文件。
- `decode(self, ids: list[int]) -> str` 将词元 ID 序列解码为文本。

实现 `adapters.get_tokenizer`，运行 `uv run pytest tests/test_tokenizer.py`，通过全部测试。

## 解答

见 [分词器实现](cs336_basics/tokenizer/tokenizer.py#L10) 。

# 7. 分词器实验（tokenizer_experiments，4 分）

## 题目

每小题用一至两句话回答。

(a) 从 TinyStories 和 OpenWebText 各抽取 10 篇文档，分别用此前训练的对应分词器（词表大小分别为 10K 和 32K）编码为整数 ID。两个分词器各自的压缩率（字节数/词元数）是多少？

(b) 用 TinyStories 分词器处理 OpenWebText 样本会怎样？比较压缩率或定性描述观察结果，也可以两者都做。

(c) 估算分词器的吞吐量（如字节/秒）。对数据集 Pile 的 825 GB 文本分词需要多久？

(d) 用各自的分词器将 TinyStories 和 OpenWebText 的训练集与开发集编码为整数词元 ID 序列，供后续训练语言模型使用。建议将 ID 序列化为 `uint16` 类型的 NumPy 数组。为什么 `uint16` 合适？

## 解答

(a) 从两个验证集各随机抽取 10 篇文档，排除文档分隔符后，用 UTF-8 总字节数除以总词元数计算压缩率。TinyStories 和 OpenWebText 分词器在各自样本上的压缩率分别为 4.065 和 4.582 字节/词元。

(b) 用 TinyStories 分词器编码 OpenWebText 样本时，词元数从 13,828 增至 19,206（增加 38.9%），反过来用 OpenWebText 分词器编码 TinyStories 样本时，词元数从 1,753 增至 1,824（增加 4.1%）。这种差异可能与 OpenWebText 的训练语料更多样、词表更大有关，本次实验无法区分这两个因素各自的影响。

**交叉压缩率（字节/词元）**

| 验证集样本 | TinyStories 分词器（10K） | OpenWebText 分词器（32K） |
| --- | ---: | ---: |
| TinyStories | **4.065** | 3.907 |
| OpenWebText | 3.299 | **4.582** |

(c) 用单进程分别编码各自验证集中约 10 MiB 的文本，预热一次后取三次编码耗时的中位数，测得 TinyStories 和 OpenWebText 分词器的吞吐量分别为 610,513 和 502,889 字节/秒。假设在 Pile 上保持相同吞吐量，处理 825 GB 文本分别约需 375.4 小时（15.6 天）和 455.7 小时（19.0 天）。

(d) TinyStories 和 OpenWebText 的词元 ID 分别为 0～9,999 和 0～31,999，均在 `uint16` 的取值范围（0～65,535）内，可以无损存储。每个 ID 只占 2 字节，相比 `int64` 可节省 75% 的存储空间，训练时只需将当前批次转换为嵌入层所需的整数索引类型。


# 8. 实现线性层（linear，1 分）

## 题目

实现继承 `torch.nn.Module` 的 `Linear` 类，执行线性变换。接口仿照 `nn.Linear`，但不接受偏置参数，也不存储偏置。

- `__init__(self, in_features, out_features, device=None, dtype=None)` 中，`in_features: int` 和 `out_features: int` 分别为输入和输出的最后一维大小，`device: torch.device | None` 和 `dtype: torch.dtype | None` 指定参数的设备和数据类型。
- `forward(self, x: torch.Tensor) -> torch.Tensor` 对输入执行线性变换。

调用父类构造函数，用 `nn.Parameter` 存储权重 $W$ 本身，形状为 `(out_features, in_features)`，不要存储 $W^\top$。不得使用 `nn.Linear` 或 `nn.functional.linear`。用 `torch.nn.init.trunc_normal_` 初始化，均值为 0，方差为 $2/(d_{in}+d_{out})$，截断区间为 $[-3\sigma,3\sigma]$。

实现 `adapters.run_linear`，在适配器中加载给定权重（可用 `Module.load_state_dict`），运行 `uv run pytest -k test_linear`。

## 解答
见 [Linear 实现](cs336_basics/transformer/layers.py)。


# 9. 实现嵌入层（embedding，1 分）

## 题目

实现继承 `torch.nn.Module` 的 `Embedding` 类，按 ID 查找嵌入向量。接口仿照 `nn.Embedding`。

- `__init__(self, num_embeddings, embedding_dim, device=None, dtype=None)` 中，`num_embeddings: int` 为词表大小，`embedding_dim: int` 为向量维度 `d_model`，`device: torch.device | None` 和 `dtype: torch.dtype | None` 指定参数的设备和数据类型。
- `forward(self, token_ids: torch.Tensor) -> torch.Tensor` 查找给定词元 ID 对应的嵌入向量。

调用父类构造函数，将嵌入矩阵初始化为 `nn.Parameter`，最后一维为 `d_model`。不得使用 `nn.Embedding` 或 `nn.functional.embedding`。用 `torch.nn.init.trunc_normal_` 初始化，均值为 0，方差为 1，截断区间为 $[-3,3]$。

实现 `adapters.run_embedding`，运行并通过 `uv run pytest -k test_embedding`。

## 解答

见 [Embedding 实现](cs336_basics/transformer/layers.py)。

# 10. 均方根层归一化（rmsnorm，1 分）

## 题目

将 `RMSNorm` 实现为 `torch.nn.Module`。建议采用以下接口。

- `__init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None)` 中，`d_model` 为隐藏维度，`eps` 用于数值稳定，`device: torch.device | None` 和 `dtype: torch.dtype | None` 指定参数的设备和数据类型。缩放参数初始化为全 1。
- `forward(self, x: torch.Tensor) -> torch.Tensor` 接受形状为 `(batch_size, sequence_length, d_model)` 的张量，返回相同形状的张量。

归一化前将输入提升为 `torch.float32`，完成后转回原数据类型。

实现 `adapters.run_rmsnorm`，运行并通过 `uv run pytest -k test_rmsnorm`。

## 解答

见 [RMSNorm 实现](cs336_basics/transformer/layers.py)。

# 11. 实现逐位置前馈网络（positionwise_feedforward，2 分）

## 题目

实现由 SiLU 激活函数和 GLU 组成的 SwiGLU 前馈网络。为提高数值稳定性，本题可以直接使用 `torch.sigmoid`。设置 $d_{ff}\approx \frac{8}{3}d_{model}$，并确保前馈网络内层维度为 64 的倍数，以充分利用硬件。

实现 `adapters.run_swiglu`，运行并通过 `uv run pytest -k test_swiglu`。

## 解答

见 [SwiGLU 实现](cs336_basics/transformer/layers.py)。

# 12. 实现旋转位置编码 RoPE（rope，2 分）

## 题目

实现 `RotaryPositionalEmbedding` 类，对输入张量应用 RoPE。建议采用以下接口。

- `__init__(self, theta: float, d_k: int, max_seq_len: int, device=None)` 构造模块，按需创建缓冲区。`theta` 为 RoPE 的 Θ，`d_k` 为查询和键向量的维度，`max_seq_len` 为最大输入序列长度，`device: torch.device | None` 指定缓冲区的设备。
- `forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor` 处理形状为 `(..., seq_len, d_k)` 的输入，返回相同形状的张量。支持任意数量的批次维。`token_positions` 形状为 `(..., seq_len)`，指定输入沿序列维的词元位置。

根据词元位置沿序列维索引余弦和正弦张量，这两个张量可以预先计算。

实现 `adapters.run_rope`，运行并通过 `uv run pytest -k test_rope`。

## 解答

见 [RoPE 实现](cs336_basics/transformer/attention.py)。

# 13. 实现 softmax（softmax，1 分）

## 题目

编写函数，接收张量和维度 $i$，沿输入张量的第 $i$ 维执行 softmax。输出形状与输入相同，沿第 $i$ 维得到归一化概率分布。为保证数值稳定，沿该维度从每个元素中减去对应的最大值。

实现 `adapters.run_softmax`，运行并通过 `uv run pytest -k test_softmax_matches_pytorch`。

## 解答

见 [softmax 实现](cs336_basics/transformer/attention.py)。

# 14. 实现缩放点积注意力（scaled_dot_product_attention，5 分）

## 题目

实现缩放点积注意力函数。键和查询的形状为 `(batch_size, ..., seq_len, d_k)`，值和输出的形状为 `(batch_size, ..., seq_len, d_v)`。省略号代表任意数量的额外批次维，参见第 3.2 节。

支持用户可选传入的布尔掩码，形状为 `(seq_len, seq_len)`。对每个查询，掩码为 `True` 的位置的注意力概率之和应为 1，为 `False` 的位置的概率应为 0。

实现 `adapters.run_scaled_dot_product_attention`。运行 `uv run pytest -k test_scaled_dot_product_attention` 测试三阶张量，运行 `uv run pytest -k test_4d_scaled_dot_product_attention` 测试四阶张量。

## 解答

见 [缩放点积注意力实现](cs336_basics/transformer/attention.py)。

# 15. 实现因果多头自注意力（multihead_self_attention，5 分）

## 题目

用 `torch.nn.Module` 实现因果多头自注意力。至少接受 `d_model: int`（Transformer 块的输入维度）和 `num_heads: int`（注意力头数）。按 Vaswani 等人的设定，令 $d_k=d_v=d_{model}/h$，其中 $h$ 为头数。

按第 3.4 节的说明，每个位置 $i$ 只能关注 $j\le i$ 的位置。将头维视为批次维，对各头的查询和键应用相同的 RoPE 旋转，值向量不旋转。

实现 `adapters.run_multihead_self_attention`，运行并通过 `uv run pytest -k test_multihead_self_attention`。

## 解答

见 [因果多头自注意力实现](cs336_basics/transformer/attention.py)。

# 16. 实现 Transformer 块（transformer_block，3 分）

## 题目

按第 3.4 节和图 2 实现前置归一化（pre-norm）的 Transformer 块。至少接受以下参数。

- `d_model: int` 为块的输入维度。
- `num_heads: int` 为多头自注意力的头数。
- `d_ff: int` 为逐位置前馈网络的内层维度。

提交通过所给测试的 Transformer 块代码。

实现 `adapters.run_transformer_block`，运行并通过 `uv run pytest -k test_transformer_block`。

## 解答

见 [Transformer 块实现](cs336_basics/transformer/model.py)。

# 17. 实现 Transformer 语言模型（transformer_lm，3 分）

## 题目

按照第 3.1 节和图 1 组装 Transformer 语言模型。除 Transformer 块的全部构造参数外，至少还应接受以下参数。

- `vocab_size: int` 为词表大小，用于确定词元嵌入矩阵的维度。
- `context_length: int` 为最大上下文长度，用于确定 RoPE 正弦和余弦缓冲区的维度。
- `num_layers: int` 为 Transformer 块的数量。

提交通过所给测试的 Transformer 语言模型模块。

实现 `adapters.run_transformer_lm`，运行并通过 `uv run pytest -k test_transformer_lm`。

## 解答

见 [Transformer LM 实现](cs336_basics/transformer/model.py)。

# 18. 估算 Transformer 语言模型的资源开销（transformer_accounting，5 分）

## 题目

(a) 使用本作业的架构构造 GPT-2 XL 规模的模型，配置如下。

| 参数 | 取值 |
| --- | ---: |
| `vocab_size` | 50,257 |
| `context_length` | 1,024 |
| `num_layers` | 48 |
| `d_model` | 1,600 |
| `num_heads` | 25 |
| `d_ff` | 4,288 |

其中 4,288 是最接近 $\frac{8}{3}\times 1600$ 的 64 的倍数。模型有多少可训练参数？如果每个参数都用单精度浮点数表示，仅加载模型需要多少内存？用一至两句话回答。

(b) 假设输入序列含有 `context_length` 个词元，列出该 GPT-2 XL 规模模型完成一次前向传播所需的矩阵乘法，逐项说明并给出总浮点运算次数（FLOPs）。

(c) 根据以上分析，模型中哪些部分需要的 FLOPs 最多？用一至两句话回答。

(d) 对以下三个规模的 GPT-2 重复分析。模型变大时，Transformer 语言模型中哪些部分的 FLOPs 占比上升，哪些下降？

| 模型 | 层数 | `d_model` | 头数 |
| --- | ---: | ---: | ---: |
| small | 12 | 768 | 12 |
| medium | 24 | 1,024 | 16 |
| large | 36 | 1,280 | 20 |

分别列出每个模型各组件的 FLOPs 占一次前向传播总 FLOPs 的比例，并用一至两句话概括模型规模对各组件占比的影响。

(e) 将 GPT-2 XL 的上下文长度增加至 16,384。一次前向传播的总 FLOPs 如何变化？各组件的相对贡献如何变化？用一至两句话回答。

## 解答

设词表大小为 $V$，序列长度为 $S$，模型宽度为 $d$，前馈内层宽度为 $f$，层数为 $L$，头数为 $h$，每头宽度为 $d_h=d/h$。按单条序列的稠密矩阵乘法计数，$(m\times n)(n\times p)$ 记为 $2mnp$ FLOPs。

(a) 词元嵌入和输出投影各有 $Vd$ 个参数，每个块含四个注意力投影、三个 SwiGLU 投影和两组 RMSNorm 权重，块堆叠后还有一组最终 RMSNorm 权重。

$$
P=2Vd+L(4d^2+3df+2d)+d
 =2(50{,}257)(1{,}600)+48[4(1{,}600)^2+3(1{,}600)(4{,}288)+2(1{,}600)]+1{,}600
 =1{,}640{,}452{,}800.
$$

仅加载 FP32 参数需要 $4P=6{,}561{,}811{,}200$ 字节，约为 **6.56 GB（6.11 GiB）**。

(b) 各项矩阵乘法如下。词元嵌入通过查表完成。这里的 FLOPs 只统计矩阵乘法，RoPE、RMSNorm、softmax 和门控的逐元素操作不计入。

| 矩阵乘法 | 形状与计算式 | XL FLOPs（全模型） |
| --- | --- | ---: |
| $Q,K,V$ 输入投影 | 三个 $(S\times d)(d\times d)$，合计 $6LSd^2$ | 754,974,720,000 |
| $QK^\top$ 注意力分数 | 每头 $(S\times d_h)(d_h\times S)$，合计 $2LhS^2d_h=2LS^2d$ | 161,061,273,600 |
| 注意力权重乘 $V$ | 每头 $(S\times S)(S\times d_h)$，合计 $2LS^2d$ | 161,061,273,600 |
| 注意力输出投影 | $(S\times d)(d\times d)$，合计 $2LSd^2$ | 251,658,240,000 |
| SwiGLU 的 $W_1,W_3$ 投影 | 两个 $(S\times d)(d\times f)$，合计 $4LSdf$ | 1,348,888,166,400 |
| SwiGLU 的 $W_2$ 投影 | $(S\times f)(f\times d)$，合计 $2LSdf$ | 674,444,083,200 |
| LM 输出投影 | $(S\times d)(d\times V)$，合计 $2SdV$ | 164,682,137,600 |

$$
F=8LSd^2+4LS^2d+6LSdf+2SdV=3{,}516{,}769{,}894{,}400\ \mathrm{FLOPs}.
$$

(c) SwiGLU 的三次投影合计约占 **57.53%**，是开销最大的组件。其次是 $Q,K,V$ 输入投影，约占 **21.47%**。

(d) 保持 $S=1{,}024$、$V=50{,}257$，将 $f$ 取为最接近 $8d/3$ 的 64 的倍数。下表各组件的占比为对应项的 FLOPs 除以 $F$。

| 模型 | $f$ | 总 FLOPs | QKV 投影 | $QK^\top$ | 权重乘 $V$ | 注意力输出投影 | SwiGLU | LM 输出投影 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| small | 2,048 | 291,648,307,200 | 14.91% | 6.63% | 6.63% | 4.97% | 39.76% | 27.10% |
| medium | 2,752 | 830,172,299,264 | 18.62% | 6.21% | 6.21% | 6.21% | 50.05% | 12.70% |
| large | 3,392 | 1,768,530,903,040 | 20.49% | 5.46% | 5.46% | 6.83% | 54.30% | 7.45% |
| XL | 4,288 | 3,516,769,894,400 | 21.47% | 4.58% | 4.58% | 7.16% | 57.53% | 4.68% |

固定上下文长度时，块内投影的开销近似按 $Ld^2$ 增长，因此 SwiGLU 和注意力投影的占比上升。注意力分数与加权求和按 $Ld$ 增长，LM 输出投影按 $d$ 增长，这三项的占比下降。

(e) 将 $S$ 从 1,024 增至 16,384，投影项随 $S$ 增为 16 倍，注意力分数与加权求和项随 $S^2$ 增为 256 倍，因此
$F_{\text{long}}=16(F_{\text{short}}-4LS^2d)+256(4LS^2d)=133{,}577{,}729{,}638{,}400$ FLOPs（式中 $S=1{,}024$），约为原来的 **37.98 倍**。两项注意力矩阵乘法的合计占比从 **9.16%** 升至 **61.73%**，QKV、注意力输出、SwiGLU 和 LM 输出投影则分别降至 **9.04%、3.01%、24.24% 和 1.97%**。

# 19. 实现交叉熵（cross_entropy，1 分）

## 题目

编写函数，接收预测的 logits $o_i$ 和目标 $x_{i+1}$，计算交叉熵 $\ell_i=-\log\operatorname{softmax}(o_i)[x_{i+1}]$。

- 减去最大元素以保证数值稳定。
- 尽可能消去相互抵消的 log 和 exp。
- 支持任意额外批次维，返回整个批次的平均值。按第 3.2 节的约定，所有批次维均位于词表维之前。

实现 `adapters.run_cross_entropy`，运行并通过 `uv run pytest -k test_cross_entropy`。

## 解答

见 [交叉熵实现](cs336_basics/training/losses.py)。

# 20. 调整 SGD 学习率（learning_rate_tuning，1 分）

## 题目

学习率是对训练影响最大的超参数之一。将 PDF 第 30–31 页 SGD 示例中的学习率从 1 分别改为 `1e1`、`1e2` 和 `1e3`，每次只训练 10 步。各学习率下损失如何变化？下降更快、更慢，还是发散（训练过程中损失上升）？用一至两句话描述观察结果。

## 解答

学习率为 10 时，损失比学习率为 1 时下降更快，而学习率为 100 更快，损失迅速趋近于 0。学习率为 1000 时，损失快速增加，出现发散。

# 21. 实现 AdamW（adamw，2 分）

## 题目

继承 `torch.optim.Optimizer` 实现 AdamW 优化器。`__init__` 应接受学习率 $\alpha$ 和超参数 $\beta_1,\beta_2,\epsilon,\lambda$。基类提供的 `self.state` 字典将每个 `nn.Parameter` 对象映射到一个字典，可用来保存该参数所需的状态，如 AdamW 的矩估计。

实现 `adapters.get_adamw_cls`，运行并通过 `uv run pytest -k test_adamw`。

## 解答

见 [AdamW 实现](cs336_basics/training/optim.py)。

# 22. 估算使用 AdamW 训练的资源开销（adamw_accounting，2 分）

## 题目

估算运行 AdamW 所需的内存和计算量。假设所有张量都使用 `float32`。

(a) 使用 AdamW 训练需要多少峰值内存？分别给出参数、激活值、梯度、优化器状态以及总内存的代数表达式。用 `batch_size` 和模型超参数 `vocab_size`、`context_length`、`num_layers`、`d_model`、`num_heads` 表示，假设 $d_{ff}=\frac{8}{3}d_{model}$。

为简化计算，激活值只考虑以下部分。

- Transformer 块中的各个 RMSNorm。
- 多头自注意力子层的 Q、K、V 投影，$QK^\top$ 矩阵乘法，softmax，值向量的加权求和以及输出投影。
- 逐位置前馈网络（SwiGLU）中的 $W_1$、$W_2$、门控分支上的 SiLU、逐元素乘积和 $W_3$。
- 最后的 RMSNorm、输出嵌入以及对 logits 计算的交叉熵。

(b) 代入 GPT-2 XL 规模的模型配置，得到只依赖于批量大小 $B$ 的表达式。在 80 GB 内存内，最大批量是多少？给出形如 $aB+b$ 的表达式，写出 $a,b$ 的数值及最大批量。

(c) 执行一步 AdamW 需要多少 FLOPs？给出代数表达式并简要说明理由。

(d) 模型 FLOPs 利用率（MFU）衡量实际吞吐量（词元/秒）相对于硬件理论峰值所对应吞吐量的比例。NVIDIA H100 的「float32」（实际为 TensorFloat-32，即题中所称的「bfloat19」）理论峰值为 495 TFLOP/s。假设 MFU 为 50%，在单张 H100 上以 1,024 的批量训练 GPT-2 XL 共 400,000 步需要多久？假设反向传播的 FLOPs 是前向传播的两倍。给出小时数并简要说明理由。

## 解答

(a) 设 $B,S,V,L,d,h$ 分别为批量大小、上下文长度、词表大小、层数、模型宽度和头数，取前馈宽度 $f=8d/3$。FP32 每个元素占 4 字节。

**1. 权重相关显存**

先数可训练参数。输入嵌入和 LM 输出投影各有 $Vd$ 个参数。每个 Transformer 块中，Q、K、V 和注意力输出投影共 $4d^2$，三个 SwiGLU 投影共 $3df$，两次 RMSNorm 共 $2d$。模型末尾还有一组大小为 $d$ 的 RMSNorm 权重。因此参数总数为

$$
P=2Vd+L(4d^2+3df+2d)+d=2Vd+L(12d^2+2d)+d.
$$

每个参数对应一个梯度和两个 AdamW 矩估计。参数本身占 $4P$ 字节，梯度占 $4P$ 字节，优化器状态占 $8P$ 字节，合计 $16P$ 字节。

**2. 激活显存**

按题目列出的算子，每项计一份主要输出。下表前三行是**每个 Transformer 块**，最后一行在整个模型中只算一次。

| 范围 | 各项激活的元素数 | 小计 |
| --- | --- | ---: |
| 块内 RMSNorm | 两个输出，各 $BSd$ | $2BSd$ |
| 块内注意力 | Q、K、V、值向量加权求和、输出投影各 $BSd$，注意力分数和 softmax 权重各 $BhS^2$ | $5BSd+2BhS^2$ |
| 块内 SwiGLU | $W_1$、$W_3$、SiLU 和门控乘积的输出各 $BSf$，$W_2$ 的输出为 $BSd$ | $4BSf+BSd$ |
| 模型末尾 | 最终 RMSNorm 为 $BSd$，LM logits 和交叉熵中间量各按 $BSV$ 计 | $BSd+2BSV$ |

因此激活值共有 $A=L(8BSd+2BhS^2+4BSf)+BSd+2BSV$ 个元素，占 $4A$ 字节。

**合计**

$$
M=M_{\mathrm{weights}}+M_{\mathrm{act}}=16P+4A\quad\text{字节}.
$$

这是将各项相加得到的峰值估算，忽略临时缓冲区、分配器开销、步数计数器和每个词元的标量统计。

(b) 代入第 18 题的 GPT-2 XL 配置，采用其实际取整后的 $f=4{,}288$，得到 $P=1{,}640{,}452{,}800$，于是

$$
M(B)=16{,}373{,}391{,}360B+26{,}247{,}244{,}800\quad\text{字节}.
$$

按 $80\,\mathrm{GB}=80\times10^9$ 字节计算，$B_{\max}=\left\lfloor(80\times10^9-26{,}247{,}244{,}800)/16{,}373{,}391{,}360\right\rfloor=3$（批量为 3 时约占 75.37 GB，为 4 时约占 91.74 GB）。

(c) 单次 AdamW 参数更新约需 $13P$ FLOPs。把加、减、乘、除和平方根各计为一次，逐元素操作包括权重衰减 1 次、一阶矩更新 3 次、二阶矩更新 4 次、分母的开方与加 $\varepsilon$ 共 2 次，以及最后的除法、缩放和减法共 3 次。学习率与偏差修正系数的标量计算忽略不计。

(d) 第 18 题给出 GPT-2 XL 单条序列的前向矩阵乘法开销 $F=3{,}516{,}769{,}894{,}400$ FLOPs。反向传播按前向的两倍估算（矩阵求导需要两次矩阵乘法），有效算力为 $0.5\times495\times10^{12}$ FLOP/s，因此训练时间为

$$
T=\frac{400{,}000\,[3\times1{,}024\times F+13P]}{0.5\times495\times10^{12}\times3{,}600}
\approx 4{,}850\ \text{小时}.
$$


# 23. 实现带预热的余弦学习率调度（learning_rate_schedule，1 分）

## 题目

编写函数，接受当前迭代步 $t$、最大学习率 $\alpha_{\max}$、最小学习率 $\alpha_{\min}$、预热步数 $T_w$ 和余弦退火结束步 $T_c$，按第 4.4 节的调度规则返回 $\alpha_t$。

- $t<T_w$ 时，$\alpha_t=\frac{t}{T_w}\alpha_{\max}$。
- $T_w\le t\le T_c$ 时，$\alpha_t=\alpha_{\min}+\frac12(1+\cos(\frac{t-T_w}{T_c-T_w}\pi))(\alpha_{\max}-\alpha_{\min})$。
- $t>T_c$ 时，$\alpha_t=\alpha_{\min}$。

实现 `adapters.get_lr_cosine_schedule`，运行并通过 `uv run pytest -k test_get_lr_cosine_schedule`。

## 解答

见 [带预热的余弦学习率调度实现](cs336_basics/training/optim.py)。

# 24. 实现梯度裁剪（gradient_clipping，1 分）

## 题目

编写梯度裁剪函数，接收参数列表和最大 $\ell_2$ 范数，按第 4.5 节的定义对所有参数的梯度计算整体范数，原地修改各参数的梯度。使用 PyTorch 默认的 $\epsilon=10^{-6}$。

实现 `adapters.run_gradient_clipping`，运行并通过 `uv run pytest -k test_gradient_clipping`。

## 解答

见 [梯度裁剪实现](cs336_basics/training/optim.py)。

# 25. 实现数据加载（data_loading，2 分）

## 题目

编写函数，接收包含整数词元 ID 的 NumPy 数组 $x$、`batch_size`、`context_length` 和 PyTorch 设备字符串（如 `'cpu'` 或 `'cuda:0'`）。返回一对张量，分别为采样得到的输入序列和对应的下一词元目标。两个张量都应包含词元 ID，形状均为 `(batch_size, context_length)`，并放在指定设备上。

实现 `adapters.run_get_batch`，运行并通过 `uv run pytest -k test_get_batch`。

## 解答

见 [数据加载实现](cs336_basics/training/data.py)。

# 26. 实现模型检查点的保存与加载（checkpointing，1 分）

## 题目

实现以下两个函数。

- `save_checkpoint(model, optimizer, iteration, out)` 将模型、优化器的全部状态和迭代步数写入 `out`。可分别用 `state_dict` 获取状态，再用 `torch.save(obj, out)` 保存。通常用字典组织，也可以采用其他能正确加载的格式。
- `load_checkpoint(src, model, optimizer)` 从路径或类文件对象 `src` 加载检查点，恢复模型和优化器的状态，并返回保存的迭代步数。可用 `torch.load(src)` 读取，再分别调用 `load_state_dict` 恢复。

两个接口中的参数类型为 `model: torch.nn.Module`、`optimizer: torch.optim.Optimizer`。保存时的 `iteration` 为 `int`，`out` 和 `src` 均支持 `str | os.PathLike | typing.BinaryIO | typing.IO[bytes]`。

实现 `adapters.run_save_checkpoint` 和 `adapters.run_load_checkpoint`，运行并通过 `uv run pytest -k test_checkpointing`。

## 解答

见 [模型检查点的保存与加载](cs336_basics/training/checkpoint.py)。

# 27. 整合训练循环（training_together，4 分）

## 题目

编写脚本，在用户提供的输入上运行训练循环并训练模型。建议至少支持以下功能。

- 配置和控制模型及优化器的各项超参数。
- 使用 `np.memmap` 节省内存，高效加载大型训练集和验证集。
- 将检查点序列化到用户指定的路径。
- 定期记录训练和验证表现，例如输出到控制台或发送至 Weights & Biases 等外部服务。

## 解答

见 [训练循环实现](scripts/train_lm.py)。

# 28. 解码（decoding，3 分）

## 题目

实现从语言模型解码的函数。建议支持以下功能。

- 根据用户提供的提示 $x_{1:t}$ 采样续写，直到遇到 `<|endoftext|>`。
- 允许用户控制最多生成的词元数。
- 采样前根据指定温度对预测下一词元的分布进行 softmax 温度缩放。
- 根据用户指定的阈值进行 top-p 采样（也称核采样）。

## 解答

见 [解码实现](cs336_basics/decoder.py) 和 [交互式推理脚本](scripts/generate.py)。

# 29. 记录实验（experiment_log，3 分）

## 题目

为训练和评估代码建立实验跟踪机制，记录实验及损失曲线。定期评估验证损失，同时记录梯度更新步数和实际经过的时间，使损失曲线可以分别以这两者为横轴。

提交实验日志相关代码和一份实验记录文档，涵盖第 7 节后续各题中做过的所有尝试。

## 解答

使用 SwanLab 实时跟踪实验指标，并存到本地`artifacts/lm/<数据集>/<实验名>/metrics.json` ，见 [实验跟踪实现](scripts/train_lm.py)。


# 30. 调整语言模型的学习率（learning_rate，3 分，预计 2 B200 小时）

## 题目

学习率是最重要的待调超参数之一。使用已训练的基础模型回答以下问题。

第 7.2.1 节给出的 TinyStories 起始配置为词表大小 10,000，上下文长度 256，`d_model=512`，`d_ff=1344`，RoPE 的 $\Theta=10000$，4 层，16 个头，非嵌入参数约 1,700 万。批量大小、总步数与上下文长度的乘积应约为 327,680,000 个词元。尝试改变词表大小，观察词表和模型行为的变化，并改变上下文长度，观察每步耗时和最终困惑度。通过试验选择学习率、预热设置、AdamW 的 $\beta_1,\beta_2,\epsilon$ 和权重衰减。

(a) 扫描多个学习率，报告各次训练的最终损失，若优化器发散则注明。提交不同学习率下的学习曲线，解释超参数搜索策略，并提交一个在 TinyStories 上每词元验证损失不超过 1.45 的模型。

低算力提示：使用 CPU 或 MPS 时，将训练词元总数减至约 40,000,000，可将验证损失目标放宽至 2.00。若共训练 $N$ 步，建议让余弦衰减在第 $N$ 步恰好达到最小学习率。MPS 上不要启用 TF32 内核。

(b) 一种经验说法是最佳学习率位于「稳定性的边缘」。研究训练开始发散的学习率与最佳学习率之间的关系。提交逐渐增大学习率时的学习曲线，至少包含一次发散的训练，并分析这与收敛速度有何关系。

## 解答

在 TinyStories 上使用题目给出的模型配置，批量大小为 32，上下文长度为 256。AdamW 取 $\beta_1=0.9$、$\beta_2=0.95$、$\epsilon=10^{-8}$，权重衰减为 0.1。前 1,000 步线性预热，随后余弦衰减至峰值学习率的十分之一。各组先训练 3,000 步，选出最佳学习率后续训至 40,000 步，共训练 327,680,000 个词元。

### 学习率搜索

借鉴对数随机搜索，采用先粗搜、后细搜的策略。详见[学习率搜索脚本](scripts/sweep_lr.py)。

1. 粗搜：在 0.0001 到 0.1 之间按对数尺度等距选取 7 个峰值学习率，发现 0.001 和 0.003162 附近的验证损失最低。
2. 细搜：将范围缩小到 0.0007 至 0.005，保留粗搜中表现最好的两组，在附近补充 5 个取值。第 3,000 步时，0.0015 的验证损失最低。

[![TinyStories 学习率粗搜与细搜的验证损失曲线](src/picture/lr/lr_search.svg)](src/picture/lr/lr_search.svg)

| 粗搜峰值学习率 | 第 3,000 步验证损失 | 细搜峰值学习率 | 第 3,000 步验证损失 |
|---:|---:|---:|---:|
| 0.0001 | 2.3935 （收敛）| 0.0007 | 1.9039 |
| 0.0003162 | 2.0040 （收敛）| 0.001 | 1.8962 |
| 0.001 | **1.8962**（收敛） | 0.0015 | **1.8903** |
| 0.003162 | 1.9085（收敛） | 0.002 | 1.8956 |
| 0.01 | 2.1474（收敛） | 0.0025 | 1.8971 |
| 0.03162 | 3.2722（抖动） | 0.003162 | 1.9085 |
| 0.1 | 5.0778（发散） | 0.005 | 1.9460 |

### 训练
选择峰值学习率 **0.0015** 继续训练，第 40,000 步的验证损失为 1.3963。最佳检查点 `lr_fine_03_lr0.0015/checkpoints/best.pt` 保存在第 39,500 步，验证损失为 **1.3948**，低于目标值 1.45。

TinyStories 最优权重见 [tinystories.pt](src/weights/tinystories.pt)。

| 训练损失 | 验证损失 |
|---|---|
| [![TinyStories 基准模型的训练损失](src/picture/TinyStory_baseline/TinyStory_train.png)](src/picture/TinyStory_baseline/TinyStory_train.png) | [![TinyStories 基准模型的验证损失](src/picture/TinyStory_baseline/TinyStory_val.png)](src/picture/TinyStory_baseline/TinyStory_val.png) |

### 学习率与收敛速度

第 500 步时，0.003162 组的验证损失为 2.5713，低于 0.0015 组的 2.7026，但到第 1,000 步时，0.0015 组已经反超。继续增大学习率，0.03162 组的损失在预热后下降缓慢，0.1 组则大幅震荡，验证损失从第 500 步的 4.3369 升至第 3,000 步的 5.0778。

较大的更新步幅能加快初期收敛，也容易使参数反复越过低损失区域。本次实验中，学习率增大到训练失稳之前，收敛速度就已经开始下降，最佳学习率 0.0015 离发散区间还有较大距离，因此题目中的说法并不一定正确。

# 31. 改变批量大小（batch_size_experiment，1 分，预计 1 B200 小时）

## 题目

将批量大小从 1 一直调整到 GPU 显存允许的上限。中间至少尝试几种不同的批量大小，包括 64 和 128 等典型值。

提交不同批量大小下的学习曲线，必要时重新优化学习率。用几句话讨论观察结果及批量大小对训练的影响。

## 解答

各组峰值学习率预热步数和余弦退火周期随批量大小等比例缩短，使各组在处理相同数量的词元时使用相同的学习率。增至 160 时，A10 显存不足，128 是本次成功运行的最大批量。

| 训练损失 | 验证损失 |
|---|---|
| [![不同批量大小下的训练损失](src/picture/Batch/Batch_train.png)](src/picture/Batch/Batch_train.png) | [![不同批量大小下的验证损失](src/picture/Batch/Batch_val.png)](src/picture/Batch/Batch_val.png) |

| 批量大小 | 更新步数 | 训练耗时（秒） | 最终验证损失 |
|---:|---:|---:|---:|
| 1 | 96,000 | 1,813 | 2.7425 |
| 8 | 12,000 | 628 | 2.0572 |
| 16 | 6,000 | 597 | 1.9474 |
| 32 | 3,000 | 567 | **1.8952** |
| 128 | 750 | 543 | 1.9082 |


批量大小从 1 增至 32 时，训练耗时明显缩短，验证损失也随之下降。较大的批量能让 GPU 并行处理更多词元，还能减少梯度估计的波动。继续增至 128 后，训练只快了 24 秒，参数更新次数却降至原来的四分之一，验证损失略有升高。这说明吞吐量的提升已经很有限，而更少的更新机会可能抵消了梯度更稳定的好处。在本次学习率和词元预算下，批量大小为 32 时验证损失最低，因此在完成批次测试后我们采用 32 训练模型。

# 32. 生成文本（generate，1 分）

## 题目

使用自己的解码器和训练好的检查点，报告模型生成的文本。为获得流畅的输出，可能需要调整温度、top-p 等解码参数。

提交至少 256 个词元的生成文本，若先遇到 `<|endoftext|>` 则在第一次出现时停止。简评输出的流畅度，并讨论至少两个影响输出质量的因素。

## 解答

使用 [解码器](cs336_basics/decoder.py) 和 [生成脚本](scripts/generate.py)，加载 TinyStories 实验 `lr_fine_03_lr0.0015` 最佳检查点（验证损失为 1.3948）。每组最多生成 256 个新词元，首次遇到 `<|endoftext|>` 时停止，展示时省略结束符。五组使用相同的提示词：

> One morning, a little girl named Lily found a strange box in her garden.

### 基准组（温度 0.8，top-p 0.9）

> The box was big and had a bow on it. Lily was very curious about the box. She opened it and saw a tiny, friendly bug inside. The bug was scared and didn't want to be eaten.
>
> Lily said, "Don't be scared, little bug! I won't hurt you. I just want to be friends." The bug was happy and they became friends. They played together in the garden every day. The bug was not a bad bug, it just wanted to play.
>
> One day, Lily saw the bug again. This time, the bug was not dead. It was just sleeping. Lily went to the bug and said, "Hello, little bug! Can we be friends?" The bug woke up and said, "Yes, Lily! I would love to be friends. Thank you for being my friend."
>
> From that day on, Lily and the bug played together in the garden. They were the best of friends, and they lived happily ever after.

开头从发现盒子自然过渡到安慰小虫，对话也很流畅。模型能写出通顺的句子，却偶尔会忘记前文已经交代的情节。

### 低温度（温度 0.1，top-p 0.9）

> The box was big and had a pretty bow on it. Lily was very curious about the box. She opened it and saw a tiny, talking bird inside. The bird said, "Hello, I am a magic bird. I can grant you one wish."
>
> Lily thought for a moment and said, "I wish for a big, yummy cake to share with my friends." The magic bird smiled and said, "Your wish is granted!" Lily was so happy and excited. She knew that her wish had come true.
>
> From that day on, Lily and the magic bird became best friends. They played together every day and shared many more yummy treats. And they lived happily ever after.

温度为 0.1 时，魔法鸟许诺、Lily 许愿、愿望实现，情节完整。

### 高温度（温度 2.0，top-p 0.9）

> shined safely behind turtle eyes, trying These mama pot slipping down outside earlier. scolds Daisy so stretches keeping son comfy swamp horizon and adding scratched and cab sandwked running humble sleep fortimbfused letter Wally palaceed from brave shelfing tunes TwoocOlive glasses before brafullyments. bears guine zippimp books and ate foodAre helpingboard Match frustration doesn visiting pirateerries weeks!Coco feltoppy working radio deserved beauty spoons before Fairy lawyer Halloween yet Fr argued collar Coal Mint Beaky fabric sack Find refused hBuzz watermelon". capeled genie journ roadsirring very newspaperination stickerJazzonnie wedding shoulduddles scratches officer Ratty - Pill cro thumpites Doggy sprout Flap Gerry revealing brand themBang ideups Silver relieretch Fuzzyaif scr opportunity. massDoctoreverse amused Will hippop leop disobeyed to melt in expophiaised fork Noraffic� succeed appearedAmhny prop unsure pal ants remote over plays compassionate”.Mikeylcanoso requested Catanges zip Squeak More shoot Flickerlers favorite stupidaster appro cupcakes mor Duke riversxygen saw seekerSquCocovito sel begin foolishoscope Henny chirped radio simpresses students Mr mag Tellbble tricycle pickingd builder Piggy cries points inside creatures crossedt nuzzled hisurrye Loop.itt center smiles rece steering riderDuringularShoo arrows� Jennyound Stella wastebbing against neat including oats

温度升至 2.0 后，概率分布变平，低概率词元更容易被采到。续写很快偏离了提示词，出现大量拼接错误和乱码，几乎无法读出完整的句子。

### 缩小采样范围（温度 0.8，top-p 0.1）

> She opened the box and saw a tiny, talking bird inside. The bird said, "Hello, I am a magic bird. I can make your wishes come true."
>
> Lily was very surprised. She asked the bird, "Can you make my wish come true?" The bird said, "I can make your wish come true. What do you want?" Lily thought for a moment and said, "I want to make a big, yummy cake for my friends."
>
> The bird waved its wings and made a big, yummy cake for Lily. She was so happy and thanked the bird. From that day on, Lily and the bird became best friends. They played together every day and shared many more adventures.

top-p 为 0.1 时，整体逻辑很通顺，我认为生成效果甚至超过了 Baseline 
### 关闭核采样过滤（温度 0.8，top-p 1.0）

> She was very curious about what was inside. She opened the box and found a big, shiny rock. Lily thought the rock was special and wanted to take it home.
>
> Lily picked up the shiny rock and showed it to her friend, Tom. Tom said, "I think this rock is special. Let's find out what it is for!" They went inside and asked their moms if they could keep the rock. Their moms said yes, but they had to be careful not to break it.
>
> Later, Lily and Tom visited their neighbors, sharing yummy snacks with their neighbor. They showed the rock to their neighbor and told him all the things they found. The neighbor was happy that they had found something to share with their neighbor.
>
> From that day on, Lily and Tom learned that sharing is a lot of fun. They also learned that the rock was special and they loved it even more. The moral of the story is that sharing can help us in a special way.

top-p 为 1.0 时，故事引入了石头、Tom 和邻居，整体还是不错的。

### 结论
由此，我认为这次训练出来的模型其实判断比较准确，不希望有较大的随机性。

# 33. 移除 RMSNorm 并训练（layer_norm_ablation，1 分，预计 0.5 B200 小时）

## 题目

移除 Transformer 中所有 RMSNorm 并训练。使用之前的最佳学习率会怎样？降低学习率能否让训练恢复稳定？

提交移除 RMSNorm 后的训练学习曲线，以及最佳学习率下的学习曲线。用几句话评论 RMSNorm 的影响。

## 解答


使用峰值学习率为 0.0015 的原始配置，

| 训练损失 | 验证损失 |
|---|---|
| [![移除 RMSNorm的训练损失](src/picture/no_norm/no_norm_train.png)](src/picture/no_norm/no_norm_train.png) | [![移除 RMSNorm的验证损失](src/picture/no_norm/no_norm_val.png)](src/picture/no_norm/no_norm_val.png) |



把峰值学习率降至 0.00015，降至原来的十分之一后，损失曲线恢复平稳，但收敛较慢：

| 训练损失 | 验证损失 |
|---|---|
| [![移除 RMSNorm 并降低学习率的训练损失](src/picture/no_norm_low_lr/no_norm_low_lr_train.png)](src/picture/no_norm_low_lr/no_norm_low_lr_train.png) | [![移除 RMSNorm 并降低学习率的验证损失](src/picture/no_norm_low_lr/no_norm_low_lr_val.png)](src/picture/no_norm_low_lr/no_norm_low_lr_val.png) |


RMSNorm 能控制输入各子层的激活值尺度。移除它后，残差反复相加可能放大激活值的波动，使训练对学习率更敏感。降低学习率能减小每次参数更新的幅度，但在相同步数下，两组的验证损失都高于基准。

# 34. 实现后置归一化并训练（pre_norm_ablation，1 分，预计 0.5 B200 小时）

## 题目

将前置归一化（pre-norm）的 Transformer 改为后置归一化（post-norm），即按公式（27）和（28）在残差相加之后应用 RMSNorm。训练后置归一化模型，观察结果。

提交后置归一化 Transformer 的学习曲线，与前置归一化模型进行比较。

## 解答

| 训练损失 | 验证损失 |
|---|---|
| [![前置与后置归一化的训练损失](src/picture/post_norm/postnorm_train.png)](src/picture/post_norm/postnorm_train.png) | [![前置与后置归一化的验证损失](src/picture/post_norm/postnorm_val.png)](src/picture/post_norm/postnorm_val.png) |

两种模型都能稳定训练，但从第 1,000 步起，前置归一化在各验证点的损失都更低。

前置归一化保留了残差分支上的恒等映射，梯度可以沿这条路径直接跨层传播。后置归一化在残差相加后再做归一化，梯度沿这条路径传播时也要经过 RMSNorm，这可能解释了两者收敛速度的差异。

# 35. 实现 NoPE（no_pos_emb，1 分，预计 0.5 B200 小时）

## 题目

修改使用 RoPE 的 Transformer，完全移除位置嵌入信息，观察结果。提交比较 RoPE 与 NoPE 表现的学习曲线。

## 解答

| 训练损失 | 验证损失 |
|---|---|
| [![RoPE 与 NoPE的训练损失](src/picture/NoPE/NoPE_train.png)](src/picture/NoPE/NoPE_train.png) | [![RoPE 与 NoPE的验证损失](src/picture/NoPE/NoPE_val.png)](src/picture/NoPE/NoPE_val.png) |

移除 RoPE 后，模型仍能学习，但验证损失始终高于使用 RoPE 的模型。第 10,000 步时，RoPE 和 NoPE 的验证损失分别为 **1.6680** 和 **1.7552**。

因果掩码让不同位置能看到的前缀长度不同，NoPE 仍有机会从中学到部分顺序信息。RoPE 进一步让注意力分数直接依赖词元之间的相对位置，因此模型更容易区分紧邻的词和较远的词，学习局部词序。

# 36. 比较 SwiGLU 与 SiLU（swiglu_ablation，1 分，预计 0.5 B200 小时）

## 题目

比较 SwiGLU 前馈网络与使用 SiLU 激活、不含门控线性单元（GLU）的前馈网络，检验门控的重要性。按公式（29），$\operatorname{FFN}_{\mathrm{SiLU}}(x)=W_2\operatorname{SiLU}(W_1x)$。

SwiGLU 的内层维度约为 $\frac83d_{model}$，且为 64 的倍数。SiLU 基线应设 $d_{ff}=4d_{model}$，使两种网络的参数量大致相同。

提交两种网络在参数量大致相同时的学习曲线，并用几句话讨论发现。

## 解答

| 训练损失 | 验证损失 |
|---|---|
| [![SwiGLU 与 SiLU的训练损失](src/picture/silu/silu_train.png)](src/picture/silu/silu_train.png) | [![SwiGLU 与 SiLU的验证损失](src/picture/silu/silu_val.png)](src/picture/silu/silu_val.png) |

| 前馈网络 | 隐藏层维度 | 模型总参数量 | 第 10,000 步验证损失 |
|---|---:|---:|---:|
| SwiGLU | 1,344 | 22,696,448 | **1.6680** |
| SiLU | 2,048 | 22,827,520 | 1.6922 |

SiLU 少了一次线性投影，因此将隐藏层加宽到 2,048，使两组总参数量相差不到 1%。两组损失曲线接近，SwiGLU 的验证损失低了 0.0242。SwiGLU 将门控分支的输出与另一条分支的特征逐元素相乘，可以根据当前输入调节各个特征的强度。这可能是它在本次实验中略占优势的原因。

# 37. 在 OpenWebText 上实验（main_experiment，2 分，预计 2 B200 小时）

## 题目

使用与 TinyStories 实验相同的模型架构和总训练迭代次数，在 OpenWebText 上训练语言模型。模型表现如何？可能需要重新调整学习率或批量大小等超参数。

- 提交模型在 OpenWebText 上的学习曲线。描述损失与 TinyStories 实验有何差异，应如何解读这些损失？
- 按 TinyStories 生成实验的相同格式，提交 OpenWebText 模型生成的文本。文本是否流畅？为什么在模型和计算预算相同的情况下，输出质量更差？

## 解答

### 学习曲线与损失分析

沿用 TinyStories 的结构和学习率调度
| 训练损失 | 验证损失 |
|---|---|
| [![TinyStories 与 OWT 的训练损失](src/picture/37/37_train.png)](src/picture/37/37_train.png) | [![TinyStories 与 OWT 的验证损失](src/picture/37/37_val.png)](src/picture/37/37_val.png) |

可以发现，OWT 不管是训练损失还是验证损失，都一直高于 TinyStories。

### 生成文本与质量分析

使用 `owt_baseline` 的 `best.pt`，沿用第 32 题的提示词。每组最多续写 256 个词元，首次遇到 `<|endoftext|>` 时停止。

> One morning, a little girl named Lily found a strange box in her garden.

#### 温度 0.8，top-p 0.1

> She was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little old, and she was a little

当 top-p 为 0.1 时，TinyStories 模型能围绕盒子里的魔法鸟展开故事，OWT 模型却一直重复“she was a little old”。

#### 温度 0.8，top-p 0.9

> She saw her, and brought them back, and was not at the top of her room, but it was always almost a big picture, her eyes glued, the tail of the floor. I think, the exact size of her in a different manner of eyes.
>
> Cheryl has a spot of the girl's life, and the woman looks like a book or a strip of her hair.
>
> The woman's most attractive, bright flash, and a gray tight smile, and a smile, her smile and impatience, has a smoke.
>
> As I wrote in her collection, "I think that if I couldn't be a great girl, I would have been a woman who went to the house and said, 'Don't forget me?' and I thought that would be a little cute, for him.
>
> "He was a girl, so I was a little hurt, which was really just a bit of a thing. I was so worried about it. I thought I was the baby, but I didn't know what was going to happen, it was. I thought I was a girl.
>
> "You said I was a girl. I'd had a good kid, so I needed to be a girl."

生成效果会比上面的配置更好，但也不能构成通顺的语段。

### 结论
OWT 包含新闻、评论、小说等多种文本，相同的前缀往往有更多合理的续写方式，模型更难给实际出现的下一个词元分配高概率。两组使用的 BPE 词表大小也不同，OWT 为 32,000，远大于 TinyStories 的 10,000。因此，相同架构和训练量下，OWT数据集上面训练出来的模型对数据的拟合效果更差。

同时，这个提示词很符合 TinyStories 的儿童故事风格，更符合数据分布，模型可以沿用训练中反复出现的情节和对话模式。OWT 模型要同时学习更多主题、文体和跨句关系，能用于学习这类故事的样本相对较少，因此更难保持人物和情节连贯。这就是生成质量更差的原因。

最后，还可以发现，当模型对数据集拟合较好的时候，应该降低模型生成的随机性；当拟合较差的时候，应该增加模型生成的随机性，这样才能分别取得相对更好的生成效果。

# 38. 排行榜（leaderboard，6 分，预计 10 B200 小时）

## 题目

按照第 7.5 节的排行榜规则训练模型，目标是在 0.75 B200 小时内尽量降低语言模型的验证损失。

- 单次提交在一张 B200 上最多运行 45 分钟。使用 SLURM 或 Modal 时可在提交脚本中设置时限。
- 只能使用课程提供的 OpenWebText 训练集。在上述排行榜规则范围内可自行调整架构和超参数。建议先在 OpenWebText 的小子集或 TinyStories 上测试修改，再进行完整训练。

提交最终记录的验证损失、对应的学习曲线以及所做修改的说明。曲线必须清楚地以实际经过的时间为横轴，显示耗时少于 45 分钟。排行榜提交的验证损失应低于朴素基线 5.0。按[课程排行榜仓库](https://github.com/stanford-cs336/assignment1-basics-leaderboard)的 README 说明提交拉取请求。

## 解答

### 学习率

固定模型结构和批量大小，分别将峰值学习率设为 0.002、0.005 和 0.01。三组都先线性预热 500 步，再按余弦曲线衰减，最低学习率均为峰值的十分之一。

| 训练损失 | 验证损失 |
|---|---|
| [![不同学习率下的训练损失](src/picture/owt_lr/owt_lr_train.png)](src/picture/owt_lr/owt_lr_train.png) | [![不同学习率下的验证损失](src/picture/owt_lr/owt_lr_val.png)](src/picture/owt_lr/owt_lr_val.png) |

其实可以看出随着学习率的增大模型应该是收敛速度先增大再减慢然后发散的，并不是说在稳定边缘的学习率更好

### 训练配置与结果

将模型从 4 层加深到 12 层，隐藏维度从 512 增至 768，上下文长度从 256 增至 512，将批量大小从 32 增至 128。

训练时使用单张 B200，开启 BF16 混合精度。

| 训练损失 | 验证损失 |
|---|---|
| [![OWT 训练损失](src/picture/owt/owt_train.png)](src/picture/owt/owt_train.png) | [![OWT 验证损失](src/picture/owt/owt_val.png)](src/picture/owt/owt_val.png) |

完整实验累计训练 491,520,000 个词元，耗时 75 分 24 秒。第 7,500 步的训练损失为 3.4944，验证损失为 **3.4986**，也是本次实验的最低验证损失。

OpenWebText 最优权重见 [owt.pt](src/weights/owt.pt)。

完整实验超过了排行榜规定的 45 分钟。取模型训练 **4,250 步** 的时刻，耗时 **42 分 37 秒**，验证损失为 **3.7180**，低于 5.0。

[![OWT 前 4,250 步的训练和验证损失随实际耗时的变化](src/picture/owt/owt_elapsed.svg)](src/picture/owt/owt_elapsed.svg)
