# CS336 Assignment 1 

本仓库实现了字节级 BPE 分词器和 Transformer 语言模型，支持在 Modal 上使用 TinyStories 或 OpenWebText（OWT）训练模型，并在本地终端交互式续写文本。

[课程说明](Assignment1.md) · [作业原文](cs336_assignment1_basics.pdf) · [中文题目与解答](writeup.md)

> **模型权重说明**
>
> 由于存储空间限制，本仓库仅提供 [TinyStories](src/weights/tinystories.pt) 和 [OpenWebText](src/weights/owt.pt) 两个数据集上验证损失最低的模型权重。其余权重均保存在作者的 Modal 容器挂载的存储卷中。如有需要，请联系 [pzh_sjcs@sjtu.edu.cn](mailto:pzh_sjcs@sjtu.edu.cn)。

## 目录结构
在原仓库的基础上，增加了`cs336_basics/`和`scripts/`下的代码，详细功能及仓库其他组成部分见下：
```text
.
├── cs336_basics/
│   ├── tokenizer/       # BPE 训练、编码与解码
│   ├── transformer/     # 基础层、注意力和语言模型
│   ├── training/        # 批次采样、损失、优化器和检查点
│   ├── decoder.py       # 自回归生成、温度缩放和 top-p 采样
│   └── modal_utils.py   # Modal 环境、存储卷和密钥配置
├── scripts/
│   ├── download_dataset.py    # 下载数据集
│   ├── train_bpe.py           # 训练分词器
│   ├── evaluate_tokenizer.py  # 评估分词器
│   ├── encode_dataset.py      # 将语料编码为 uint16 词元序列
│   ├── train_lm.py            # 训练、验证和断点续训
│   ├── sweep_lr.py            # 并行搜索峰值学习率
│   ├── sweep_batch.py         # 固定词元预算比较批量大小
│   ├── sweep_utils.py         # 并发调度和实验汇总
│   └── generate.py            # 单轮交互式推理
├── artifacts/           # 本地实验报告
├── src/
│   ├── picture/         # 实验曲线
│   └── weights/         # TinyStories 和 OWT 的最优模型权重
├── data/                # 本地数据目录
├── tests/               # 课程测试和适配器
├── pyproject.toml       # 项目依赖
└── writeup.md           # 作业报告
```

## 运行准备

在仓库根目录执行 `uv sync` 安装依赖。首次使用 Modal 时，运行 `uv run modal setup` 完成认证。

[Modal 配置](cs336_basics/modal_utils.py) 默认将 `basics-peng` 卷挂载到 `/root/data`。以下命令假设卷中已有对应数据集的分词器和编码文件。使用自己的 Modal 账号时，请先核对卷名。

```text
/root/data/artifacts/
├── bpe/<dataset>/         # vocab.pkl、merges.pkl
└── tokenized/<dataset>/   # train.bin、valid.bin、metrics.json
```

训练容器固定加载 Modal Secret `swanlab-secret`，其中需配置 `SWANLAB_API_KEY`。仅在命令中加入 `--swanlab` 时上传实验指标。推理无需此密钥。

## 训练

使用 [train_lm.py](scripts/train_lm.py) 在 A10 上训练 TinyStories 模型。训练 OWT 时，将 `--dataset` 改为 `owt`。每组新实验使用独立的 `--run-name`。

```bash
uv run modal run scripts/train_lm.py \
    --dataset tinystories --run-name baseline \
    --gpu A10 --cpu 2 --memory 8192 \
    --batch-size 32 --context-length 256 --max-steps 40000 \
    --log-interval 100 --eval-interval 500 \
    --checkpoint-interval 2000 --keep-last 0 --swanlab
```

默认每 100 步记录训练指标，每 500 步验证，每 2,000 步保存完整检查点。`--keep-last 0` 保留全部检查点。`--memory 8192` 申请 8 GiB 主机内存。

默认使用 FP32。添加 `--bf16` 可在支持原生 BF16 的 GPU 上为训练和验证启用混合精度。模型权重、优化器状态和交叉熵计算保持 FP32。续训时保持原实验的精度设置。

训练产物保存在云端 `/root/data/artifacts/lm/<dataset>/<run-name>/`。

- `checkpoints/best.pt` 保存验证损失最低时的模型权重。
- `checkpoints/step_<步数>.pt` 保存模型、优化器状态和已完成步数。
- `metrics.json` 记录配置、损失、耗时、吞吐量和显存峰值。训练正常结束后，报告自动保存到本地 `artifacts/lm/<dataset>/<run-name>/`。

续训时保留原命令的训练配置，追加 `--resume` 从最新完整检查点继续，或追加 `--resume-step 2000` 从第 2,000 步另开实验。两者只能选一个。

## 架构消融（第 33～36 题）

`train_lm.py` 和 `sweep_lr.py` 共用以下开关。默认模型为 Pre-Norm、RoPE 和 SwiGLU。做单项对照时，每次只改一项，并为实验指定独立名称。

| 题号 | 命令行参数 | 改动 |
| --- | --- | --- |
| 33 | `--norm none` | 移除所有 RMSNorm，包括输出层前的归一化 |
| 34 | `--norm post` | 在块内每次残差相加后做 RMSNorm，保留模型末尾的 RMSNorm |
| 35 | `--pos-emb none` | 关闭 RoPE，保留因果掩码 |
| 36 | `--ffn silu` | 使用两个线性投影和 SiLU 激活，移除门控 |

以第 36 题为例，省略 `--d-ff` 时，模型宽度为 512 的 SwiGLU 和 SiLU 分别使用 1,344 和 2,048 的内层宽度。显式设置 `--d-ff` 会覆盖自动选择。

```bash
uv run modal run scripts/train_lm.py \
    --dataset tinystories --run-name silu --ffn silu --swanlab
```

第 33 题可用同一无归一化架构对比多个学习率。下面的示例运行完整训练，实际学习率请根据第 30 题结果选择。

```bash
uv run modal run scripts/sweep_lr.py \
    --dataset tinystories --sweep-name no_norm --norm none \
    --rates 0.001,0.0003,0.0001 --stop-step 0 --swanlab
```

断点续训时保留原架构参数。推理脚本会从 `metrics.json` 自动恢复模型架构。

## 并行搜索学习率

[sweep_lr.py](scripts/sweep_lr.py) 复用单次训练脚本。下面的命令在两个端点之间按对数间距取 5 个峰值学习率，最低学习率设为各自峰值的 10%。最多同时运行 2 个实验，每个实验单独申请一张 A10。

```bash
uv run modal run scripts/sweep_lr.py \
    --dataset tinystories --sweep-name lr01 --parallelism 2 \
    --lr-low 0.0003 --lr-high 0.03 --trials 5 --min-lr-ratio 0.1 \
    --max-steps 40000 --stop-step 3000 --swanlab
```

默认沿用 40,000 步的学习率调度，在第 3,000 步验证并保存检查点。按初筛终点的验证损失比较各组，运行结果和续训命令保存在本地 `artifacts/lm/tinystories/sweeps/lr01.json`。新搜索请更换 `--sweep-name`。将 `--stop-step` 设为 `0` 可让每组直接跑完整周期。

## 批量大小实验（第 31 题）

从本地基线报告读取模型、学习率、随机种子和训练预算。以基线 3,000 步对应的词元数为预算，所有组（包括批量 32）均在 A10 上从头训练 24,576,000 个词元。预热、退火和记录间隔按批量大小反向缩放。每次验证仍使用基线的 20 批 × 32 条序列。

```bash
uv run modal run scripts/sweep_batch.py \
    --sweep-name batch01 --baseline lr_fine_03_lr0.0015 \
    --batch-sizes 1,8,16,32,64,128,160 --reference-steps 3000 \
    --gpu A10 --parallelism 3 --swanlab
```

- 加 `--dry-run` 可预览步数和词元预算，不提交 GPU 训练。批量 1 需 96,000 步，160 可能超过显存上限。
- 汇总和曲线数据保存在 `artifacts/lm/tinystories/sweeps/batch01.json` 和同名 CSV。比较学习曲线时用 `tokens_seen` 作横轴。加 `--reference-steps 0` 可使用完整训练预算。

## 交互式推理

使用 [generate.py](scripts/generate.py) 加载同一数据集和实验名下的检查点。

```bash
uv run modal run --quiet scripts/generate.py \
    --dataset tinystories --run-name baseline --checkpoint best \
    --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --gpu A10
```

`--quiet` 关闭 Modal 的进度动画，避免干扰终端输入。在终端输入一行提示词，例如 `Once upon a time`，按回车后才会请求远程 GPU。程序输出续写内容，遇到结束符或达到生成上限后退出。

| 参数 | 用法 |
| --- | --- |
| `--checkpoint` | `best` 加载最佳权重，`step_2000` 加载第 2,000 步的检查点 |
| `--max-new-tokens` | 最多生成的词元数，不含提示词 |
| `--temperature` | 温度越低，采样越集中。设为 `0` 使用贪心解码 |
| `--top-p` | 保留累计概率达到阈值的最小候选集合。设为 `1` 关闭过滤 |

完整参数可通过 `uv run modal run scripts/train_lm.py --help` 和 `uv run modal run scripts/generate.py --help` 查看。
