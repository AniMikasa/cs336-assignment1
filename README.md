# CS336 Assignment 1 

本仓库实现了字节级 BPE 分词器和 Transformer 语言模型，支持在 Modal 上使用 TinyStories 或 OpenWebText（OWT）训练模型，并在本地终端交互式续写文本。

[课程说明](Assignment1.md) · [作业原文](cs336_assignment1_basics.pdf) · [中文题目与解答](writeup.md)

## 目录结构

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
│   └── generate.py            # 单轮交互式推理
├── artifacts/           # 本地实验报告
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

训练产物保存在云端 `/root/data/artifacts/lm/<dataset>/<run-name>/`。

- `checkpoints/best.pt` 保存验证损失最低时的模型权重。
- `checkpoints/step_<步数>.pt` 保存模型、优化器状态和已完成步数。
- `metrics.json` 记录配置、损失、耗时、吞吐量和显存峰值。训练正常结束后，报告自动保存到本地 `artifacts/lm/<dataset>/<run-name>/`。

续训时保留原命令的训练配置，追加 `--resume` 从最新完整检查点继续，或追加 `--resume-step 2000` 从第 2,000 步另开实验。两者只能选一个。

## 交互式推理

使用 [generate.py](scripts/generate.py) 加载同一数据集和实验名下的检查点。

```bash
uv run modal run scripts/generate.py \
    --dataset tinystories --run-name baseline --checkpoint best \
    --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --gpu A10
```

在终端输入一行提示词，例如 `Once upon a time`，按回车后才会请求远程 GPU。程序只输出续写内容，遇到结束符或达到生成上限后退出。

| 参数 | 用法 |
| --- | --- |
| `--checkpoint` | `best` 加载最佳权重，`step_2000` 加载第 2,000 步的检查点 |
| `--max-new-tokens` | 最多生成的词元数，不含提示词 |
| `--temperature` | 温度越低，采样越集中。设为 `0` 使用贪心解码 |
| `--top-p` | 保留累计概率达到阈值的最小候选集合。设为 `1` 关闭过滤 |

完整参数可通过 `uv run modal run scripts/train_lm.py --help` 和 `uv run modal run scripts/generate.py --help` 查看。
