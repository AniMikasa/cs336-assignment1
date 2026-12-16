r"""单轮文本续写。先在本地输入提示词，再调用 Modal 生成一次并退出。

uv run modal run --quiet scripts/generate.py \
    --dataset tinystories --run-name baseline --checkpoint best \
    --max-new-tokens 256 --temperature 0.8 --top-p 0.9 --gpu A10

--checkpoint best 加载最佳权重，--checkpoint step_2000 加载第 2000 步的权重。
--temperature 0 使用贪心解码，--top-p 1 关闭核采样过滤。
"""

import json
import math
from pathlib import Path

import torch

from cs336_basics.decoder import generate
from cs336_basics.modal_utils import DATA_PATH, VOLUME_MOUNTS, app, build_image
from cs336_basics.tokenizer.tokenizer import Tokenizer
from cs336_basics.transformer.model import TransformerLM

EOT = "<|endoftext|>"


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=1800)
def complete(
    prompt: str,
    dataset: str,
    run_name: str,
    checkpoint: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    """从训练报告恢复模型配置，只返回新生成的文本。"""
    root = Path("/root") / DATA_PATH / "artifacts"
    run_dir = root / "lm" / dataset / run_name
    report = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    model_args = report["config"]["model"]
    folder = root / "bpe" / dataset
    tokenizer = Tokenizer.from_files(str(folder / "vocab.pkl"), str(folder / "merges.pkl"), special_tokens=[EOT])
    if len(tokenizer.vocab) != model_args["vocab_size"]:
        raise ValueError("分词器词表大小与训练配置不一致")

    # best.pt 直接保存权重，分步检查点还包含优化器状态和步数。
    path = run_dir / "checkpoints" / f"{checkpoint}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = TransformerLM(**model_args)
    model.load_state_dict(state if checkpoint == "best" else state["model"])
    del state
    model.to("cuda").eval()

    input_ids = torch.tensor(tokenizer.encode(prompt), dtype=torch.long, device="cuda")
    eos_token_id = tokenizer.bytes_to_id[EOT.encode()]
    tokens = generate(model, input_ids, max_new_tokens, eos_token_id, temperature, top_p)
    completion = tokens[input_ids.numel() :].tolist()
    if completion and completion[-1] == eos_token_id:
        completion.pop()
    return tokenizer.decode(completion)


@app.local_entrypoint()
def main(
    dataset: str,
    run_name: str,
    checkpoint: str = "best",
    max_new_tokens: int = 256,
    temperature: float = 0.8,
    top_p: float = 0.9,
    gpu: str = "A10",
):
    if dataset not in ("tinystories", "owt"):
        raise ValueError("请指定 --dataset tinystories 或 --dataset owt")
    if not run_name or run_name in (".", "..") or Path(run_name).name != run_name:
        raise ValueError("--run-name 应为单个实验目录名")
    checkpoint = checkpoint.removesuffix(".pt")
    if checkpoint != "best" and not (checkpoint.startswith("step_") and checkpoint[5:].isdecimal()):
        raise ValueError("--checkpoint 应为 best 或 step_步数，例如 step_2000")
    if max_new_tokens <= 0:
        raise ValueError("--max-new-tokens 必须为正数")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("温度必须为非负有限数，top-p 必须在 (0, 1] 内")

    # 等待用户输入期间不启动远程 GPU。
    try:
        prompt = input("请输入提示词，按回车生成：")
    except EOFError:
        return
    if not prompt.strip():
        return
    print("正在请求远程 GPU 并生成文本……", flush=True)
    result = complete.with_options(gpu=gpu).remote(
        prompt, dataset, run_name, checkpoint, max_new_tokens, temperature, top_p
    )
    print("续写结果：")
    print(result)
