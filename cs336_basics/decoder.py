"""语言模型的温度采样、核采样与自回归解码。"""

import math

import torch

from .transformer.attention import softmax
from .transformer.model import TransformerLM


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """从每行 logits 中采样一个词元，返回形状为 (batch_size, 1) 的词元 ID。"""
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature 必须是非负有限数")
    if not 0 < top_p <= 1:
        raise ValueError("top_p 必须在 (0, 1] 内")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    probs = softmax(logits.float() / temperature, dim=-1)
    if top_p == 1:
        return torch.multinomial(probs, num_samples=1)

    sorted_probs, token_ids = probs.sort(dim=-1, descending=True)
    # 仅当前面词元的累计概率已达到阈值时才丢弃当前词元，保留首次达到阈值的那一项。
    cumulative = sorted_probs.cumsum(dim=-1)
    sorted_probs[..., 1:].masked_fill_(cumulative[..., :-1] >= top_p, 0.0)
    # multinomial 接受未归一化的权重，采样后将排序位置映射回词表 ID。
    index = torch.multinomial(sorted_probs, num_samples=1)
    return token_ids.gather(-1, index)


@torch.no_grad()
def generate(
    model: TransformerLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """续写单条提示，输入形状为 (T,) 或 (1, T)，返回同维数的完整序列，包含提示及生成的结束符。"""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens 不能为负数")
    if input_ids.numel() == 0 or not (input_ids.ndim == 1 or (input_ids.ndim == 2 and input_ids.size(0) == 1)):
        raise ValueError("input_ids 应为一条非空的词元序列")

    tokens = input_ids.reshape(1, -1)
    was_training = model.training
    model.eval()
    try:
        for _ in range(max_new_tokens):
            # 只将最近的上下文送入模型，保留完整序列用于最终输出。
            context = tokens[:, -model.context_length :]
            logits = model(context)[:, -1, :]
            next_token = sample_next_token(logits, temperature, top_p)
            tokens = torch.cat((tokens, next_token), dim=-1)
            if next_token.item() == eos_token_id:
                break
    finally:
        model.train(was_training)

    return tokens.squeeze(0) if input_ids.ndim == 1 else tokens
