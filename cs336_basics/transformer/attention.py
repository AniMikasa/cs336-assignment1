"""RoPE、softmax、缩放点积注意力和多头自注意力。"""

import math

import torch
from torch import nn

from .layers import Linear


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """沿指定维度将输入归一化为概率分布。"""
    # 减去该维度的最大值，避免指数运算上溢。
    shifted = x - x.amax(dim=dim, keepdim=True)
    exp_values = shifted.exp()
    return exp_values / exp_values.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """沿键序列分配注意力权重，掩码为 True 的位置可参与计算。"""
    scores = (query @ key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    if mask is None:
        return softmax(scores, dim=-1) @ value

    scores = scores.masked_fill(~mask, float("-inf"))
    # 整行被屏蔽时先用有限分数计算，再把该行概率清零。
    scores = scores.masked_fill(~mask.any(dim=-1, keepdim=True), 0.0)
    weights = softmax(scores, dim=-1).masked_fill(~mask, 0.0)
    return weights @ value


class RotaryPositionalEmbedding(nn.Module):
    """旋转位置编码实现"""

    def __init__(
        self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None
    ) -> None:
        super().__init__()
        if d_k <= 0 or d_k % 2:
            raise ValueError("d_k must be a positive even number")

        exponents = torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k
        frequencies = theta ** (-exponents)
        positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
        angles = torch.outer(positions, frequencies)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """根据 token 位置查表旋转位置编码，并将其应用于输入张量。"""
        cos = self.cos[token_positions]
        sin = self.sin[token_positions]
        even, odd = x[..., 0::2], x[..., 1::2]
        rotated_even = even * cos - odd * sin
        rotated_odd = even * sin + odd * cos
        return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(x.dtype)


class MultiHeadSelfAttention(nn.Module):
    """使用可选 RoPE 和因果掩码的多头自注意力。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.rope = rope
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.o_proj = Linear(d_model, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = x.shape[-2]
        positions = torch.arange(seq_len, device=x.device)
        mask = positions[None, :] <= positions[:, None]

        # 一次矩阵乘法计算所有头的 Q、K 和 V。
        qkv_weight = torch.cat((self.q_proj.weight, self.k_proj.weight, self.v_proj.weight), dim=0)
        query, key, value = (x @ qkv_weight.T).chunk(3, dim=-1)
        query, key, value = (
            projection.unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)
            for projection in (query, key, value)
        )
        if self.rope is not None:
            rope_positions = positions if token_positions is None else token_positions
            # 在序列维前加入单例头维，让所有头共享位置编号。
            rope_positions = rope_positions.unsqueeze(-2)
            query = self.rope(query, rope_positions)
            key = self.rope(key, rope_positions)

        attended = scaled_dot_product_attention(query, key, value, mask)
        return self.o_proj(attended.transpose(-3, -2).flatten(-2))
