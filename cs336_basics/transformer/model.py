"""Transformer Block and Transformer LM"""

import torch
from torch import nn

from .attention import MultiHeadSelfAttention, RotaryPositionalEmbedding
from .layers import Embedding, Linear, RMSNorm, SiLUFFN, SwiGLU


class TransformerBlock(nn.Module):
    """Transformer 块实现"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int | None = None,
        *,
        rope: RotaryPositionalEmbedding | None = None,
        norm: str = "pre",
        ffn: str = "swiglu",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if norm not in ("pre", "post", "none"):
            raise ValueError("norm 必须为 pre、post 或 none")
        if ffn not in ("swiglu", "silu"):
            raise ValueError("ffn 必须为 swiglu 或 silu")
        self.norm = norm
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        self.attn = MultiHeadSelfAttention(d_model, num_heads, rope=rope, device=device, dtype=dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        ffn_class = SwiGLU if ffn == "swiglu" else SiLUFFN
        self.ffn = ffn_class(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        if self.ln1 is None or self.ln2 is None:
            x = x + self.attn(x, token_positions)
            return x + self.ffn(x)
        if self.norm == "post":
            # 后置归一化在每次残差相加后执行，对应公式（27）、（28）。
            x = self.ln1(x + self.attn(x, token_positions))
            return self.ln2(x + self.ffn(x))
        x = x + self.attn(self.ln1(x), token_positions)
        return x + self.ffn(self.ln2(x))


class TransformerLM(nn.Module):
    """Transformer LM 实现"""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int | None,
        rope_theta: float,
        *,
        norm: str = "pre",
        pos_emb: str = "rope",
        ffn: str = "swiglu",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if pos_emb not in ("rope", "none"):
            raise ValueError("pos_emb 必须为 rope 或 none")
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        # NoPE 跳过旋转位置编码，注意力层仍会构造因果掩码。
        rope = None
        if pos_emb == "rope":
            rope = RotaryPositionalEmbedding(rope_theta, d_model // num_heads, context_length, device=device)
        self.layers = nn.ModuleList(
            TransformerBlock(d_model, num_heads, d_ff, rope=rope, norm=norm, ffn=ffn, device=device, dtype=dtype)
            for _ in range(num_layers)
        )
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype) if norm != "none" else None
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        seq_len = token_ids.shape[-1]
        if seq_len > self.context_length:
            raise ValueError("Input sequence exceeds the model context length")
        # 未指定位置时，注意力层会复用因果掩码的位置索引。
        x = self.token_embeddings(token_ids)
        for block in self.layers:
            x = block(x, token_positions)
        if self.ln_final is not None:
            x = self.ln_final(x)
        return self.lm_head(x)
