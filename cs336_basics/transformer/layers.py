"""线性层、词元嵌入、RMSNorm 和 SwiGLU 前馈网络。"""

import math
import torch
from torch import nn


class Linear(nn.Module):
    """线性层实现"""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))
        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.weight.T


class Embedding(nn.Module):
    """嵌入层实现"""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """沿最后一维进行均方根归一化，并应用可学习的缩放权重。"""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        # 在平方前提升精度，避免半精度激活值的平方溢出。
        x = x.to(torch.float32)
        mean_square = x.square().mean(dim=-1, keepdim=True)
        normalized = x * torch.rsqrt(mean_square + self.eps)
        return (normalized * self.weight).to(input_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """逐元素应用 SiLU 激活。"""
    return x * torch.sigmoid(x)


def resolve_d_ff(d_model: int, ffn: str, d_ff: int | None = None) -> int:
    """按前馈网络类型选择内层宽度，显式给出的宽度优先。"""
    if ffn not in ("swiglu", "silu"):
        raise ValueError("ffn 必须为 swiglu 或 silu")
    if d_ff is not None:
        if d_ff <= 0:
            raise ValueError("d_ff 必须为正数")
        return d_ff
    if ffn == "silu":
        return 4 * d_model
    # SwiGLU 有三个投影，将 8/3 倍模型宽度取到最接近的正 64 倍数。
    return max(64, 64 * round(d_model / 24))


class SwiGLU(nn.Module):
    """使用三个无偏置线性投影的逐位置前馈网络。"""

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        d_ff = resolve_d_ff(d_model, "swiglu", d_ff)
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))


class SiLUFFN(nn.Module):
    """使用两个无偏置线性投影和 SiLU 激活的非门控前馈网络。"""

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        d_ff = resolve_d_ff(d_model, "silu", d_ff)
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(silu(self.w1(x)))
