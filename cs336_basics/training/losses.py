"""语言模型训练的损失函数。"""

import torch


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """沿最后一维计算交叉熵，对所有样本位置取平均。"""
    if logits.dtype in (torch.float16, torch.bfloat16):
        # 需要将 logits 转换为 float32，以避免后续出现溢出。
        logits = logits.float()

    # 分子和分母使用同一个平移量，避免指数运算上溢。
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_normalizer = shifted.exp().sum(dim=-1).log()
    target_scores = shifted.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    return (log_normalizer - target_scores).mean()
