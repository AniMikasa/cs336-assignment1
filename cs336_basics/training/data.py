"""从词元 ID 序列中采样训练批次。"""

import numpy as np
import torch


def get_batch(
    dataset: np.ndarray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """随机采样连续的词元序列，返回输入和对应的下一词元目标。"""
    if batch_size <= 0 or context_length <= 0:
        raise ValueError("batch_size and context_length must be postive")
    if dataset.ndim != 1 or len(dataset) <= context_length:
        raise ValueError("dataset must be a vector，and token must be more than context_length")

    # 每段多取一个词元，作为最后一个输入位置的预测目标。
    starts = np.random.randint(0, len(dataset) - context_length, size=batch_size)
    indices = starts[:, None] + np.arange(context_length + 1)
    # 只将采样到的词元转为 int64，避免复制整个数据集。
    tokens = torch.from_numpy(dataset[indices].astype(np.int64, copy=False)).to(device)
    return tokens[:, :-1], tokens[:, 1:]
