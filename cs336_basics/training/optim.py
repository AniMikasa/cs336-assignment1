"""优化器、学习率调度和梯度裁剪。"""

import math
from collections.abc import Iterable

import torch


@torch.no_grad()
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """按全局 L2 范数原地裁剪梯度"""
    if max_l2_norm < 0:
        raise ValueError("max_l2_norm must be nonnegative")
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return

    # 只汇总每个梯度的范数，避免拼接整个模型的梯度
    norms = [
        torch.linalg.vector_norm(g, dtype=torch.float32 if g.dtype in (torch.float16, torch.bfloat16) else g.dtype)
        for g in grads
    ]
    total_norm = torch.linalg.vector_norm(torch.stack(norms))
    scale = torch.where(total_norm > max_l2_norm, max_l2_norm / (total_norm + 1e-6), 1.0)
    for grad in grads:
        grad.mul_(scale)


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """先线性预热，再余弦退火，达到结束步后保持最小学习率"""
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate

    # 退火进度从预热结束时的 0 增长到整个周期结束时的 1
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    scale = 0.5 * (1 + math.cos(math.pi * progress))
    return min_learning_rate + scale * (max_learning_rate - min_learning_rate)


class AdamW(torch.optim.Optimizer):
    """ AdamW """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        if not lr >= 0 or not eps >= 0 or not weight_decay >= 0:
            raise ValueError("lr, eps and weight_decay must be nonnegative")
        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError("betas must be in [0, 1)")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[param]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(param)
                    state["exp_avg_sq"] = torch.zeros_like(param)
                state["step"] += 1
                step = state["step"]
                first_moment = state["exp_avg"]
                second_moment = state["exp_avg_sq"]

                # 权重衰减使用原始学习率，独立于梯度和矩估计。
                param.mul_(1 - lr * group["weight_decay"])
                first_moment.mul_(beta1).add_(grad, alpha=1 - beta1)
                second_moment.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                step_size = lr * math.sqrt(1 - beta2**step) / (1 - beta1**step)
                denominator = second_moment.sqrt().add_(group["eps"])
                param.addcdiv_(first_moment, denominator, value=-step_size)
        return loss
