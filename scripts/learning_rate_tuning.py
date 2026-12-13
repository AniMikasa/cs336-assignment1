"""复现第 20 题的 SGD 学习率实验。"""

import math

import torch


class SGD(torch.optim.Optimizer):
    """按作业示例使用反平方根衰减的 SGD。"""

    def __init__(self, params, lr: float = 1e-3) -> None:
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                step = state.get("t", 0)
                parameter.add_(parameter.grad, alpha=-group["lr"] / math.sqrt(step + 1))
                state["t"] = step + 1
        return loss


def main() -> None:
    generator = torch.Generator().manual_seed(42)
    initial_weights = 5 * torch.randn((10, 10), generator=generator)
    for lr in (1, 10, 100, 1000):
        weights = torch.nn.Parameter(initial_weights.clone())
        optimizer = SGD([weights], lr=lr)
        print(f"lr={lr}")
        for step in range(10):
            optimizer.zero_grad()
            loss = weights.square().mean()
            print(f"  step={step + 1:2d}  loss={loss.item():.8g}")
            loss.backward()
            optimizer.step()


if __name__ == "__main__":
    main()
