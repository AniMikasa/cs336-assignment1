r"""按对数间距并行搜索峰值学习率

uv run modal run scripts/sweep_lr.py \
    --dataset tinystories --sweep-name lr01 --gpu A10 --parallelism 2 \
    --lr-low 0.0003 --lr-high 0.03 --trials 5 --min-lr-ratio 0.1 \
    --max-steps 40000 --stop-step 3000 --warmup-steps 1000 --swanlab

细搜时可指定学习率，并复用配置相同的粗搜结果。

uv run modal run scripts/sweep_lr.py \
    --sweep-name lr_fine --gpu T4 --parallelism 3 --reuse-sweep lr_coarse \
    --rates 0.0007,0.001,0.0015,0.002,0.0025,0.00316227766017,0.005 --swanlab

--stop-step 0 表示每组跑完整周期。每个并发实验使用一张 GPU。
"""

import json
import math
from pathlib import Path

import numpy as np

import train_lm
from sweep_utils import run_sweep


@train_lm.app.local_entrypoint()
def sweep(
    sweep_name: str,
    dataset: str = "tinystories",
    lr_low: float = 0.0003,
    lr_high: float = 0.03,
    trials: int = 5,
    rates: str = "",
    reuse_sweep: str = "",
    min_lr_ratio: float = 0.1,
    parallelism: int = 2,
    max_steps: int = 40000,
    stop_step: int = 3000,
    warmup_steps: int = 1000,
    batch_size: int = 32,
    seed: int = 42,
    gpu: str = "A10",
    cpu: float = 2.0,
    memory: int = 8192,
    swanlab: bool = False,
    norm: str = "pre",
    pos_emb: str = "rope",
    ffn: str = "swiglu",
    d_model: int = 512,
    d_ff: int | None = None,
):
    if dataset not in ("tinystories", "owt"):
        raise ValueError("请选择 tinystories 或 owt")
    if not sweep_name or sweep_name in (".", "..") or Path(sweep_name).name != sweep_name:
        raise ValueError("--sweep-name 应为单个实验组名称")
    if not 0 <= min_lr_ratio <= 1 or parallelism < 1:
        raise ValueError("min-lr-ratio 应在 [0, 1] 内，并发数至少为 1")
    if rates:
        peaks = [float(item) for item in rates.split(",")]
        if not all(0 < lr < math.inf for lr in peaks) or len(set(peaks)) != len(peaks):
            raise ValueError("--rates 应为逗号分隔且不重复的正有限数")
    else:
        if not 0 < lr_low < lr_high < math.inf or trials < 2:
            raise ValueError("对数搜索要求 0 < lr-low < lr-high，且至少两组学习率")
        peaks = [float(f"{rate:.12g}") for rate in np.geomspace(lr_low, lr_high, trials)]
    if not 0 <= warmup_steps < (stop_step or max_steps) <= max_steps or stop_step < 0:
        raise ValueError("初筛应超过预热期，且不能超过完整训练步数")

    architecture = train_lm.architecture_options(d_model, d_ff, norm, pos_emb, ffn)
    folder = Path("artifacts/lm") / dataset
    summary = folder / "sweeps" / f"{sweep_name}.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    if summary.exists():
        raise FileExistsError(f"{summary} 已存在，请更换 --sweep-name")

    previous = {}
    if reuse_sweep:
        if Path(reuse_sweep).name != reuse_sweep:
            raise ValueError("--reuse-sweep 应为已有实验组名称")
        source = summary.with_name(f"{reuse_sweep}.json")
        for row in json.loads(source.read_text(encoding="utf-8"))["runs"]:
            if "valid_loss" in row and row["step"] == (stop_step or max_steps):
                previous[row["options"]["max_lr"]] = row

    runs = []
    for i, peak in enumerate(peaks, start=1):
        options = dict(
            **architecture,
            dataset=dataset,
            run_name=f"{sweep_name}_{i:02d}_lr{peak:g}",
            max_lr=peak,
            min_lr=float(f"{peak * min_lr_ratio:.12g}"),
            max_steps=max_steps,
            stop_step=stop_step,
            warmup_steps=warmup_steps,
            batch_size=batch_size,
            seed=seed,
            gpu=gpu,
            cpu=cpu,
            memory=memory,
            swanlab=swanlab,
        )
        old = previous.get(peak)
        if old is not None:
            # 保留原实验名和续训命令，不复制或覆盖旧检查点。
            # 原始搜索脚本仅支持默认的 512 宽度基线，避免跨架构复用损失。
            prior = {**train_lm.BASELINE_ARCH, "d_model": 512, "d_ff": 1344, **old["options"]}
            if prior != {**options, "run_name": prior["run_name"], "gpu": prior["gpu"]}:
                raise ValueError(f"学习率 {peak} 的历史配置与当前配置不同，请检查搜索参数")
            if prior["gpu"] != gpu:
                print(f"学习率 {peak} 复用 {prior['gpu']} 的结果，耗时和吞吐量请按 GPU 分开比较")
            runs.append({**old, "reused_from": reuse_sweep})
        else:
            runs.append(dict(options=options, status="pending"))

    run_sweep(runs, summary, parallelism)
