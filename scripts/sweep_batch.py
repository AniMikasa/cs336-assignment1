r"""第 31 题。固定训练词元预算，在 Modal 上比较不同 Batch Size。

uv run modal run scripts/sweep_batch.py \
    --sweep-name batch01 --baseline lr_fine_03_lr0.0015 \
    --batch-sizes 1,8,16,32,64,128,160 --reference-steps 3000 \
    --gpu A10 --parallelism 3 --swanlab

基线只提供训练配置。所有组均从头训练，包括原基线的批量大小。
"""

import csv
import json
from pathlib import Path

import train_lm
from sweep_utils import run_sweep


def trial_options(config: dict, batch: int, reference_steps: int) -> dict:
    """保持训练、预热、验证和保存间隔对应的词元数尽量一致。"""
    reference_batch = config["batch_size"]

    def scale(steps: int) -> int:
        return max(1, round(steps * reference_batch / batch)) if steps else 0

    schedule = config["schedule"]
    optimizer = config["optimizer"]
    model = {**train_lm.BASELINE_ARCH, **config["model"]}
    model.pop("vocab_size")  # 训练入口从编码报告读取词表大小。
    return dict(
        **model,
        batch_size=batch,
        max_steps=scale(config["max_steps"]),
        stop_step=scale(reference_steps),
        warmup_steps=scale(schedule["warmup_iters"]),
        max_lr=schedule["max_learning_rate"],
        min_lr=schedule["min_learning_rate"],
        beta1=optimizer["betas"][0],
        beta2=optimizer["betas"][1],
        eps=optimizer["eps"],
        weight_decay=optimizer["weight_decay"],
        max_l2_norm=config["max_l2_norm"],
        log_interval=scale(config["log_interval"]),
        eval_interval=scale(config["eval_interval"]),
        eval_batch_size=config.get("eval_batch_size", reference_batch),
        eval_batches=config["eval_batches"],
        checkpoint_interval=scale(config["checkpoint_interval"]),
        seed=config["seed"],
    )


def export_curves(folder: Path, runs: list[dict], path: Path) -> None:
    """从各组报告截取本轮预算内的曲线，按累计词元数进行比较。"""
    fields = ["batch_size", "step", "tokens_seen", "elapsed_seconds", "train_loss", "valid_loss", "lr"]
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for run in runs:
            if "valid_loss" not in run:
                continue
            options = run["options"]
            report = folder / options["run_name"] / "metrics.json"
            for row in json.loads(report.read_text(encoding="utf-8"))["history"]:
                if row["step"] <= run["step"]:
                    writer.writerow({"batch_size": options["batch_size"], **row})


@train_lm.app.local_entrypoint()
def sweep_batch(
    sweep_name: str,
    dataset: str = "tinystories",
    baseline: str = "lr_fine_03_lr0.0015",
    batch_sizes: str = "1,8,16,32,64,128,160",
    reference_steps: int = 3000,
    parallelism: int = 3,
    gpu: str = "A10",
    cpu: float = 2.0,
    memory: int = 8192,
    swanlab: bool = False,
    dry_run: bool = False,
):
    """reference_steps 按基线的步数计算，设为 0 跑完整预算。"""
    if dataset not in ("tinystories", "owt"):
        raise ValueError("请选择 tinystories 或 owt")
    for name in (sweep_name, baseline):
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("实验组和基线名称必须是单个目录名")
    sizes = [int(item) for item in batch_sizes.split(",")]
    if min(sizes) < 1 or len(set(sizes)) != len(sizes) or min(parallelism, cpu, memory) <= 0:
        raise ValueError("批量大小必须为互异正整数，并发数和资源申请必须为正数")

    folder = Path("artifacts/lm") / dataset
    summary = folder / "sweeps" / f"{sweep_name}.json"
    report = json.loads((folder / baseline / "metrics.json").read_text(encoding="utf-8"))
    config = report["config"]
    target = reference_steps or config["max_steps"]
    if report["dataset"] != dataset or not 0 < target <= config["max_steps"]:
        raise ValueError("请核对基线数据集及目标步数")
    runs = []
    print("Batch   预热步数   训练步数   调度步数   训练词元数   GPU")
    for batch in sizes:
        options = trial_options(config, batch, target)
        options.update(
            dataset=dataset, run_name=f"{sweep_name}_bs{batch}", swanlab=swanlab, gpu=gpu, cpu=cpu, memory=memory
        )
        runs.append(dict(options=options, status="pending"))
        tokens = batch * options["context_length"] * options["stop_step"]
        print(
            f"{batch:5} {options['warmup_steps']:9} {options['stop_step']:9} {options['max_steps']:9} "
            f"{tokens:12,}   {gpu}"
        )
    if dry_run:
        return
    if summary.exists():
        raise FileExistsError(f"{summary} 已存在，请更换 --sweep-name")
    summary.parent.mkdir(parents=True, exist_ok=True)
    run_sweep(runs, summary, parallelism, batch=True)
    curves = summary.with_suffix(".csv")
    export_curves(folder, runs, curves)
    print(f"曲线数据 {curves}")
