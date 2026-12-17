r"""The Trainning Script

uv run modal run scripts/train_lm.py \
    --dataset tinystories --run-name baseline \
    --gpu A10 --cpu 2.0 --memory 8192 \
    --batch-size 32 --context-length 256 \
    --d-model 512 --num-layers 4 --num-heads 16 --norm pre --pos-emb rope --ffn swiglu \
    --rope-theta 10000.0 --max-steps 40000 --stop-step 0 \
    --max-lr 0.001 --min-lr 0.0001 --warmup-steps 1000 \
    --beta1 0.9 --beta2 0.95 --eps 1e-8 --weight-decay 0.1 \
    --max-l2-norm 1.0 --log-interval 100 \
    --eval-interval 500 --eval-batches 20 \
    --checkpoint-interval 2000 --keep-last 0 \
    --seed 42 --no-resume --resume-step 0 --no-bf16 --swanlab

省略 --d-ff 时按前馈网络类型自动计算宽度。--norm 可选 pre、post、none，--pos-emb 可选 rope、none。
训练容器固定加载 swanlab-secret。仅指定 --swanlab 时上传实验指标。

train OWT : --dataset owt
From latest checkpoint : change --no-resume to --resume
From step 200 : --no-resume  --resume-step 200

"""

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cs336_basics.modal_utils import DATA_PATH, SWANLAB_SECRET, VOLUME_MOUNTS, app, build_image, user_volume
from cs336_basics.training.checkpoint import load_checkpoint, save_checkpoint
from cs336_basics.training.data import get_batch
from cs336_basics.training.losses import cross_entropy
from cs336_basics.training.optim import AdamW, get_lr_cosine_schedule, gradient_clipping
from cs336_basics.transformer.layers import resolve_d_ff
from cs336_basics.transformer.model import TransformerLM


BASELINE_ARCH = {"norm": "pre", "pos_emb": "rope", "ffn": "swiglu"}


def architecture_options(d_model: int, d_ff: int | None, norm: str, pos_emb: str, ffn: str) -> dict:
    """在申请 GPU 前检查消融参数，并记录实际使用的前馈层宽度。"""
    if norm not in ("pre", "post", "none"):
        raise ValueError("--norm 必须为 pre、post 或 none")
    if pos_emb not in ("rope", "none"):
        raise ValueError("--pos-emb 必须为 rope 或 none")
    return dict(d_model=d_model, d_ff=resolve_d_ff(d_model, ffn, d_ff), norm=norm, pos_emb=pos_emb, ffn=ffn)


def open_split(folder: Path, split: str, metadata: dict) -> np.memmap:
    """按编码脚本的格式只读映射数据，检查文件是否完整"""
    path = folder / f"{split}.bin"
    if path.stat().st_size != 2 * metadata["splits"][split]["tokens"]:
        raise ValueError(f"词元文件大小与编码报告不符 {path}")
    return np.memmap(path, dtype="<u2", mode="r")


def batch_loss(model, data, batch_size, context_length, device, bf16):
    x, y = get_batch(data, batch_size, context_length, device)
    # 仅对模型前向启用混合精度，交叉熵内部会将半精度输入提升到 FP32。
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16):
        logits = model(x)
    return cross_entropy(logits, y)


@torch.no_grad()
def evaluate(model, data, batch_size, context_length, device, eval_batches, seed, bf16):
    """每次验证使用相同的随机窗口，方便比较不同训练步的损失"""
    model.eval()
    np.random.seed(seed)
    losses = [batch_loss(model, data, batch_size, context_length, device, bf16) for _ in range(eval_batches)]
    model.train()
    return torch.stack(losses).mean().item()


def write_report(path: Path, report: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def step_checkpoints(folder: Path) -> dict[int, Path]:
    """按实际步数排序，排除 best.pt 和未写完的临时文件。"""
    files = {}
    for path in folder.glob("step_*.pt"):
        number = path.stem.removeprefix("step_")
        if number.isdecimal():
            files[int(number)] = path
    return dict(sorted(files.items()))


def record_gpu_peak(report, row, device):
    """累计训练和验证期间的 PyTorch 显存峰值，单位为 GiB。"""
    previous = report.get("gpu_peak_gib", {})
    peak = {
        "allocated": max(previous.get("allocated", 0), torch.cuda.max_memory_allocated(device) / 1024**3),
        "reserved": max(previous.get("reserved", 0), torch.cuda.max_memory_reserved(device) / 1024**3),
    }
    report["gpu_peak_gib"] = row["gpu_peak_gib"] = peak


def save_progress(folder, model, optimizer, report, row, save_step, keep_last):
    """独立保存最佳权重和完整训练状态，只清理旧的分步检查点"""
    step = row["step"]
    improved = "valid_loss" in row and row["valid_loss"] < report.get("best_valid_loss", math.inf)
    if not (save_step or improved):
        return
    if improved:
        tmp = folder / "best.tmp"
        torch.save(model.state_dict(), tmp)
        tmp.replace(folder / "best.pt")
        report.update(best_step=step, best_valid_loss=row["valid_loss"])
    if save_step:
        step_tmp = folder / f"step_{step}.tmp"
        save_checkpoint(model, optimizer, step, step_tmp)
    write_report(folder.parent / "metrics.json", report)
    if save_step:
        step_tmp.replace(folder / f"step_{step}.pt")
    user_volume.commit()
    # 新检查点持久化成功后再清理
    if save_step and keep_last:
        expired = list(step_checkpoints(folder).values())[:-keep_last]
        for path in expired:
            path.unlink()
        if expired:
            user_volume.commit()


@contextmanager
def track_experiment(enabled: bool, name: str, report: dict):
    """按需接入 SwanLab，使用实验 ID 续接同一次训练。"""
    if not enabled:
        yield None
        return

    import swanlab

    run_id = report.get("swanlab_id")
    settings = swanlab.Settings(
        terminal=swanlab.Settings.Terminal(proxy_type="none"),
        probe=swanlab.Settings.Probe(
            hardware=False, runtime=False, requirements=False, git=False, swanlab=False, monitor=False
        ),
    )
    with swanlab.init(
        project="CS336-Assignment1",
        name=f"{report['dataset']}-{name}",
        config={"dataset": report["dataset"], **report["config"]},
        id=run_id,
        resume="must" if run_id else "never",
        settings=settings,
        mode="online",
        on_online_error="raise",
    ) as run:
        report["swanlab_id"] = run.id
        run.define_metric("elapsed_seconds", hidden=True)
        run.define_metric("time/train_loss", x_axis="elapsed_seconds")
        run.define_metric("time/valid_loss", x_axis="elapsed_seconds")
        yield run


def log_metrics(run, row: dict) -> None:
    """同一次上报同时提供步数和时间横轴，验证曲线只记录实际验证点。"""
    metrics = {
        "train/loss": row["train_loss"],
        "train/lr": row["lr"],
        "train/tps": row["tokens_per_second"],
        "elapsed_seconds": row["elapsed_seconds"],
        "time/train_loss": row["train_loss"],
    }
    if "valid_loss" in row:
        metrics["valid/loss"] = row["valid_loss"]
        metrics["time/valid_loss"] = row["valid_loss"]
    run.log(metrics, step=row["step"])


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, secrets=[SWANLAB_SECRET], timeout=86400)
def train_lm(
    dataset: str,
    run_dir: str,
    config: dict,
    resume: bool,
    resume_step: int,
    keep_last: int,
    source_dir: str,
    use_swanlab: bool = False,
    stop_step: int = 0,
    show_progress: bool = True,
) -> dict:
    root = Path("/root") / DATA_PATH
    folder = root / "artifacts/tokenized" / dataset
    metadata = json.loads((folder / "metrics.json").read_text())
    if metadata["dtype"] != "uint16" or metadata["byte_order"] != "little":
        raise ValueError("训练数据应为小端 uint16")
    train_data = open_split(folder, "train", metadata)
    valid_data = open_split(folder, "valid", metadata)
    output = root / run_dir
    checkpoints = output / "checkpoints"
    report_path = output / "metrics.json"
    if not resume and (checkpoints.exists() or (output / "latest.pt").exists() or report_path.exists()):
        raise FileExistsError("实验已存在，请更换 --run-name 或使用 --resume")

    model_args = config["model"]
    model_args["vocab_size"] = metadata["vocab_size"]
    context_length = model_args["context_length"]
    batch_size = config["batch_size"]
    # 初筛可提前结束，学习率仍按完整训练周期调度。
    end_step = stop_step or config["max_steps"]
    seed = config["seed"]
    bf16 = config["bf16"]
    device = torch.device("cuda")
    torch.cuda.init()
    if bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("当前 GPU 不支持原生 BF16，请去掉 --bf16 或更换 GPU")
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    model = TransformerLM(**model_args, device=device)
    optimizer = AdamW(model.parameters(), **config["optimizer"])
    start_step = 0
    elapsed = 0.0
    report = {
        "dataset": dataset,
        "config": config,
        "parameters": sum(p.numel() for p in model.parameters()),
        "history": [],
    }
    if resume or resume_step:
        source = root / source_dir
        available = step_checkpoints(source / "checkpoints")
        if resume_step and resume_step not in available:
            raise FileNotFoundError(f"未保留第 {resume_step} 步，可用步数为 {list(available)}")
        # 兼容旧脚本保存的 latest.pt。
        checkpoint = available[resume_step or max(available)] if available else source / "latest.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError("没有可续训的完整检查点，best.pt 仅包含模型权重")
        report = json.loads((source / "metrics.json").read_text())
        # 未记录精度的旧实验使用 FP32。
        report["config"].setdefault("bf16", False)
        # 早期检查点固定使用 Pre-Norm、RoPE 和 SwiGLU。
        report["config"]["model"] = {**BASELINE_ARCH, **report["config"]["model"]}
        if report["config"] != config or report["dataset"] != dataset:
            raise ValueError("续训请使用原实验的训练配置")
        start_step = load_checkpoint(checkpoint, model, optimizer)
        # 若上次在写完报告后中断，从实际保存的步数重新记录。
        report["history"] = [row for row in report["history"] if row["step"] <= start_step]
        if not report["history"] or report["history"][-1]["step"] != start_step:
            raise ValueError("检查点和报告的步数不一致")
        elapsed = report["history"][-1]["elapsed_seconds"]
        # 只继承恢复步及之前的峰值，避免引入后续步骤的数据。
        report["gpu_peak_gib"] = report["history"][-1].get("gpu_peak_gib", {})
        if resume_step:
            # 从指定步数另开实验，原实验后续的权重和记录保持不变。
            report["resumed_from"] = str(checkpoint.relative_to(root))
            report.pop("swanlab_id", None)
            report.pop("best_step", None)
            report.pop("best_valid_loss", None)
            row = report["history"][-1]
            if "valid_loss" not in row:
                row["valid_loss"] = evaluate(
                    model,
                    valid_data,
                    config.get("eval_batch_size", batch_size),
                    context_length,
                    device,
                    config["eval_batches"],
                    seed,
                    bf16,
                )
            record_gpu_peak(report, row, device)
            checkpoints.mkdir(parents=True, exist_ok=True)
            save_progress(checkpoints, model, optimizer, report, row, True, keep_last)

    if show_progress:
        print(f"{dataset} | {torch.cuda.get_device_name()} | {report['parameters']:,} parameters | step {start_step}")
    model.train()
    last_step = start_step
    loss_sum = torch.zeros((), device=device)
    latest_valid_loss = next((r["valid_loss"] for r in reversed(report["history"]) if "valid_loss" in r), None)
    # 进度条每步刷新，训练指标仍按配置的间隔统计。
    with (
        track_experiment(use_swanlab and start_step < end_step, output.name, report) as run,
        tqdm(
            total=end_step,
            initial=start_step,
            desc=dataset,
            unit="step",
            miniters=1,
            mininterval=0,
            disable=not show_progress,
        ) as progress,
    ):
        started = interval_start = time.perf_counter()
        for step in range(start_step + 1, end_step + 1):
            lr = get_lr_cosine_schedule(step, **config["schedule"])
            for group in optimizer.param_groups:
                group["lr"] = lr

            np.random.seed((seed + step) % 2**32)
            optimizer.zero_grad(set_to_none=True)
            loss = batch_loss(model, train_data, batch_size, context_length, device, bf16)
            loss.backward()
            gradient_clipping(model.parameters(), config["max_l2_norm"])
            optimizer.step()
            loss_sum += loss.detach()

            save = step % config["checkpoint_interval"] == 0 or step == end_step
            validate = step % config["eval_interval"] == 0 or step == end_step
            if not (save or validate or step % config["log_interval"] == 0 or step == 1):
                progress.update(1)
                continue

            count = step - last_step
            train_loss = loss_sum.item() / count
            seconds = time.perf_counter() - interval_start
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"第 {step} 步训练损失异常，保留上次检查点")
            row = dict(
                step=step,
                tokens_seen=step * batch_size * context_length,
                lr=lr,
                train_loss=train_loss,
                tokens_per_second=count * batch_size * context_length / seconds,
            )
            if validate:
                row["valid_loss"] = evaluate(
                    model,
                    valid_data,
                    config.get("eval_batch_size", batch_size),
                    context_length,
                    device,
                    config["eval_batches"],
                    seed,
                    bf16,
                )
                if not math.isfinite(row["valid_loss"]):
                    raise FloatingPointError(f"第 {step} 步验证损失异常，保留上次检查点")
                latest_valid_loss = row["valid_loss"]
            row["elapsed_seconds"] = elapsed + time.perf_counter() - started
            record_gpu_peak(report, row, device)
            report["history"].append(row)
            if run is not None:
                log_metrics(run, row)
            progress.set_postfix(
                loss=f"{train_loss:.4f}",
                val=f"{latest_valid_loss:.4f}" if latest_valid_loss is not None else "-",
                refresh=False,
            )
            progress.update(1)

            if save or validate:
                checkpoints.mkdir(parents=True, exist_ok=True)
                save_progress(checkpoints, model, optimizer, report, row, save, keep_last)
            last_step = step
            loss_sum.zero_()
            interval_start = time.perf_counter()
    return report


def run_training(
    dataset: str,
    run_name: str,
    gpu: str = "A10",
    cpu: float = 2.0,
    memory: int = 8192,
    batch_size: int = 32,
    context_length: int = 256,
    d_model: int = 512,
    num_layers: int = 4,
    num_heads: int = 16,
    d_ff: int | None = None,
    rope_theta: float = 10000.0,
    max_steps: int = 40000,
    stop_step: int = 0,
    max_lr: float = 0.001,
    min_lr: float = 0.0001,
    warmup_steps: int = 1000,
    beta1: float = 0.9,
    beta2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.1,
    max_l2_norm: float = 1.0,
    log_interval: int = 100,
    eval_interval: int = 500,
    eval_batches: int = 20,
    eval_batch_size: int | None = None,
    checkpoint_interval: int = 2000,
    keep_last: int = 0,
    resume_step: int = 0,
    seed: int = 42,
    resume: bool = False,
    swanlab: bool = False,
    show_progress: bool = True,
    norm: str = "pre",
    pos_emb: str = "rope",
    ffn: str = "swiglu",
    bf16: bool = False,
):
    if not 0 <= stop_step <= max_steps:
        raise ValueError("--stop-step 应在 0 和 --max-steps 之间，0 表示完整训练")
    if keep_last < 0 or resume_step < 0 or (resume and resume_step):
        raise ValueError("保留数量和恢复步数应非负，--resume 与 --resume-step 不能同时使用")
    if dataset not in ("tinystories", "owt"):
        raise ValueError("请指定 --dataset tinystories 或 --dataset owt")
    if not run_name or run_name in (".", "..") or Path(run_name).name != run_name:
        raise ValueError("--run-name 应为单个实验目录名")
    if (
        min(
            cpu,
            memory,
            batch_size,
            context_length,
            d_model,
            num_layers,
            num_heads,
            rope_theta,
            max_steps,
            log_interval,
            eval_interval,
            eval_batches,
            checkpoint_interval,
            max_l2_norm,
            eps,
        )
        <= 0
    ):
        raise ValueError("资源、模型维度、训练步数、记录间隔、梯度阈值和 eps 必须为正数")
    architecture = architecture_options(d_model, d_ff, norm, pos_emb, ffn)
    if d_model % num_heads:
        raise ValueError("模型宽度必须能被注意力头数整除")
    if pos_emb == "rope" and (d_model // num_heads) % 2:
        raise ValueError("每个注意力头的维度必须为偶数")
    if not 0 <= warmup_steps < max_steps or not 0 <= min_lr <= max_lr:
        raise ValueError("预热步数或学习率范围无效")
    if not (0 <= beta1 < 1 and 0 <= beta2 < 1 and weight_decay >= 0 and 0 <= seed < 2**32):
        raise ValueError("AdamW 参数或随机种子无效")

    config = dict(
        model=dict(
            context_length=context_length,
            **architecture,
            num_layers=num_layers,
            num_heads=num_heads,
            rope_theta=rope_theta,
        ),
        optimizer=dict(lr=max_lr, betas=[beta1, beta2], eps=eps, weight_decay=weight_decay),
        schedule=dict(
            max_learning_rate=max_lr, min_learning_rate=min_lr, warmup_iters=warmup_steps, cosine_cycle_iters=max_steps
        ),
        batch_size=batch_size,
        bf16=bf16,
        max_steps=max_steps,
        max_l2_norm=max_l2_norm,
        log_interval=log_interval,
        eval_interval=eval_interval,
        eval_batches=eval_batches,
        checkpoint_interval=checkpoint_interval,
        seed=seed,
    )
    # 批量大小实验固定验证批次，保持每次评估使用相同的词元窗口。
    if eval_batch_size is not None and eval_batch_size != batch_size:
        if eval_batch_size <= 0:
            raise ValueError("--eval-batch-size 必须为正数")
        config["eval_batch_size"] = eval_batch_size
    source_dir = Path("artifacts/lm") / dataset / run_name
    run_dir = source_dir.with_name(f"{run_name}-from-{resume_step}") if resume_step else source_dir
    if show_progress:
        print(f"训练目录： {run_dir}", flush=True)
    remote = train_lm.with_options(gpu=gpu, cpu=cpu, memory=memory)
    report = remote.remote(
        dataset,
        str(run_dir),
        config,
        resume,
        resume_step,
        keep_last,
        str(source_dir),
        swanlab,
        stop_step,
        show_progress,
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_report(run_dir / "metrics.json", report)
    if show_progress:
        print(f"训练报告： {run_dir / 'metrics.json'}")
    return report


main = app.local_entrypoint()(run_training)
