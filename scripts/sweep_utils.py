"""学习率与批量大小实验共用的本地并发调度和结果汇总。"""

import shlex
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

import train_lm


def run_trial(options: dict) -> dict:
    """本地线程只负责发起并等待远程调用，训练和保存报告复用单次训练入口。"""
    report = train_lm.run_training(**options, show_progress=False)
    return summarize_trial(report, options)


def summarize_trial(report: dict, options: dict) -> dict:
    last = report["history"][-1]
    result = dict(
        status="completed" if last["step"] == options["max_steps"] else "screened",
        step=last["step"],
        train_loss=last["train_loss"],
        valid_loss=last["valid_loss"],
        best_valid_loss=report["best_valid_loss"],
        best_step=report["best_step"],
        elapsed_seconds=last["elapsed_seconds"],
        tokens_seen=last["tokens_seen"],
        effective_tps=last["tokens_seen"] / last["elapsed_seconds"],
        gpu_peak_gib=last["gpu_peak_gib"],
    )
    if result["status"] == "screened":
        # 保留精确的学习率和原有训练配置，去掉初筛步数限制。
        command = ["uv", "run", "modal", "run", "scripts/train_lm.py", "--resume"]
        for key, value in options.items():
            if key == "stop_step" or value is False:
                continue
            command.append("--" + key.replace("_", "-"))
            if value is not True:
                command.append(str(value))
        result["resume_command"] = shlex.join(command)
    return result


def run_sweep(runs: list[dict], summary: Path, parallelism: int, *, batch: bool = False):
    key = "batch_size" if batch else "max_lr"
    label = "batch" if batch else "lr"
    title = "Batch Sweep" if batch else "LR Sweep"
    pending = [r for r in runs if r["status"] == "pending"]
    workers = min(len(pending), parallelism)
    print(f"复用 {len(runs) - len(pending)} 组，新增 {len(pending)} 组，最多并行 {workers} 组")
    print(f"待训练 {label} {[r['options'][key] for r in pending]}")
    if not pending:
        raise ValueError("所有实验均已有结果，无需重复训练")
    best = min((r for r in runs if "valid_loss" in r), key=lambda r: r["valid_loss"], default=None)
    results = dict(runs=runs, best_run=best["options"]["run_name"] if best else None)
    train_lm.write_report(summary, results)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks = {pool.submit(run_trial, r["options"]): r for r in pending}
        for task in tqdm(as_completed(tasks), total=len(pending), desc=title, unit="trial", mininterval=0):
            row = tasks[task]
            try:
                row.update(task.result())
            except Exception as exc:
                # 一组发散或调用失败时，其余组继续。普通运行错误不能判为学习率发散。
                status = "diverged" if isinstance(exc, FloatingPointError) else "failed"
                if "cuda out of memory" in str(exc).lower():
                    status = "oom"
                row.update(status=status, error=str(exc))
            param = row["options"][key]
            if "valid_loss" in row:
                tqdm.write(f"[完成] {label}={param:g}  step={row['step']}  valid_loss={row['valid_loss']:.4f}")
            else:
                state = {"diverged": "发散", "oom": "显存不足"}.get(row["status"], "失败")
                tqdm.write(f"[{state}] {label}={param:g}  {row['error']}")
            if "valid_loss" in row and (best is None or row["valid_loss"] < best["valid_loss"]):
                best = row
                results["best_run"] = best["options"]["run_name"]
            train_lm.write_report(summary, results)

    print(f"搜索汇总 {summary}")
    if not any("valid_loss" in r for r in pending) or best is None:
        raise RuntimeError("没有成功完成的实验，请检查搜索汇总")
    print(f"终点验证损失最低的实验 {results['best_run']}")
    if "resume_command" in best and not best.get("reused_from"):
        print(best["resume_command"])
