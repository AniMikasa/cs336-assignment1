import argparse
import cProfile
import csv
import json
import multiprocessing as mp
import os
import pickle
import shutil
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import modal
import psutil

from cs336_basics.modal_utils import DATA_PATH, VOLUME_MOUNTS, app, build_image, user_volume
from cs336_basics.tokenizer.pretokenization import DEFAULT_CHUNK_SIZE_MB
from cs336_basics.tokenizer.trainer import train_bpe


def combine_files(
    input_paths: list[Path],
    output_path: Path,
):
    """Combine multiple text files into one corpus."""

    with open(output_path, "wb") as output:
        for i, path in enumerate(input_paths):
            with open(path, "rb") as source:
                shutil.copyfileobj(source, output)

                # Add a newline if two files would otherwise
                # be joined without a text boundary.
                if i < len(input_paths) - 1:
                    source.seek(0, os.SEEK_END)

                    if source.tell() > 0:
                        source.seek(-1, os.SEEK_END)
                        last_byte = source.read(1)

                        if last_byte not in b" \t\n\r\v\f":
                            output.write(b"\n")


DEFAULT_WORKERS = 4
DATASETS = {
    "tinystories": ("TinyStoriesV2-GPT4-train.txt", 10_000),
    "owt": ("owt_train.txt", 32_000),
}
MIB = 1024**2
INTERVAL = 0.5


class TrainingReport:
    """Collect stage timings and simultaneous process-memory samples."""

    def __init__(self, stack, output, config):
        self.config = config
        self.timings = {}
        self.stats = {}
        self.processes = {}
        self.stage_peaks = {}
        self.complete_pss = True
        self.main = psutil.Process()
        self.workers = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.memory_csv = csv.writer(stack.enter_context((output / "memory.csv").open("w", newline="")))
        self.memory_csv.writerow(["time_s", "stage", "process", "pid", "rss_mib", "pss_mib", "cpu_percent"])
        self.merge_csv = csv.writer(stack.enter_context((output / "merge.csv").open("w", newline="")))
        self.merge_csv.writerow(
            [
                "time_s",
                "merges",
                "vocab_size",
                "active_pairs",
                "heap_size",
                "pair_versions",
                "indexed_pairs",
                "main_rss_mib",
                "merges_per_sec",
            ]
        )
        self.stage = "startup"
        self.start = self.since = time.perf_counter()
        self.thread = threading.Thread(target=self.monitor, daemon=True)
        self.thread.start()
        stack.callback(self.close)

    def monitor(self):
        while not self.stop.wait(INTERVAL):
            with self.lock:
                if self.stage != "done":
                    self.sample()

    def close(self):
        self.stop.set()
        self.thread.join()

    def sample(self):
        elapsed = time.perf_counter() - self.start
        rss_sum = pss_sum = 0
        for i, process in enumerate([self.main, *self.workers]):
            try:
                try:
                    info = process.memory_full_info()
                except (psutil.AccessDenied, NotImplementedError, PermissionError):
                    info = process.memory_info()
                cpu = process.cpu_percent()
            except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
                continue
            name = "main" if i == 0 else f"worker_{i - 1}"
            rss = info.rss / MIB
            pss = getattr(info, "pss", None)
            # The first non-blocking cpu_percent call only establishes a baseline.
            if process.pid not in self.processes:
                cpu = None
            peak = self.processes.setdefault(
                process.pid, dict(process=name, pid=process.pid, peak_rss=0, peak_pss=None)
            )
            peak["peak_rss"] = max(peak["peak_rss"], rss)
            rss_sum += rss
            if pss is None:
                self.complete_pss = False
            else:
                pss /= MIB
                pss_sum += pss
                peak["peak_pss"] = max(peak["peak_pss"] or 0, pss)
            self.memory_csv.writerow([round(elapsed, 6), self.stage, name, process.pid, rss, pss, cpu])
        peaks = self.stage_peaks.setdefault(self.stage, {"rss": 0, "pss": 0})
        peaks["rss"] = max(peaks["rss"], rss_sum)
        peaks["pss"] = max(peaks["pss"], pss_sum)

    def __call__(self, event, **data):
        if event == "progress":
            print(f"Chunks {data['chunks_done']}/{self.config['num_chunks']}", flush=True)
            return
        if event == "merge_progress":
            now = time.perf_counter()
            speed = data["merges"] / max(now - self.since, 1e-9)
            rss = self.main.memory_info().rss / MIB
            self.merge_csv.writerow(
                [
                    now - self.start,
                    data["merges"],
                    data["vocab_size"],
                    data["active_pairs"],
                    data["heap_size"],
                    data["pair_versions"],
                    data["indexed_pairs"],
                    rss,
                    speed,
                ]
            )
            print(
                f"Merges {data['merges']}/{self.stats['target_merges']} | pairs {data['active_pairs']} | "
                f"heap {data['heap_size']} | main RSS {rss:.1f} MiB | {speed:.1f} merges/s",
                flush=True,
            )
            return
        with self.lock:
            if event == "workers_started":
                # Exclude the multiprocessing resource tracker and unrelated children.
                for child in sorted(mp.active_children(), key=lambda p: p.pid):
                    if "PoolWorker" in child.name:
                        try:
                            self.workers.append(psutil.Process(child.pid))
                        except psutil.NoSuchProcess:
                            continue
                self.sample()
                return
            self.sample()
            if event == "workers_finished":
                self.workers.clear()
                return
            now = time.perf_counter()
            self.timings[self.stage] = now - self.since
            self.stage, self.since = event, now
            if event == "pretokenization":
                self.config.update(data)
            else:
                self.stats.update(data)
            if event != "done":
                print(f"[{event}] {data or ''}", flush=True)

    def summary(self, vocab, merges):
        metric = "pss" if self.complete_pss else "rss"
        peaks = {k: v[metric] for k, v in self.stage_peaks.items()}
        processes = list(self.processes.values())
        longest_id = max(vocab, key=lambda i: len(vocab[i]))
        longest = vocab[longest_id]
        results = dict(
            self.stats,
            vocab_size=len(vocab),
            num_merges=len(merges),
            longest_token_id=longest_id,
            longest_token=longest.decode(errors="replace"),
            longest_token_bytes=len(longest),
            longest_token_hex=longest.hex(),
        )
        total = sum(v for k, v in self.timings.items() if k not in ("startup", "serialization"))
        pre = self.timings.get("pretokenization")
        merging = self.timings.get("merging")
        performance = {
            "pretokenization_mib_per_sec": self.config["input_size_bytes"] / MIB / pre if pre else None,
            "merges_per_sec": len(merges) / merging if merging else None,
        }
        memory = dict(
            sampling_interval_seconds=INTERVAL,
            metric=metric,
            peak_total=max(peaks.values()),
            stage_peaks=peaks,
            main=processes[0],
            workers=processes[1:],
        )
        print("\nBPE training summary")
        for stage, seconds in self.timings.items():
            ratio = f"{seconds / total:.1%}" if total and stage not in ("startup", "serialization") else ""
            print(f"{stage:24} {seconds:10.3f}s  {ratio}")
        print(f"Training: {total:.3f}s | Peak sampled total {metric.upper()}: {memory['peak_total']:.1f} MiB")
        for process in processes:
            print(
                f"{process['process']} PID {process['pid']} | peak RSS {process['peak_rss']:.2f} MiB | "
                f"peak PSS {process['peak_pss']:.2f} MiB"
                if process["peak_pss"] is not None
                else f"{process['process']} PID {process['pid']} | peak RSS {process['peak_rss']:.2f} MiB"
            )
        print("Stage peaks (MiB):", peaks)
        print("Results:", results)
        print("Performance:", performance)
        return dict(
            config=self.config,
            timing_seconds=dict(self.timings, total_training=total),
            memory_mib=memory,
            results=results,
            performance=performance,
        )


def run_training(
    inputs, output, vocab_size, special_tokens, workers, chunk_size_mb, profile, log_interval, dataset=None
):
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    if min(vocab_size, workers, chunk_size_mb, log_interval) <= 0:
        raise ValueError("Vocabulary size, workers, chunk size and log interval must be positive.")

    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        corpus = inputs[0]
        if len(inputs) > 1:
            corpus = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "combined.txt"
            combine_files(inputs, corpus)
        config = dict(
            environment="local" if modal.is_local() else "modal",
            dataset=dataset or "custom",
            inputs=list(map(str, inputs)),
            input_size_bytes=corpus.stat().st_size,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            requested_workers=workers,
            num_workers=0,
            num_chunks=0,
            chunk_size_mb=chunk_size_mb,
            log_interval=log_interval,
            profile_scope="main" if profile else None,
        )
        print("BPE training:", {k: v for k, v in config.items() if k not in ("num_workers", "num_chunks")}, flush=True)
        profiler = cProfile.Profile() if profile else None
        report = TrainingReport(stack, output, config)
        if profiler:
            profiler.enable()
        try:
            vocab, merges = train_bpe(
                input_path=corpus,
                vocab_size=vocab_size,
                special_tokens=special_tokens,
                num_processes=workers,
                chunk_size_mb=chunk_size_mb,
                report=report,
                log_interval=log_interval,
            )
        finally:
            if profiler:
                profiler.disable()

        report("serialization")
        for filename, value in (("vocab.pkl", vocab), ("merges.pkl", merges)):
            with (output / filename).open("wb") as file:
                pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
        report("done")

    if profiler:
        profiler.dump_stats(str(output / "profile.prof"))
    summary = report.summary(vocab, merges)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Artifacts saved to {output}", flush=True)


@app.function(image=build_image(), volumes=VOLUME_MOUNTS)
def train_remote(dataset: str, profile: bool, chunk_size_mb: int, log_interval: int, workers: int):
    filename, vocab_size = DATASETS[dataset]
    root = Path("/root") / DATA_PATH
    run_training(
        [root / filename],
        root / "artifacts/bpe" / dataset,
        vocab_size,
        ["<|endoftext|>"],
        workers,
        chunk_size_mb,
        profile,
        log_interval,
        dataset,
    )
    user_volume.commit()
    print("Volume committed successfully.")


@app.local_entrypoint()
def modal_main(
    dataset: str,
    num_processes: int = DEFAULT_WORKERS,
    memory: int = 4096,
    profile: bool = False,
    chunk_size_mb: int = DEFAULT_CHUNK_SIZE_MB,
    log_interval: int = 500,
):
    """Request one CPU core per configured worker and specify memory in MiB."""
    if dataset not in DATASETS:
        raise ValueError("Use --dataset tinystories or --dataset owt")
    if min(num_processes, memory, chunk_size_mb, log_interval) <= 0:
        raise ValueError("Worker count, memory, chunk size and log interval must be positive.")
    timeout = 1800 if dataset == "tinystories" else 43200
    print(f"Modal request: {num_processes} workers, {num_processes} CPU cores, {memory} MiB")
    train = train_remote.with_options(cpu=num_processes, memory=memory, timeout=timeout)
    train.remote(dataset, profile, chunk_size_mb, log_interval, num_processes)

    # Volume-relative report paths mirror the local layout.
    output = Path("artifacts/bpe") / dataset
    output.mkdir(parents=True, exist_ok=True)
    reports = ["metrics.json", "memory.csv", "merge.csv"]
    if profile:
        reports.append("profile.prof")
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        for name in reports:
            with (Path(tmp) / name).open("wb") as file:
                for chunk in user_volume.read_file((output / name).as_posix()):
                    file.write(chunk)
        for name in reports:
            (Path(tmp) / name).replace(output / name)
    print(f"Reports saved locally to {output}: {', '.join(reports)}")


def main():
    parser = argparse.ArgumentParser(description="Train a byte-level BPE tokenizer locally.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", type=Path)
    source.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--special-tokens", nargs="+", default=["<|endoftext|>"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num-processes", type=int)
    parser.add_argument(
        "--chunk-size-mb",
        type=int,
        default=DEFAULT_CHUNK_SIZE_MB,
        help="Target chunk size in MiB, aligned to special tokens.",
    )
    parser.add_argument("--profile", action="store_true", help="Save main process cProfile stats.")
    parser.add_argument("--log-interval", type=int, default=500, help="Report every N merges.")
    args = parser.parse_args()
    inputs = args.input
    output = Path("artifacts/bpe")
    default_vocab = 10000
    if args.dataset:
        filename, default_vocab = DATASETS[args.dataset]
        inputs = [DATA_PATH / filename]
        output /= args.dataset
    workers = args.num_processes
    if workers is None:
        workers = DEFAULT_WORKERS if args.dataset else (os.cpu_count() or 1)
    run_training(
        inputs,
        args.output_dir or output,
        default_vocab if args.vocab_size is None else args.vocab_size,
        args.special_tokens,
        workers,
        args.chunk_size_mb,
        args.profile,
        args.log_interval,
        args.dataset,
    )


if __name__ == "__main__":
    main()
