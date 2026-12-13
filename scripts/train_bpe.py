import argparse
import json
import os
import pickle
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import modal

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


class TrainingReport:
    """Time training stages and print progress without background sampling."""

    def __init__(self, config):
        self.config = config
        self.timings = {}
        self.stats = {}
        self.stage = None
        self.since = time.perf_counter()

    def __call__(self, event, **data):
        now = time.perf_counter()
        elapsed = now - self.since
        if event == "progress":
            print(f"Chunks {data['chunks_done']}/{self.config['num_chunks']} | {elapsed:.1f}s", flush=True)
            return
        if event == "merge_progress":
            print(f"Merges {data['merges']}/{self.stats['target_merges']} | {elapsed:.1f}s", flush=True)
            return
        if self.stage is not None:
            self.timings[self.stage] = elapsed
        self.stage, self.since = event, now
        if event == "pretokenization":
            self.config.update(data)
        else:
            self.stats.update(data)
        if event != "done":
            print(f"[{event}] {data or ''}", flush=True)

    def summary(self, vocab, merges):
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
        total = sum(v for k, v in self.timings.items() if k != "serialization")
        print("\nBPE training summary")
        for stage, seconds in self.timings.items():
            ratio = f"{seconds / total:.1%}" if total and stage != "serialization" else ""
            print(f"{stage:24} {seconds:10.3f}s  {ratio}")
        print(f"Training: {total:.3f}s")
        print("Results:", results)
        return dict(
            config=self.config,
            timing_seconds=dict(self.timings, total_training=total),
            results=results,
        )


def run_training(inputs, output, vocab_size, special_tokens, workers, chunk_size_mb, log_interval, dataset=None):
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
        )
        print("BPE training:", {k: v for k, v in config.items() if k not in ("num_workers", "num_chunks")}, flush=True)
        report = TrainingReport(config)
        vocab, merges = train_bpe(
            input_path=corpus,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            num_processes=workers,
            chunk_size_mb=chunk_size_mb,
            report=report,
            log_interval=log_interval,
        )
        report("serialization")
        for filename, value in (("vocab.pkl", vocab), ("merges.pkl", merges)):
            with (output / filename).open("wb") as file:
                pickle.dump(value, file, protocol=pickle.HIGHEST_PROTOCOL)
        report("done")

    summary = report.summary(vocab, merges)
    (output / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Artifacts saved to {output}", flush=True)


@app.function(image=build_image(), volumes=VOLUME_MOUNTS)
def train_remote(dataset: str, chunk_size_mb: int, log_interval: int, workers: int):
    filename, vocab_size = DATASETS[dataset]
    root = Path("/root") / DATA_PATH
    run_training(
        [root / filename],
        root / "artifacts/bpe" / dataset,
        vocab_size,
        ["<|endoftext|>"],
        workers,
        chunk_size_mb,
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
    train.remote(dataset, chunk_size_mb, log_interval, num_processes)

    # Volume-relative report paths mirror the local layout.
    output = Path("artifacts/bpe") / dataset
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "metrics.json"
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        temp_path = Path(tmp) / report_path.name
        with temp_path.open("wb") as file:
            for chunk in user_volume.read_file(report_path.as_posix()):
                file.write(chunk)
        temp_path.replace(report_path)
    print(f"Report saved locally to {report_path}")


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
        args.log_interval,
        args.dataset,
    )


if __name__ == "__main__":
    main()
