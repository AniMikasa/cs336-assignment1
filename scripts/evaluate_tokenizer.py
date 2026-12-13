"""CS336 7(a–c). Run with uv run modal run scripts/evaluate_tokenizer.py."""

import json
import random
import time
from collections.abc import Iterator
from pathlib import Path
from statistics import median

from cs336_basics.modal_utils import DATA_PATH, VOLUME_MOUNTS, app, build_image, user_volume
from cs336_basics.tokenizer.tokenizer import Tokenizer

EOT = "<|endoftext|>"
MIB = 1024**2
PILE_BYTES = 825 * 10**9
VALIDATION = {
    "tinystories": "TinyStoriesV2-GPT4-valid.txt",
    "owt": "owt_valid.txt",
}
REPORT = Path("artifacts/tokenizer_experiments/metrics.json")


def documents(path: Path) -> Iterator[bytes]:
    """Yield documents between markers, skipping potentially truncated file edges."""
    marker = EOT.encode()
    with path.open("rb") as source:
        pending = b""
        seen_marker = False
        while block := source.read(MIB):
            parts = (pending + block).split(marker)
            pending = parts.pop()
            for doc in parts:
                if seen_marker and doc.strip():
                    yield doc
                seen_marker = True


def select_samples(path: Path, num_docs: int, seed: int, target_bytes: int):
    """Uniform reservoir sample for compression and a separate prefix for timing."""
    rng = random.Random(seed)
    sample = []
    benchmark = []
    size = 0
    for index, doc in enumerate(documents(path)):
        if size < target_bytes:
            benchmark.append(doc.decode("utf-8"))
            size += len(doc)
        slot = index if index < num_docs else rng.randrange(index + 1)
        if slot < num_docs:
            entry = (index, doc.decode("utf-8"))
            if index < num_docs:
                sample.append(entry)
            else:
                sample[slot] = entry

    if len(sample) < num_docs:
        raise ValueError(f"{path}: only {len(sample)} complete documents, requested {num_docs}")
    return sample, benchmark, size


def compression(texts: list[str], tokenizer: Tokenizer) -> dict:
    byte_count = sum(len(text.encode("utf-8")) for text in texts)
    token_count = sum(len(tokenizer.encode(text)) for text in texts)
    return {"bytes": byte_count, "tokens": token_count, "bytes_per_token": byte_count / token_count}


def benchmark_encoding(tokenizer: Tokenizer, texts: list[str], size: int, repeats: int) -> dict:
    # Encode one document at a time. File I/O and UTF-8 decoding are outside the timer.
    def encode_all():
        return sum(len(tokenizer.encode(text)) for text in texts)

    tokens = encode_all()  # One untimed warm-up.
    durations = []
    for i in range(repeats):
        start = time.perf_counter()
        count = encode_all()
        elapsed = time.perf_counter() - start
        if count != tokens:
            raise RuntimeError("Token count changed between benchmark runs")
        durations.append(elapsed)
        print(f"Run {i + 1}/{repeats}: {elapsed:.3f} s", flush=True)

    seconds = median(durations)
    rate = size / seconds
    return {
        "documents": len(texts),
        "bytes": size,
        "tokens": tokens,
        "runs_seconds": durations,
        "median_seconds": seconds,
        "bytes_per_second": rate,
        "mib_per_second": rate / MIB,
        "tokens_per_second": tokens / seconds,
        "pile_hours": PILE_BYTES / rate / 3600,
    }


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, cpu=1, memory=2048, timeout=1800)
def evaluate(num_docs: int, seed: int, benchmark_size_mb: int, repeats: int) -> dict:
    root = Path("/root") / DATA_PATH
    tokenizers = {}
    for name in VALIDATION:
        folder = root / "artifacts/bpe" / name
        tokenizers[name] = Tokenizer.from_files(
            str(folder / "vocab.pkl"), str(folder / "merges.pkl"), special_tokens=[EOT]
        )

    results = {
        "config": {
            "num_docs": num_docs,
            "seed": seed,
            "benchmark_size_mib": benchmark_size_mb,
            "repeats": repeats,
            "warmups": 1,
            "pile_bytes": PILE_BYTES,
            "vocab_sizes": {name: len(tok.vocab) for name, tok in tokenizers.items()},
            "validation_files": VALIDATION,
            "sampling": "Nonempty documents between EOT markers, excluding markers and file edges",
        },
        "sample_indices": {},
        "compression": {},
        "throughput": {},
    }
    for dataset, filename in VALIDATION.items():
        print(f"Sampling {filename}", flush=True)
        sample, texts, size = select_samples(root / filename, num_docs, seed, benchmark_size_mb * MIB)
        results["sample_indices"][dataset] = [i for i, _ in sample]
        docs = [doc for _, doc in sample]
        results["compression"][dataset] = {name: compression(docs, tok) for name, tok in tokenizers.items()}
        print(f"Benchmarking {dataset} on {size / MIB:.2f} MiB", flush=True)
        results["throughput"][dataset] = benchmark_encoding(tokenizers[dataset], texts, size, repeats)

    save_report(root / REPORT, results)
    user_volume.commit()
    return results


def save_report(path: Path, results: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@app.local_entrypoint()
def main(num_docs: int = 10, seed: int = 42, benchmark_size_mb: int = 10, repeats: int = 3):
    if min(num_docs, benchmark_size_mb, repeats) <= 0:
        raise ValueError("Document count, benchmark size and repeats must be positive")
    results = evaluate.remote(num_docs, seed, benchmark_size_mb, repeats)
    save_report(REPORT, results)
    print("\nCompression (bytes/token)")
    print(f"{'Dataset':16} {'TinyStories':>14} {'OWT':>14}")
    for dataset, row in results["compression"].items():
        print(f"{dataset:16} {row['tinystories']['bytes_per_token']:14.4f} {row['owt']['bytes_per_token']:14.4f}")
    print("\nSingle-process encoding on matching validation data")
    print(f"{'Tokenizer':16} {'MiB/s':>12} {'tokens/s':>14} {'Pile hours':>14}")
    for name, stats in results["throughput"].items():
        print(
            f"{name:16} {stats['mib_per_second']:12.3f} {stats['tokens_per_second']:14,.0f} {stats['pile_hours']:14.2f}"
        )
    print(f"Local report: {REPORT}")
