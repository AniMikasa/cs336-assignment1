"""CS336 7(d): uv run modal run scripts/encode_dataset.py --dataset tinystories."""

import json
import multiprocessing as mp
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cs336_basics.modal_utils import DATA_PATH, VOLUME_MOUNTS, app, build_image, user_volume
from cs336_basics.tokenizer.pretokenization import find_chunk_boundaries
from cs336_basics.tokenizer.tokenizer import Tokenizer

EOT = "<|endoftext|>"
MIB = 1024**2
FILES = {
    "tinystories": {"train": "TinyStoriesV2-GPT4-train.txt", "valid": "TinyStoriesV2-GPT4-valid.txt"},
    "owt": {"train": "owt_train.txt", "valid": "owt_valid.txt"},
}
OUTPUT = Path("artifacts/tokenized")
_tokenizer: Tokenizer


def init_worker(tokenizer: Tokenizer):
    global _tokenizer
    _tokenizer = tokenizer


def encode_chunk(path: Path, start: int, end: int, verify: bool) -> tuple[bytes, int]:
    with path.open("rb") as source:
        source.seek(start)
        raw = source.read(end - start)
    if len(raw) != end - start:
        raise OSError(f"Short read at {path}:{start}")
    text = raw.decode("utf-8")
    ids = _tokenizer.encode(text)
    if verify and _tokenizer.decode(ids) != text:
        raise ValueError(f"Round-trip check failed at {path}:{start}")
    # The entire vocabulary was checked before starting the pool.
    encoded = np.asarray(ids, dtype="<u2")
    markers = raw.count(EOT.encode())
    if np.count_nonzero(encoded == _tokenizer.bytes_to_id[EOT.encode()]) != markers:
        raise ValueError(f"Special-token count mismatch at {path}:{start}")
    return encoded.tobytes(), markers


def encode_split(pool: ProcessPoolExecutor, path: Path, output: Path, workers: int, chunk_size_mb: int) -> dict:
    started = time.perf_counter()
    with path.open("rb") as source:
        bounds = find_chunk_boundaries(source, chunk_size_mb * MIB, [EOT.encode()])
    chunks = len(bounds) - 1
    if not chunks:
        raise ValueError(f"Empty dataset: {path}")
    if chunks == 1 and bounds[-1] > 2 * chunk_size_mb * MIB:
        raise ValueError(f"No safe split found in {path}; check the document separator")
    print(f"{path.name}: {chunks} chunks", flush=True)

    # Submit a bounded window of offsets. Only the parent writes, in input order.
    pending = deque()
    num_tokens = num_markers = 0
    offsets = iter(enumerate(pairwise(bounds)))
    with output.open("wb") as dest:
        for done in range(1, chunks + 1):
            while len(pending) < 2 * workers:
                task = next(offsets, None)
                if task is None:
                    break
                index, (start, end) = task
                verify = index in (0, chunks // 2, chunks - 1)
                pending.append(pool.submit(encode_chunk, path, start, end, verify))
            data, markers = pending.popleft().result()
            dest.write(data)
            num_tokens += len(data) // 2
            num_markers += markers
            if done % max(1, chunks // 20) == 0 or done == chunks:
                print(
                    f"{path.name}: {done}/{chunks} | {num_tokens:,} tokens | {time.perf_counter() - started:.1f}s",
                    flush=True,
                )

    size = output.stat().st_size
    if size != num_tokens * 2:
        raise OSError(f"Unexpected output size: {output}")
    seconds = time.perf_counter() - started
    return dict(
        source=path.name,
        input_bytes=bounds[-1],
        output_bytes=size,
        chunks=chunks,
        tokens=num_tokens,
        endoftext_tokens=num_markers,
        seconds=seconds,
        tokens_per_second=num_tokens / seconds,
        mib_per_second=bounds[-1] / MIB / seconds,
    )


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, timeout=43200)
def encode_dataset(dataset: str, workers: int, chunk_size_mb: int) -> dict:
    root = Path("/root") / DATA_PATH
    folder = root / "artifacts/bpe" / dataset
    tokenizer = Tokenizer.from_files(str(folder / "vocab.pkl"), str(folder / "merges.pkl"), special_tokens=[EOT])
    if min(tokenizer.vocab) < 0 or max(tokenizer.vocab) > np.iinfo(np.uint16).max:
        raise ValueError("Token IDs do not fit in uint16")

    output = root / OUTPUT / dataset
    output.mkdir(parents=True, exist_ok=True)
    sources = {split: root / name for split, name in FILES[dataset].items()}
    for path in sources.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    results = {}
    report = dict(
        dataset=dataset,
        vocab_size=len(tokenizer.vocab),
        workers=workers,
        chunk_size_mb=chunk_size_mb,
        dtype="uint16",
        byte_order="little",
        splits=results,
    )
    started = time.perf_counter()
    # Stage both splits before replacing existing files on the volume.
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=mp.get_context("spawn"), initializer=init_worker, initargs=(tokenizer,)
        ) as pool:
            for split, path in sources.items():
                results[split] = encode_split(pool, path, staging / f"{split}.bin", workers, chunk_size_mb)
        report["total_seconds"] = time.perf_counter() - started
        (staging / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        for name in ("train.bin", "valid.bin", "metrics.json"):
            (staging / name).replace(output / name)
    user_volume.commit()
    return report


@app.local_entrypoint()
def main(dataset: str, num_processes: int = 4, memory: int = 4096, chunk_size_mb: int = 4):
    """Request one CPU core per worker. Memory and chunk size are in MiB."""
    if dataset not in FILES:
        raise ValueError("Use --dataset tinystories or --dataset owt")
    if min(num_processes, memory, chunk_size_mb) <= 0:
        raise ValueError("Worker count, memory and chunk size must be positive")
    remote = encode_dataset.with_options(cpu=num_processes, memory=memory)
    report = remote.remote(dataset, num_processes, chunk_size_mb)
    path = OUTPUT / dataset / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(report, indent=2)
    path.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Local report: {path}")
