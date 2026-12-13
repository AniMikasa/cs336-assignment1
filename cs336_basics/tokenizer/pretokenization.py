import multiprocessing as mp
import os
from collections import Counter
from collections.abc import Callable, Sequence

# 避免函数重复运行的装饰器
from functools import lru_cache
from typing import BinaryIO

import regex as re

DEFAULT_CHUNK_SIZE_MB = 16

REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PRETOKEN_PATTERN = re.compile(REGEX)


def pretokenize(text: str) -> Counter[bytes]:
    return Counter(
        match.group().encode("utf-8")
        for match in PRETOKEN_PATTERN.finditer(text)
    )


@lru_cache(maxsize=128)
def _compile_special_token_pattern(
    special_tokens: tuple[str, ...],
):
    if not special_tokens:
        return None

    pattern = "|".join(
        re.escape(token)
        for token in special_tokens
    )

    return re.compile(pattern)


def split_special_tokens(
    text: str,
    special_tokens: Sequence[str],
) -> list[str]:
    """
    Split text at special tokens.

    Special tokens themselves are excluded from the result.
    """
    if any(not token for token in special_tokens):
        raise ValueError("Special tokens cannot be empty.")

    tokens = tuple(
        sorted(
            set(special_tokens),
            key=lambda token: (-len(token), token),
        )
    )

    if not tokens:
        return [text]

    pattern = _compile_special_token_pattern(tokens)

    return pattern.split(text)



def find_chunk_boundaries(
    file: BinaryIO,
    chunk_size_bytes: int,
    split_special_tokens: list[bytes],
) -> list[int]:
    """Target a byte size, cutting only at complete special-token boundaries."""
    if chunk_size_bytes <= 0:
        raise ValueError("chunk_size_bytes must be positive.")

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)
    if not file_size:
        return [0]
    if not split_special_tokens or file_size <= chunk_size_bytes:
        return [0, file_size]

    tokens = sorted(set(split_special_tokens), key=lambda t: (-len(t), t))
    pattern = re.compile(b"|".join(re.escape(token) for token in tokens))
    boundaries = [0]
    # Retain enough bytes to resolve even the longest token across reads.
    overlap = len(tokens[0]) - 1
    carry = b""
    while file.tell() < file_size:
        offset = file.tell() - len(carry)
        data = carry + file.read(1024 * 1024)
        limit = len(data) if file.tell() == file_size else max(0, len(data) - overlap)
        consumed = limit
        for match in pattern.finditer(data):
            if match.start() >= limit:
                break
            consumed = max(consumed, match.end())
            position = offset + match.start()
            if position - boundaries[-1] >= chunk_size_bytes:
                boundaries.append(position)
        carry = data[consumed:]

    return boundaries + [file_size]


def process_chunk(
    input_path: str,
    start: int,
    end: int,
    special_tokens: Sequence[str],
) -> Counter[bytes]:

    with open(input_path, "rb") as f:
        f.seek(start)

        chunk = f.read(end - start).decode(
            "utf-8",
            errors="ignore",
        )

    # Split around special tokens.
    text_segments = split_special_tokens(
        chunk,
        special_tokens,
    )

    # Count all pre-tokens using only one Counter.
    return Counter(
        match.group().encode("utf-8")
        for segment in text_segments
        for match in PRETOKEN_PATTERN.finditer(segment)
    )



def _process_task(task: tuple[str, int, int, list[str]]) -> Counter[bytes]:
    return process_chunk(*task)


def parallel_pretokenize(
    input_path: str,
    special_tokens: list[str],
    num_processes: int | None = None,
    *,
    chunk_size_mb: int = DEFAULT_CHUNK_SIZE_MB,
    report: Callable | None = None,
) -> Counter[bytes]:
    """
    Parallel pre-tokenization of a text corpus.

    Returns:
        Counter[bytes]: global pre-token frequencies.
    """

    if num_processes is None:
        num_processes = os.cpu_count() or 1

    if num_processes <= 0:
        raise ValueError("num_processes must be positive.")

    if any(not token for token in special_tokens):
        raise ValueError("Special tokens cannot be empty.")

    # Convert special tokens to bytes for boundary searching.
    special_token_bytes = [
        token.encode("utf-8")
        for token in special_tokens
    ]

    if report:
        report("chunk_boundaries")
    # 1. Find safe chunk boundaries.
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            file=f,
            chunk_size_bytes=chunk_size_mb * 1024 * 1024,
            split_special_tokens=special_token_bytes,
        )

    # 2. Construct chunk tasks.
    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(
            boundaries[:-1],
            boundaries[1:],
        )
    ]

    workers = min(num_processes, len(tasks))
    if report:
        report("pretokenization", num_chunks=len(tasks), num_workers=workers)

    total_counts = Counter()

    def aggregate(results):
        for done, counts in enumerate(results, 1):
            total_counts.update(counts)
            if report and (done % max(1, len(tasks) // 10) == 0 or done == len(tasks)):
                report("progress", chunks_done=done)

    if workers <= 1:
        aggregate(map(_process_task, tasks))
    else:
        # Avoid forking a process with a live memory sampler thread.
        context = mp.get_context("spawn") if report else mp.get_context()
        with context.Pool(processes=workers) as pool:
            if report:
                report("workers_started")
            aggregate(pool.imap_unordered(_process_task, tasks, chunksize=1))
            if report:
                report("workers_finished")

    return total_counts
