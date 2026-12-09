import os
import multiprocessing as mp
from collections import Counter
# 避免函数重复运行的装饰器
from functools import lru_cache
from typing import BinaryIO, Sequence
import regex as re


REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def pretokenize(text: str) -> Counter[bytes]:
    """
    Split text into GPT-2 pre-tokens and count their frequencies.

    Returns:
        Counter[bytes]: pre-token -> frequency
    """
    return Counter(
        match.group().encode("utf-8")
        for match in re.finditer(REGEX, text)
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
    desired_num_chunks: int,
    split_special_tokens: list[bytes],
) -> list[int]:

    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if file_size == 0:
        return [0]

    if not split_special_tokens:
        return [0, file_size]

    chunk_size = file_size // desired_num_chunks

    chunk_boundaries = [
        i * chunk_size
        for i in range(desired_num_chunks + 1)
    ]

    chunk_boundaries[-1] = file_size

    tokens = sorted(
        set(split_special_tokens),
        key=lambda token: (-len(token), token),
    )

    pattern = re.compile(
        b"|".join(re.escape(token) for token in tokens)
    )

    data = file.read()

    bi = 1

    for match in pattern.finditer(data):

        position = match.start()

        while (
            bi < desired_num_chunks
            and chunk_boundaries[bi] <= position
        ):
            chunk_boundaries[bi] = position
            bi += 1

        if bi == desired_num_chunks:
            break

    while bi < desired_num_chunks:
        chunk_boundaries[bi] = file_size
        bi += 1

    return sorted(set(chunk_boundaries))



def process_chunk(
    input_path: str,
    start: int,
    end: int,
    special_tokens: Sequence[str],
) -> Counter[bytes]:
    """
    Read one chunk, remove special tokens, perform
    pre-tokenization, and return local frequencies.
    """

    with open(input_path, "rb") as f:
        f.seek(start)

        chunk = f.read(end - start).decode(
            "utf-8",
            errors="ignore",
        )

    counts = Counter()

    # Split around special tokens.
    text_segments = split_special_tokens(
        chunk,
        special_tokens,
    )

    # Pre-tokenize each segment independently.
    for segment in text_segments:
        counts.update(pretokenize(segment))

    return counts



def parallel_pretokenize(
    input_path: str,
    special_tokens: list[str],
    num_processes: int | None = None,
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

    # 1. Find safe chunk boundaries.
    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(
            file=f,
            desired_num_chunks=num_processes,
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

    if not tasks:
        return Counter()

    # 3. Process chunks.
    if len(tasks) == 1:
        partial_counts = [
            process_chunk(*tasks[0])
        ]

    else:
        with mp.Pool(
            processes=min(num_processes, len(tasks))
        ) as pool:
            partial_counts = pool.starmap(
                process_chunk,
                tasks,
            )

    # 4. Aggregate local Counters.
    total_counts = Counter()

    for counts in partial_counts:
        total_counts.update(counts)

    return total_counts
