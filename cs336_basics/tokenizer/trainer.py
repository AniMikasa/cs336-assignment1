import heapq
import os
from collections import Counter, defaultdict
from collections.abc import Callable

from .pretokenization import DEFAULT_CHUNK_SIZE_MB, parallel_pretokenize

Pair = tuple[bytes, bytes]


def _merge_pair(
    tokens: list[bytes],
    pair: Pair,
) -> list[bytes]:
    """Merge all non-overlapping occurrences of pair."""
    result = []
    i = 0

    while i < len(tokens):
        if (
            i + 1 < len(tokens)
            and tokens[i] == pair[0]
            and tokens[i + 1] == pair[1]
        ):
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(tokens[i])
            i += 1

    return result


def _pop_best_pair(
    heap: list,
    pair_freq: Counter[Pair],
    pair_versions: dict[Pair, int],
) -> Pair | None:
    """
    Pop the highest-frequency pair.

    If frequencies are tied, choose the lexicographically
    greatest pair.

    Stale heap entries are discarded using version numbers.
    """
    while heap:
        neg_freq, pair, version = heapq.heappop(heap)

        # Check whether this heap entry is still valid.
        if pair_versions.get(pair) != version:
            continue

        if pair_freq.get(pair, 0) != -neg_freq:
            continue

        best_freq = -neg_freq
        candidates = [(pair, version)]

        # Collect all valid pairs with the same frequency.
        while heap and heap[0][0] == neg_freq:
            _, other_pair, other_version = heapq.heappop(heap)

            if (
                pair_versions.get(other_pair) == other_version
                and pair_freq.get(other_pair, 0) == best_freq
            ):
                candidates.append((other_pair, other_version))

        # Lexicographically greatest pair wins.
        best_pair = max(p for p, _ in candidates)

        # Put the other candidates back.
        for p, v in candidates:
            if p != best_pair:
                heapq.heappush(heap, (-best_freq, p, v))

        return best_pair

    return None


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    num_processes: int | None = None,
    chunk_size_mb: int = DEFAULT_CHUNK_SIZE_MB,
    report: Callable | None = None,
    log_interval: int = 500,
) -> tuple[dict[int, bytes], list[Pair]]:
    """
    Train a byte-level BPE tokenizer.

    Returns:
        vocab: Mapping from token ID to token bytes.
        merges: BPE merge rules in creation order.
    """

    # --------------------------------------------------
    # 1. Validate inputs
    # --------------------------------------------------

    if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
        raise ValueError("vocab_size must be a positive integer.")

    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive.")

    if any(not isinstance(token, str) or not token for token in special_tokens):
        raise ValueError("Special tokens must be non-empty strings.")

    # --------------------------------------------------
    # 2. Initialize vocabulary
    # --------------------------------------------------

    if log_interval <= 0:
        raise ValueError("log_interval must be positive.")
    if report:
        report("vocab_initialization")
    vocab: dict[int, bytes] = {
        i: bytes([i])
        for i in range(256)
    }

    next_id = 256
    existing_tokens = set(vocab.values())

    for token in special_tokens:
        token_bytes = token.encode("utf-8")

        if token_bytes not in existing_tokens:
            vocab[next_id] = token_bytes
            existing_tokens.add(token_bytes)
            next_id += 1

    if len(vocab) > vocab_size:
        raise ValueError(
            "vocab_size is smaller than the initial vocabulary."
        )

    merges: list[Pair] = []

    if len(vocab) == vocab_size:
        return vocab, merges

    # --------------------------------------------------
    # 3. Pre-tokenization
    # --------------------------------------------------

    word_freq = parallel_pretokenize(
        os.fspath(input_path),
        special_tokens,
        num_processes,
        chunk_size_mb=chunk_size_mb,
        report=report,
    )

    if report:
        report("word_initialization", unique_pretokens=len(word_freq), total_pretokens=word_freq.total())
    if not word_freq:
        return vocab, merges

    # Convert each pre-token into a sequence of byte tokens.
    word_tokens: dict[bytes, list[bytes]] = {
        word: [bytes([b]) for b in word]
        for word in word_freq
    }

    # --------------------------------------------------
    # 4. Initialize pair statistics
    # --------------------------------------------------

    if report:
        report("pair_initialization")
    pair_freq: Counter[Pair] = Counter()

    # Reverse index:
    # pair -> set of pre-tokens containing this pair
    pair_to_words: dict[Pair, set[bytes]] = defaultdict(set)

    for word, tokens in word_tokens.items():

        local_counts = Counter(
            zip(tokens, tokens[1:])
        )

        for pair, count in local_counts.items():
            pair_freq[pair] += count * word_freq[word]
            pair_to_words[pair].add(word)

    # --------------------------------------------------
    # 5. Initialize lazy max heap
    # --------------------------------------------------

    if report:
        report("heap_initialization")
    heap = []

    # Version number of each pair.
    pair_versions: dict[Pair, int] = {}

    def push_pair(pair: Pair) -> None:
        """Push the latest frequency of a pair into heap."""

        version = pair_versions.get(pair, 0) + 1
        pair_versions[pair] = version

        freq = pair_freq.get(pair, 0)

        if freq > 0:
            heapq.heappush(
                heap,
                (-freq, pair, version),
            )

    for pair in pair_freq:
        push_pair(pair)

    # --------------------------------------------------
    # 6. BPE merging loop
    # --------------------------------------------------

    def report_merges():
        if report:
            report(
                "merge_progress",
                merges=len(merges),
                vocab_size=len(vocab),
                active_pairs=len(pair_freq),
                heap_size=len(heap),
                pair_versions=len(pair_versions),
                indexed_pairs=len(pair_to_words),
            )

    if report:
        report("merging", target_merges=vocab_size - len(vocab))
    while len(vocab) < vocab_size:

        best_pair = _pop_best_pair(
            heap,
            pair_freq,
            pair_versions,
        )

        if best_pair is None:
            break

        affected_words = list(
            pair_to_words.get(best_pair, set())
        )

        if not affected_words:
            break

        # Record merge rule and create new vocabulary token.
        new_token = best_pair[0] + best_pair[1]

        merges.append(best_pair)
        vocab[next_id] = new_token
        next_id += 1

        # Accumulate frequency changes across affected words.
        pair_delta: Counter[Pair] = Counter()

        for word in affected_words:

            old_tokens = word_tokens[word]
            word_frequency = word_freq[word]

            # Count old adjacent pairs.
            old_counts = Counter(
                zip(old_tokens, old_tokens[1:])
            )

            # Perform merge.
            new_tokens = _merge_pair(
                old_tokens,
                best_pair,
            )

            # Count new adjacent pairs.
            new_counts = Counter(
                zip(new_tokens, new_tokens[1:])
            )

            # Calculate weighted frequency changes.
            for pair, count in old_counts.items():
                pair_delta[pair] -= count * word_frequency

            for pair, count in new_counts.items():
                pair_delta[pair] += count * word_frequency

            # Update reverse index.
            old_pairs = set(old_counts)
            new_pairs = set(new_counts)

            for pair in old_pairs - new_pairs:
                pair_to_words[pair].remove(word)

                if not pair_to_words[pair]:
                    del pair_to_words[pair]

            for pair in new_pairs - old_pairs:
                pair_to_words[pair].add(word)

            # Save updated token sequence.
            word_tokens[word] = new_tokens

        # --------------------------------------------------
        # 7. Apply incremental pair frequency updates
        # --------------------------------------------------

        for pair, delta in pair_delta.items():

            if delta == 0:
                continue

            new_freq = pair_freq.get(pair, 0) + delta

            if new_freq > 0:
                pair_freq[pair] = new_freq
            else:
                pair_freq.pop(pair, None)

            # Push updated frequency.
            # Previous heap entries become stale.
            push_pair(pair)

        if report and len(merges) % log_interval == 0:
            report_merges()

    if report:
        if not merges or len(merges) % log_interval:
            report_merges()
        report("cleanup")
    return vocab, merges
