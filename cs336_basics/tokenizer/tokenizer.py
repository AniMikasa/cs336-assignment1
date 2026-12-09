
from collections.abc import Iterable, Iterator
import pickle

import regex as re

from .pretokenization import REGEX


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)

        # Reverse vocabulary: bytes -> token ID
        self.bytes_to_id = {
            token_bytes: token_id
            for token_id, token_bytes in self.vocab.items()
        }

        # Add special tokens if they are not already in vocab.
        self.special_tokens = list(dict.fromkeys(special_tokens or []))

        if any(not token for token in self.special_tokens):
            raise ValueError("Special tokens cannot be empty.")

        next_id = max(self.vocab, default=-1) + 1

        for token in self.special_tokens:
            token_bytes = token.encode("utf-8")

            if token_bytes not in self.bytes_to_id:
                self.vocab[next_id] = token_bytes
                self.bytes_to_id[token_bytes] = next_id
                next_id += 1

        # Merge priority: smaller rank means higher priority.
        self.merge_ranks = {}

        for rank, pair in enumerate(merges):
            self.merge_ranks.setdefault(pair, rank)

        # GPT-2 pre-tokenization pattern.
        self.pretoken_pattern = re.compile(REGEX)

        # Special token pattern.
        self.special_token_pattern = None

        if self.special_tokens:
            tokens = sorted(
                self.special_tokens,
                key=lambda token: (-len(token), token),
            )

            pattern = "|".join(
                re.escape(token)
                for token in tokens
            )

            self.special_token_pattern = re.compile(pattern)

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str,
        merges_filepath: str,
        special_tokens: list[str] | None = None,
    ):
        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)

        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)

        return cls(vocab, merges, special_tokens)

    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        # Initialize each byte as an independent token.
        tokens = [
            bytes([b])
            for b in token_bytes
        ]

        while len(tokens) > 1:

            best_pair = None
            best_rank = None

            # Find the currently available pair with the
            # smallest merge rank.
            for pair in zip(tokens, tokens[1:]):
                rank = self.merge_ranks.get(pair)

                if rank is not None:
                    if best_rank is None or rank < best_rank:
                        best_pair = pair
                        best_rank = rank

            if best_pair is None:
                break

            # Merge all non-overlapping occurrences of best_pair.
            merged_tokens = []

            i = 0

            while i < len(tokens):

                if (
                    i + 1 < len(tokens)
                    and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    merged_tokens.append(
                        tokens[i] + tokens[i + 1]
                    )
                    i += 2

                else:
                    merged_tokens.append(tokens[i])
                    i += 1

            tokens = merged_tokens

        return [
            self.bytes_to_id[token]
            for token in tokens
        ]

    def _encode_text(self, text: str) -> list[int]:
        ids = []

        for match in self.pretoken_pattern.finditer(text):
            token_bytes = match.group().encode("utf-8")
            ids.extend(self._encode_pretoken(token_bytes))

        return ids

    def encode(self, text: str) -> list[int]:
        ids = []

        # No special tokens: directly pre-tokenize.
        if self.special_token_pattern is None:
            return self._encode_text(text)

        start = 0

        # Split text around special tokens.
        for match in self.special_token_pattern.finditer(text):

            # Encode ordinary text before the special token.
            normal_text = text[start:match.start()]
            ids.extend(self._encode_text(normal_text))

            # Encode the special token as a single token.
            special_bytes = match.group().encode("utf-8")
            ids.append(self.bytes_to_id[special_bytes])

            start = match.end()

        # Encode remaining ordinary text.
        ids.extend(self._encode_text(text[start:]))

        return ids

    def encode_iterable(
        self,
        iterable: Iterable[str],
    ) -> Iterator[int]:

        for text in iterable:
            yield from self.encode(text)

    def decode(self, ids: list[int]) -> str:
        # First concatenate bytes, then decode UTF-8.
        token_bytes = b"".join(
            self.vocab[token_id]
            for token_id in ids
        )

        return token_bytes.decode(
            "utf-8",
            errors="replace",
        )
