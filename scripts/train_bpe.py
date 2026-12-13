
import argparse
import os
import pickle
import shutil
import tempfile
import time
from pathlib import Path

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


def main():
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer."
    )

    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        required=True,
        help="Input text files.",
    )

    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--special-tokens",
        nargs="+",
        default=["<|endoftext|>"],
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/bpe"),
    )

    parser.add_argument(
        "--num-processes",
        type=int,
        default=None,
        help="Number of worker processes for pre-tokenization.",
    )

    parser.add_argument(
        "--chunk-size-mb",
        type=int,
        default=DEFAULT_CHUNK_SIZE_MB,
        help="Target chunk size in MiB, aligned to special tokens (default: %(default)s).",
    )

    args = parser.parse_args()
    if args.chunk_size_mb <= 0:
        parser.error("--chunk-size-mb must be positive")
    if args.num_processes is not None and args.num_processes <= 0:
        parser.error("--num-processes must be positive")

    # Check input files.
    for path in args.input:
        if not path.is_file():
            raise FileNotFoundError(path)

    if args.vocab_size <= 0:
        raise ValueError("vocab-size must be positive.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Combine files temporarily.
    with tempfile.TemporaryDirectory() as temp_dir:
        corpus_path = args.input[0]
        if len(args.input) > 1:
            corpus_path = Path(temp_dir) / "combined.txt"
            combine_files(args.input, corpus_path)

        print(f"Input files: {len(args.input)}")
        print(f"Vocabulary size: {args.vocab_size}")
        print(f"Special tokens: {args.special_tokens}")
        print(f"Target chunk size: {args.chunk_size_mb} MiB")
        print("Starting BPE training...")

        start_time = time.perf_counter()

        vocab, merges = train_bpe(
            input_path=str(corpus_path),
            vocab_size=args.vocab_size,
            special_tokens=args.special_tokens,
            num_processes=args.num_processes,
            chunk_size_mb=args.chunk_size_mb,
        )

        elapsed = time.perf_counter() - start_time

    # Save results.
    vocab_path = args.output_dir / "vocab.pkl"
    merges_path = args.output_dir / "merges.pkl"

    with open(vocab_path, "wb") as f:
        pickle.dump(
            vocab, f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    with open(merges_path, "wb") as f:
        pickle.dump(
            merges, f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print("\nTraining completed!")
    print(f"Time: {elapsed:.2f} seconds")
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of merges: {len(merges)}")
    print(f"Vocabulary saved: {vocab_path}")
    print(f"Merges saved: {merges_path}")

    # Find the longest token.
    longest_id, longest_token = max(
        vocab.items(),
        key=lambda item: len(item[1]),
    )

    print("\nLongest token:")
    print(f"ID: {longest_id}")
    print(f"Bytes: {len(longest_token)}")
    print(
        f"The token :\"{longest_token.decode("utf-8", errors="replace")}\""
    )


if __name__ == "__main__":
    main()
