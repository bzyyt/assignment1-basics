"""Train a byte-level BPE tokenizer on TinyStoriesV2-GPT4-valid.txt."""

from __future__ import annotations

import argparse
import cProfile
import pstats
import resource
import time
from pathlib import Path

from cs336_basics.bpe_train import train_bpe
from cs336_basics.tokenizer import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT_PATH = PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tinystories_valid_bpe"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer on TinyStories valid (or another corpus)."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to training text file (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=10_000,
        help="Target vocabulary size including initial bytes and special tokens (default: 10000)",
    )
    parser.add_argument(
        "--special-tokens",
        nargs="*",
        default=["<|endoftext|>"],
        help="Special tokens to add to the vocabulary (default: ['<|endoftext|>'])",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory to save vocab.json and merges.txt (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable cProfile and print top 20 hotspots by cumulative time.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip save/load round-trip verification after training.",
    )
    return parser.parse_args()


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (Linux reports ru_maxrss in KiB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main() -> None:
    args = parse_args()

    if not args.input_path.exists():
        raise FileNotFoundError(f"Input file not found: {args.input_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    vocab_path = args.output_dir / "vocab.json"
    merges_path = args.output_dir / "merges.txt"

    file_size_mb = args.input_path.stat().st_size / (1024 * 1024)
    print(f"Input corpus : {args.input_path} ({file_size_mb:.2f} MiB)")
    print(f"Vocab size   : {args.vocab_size}")
    print(f"Special toks : {args.special_tokens}")
    print(f"Output dir   : {args.output_dir}")
    print("-" * 60)

    profiler = cProfile.Profile() if args.profile else None

    start_time = time.perf_counter()
    if profiler is not None:
        profiler.enable()

    vocab, merges = train_bpe(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_tokens,
    )

    if profiler is not None:
        profiler.disable()
    elapsed_sec = time.perf_counter() - start_time
    peak_rss_mb = get_peak_rss_mb()

    print(f"Training completed in {elapsed_sec:.2f}s ({elapsed_sec / 60:.2f} min / {elapsed_sec / 3600:.4f} hr)")
    print(f"Peak RSS memory : {peak_rss_mb:.2f} MiB ({peak_rss_mb / 1024:.3f} GiB)")
    print(f"Learned vocab   : {len(vocab)} tokens, {len(merges)} merges")

    # Inspect longest tokens (by byte length)
    sorted_by_len = sorted(vocab.items(), key=lambda kv: len(kv[1]), reverse=True)
    longest_id, longest_bytes = sorted_by_len[0]
    print(
        f"Longest token   : id={longest_id}, len={len(longest_bytes)} bytes, "
        f"bytes={longest_bytes!r}, text={longest_bytes.decode('utf-8', errors='replace')!r}"
    )
    print("Top 5 longest tokens:")
    for tok_id, tok_bytes in sorted_by_len[:5]:
        print(
            f"  - id={tok_id:<5d} len={len(tok_bytes):<2d} "
            f"text={tok_bytes.decode('utf-8', errors='replace')!r}"
        )

    # Save vocab and merges using Tokenizer.save_files
    tokenizer = Tokenizer(vocab=vocab, merges=merges, special_tokens=args.special_tokens)
    tokenizer.save_files(vocab_path, merges_path)
    print(f"Saved vocab  -> {vocab_path}")
    print(f"Saved merges -> {merges_path}")

    # Verify save/load and encode/decode round-trip
    if not args.skip_verify:
        reloaded = Tokenizer.from_files(vocab_path, merges_path, special_tokens=args.special_tokens)
        assert reloaded.vocab == tokenizer.vocab, "Reloaded vocab does not match trained vocab!"
        assert reloaded.merges == tokenizer.merges, "Reloaded merges do not match trained merges!"

        with open(args.input_path, encoding="utf-8") as f:
            sample_text = f.read(1000)
        encoded = reloaded.encode(sample_text)
        decoded = reloaded.decode(encoded)
        assert decoded == sample_text, "Encode/decode round-trip mismatch on sample text!"
        compression_ratio = len(sample_text.encode("utf-8")) / len(encoded)
        print(
            f"Verification OK : 1000-char sample -> {len(encoded)} tokens "
            f"({compression_ratio:.2f} bytes/token)"
        )

    if profiler is not None:
        print("-" * 60)
        print("cProfile top 20 (cumulative time):")
        stats = pstats.Stats(profiler).sort_stats("cumulative")
        stats.print_stats(20)


if __name__ == "__main__":
    main()
