"""scripts/train_tokenizer.py — one-shot script: download FineWeb-Edu sample,
train a 32k SentencePiece BPE tokenizer on it, save into the package.

Run once at the start of the project:

    python scripts/train_tokenizer.py

The defaults pull ~50,000 documents from FineWeb-Edu's 10BT sample (≈100 MB
of text), which is plenty to learn a good 32k BPE vocab without taking
forever or filling disk.

Why a separate script and not a module:
  - Mixing "download data from the internet" with library code is gross.
  - This script is meant to be run once, interactively, with progress bars.
  - Easier for the user to read top-to-bottom.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

# Local import — must run from the repo root or after `pip install -e .`.
from nanokarpathy.data.tokenizer import train as train_tokenizer, _PKG_ROOT


# How many documents to pull from FineWeb-Edu. The 10BT sample averages
# ~2 KB per document, so 50k docs ≈ 100 MB raw text. SentencePiece can train
# a 32k vocab on that in ~5 minutes on a laptop.
DEFAULT_NUM_DOCS = 50_000

# Where the trained model goes — package-internal so `Tokenizer.from_default()`
# finds it without any path config.
DEFAULT_OUT_DIR = _PKG_ROOT / "nanokarpathy" / "data" / "tokenizer"


def stream_fineweb_to_textfile(out_path: Path, num_docs: int) -> None:
    """Pull `num_docs` examples from FineWeb-Edu (streaming, no full download)
    and write them as a newline-delimited UTF-8 text file.

    Why streaming and not `load_dataset(..., split=...)` directly:
      - The full sample/10BT subset is 28.5 GB. We do NOT want to cache it.
      - Streaming pulls one parquet shard at a time and discards it.
      - `take(num_docs)` short-circuits as soon as we have enough.
    """
    print(f"[fineweb] streaming first {num_docs:,} docs from HuggingFaceFW/fineweb-edu sample/10BT")

    # name="sample-10BT" picks the small 10-billion-token sample subset.
    # split="train" is the only split FineWeb-Edu publishes.
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    # take() returns an IterableDataset that stops after num_docs items.
    ds = ds.take(num_docs)

    with out_path.open("w", encoding="utf-8") as f:
        for ex in tqdm(ds, total=num_docs, desc="downloading"):
            # FineWeb-Edu schema: each example has a `text` field with the
            # cleaned page content. We write one document per line; the
            # tokenizer treats each line as an independent training example.
            text = ex["text"]
            # Strip newlines inside docs so each doc is exactly one line —
            # SentencePiece is line-oriented.
            text = text.replace("\n", " ").replace("\r", " ").strip()
            if not text:
                continue
            f.write(text + "\n")

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[fineweb] wrote {out_path} ({size_mb:.1f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--num-docs", type=int, default=DEFAULT_NUM_DOCS,
                   help="How many FineWeb-Edu documents to sample for tokenizer training.")
    p.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR),
                   help="Where to write the .model and .vocab files.")
    p.add_argument("--keep-corpus", action="store_true",
                   help="Keep the downloaded text file (for inspection). Default: delete after use.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # We materialize the corpus to a temp file, train, then optionally delete.
    # SentencePiece needs a file path (not an in-memory stream).
    if args.keep_corpus:
        corpus_path = out_dir / "tokenizer_corpus.txt"
        cleanup = False
    else:
        tmp = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        tmp.close()
        corpus_path = Path(tmp.name)
        cleanup = True

    try:
        stream_fineweb_to_textfile(corpus_path, args.num_docs)
        print("[tokenizer] training BPE...")
        train_tokenizer([corpus_path], out_dir=out_dir)
        print("[done] tokenizer ready. Quick smoke test:")

        # Round-trip a sentence as a sanity check. If this prints gibberish,
        # something is wrong with the training.
        from nanokarpathy.data.tokenizer import Tokenizer
        tok = Tokenizer(out_dir / "nanokarpathy.model")
        sample = "Neural networks are differentiable functions."
        ids = tok.encode(sample)
        roundtrip = tok.decode(ids)
        print(f"  input    : {sample!r}")
        print(f"  ids ({len(ids)}): {ids[:20]}{'...' if len(ids) > 20 else ''}")
        print(f"  decoded  : {roundtrip!r}")
        if sample.strip() not in roundtrip:
            print("WARNING: round-trip mismatch — investigate.", file=sys.stderr)
    finally:
        if cleanup and corpus_path.exists():
            corpus_path.unlink()


if __name__ == "__main__":
    main()
