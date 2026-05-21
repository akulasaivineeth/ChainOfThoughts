"""tokenizer.py — train and load a SentencePiece BPE tokenizer.

WHY THIS FILE EXISTS
--------------------
A neural net only sees integer IDs. The tokenizer is the function that maps
between human text and those IDs. Get this wrong and nothing downstream works.

WHY SENTENCEPIECE (and not tiktoken)
------------------------------------
- We want to *train* a vocab on our actual data distribution (FineWeb-Edu).
  Pretraining a tokenizer on the same domain as the model is the standard
  modern recipe — Llama, Mistral, Qwen all do this. tiktoken's vocabs are
  fixed (cl100k_base etc.) and were trained on a different mix.
- SentencePiece is single-binary, language-agnostic, and battle-tested.
- BPE algorithm gives us subword units — good compromise between char-level
  (long sequences, slow) and word-level (huge vocab, OOV problems).

WHAT VOCAB SIZE
---------------
32,000. Smaller than GPT-2's 50k (saves embedding params at our tiny model
size — 32k * 256 = ~8M params vs 50k * 256 = ~13M, on a 20M-param model that
matters) but big enough for English + some code/math symbols.

SPECIAL TOKENS
--------------
We define the chat-template special tokens here, NOT at fine-tune time.
This lets the model see them during pretraining as rare tokens, which makes
SFT cleaner — no "embedding shock" when a brand-new token appears at SFT.

  <pad>          — padding, never appears in real text
  <unk>          — fallback for impossible-to-encode chars
  <bos> / <eos>  — sequence boundaries
  <|user|>       — chat role marker
  <|assistant|>  — chat role marker
  <|system|>     — chat role marker
  <|end|>        — turn separator

USAGE
-----
  # one-time: train a vocab on a 100 MB FineWeb-Edu sample.
  python scripts/train_tokenizer.py
  # at runtime:
  from nanokarpathy.data.tokenizer import Tokenizer
  tok = Tokenizer.from_default()
  ids = tok.encode("hello world")
  text = tok.decode(ids)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

import sentencepiece as spm

# Default location for the trained model file. Lives inside the package so
# `Tokenizer.from_default()` Just Works after `pip install -e .`.
_PKG_ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = _PKG_ROOT / "tokenizer" / "nanokarpathy.model"

# Vocab size: 32_000 leaves room for ~24k merged BPE pieces plus byte-fallback
# coverage of all 256 bytes plus our special tokens. Power-of-2 is friendlier
# for some kernels but not strictly required.
VOCAB_SIZE = 32_000

# Special tokens. ORDER MATTERS — SentencePiece assigns these IDs in the order
# we pass them, and downstream code expects these constants to match the
# trained model. Don't reorder without retraining.
SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "<|end|>",
]


class Tokenizer:
    """Thin wrapper around sentencepiece.SentencePieceProcessor.

    Why wrap it instead of using SPP directly:
      - one canonical place for the special-token IDs
      - one place to add chat-template formatting later
      - lets us swap implementations (HF tokenizers, tiktoken) without
        breaking the rest of the codebase

    The wrapper is intentionally tiny — no unused configurability.
    """

    def __init__(self, model_path: str | os.PathLike):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found at {self.model_path}. "
                f"Run `python scripts/train_tokenizer.py` first."
            )
        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(str(self.model_path))

        # Cache special-token IDs for hot-path use. Looking up by string would
        # work but is slower than a Python attribute read.
        self.pad_id       = self.sp.PieceToId("<pad>")
        self.unk_id       = self.sp.PieceToId("<unk>")
        self.bos_id       = self.sp.PieceToId("<bos>")
        self.eos_id       = self.sp.PieceToId("<eos>")
        self.user_id      = self.sp.PieceToId("<|user|>")
        self.assistant_id = self.sp.PieceToId("<|assistant|>")
        self.system_id    = self.sp.PieceToId("<|system|>")
        self.end_id       = self.sp.PieceToId("<|end|>")

    # ------------------------------------------------------------------
    # Core encode / decode
    # ------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return self.sp.GetPieceSize()

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Plain text → list[int]. No chat formatting here."""
        ids = self.sp.EncodeAsIds(text)
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: list[int]) -> str:
        """list[int] → plain text. Special tokens are stripped by default
        because they're not real characters; if you need to see them, use
        decode_with_specials()."""
        return self.sp.DecodeIds(ids)

    def decode_with_specials(self, ids: list[int]) -> str:
        """Used for debugging — keeps <|user|>, <|assistant|>, etc. visible."""
        return "".join(self.sp.IdToPiece(i) for i in ids)

    # ------------------------------------------------------------------
    # Convenience constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_default(cls) -> "Tokenizer":
        """Load the project's canonical trained tokenizer."""
        return cls(DEFAULT_MODEL_PATH)


# ----------------------------------------------------------------------
# Training a new tokenizer
# ----------------------------------------------------------------------

def train(
    corpus_paths: Iterable[str | os.PathLike],
    out_dir: str | os.PathLike,
    vocab_size: int = VOCAB_SIZE,
    model_prefix: str = "nanokarpathy",
) -> Path:
    """Train a SentencePiece BPE tokenizer on the given text file(s).

    corpus_paths : iterable of newline-delimited UTF-8 text files
    out_dir      : directory to write `{model_prefix}.model` and `.vocab` into
    vocab_size   : target vocab size (special tokens count toward this)

    Returns the path to the trained .model file.

    Why we expose this as a function (not just a script): testing.
    Unit tests can train a 1k-vocab model on a fixture corpus and assert
    round-trip encode/decode without shelling out.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Materialize input list as comma-separated paths — SentencePiece's CLI
    # convention. The library reads these directly from disk; it doesn't
    # load them all into memory.
    inputs = ",".join(str(Path(p).resolve()) for p in corpus_paths)

    # SentencePiece training. The flags chosen here:
    #
    #   model_type=bpe           — Byte-Pair Encoding; what GPT-2/Llama use.
    #   character_coverage=0.9999 — for English+code we don't need full unicode coverage.
    #   byte_fallback=True       — any character we *can't* encode falls back to
    #                              its raw UTF-8 bytes as tokens. Means we never
    #                              produce <unk> on real input. This is what
    #                              Llama/Mistral do.
    #   split_digits=True        — "1234" becomes "1","2","3","4" instead of one
    #                              token. Helps arithmetic generalization.
    #   normalization_rule_name=identity
    #                            — don't lowercase or NFKC-normalize. We want
    #                              the model to see the text as-is so it can
    #                              learn casing and punctuation.
    #   user_defined_symbols=... — our chat-template specials.
    #   train_extremely_large_corpus=False
    #                            — our corpus is ~100 MB, well under the limit.
    spm.SentencePieceTrainer.Train(
        input=inputs,
        model_prefix=str(out_dir / model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=0.9999,
        byte_fallback=True,
        split_digits=True,
        normalization_rule_name="identity",
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        # IDs 4..7 will be assigned in order to user_defined_symbols.
        user_defined_symbols=SPECIAL_TOKENS[4:],
        # Speed knobs. num_threads=0 means "use all cores".
        num_threads=0,
        train_extremely_large_corpus=False,
    )

    model_path = out_dir / f"{model_prefix}.model"
    print(f"[tokenizer] wrote {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    return model_path


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------

def _cli() -> None:
    """Wired up by `nano-train-tokenizer` in pyproject.toml.

    Intentionally tiny — the heavy lifting is in `scripts/train_tokenizer.py`,
    which also handles downloading the FineWeb-Edu sample. This entry point
    exists for testing/use cases where the user already has a text corpus.
    """
    p = argparse.ArgumentParser(description="Train a SentencePiece BPE tokenizer.")
    p.add_argument("corpus", nargs="+", help="One or more newline-delimited UTF-8 text files.")
    p.add_argument("--out-dir", default=str(_PKG_ROOT / "tokenizer"))
    p.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    args = p.parse_args()
    train(args.corpus, args.out_dir, vocab_size=args.vocab_size)


if __name__ == "__main__":
    _cli()
