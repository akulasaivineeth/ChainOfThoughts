"""nanokarpathy — a tiny Kimi-K2-inspired MoE transformer, fine-tuned to talk like Karpathy.

This is the package root. The interesting code lives in submodules:

  nanokarpathy.model    — transformer, MoE, attention, RMSNorm
  nanokarpathy.optim    — Muon + MuonClip optimizers
  nanokarpathy.data     — tokenizer, FineWeb pipeline, Karpathy crawlers
  nanokarpathy.train    — pretraining and SFT loops
  nanokarpathy.chat     — CLI to actually talk to the model

Don't import anything heavy at package import time — keep this file empty so
`python -c "import nanokarpathy"` is instant.
"""

__version__ = "0.1.0"
