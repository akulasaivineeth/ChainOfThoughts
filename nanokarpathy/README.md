# nanokarpathy

> *A from-scratch tiny transformer that borrows ideas from Kimi K2, and gets fine-tuned to talk like Andrej Karpathy.*

This repo is a **learning project**. The goal isn't to ship a competitive LLM — it's to build the entire modern LLM pipeline end-to-end on a single laptop, and understand every line.

We borrow the most interesting ideas from Moonshot AI's **Kimi K2** (Mixture-of-Experts, MuonClip optimizer, QK-Clip, modern attention) and scale them down by ~50,000× to fit on an 8 GB Apple Silicon Mac.

---

## What you get

1. **A ~20 M-parameter MoE transformer** built file-by-file with teaching comments.
2. **The MuonClip optimizer** — Muon for matrix weights + AdamW for the rest + QK-Clip to prevent attention-logit explosions. This is the headline trick from Kimi K2.
3. **A pretrained base checkpoint** on a streamed slice of [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu).
4. **A persona-fine-tuned chat checkpoint** trained on a corpus we crawl from Karpathy's YouTube (Zero-to-Hero), blogs, GitHub, and podcasts.
5. **`chat.py`** — a CLI to actually talk to it.

---

## Honest limitations

- The base model is ~20 M params. By 2026 standards that is **tiny**. Expect coherent-but-shallow English.
- The Karpathy fine-tune will mimic his **voice and style**. It will **not** have his knowledge or judgment. If it says something technical confidently, treat it as a 20-M-param parrot, not as him.
- Pretraining on a single 8 GB Mac is multi-day calendar time, not multi-hour.

If at any point you want a higher-quality chatbot, the cleanest swap is to drop in a small pretrained open model (Qwen 2.5 0.5B, SmolLM 360M, Llama 3.2 1B) in place of our from-scratch base and use the same Karpathy corpus to LoRA-fine-tune it. See `docs/future-work.md`.

---

## Quickstart

```bash
# 1. Install
python -m venv .venv && source .venv/bin/activate
pip install -e .

# 2. Train the tokenizer (downloads ~100 MB of FineWeb-Edu sample)
python scripts/train_tokenizer.py

# 3. Pretrain (long-running, expect 24-48 h on M-series MPS)
python -m nanokarpathy.train.train_pretrain

# 4. Build the Karpathy corpus
python scripts/build_karpathy_corpus.py

# 5. Fine-tune
python -m nanokarpathy.train.train_sft

# 6. Chat
python -m nanokarpathy.chat
```

Each step has a `--help` flag. None of them assume a GPU.

---

## Repo layout

```
nanokarpathy/
├── README.md              you are here
├── CLAUDE.md              notes for future Claude / collaborators
├── PLAN.md                the design doc this repo is implementing
├── pyproject.toml         deps + entry points
├── docs/                  architecture deep-dives
├── nanokarpathy/          the actual package
│   ├── model/             transformer + MoE + attention
│   ├── optim/             Muon + MuonClip
│   ├── data/              FineWeb pipeline + Karpathy crawlers
│   └── train/             pretrain + SFT scripts
├── scripts/               one-shot CLI scripts (data prep, tokenizer)
└── tests/                 unit tests for the model + optimizer
```

---

## Acknowledgements

- **Andrej Karpathy** — for nanoGPT, micrograd, the Zero-to-Hero series, and being the persona we're trying to emulate. The repo's spirit is downstream of his.
- **Moonshot AI Kimi K2 team** — for the MuonClip optimizer and the open tech report ([arXiv:2507.20534](https://arxiv.org/abs/2507.20534)).
- **HuggingFace FineWeb team** — for releasing 1.3 T tokens of cleaned educational web data.

---

## License

MIT. Use it, fork it, send a PR.
