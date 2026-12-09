# Your Model

An independent AI assistant: its own transformer architecture, its own tokenizer,
its own training pipeline, its own weights, its own inference engine, its own
memory and database. No ChatGPT, Gemini, Claude, DeepSeek, OpenRouter or any
other AI provider is called anywhere in this code.

```
pip install -r requirements.txt   # only dependency: PyTorch
python3 server.py                 # chat:      http://localhost:8787
                                  # training:  http://localhost:8787/train
```

## What's inside

| Part | File | What it is |
|---|---|---|
| Architecture | `ym/model.py` | **YMNet**, a decoder-only transformer: RMSNorm, causal multi-head attention with rotary positions, SwiGLU MLP, tied embeddings, KV-cache for fast generation. Sizes: nano (2.6M params), micro (7M), small (27M), base (90M). |
| Tokenizer | `ym/tokenizer.py` | Byte-level BPE learned from *your* data, with chat tokens `<|user|> <|assistant|> <|memory|> <|end|>`. Saved as `models/tokenizer.json`. |
| Training | `ym/trainer.py` | Pretraining (next-token on documents), supervised fine-tuning (loss only on assistant tokens), or mixed. AdamW, warmup + cosine LR, gradient clipping, held-out validation, real loss logged every 10 steps. Every run continues from the active checkpoint and saves a new one. |
| Weights | `models/checkpoints/*.pt` | Your weights (fp16). Each file is a full model version. |
| Inference | `ym/engine.py` | Loads the active checkpoint and streams tokens (temperature, top-k, top-p, repetition penalty). |
| Memory | `server.py` | SQLite + full-text search. Facts you teach ("remember that…", "my … is …", "I prefer …") are stored instantly and retrieved into the model's `<|memory|>` context, so knowledge updates without retraining. |
| Learning from you | `server.py` | 👍 answers and 👎 corrections become fine-tuning examples; the next training run learns them. |
| API + DB | `server.py` | Plain-Python HTTP server and SQLite. Optional lock: set `ACCESS_PASSWORD`, then open `/login?key=…` once per device. |
| Dashboard | `train.html` | Datasets, live loss chart, logs, runs, checkpoints (switch/delete versions), test prompts, performance test, tokenizer viewer. |

## Honest expectations, and the stages

A model is only as good as its compute and data. Rough guide:

| Stage | Model | Data | Hardware | What you get |
|---|---|---|---|---|
| **1 (now)** | nano, 2.6M | ~4M chars of public-domain books + 9k human-written Q&A (Dolly, CC BY-SA) | any CPU, ~30 min | Learns English word patterns and the Q&A format. Answers are mostly incoherent. Memory retrieval works fully. |
| 2 | micro/small, 7–27M | 100M+ tokens (Wikipedia, more books, your own writing) | one rented GPU (e.g. RTX 4090 / A10, ~$0.40–1/hr), a few hours | Fluent sentences, simple on-topic answers. |
| 3 | base, ~90M | 2–10B tokens + 50k+ quality Q&A | A100-class GPU, ~1–3 days (~$50–200) | GPT-2-level language; useful for narrow, well-trained topics. |
| 4 | 1B+ | 50B+ tokens | multi-GPU cluster, $10k+ | General-purpose assistant quality. |

The same code runs at every stage: on a GPU machine, run `python3 server.py`, add data, pick a bigger size in the dashboard, train, then copy the `models/` folder to your server.

## Hosting notes (Render free tier)

- The free instance has a small CPU share: fine for chatting with a nano model, far too slow to train beyond a few steps. Train on a stronger machine and commit `models/`.
- Free instances have no persistent disk: chats, memories and checkpoints made *on the server* reset when it restarts or redeploys. Weights committed in `models/` always load. A paid Render disk (or a database host) fixes this.
