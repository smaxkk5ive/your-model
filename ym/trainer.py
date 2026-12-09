"""Your Model training pipeline.

Modes
  pretrain : next-token prediction on your documents (learns language + knowledge)
  sft      : supervised fine-tuning on prompt -> response pairs (conversations,
             corrections, instruction datasets). Loss only on the assistant's tokens.
  mixed    : alternates both.

Every run starts from the active checkpoint (continued training) or from random
weights, logs real loss numbers to the database, and saves a new checkpoint.
Nothing here calls any outside AI.
"""
import hashlib, json, math, os, random, threading, time, traceback
from pathlib import Path

import torch

from .model import YMNet, PRESETS
from .tokenizer import Tokenizer

MODELS = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))
CKPT_DIR = MODELS / "checkpoints"
TOK_PATH = MODELS / "tokenizer.json"
CACHE = Path(os.environ.get("CACHE_DIR", Path(__file__).resolve().parent.parent / "data" / "cache"))


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())


def fmt_sft(tok, prompt, response, ctx):
    """<|user|> prompt <|end|><|assistant|> response <|end|>  -> ids, loss mask."""
    a = [tok.id("<|user|>")] + tok.encode(prompt, allow_special=False) + [tok.id("<|end|>"), tok.id("<|assistant|>")]
    b = tok.encode(response, allow_special=False) + [tok.id("<|end|>")]
    a = a[-(ctx // 2):]
    ids = (a + b)[: ctx + 1]
    mask = ([0] * len(a) + [1] * len(b))[: ctx + 1]
    return ids, mask


class Trainer:
    def __init__(self, db):
        self.db = db
        self.thread = None
        self.stop_flag = threading.Event()
        self.state = {"running": False}
        self.lock = threading.Lock()
        MODELS.mkdir(parents=True, exist_ok=True)
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        CACHE.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ data
    def corpus_text(self):
        con = self.db()
        rows = con.execute("SELECT d.text FROM dataset_docs d JOIN datasets s ON s.id=d.dataset_id "
                           "WHERE s.enabled=1 AND s.kind='text' ORDER BY d.id").fetchall()
        mem = con.execute("SELECT text FROM memories").fetchall()
        con.close()
        return [r["text"] for r in rows] + [r["text"] for r in mem]

    def sft_pairs(self):
        con = self.db()
        rows = con.execute("SELECT e.prompt, e.response, e.source FROM sft_examples e "
                           "LEFT JOIN datasets s ON s.id=e.dataset_id "
                           "WHERE e.enabled=1 AND (e.dataset_id IS NULL OR s.enabled=1)").fetchall()
        con.close()
        return [(r["prompt"], r["response"], r["source"]) for r in rows]

    def tokenizer(self):
        return Tokenizer.load(TOK_PATH) if TOK_PATH.exists() else None

    def build_tokenizer(self, vocab_size=4096, log=None):
        texts = self.corpus_text() + [p + "\n" + r for p, r, _ in self.sft_pairs()]
        text = "\n".join(texts)
        if len(text) < 2000:
            raise RuntimeError("Need at least ~2,000 characters of data to learn a tokenizer.")
        sample = text[:8_000_000]
        tok = Tokenizer.train(sample, vocab_size, progress=lambda m, n: log and log(f"tokenizer merges {m}/{n}"))
        tok.save(TOK_PATH)
        return tok

    def pretrain_ids(self, tok):
        texts = self.corpus_text()
        h = hashlib.sha1((str(len(tok.merges)) + "".join(t[:64] + str(len(t)) for t in texts)).encode()).hexdigest()[:16]
        p = CACHE / f"pre_{h}.pt"
        if p.exists():
            return torch.load(p)
        eos = tok.id("<|eos|>")
        ids = []
        for t in texts:
            ids.extend(tok.encode(t, allow_special=False)); ids.append(eos)
        ids = torch.tensor(ids, dtype=torch.long)
        torch.save(ids, p)
        return ids

    # ------------------------------------------------------------ checkpoints
    def active_checkpoint(self):
        con = self.db()
        r = con.execute("SELECT value FROM settings WHERE key='active_ckpt'").fetchone()
        row = None
        if r and r["value"]:
            row = con.execute("SELECT * FROM checkpoints WHERE id=?", (int(r["value"]),)).fetchone()
        if not row:
            row = con.execute("SELECT * FROM checkpoints ORDER BY id DESC LIMIT 1").fetchone()
        con.close()
        return dict(row) if row else None

    def load_model(self, ckpt_row=None, preset="nano", vocab_size=None):
        if ckpt_row:
            blob = torch.load(MODELS / ckpt_row["path"], map_location="cpu")
            m = YMNet(blob["config"])
            m.load_state_dict({k: v.float() for k, v in blob["model"].items()}, strict=False)
            return m, blob.get("step", 0)
        cfg = dict(PRESETS[preset]); cfg["vocab_size"] = vocab_size
        return YMNet(cfg), 0

    def save_checkpoint(self, model, run_id, step, val_loss, train_loss, notes=""):
        con = self.db()
        n = con.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] + 1
        name = f"ym-v{n}"
        rel = f"checkpoints/{name}.pt"
        state = {k: v.detach().half() for k, v in model.state_dict().items() if k != "head.weight"}  # tied to emb  # fp16 on disk
        torch.save({"config": model.cfg, "model": state, "step": step, "val_loss": val_loss,
                    "created_at": now(), "tokenizer": "tokenizer.json"}, MODELS / rel)
        cur = con.execute("INSERT INTO checkpoints(name, run_id, path, params, step, val_loss, train_loss, "
                          "config, notes, created_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                          (name, run_id, rel, model.n_params(), step, val_loss, train_loss,
                           json.dumps(model.cfg), notes, now()))
        cid = cur.lastrowid
        con.execute("INSERT INTO settings(key,value) VALUES('active_ckpt',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(cid),))
        con.commit(); con.close()
        return cid, name

    # ------------------------------------------------------------ run control
    def start(self, opts):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("A training run is already in progress.")
            self.stop_flag.clear()
            con = self.db()
            cur = con.execute("INSERT INTO train_runs(mode, params, status, started_at) VALUES(?,?,?,?)",
                              (opts.get("mode", "mixed"), json.dumps(opts), "starting", now()))
            run_id = cur.lastrowid
            con.commit(); con.close()
            self.state = {"running": True, "run_id": run_id, "phase": "starting", "step": 0}
            self.thread = threading.Thread(target=self._run, args=(run_id, opts), daemon=True)
            self.thread.start()
            return run_id

    def stop(self):
        self.stop_flag.set()

    def _status(self, run_id, **kw):
        self.state.update(kw)
        con = self.db()
        sets = ", ".join(f"{k}=?" for k in kw if k in ("status", "error", "ended_at", "steps", "best_val", "ckpt_to", "ckpt_from", "n_params", "tokens"))
        vals = [kw[k] for k in kw if k in ("status", "error", "ended_at", "steps", "best_val", "ckpt_to", "ckpt_from", "n_params", "tokens")]
        if sets:
            con.execute(f"UPDATE train_runs SET {sets} WHERE id=?", (*vals, run_id))
        con.commit(); con.close()

    def _log(self, run_id, step, **kw):
        con = self.db()
        con.execute("INSERT INTO train_logs(run_id, step, loss, val_loss, lr, tok_s, msg, t) VALUES(?,?,?,?,?,?,?,?)",
                    (run_id, step, kw.get("loss"), kw.get("val_loss"), kw.get("lr"), kw.get("tok_s"), kw.get("msg"), now()))
        con.commit(); con.close()

    def _run(self, run_id, o):
        try:
            torch.manual_seed(int(o.get("seed", 1337)))
            threads = int(o.get("threads", 0) or os.cpu_count() or 1)
            torch.set_num_threads(max(1, threads))
            mode = o.get("mode", "mixed")
            msg = lambda m: self._log(run_id, self.state.get("step", 0), msg=m)

            tok = self.tokenizer()
            if tok is None or o.get("rebuild_tokenizer"):
                self._status(run_id, status="running", phase="tokenizer")
                msg("learning tokenizer from your data")
                tok = self.build_tokenizer(int(o.get("vocab_size", 4096)), log=msg)
                msg(f"tokenizer ready: {tok.vocab_size} tokens")

            base = None if o.get("from_scratch") else self.active_checkpoint()
            if base and json.loads(base["config"])["vocab_size"] != tok.vocab_size:
                msg("active checkpoint uses a different tokenizer; starting fresh weights")
                base = None
            model, start_step = self.load_model(base, o.get("preset", "nano"), tok.vocab_size)
            ctx = model.cfg["ctx"]
            self._status(run_id, status="running", phase="data", ckpt_from=base["id"] if base else None,
                         n_params=model.n_params())
            msg(f"model {model.n_params():,} params, {'continuing from ' + base['name'] if base else 'random init'}")

            pre = self.pretrain_ids(tok) if mode in ("pretrain", "mixed") else None
            if pre is not None and len(pre) < ctx * 4:
                if mode == "pretrain":
                    raise RuntimeError("Not enough text to pretrain. Add documents in Datasets.")
                pre = None
            sft = []
            if mode in ("sft", "mixed"):
                sft = [fmt_sft(tok, p, r, ctx) for p, r, _ in self.sft_pairs()]
                sft = [s for s in sft if sum(s[1]) > 0 and len(s[0]) > 2]
                if not sft and mode == "sft":
                    raise RuntimeError("No fine-tuning examples yet. Chat, correct, or upload Q&A pairs.")
            if pre is None and not sft:
                raise RuntimeError("No training data. Upload documents or Q&A pairs first.")

            # splits
            if pre is not None:
                cut = int(len(pre) * 0.95)
                pre_tr, pre_va = pre[:cut], pre[cut:]
                if len(pre_va) <= ctx + 1:
                    pre_va = pre_tr[-(ctx * 4):]
            random.Random(0).shuffle(sft)
            nva = max(1, len(sft) // 20) if len(sft) > 20 else 0
            sft_va, sft_tr = sft[:nva], sft[nva:] or sft
            tokens = (len(pre) if pre is not None else 0) + sum(len(s[0]) for s in sft)
            self._status(run_id, tokens=tokens)
            msg(f"data: {0 if pre is None else len(pre):,} pretrain tokens, {len(sft):,} fine-tune examples")

            B = int(o.get("batch_size", 16))
            pad = tok.id("<|pad|>")

            def batch(split):
                use_pre = pre is not None and (not sft or (mode != "sft" and random.random() < float(o.get("pretrain_mix", 0.5))))
                if use_pre:
                    src = pre_tr if split == "train" else pre_va
                    ix = torch.randint(0, len(src) - ctx - 1, (B,))
                    x = torch.stack([src[i:i + ctx] for i in ix])
                    y = torch.stack([src[i + 1:i + ctx + 1] for i in ix])
                    return x, y, None
                src = sft_tr if split == "train" or not sft_va else sft_va
                rows = [random.choice(src) for _ in range(B)]
                L = min(ctx, max(len(r[0]) - 1 for r in rows))
                x = torch.full((B, L), pad); y = torch.full((B, L), pad); m = torch.zeros((B, L))
                for i, (ids, mk) in enumerate(rows):
                    ids, mk = ids[: L + 1], mk[: L + 1]
                    n = len(ids) - 1
                    x[i, :n] = torch.tensor(ids[:-1]); y[i, :n] = torch.tensor(ids[1:]); m[i, :n] = torch.tensor(mk[1:], dtype=torch.float)
                return x, y, m

            steps = int(o.get("steps", 500))
            lr_max = float(o.get("lr", 3e-4 if base else 1e-3))
            warm = max(1, min(100, steps // 10))
            budget = float(o.get("max_minutes", 0)) * 60
            eval_every = int(o.get("eval_every", max(25, steps // 10)))
            opt = torch.optim.AdamW(model.parameters(), lr=lr_max, betas=(0.9, 0.95), weight_decay=0.1)

            @torch.no_grad()
            def evaluate():
                model.eval()
                ls = []
                for _ in range(int(o.get("eval_batches", 8))):
                    x, y, m = batch("val")
                    ls.append(model(x, y, m)[1].item())
                model.train()
                return sum(ls) / len(ls)

            self._status(run_id, phase="training")
            v0 = evaluate()
            self._log(run_id, 0, val_loss=v0, msg=f"starting val loss {v0:.3f} (perplexity {math.exp(min(v0, 20)):.1f})")
            best, t0, seen, last_loss = v0, time.time(), 0, None
            model.train()
            step = 0
            for step in range(1, steps + 1):
                if self.stop_flag.is_set():
                    msg("stopped by you; saving checkpoint"); break
                if budget and time.time() - t0 > budget:
                    msg("time budget reached; saving checkpoint"); break
                lr = lr_max * step / warm if step < warm else lr_max * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))))
                for g in opt.param_groups:
                    g["lr"] = lr
                x, y, m = batch("train")
                _, loss = model(x, y, m)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                seen += x.numel()
                last_loss = loss.item()
                self.state.update(step=step, total=steps, loss=last_loss, lr=lr,
                                  tok_s=seen / max(1e-6, time.time() - t0), elapsed=time.time() - t0)
                if step % 10 == 0:
                    self._log(run_id, step, loss=last_loss, lr=lr, tok_s=self.state["tok_s"])
                if step % eval_every == 0:
                    v = evaluate(); best = min(best, v)
                    self.state["val_loss"] = v
                    self._log(run_id, step, val_loss=v, msg=f"val loss {v:.3f}")
            v = evaluate(); best = min(best, v)
            self._log(run_id, step, val_loss=v, msg=f"final val loss {v:.3f} (perplexity {math.exp(min(v, 20)):.1f})")
            cid, name = self.save_checkpoint(model, run_id, start_step + step, v, last_loss,
                                             notes=o.get("notes", f"{mode} run #{run_id}"))
            msg(f"saved checkpoint {name}; now active")
            self._status(run_id, status="done", phase="done", ended_at=now(), steps=step, best_val=best, ckpt_to=cid)
        except Exception as e:
            self._log(run_id, self.state.get("step", 0), msg="error: " + str(e))
            self._status(run_id, status="failed", phase="failed", error=str(e)[:500], ended_at=now())
            traceback.print_exc()
        finally:
            self.state["running"] = False
