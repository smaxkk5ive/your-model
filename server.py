#!/usr/bin/env python3
"""
Your Model — your own AI: model, tokenizer, training pipeline, inference, memory.

    pip install -r requirements.txt
    python3 server.py            # http://localhost:8787   (training dashboard: /train)

No outside AI provider is used anywhere. The language model (ym/model.py) is a
transformer trained only on the data you give it; its weights live in models/.
SQLite holds chats, memories, datasets, training runs and checkpoint records.
"""
import json, os, re, sqlite3, sys, time, urllib.error, urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("DB_PATH", ROOT / "data" / "assistant.db"))
PORT = int(os.environ.get("PORT", "8787"))
UI = ROOT / "assistant.html"
TRAIN_UI = ROOT / "train.html"
ACCESS_PASSWORD = os.environ.get("ACCESS_PASSWORD", "")

DEFAULTS = {
    "name": "My Assistant",
    "temperature": "0.8",
    "max_tokens": "200",
    "learn_from_feedback": "1",
    "persona": "You are my personal assistant. Answer in my voice: direct, warm, no filler. Be brief unless asked for detail.",
    "auto_learn": "1",
    "retrieval_k": "6",
    "offline_fallback": "1",
}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    return con


def init_db():
    con = db()
    con.executescript("""
    CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE IF NOT EXISTS chats(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, created_at TEXT, updated_at TEXT);
    CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER NOT NULL, role TEXT NOT NULL,
        text TEXT NOT NULL, used_memories TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS memories(
        id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, kind TEXT DEFAULT 'fact',
        importance REAL DEFAULT 0.5, source TEXT DEFAULT 'chat', created_at TEXT, updated_at TEXT,
        uses INTEGER DEFAULT 0, last_used TEXT);
    CREATE TABLE IF NOT EXISTS feedback(
        id INTEGER PRIMARY KEY AUTOINCREMENT, message_id INTEGER, value INTEGER, note TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS datasets(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, kind TEXT, enabled INTEGER DEFAULT 1,
        n_chars INTEGER DEFAULT 0, n_items INTEGER DEFAULT 0, created_at TEXT);
    CREATE TABLE IF NOT EXISTS dataset_docs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER, text TEXT);
    CREATE TABLE IF NOT EXISTS sft_examples(
        id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id INTEGER, prompt TEXT, response TEXT,
        source TEXT, enabled INTEGER DEFAULT 1, created_at TEXT);
    CREATE TABLE IF NOT EXISTS train_runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, mode TEXT, params TEXT, status TEXT, error TEXT,
        started_at TEXT, ended_at TEXT, steps INTEGER, best_val REAL, ckpt_from INTEGER, ckpt_to INTEGER,
        n_params INTEGER, tokens INTEGER);
    CREATE TABLE IF NOT EXISTS train_logs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER, step INTEGER, loss REAL, val_loss REAL,
        lr REAL, tok_s REAL, msg TEXT, t TEXT);
    CREATE TABLE IF NOT EXISTS checkpoints(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, run_id INTEGER, path TEXT, params INTEGER,
        step INTEGER, val_loss REAL, train_loss REAL, config TEXT, notes TEXT, created_at TEXT);
    CREATE TABLE IF NOT EXISTS evals(
        id INTEGER PRIMARY KEY AUTOINCREMENT, checkpoint_id INTEGER, prompt TEXT, output TEXT,
        expected TEXT, score REAL, created_at TEXT);
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, content='memories', content_rowid='id');
    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
        INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
    END;
    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
    END;
    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
        INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
        INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text);
    END;
    """)
    con.commit()
    con.close()


def settings_all():
    con = db()
    rows = con.execute("SELECT key, value FROM settings").fetchall()
    con.close()
    out = dict(DEFAULTS)
    out.update({r["key"]: r["value"] for r in rows})
    return out


def settings_set(patch):
    con = db()
    for k, v in patch.items():
        if k in DEFAULTS:
            con.execute("INSERT INTO settings(key, value) VALUES(?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, str(v)))
    con.commit()
    con.close()


def normalize(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def save_memory(text, kind="fact", importance=0.5, source="chat"):
    text = (text or "").strip()
    if len(text) < 3:
        return None
    con = db()
    norm = normalize(text)
    existing = con.execute("SELECT id FROM memories WHERE lower(text)=lower(?)", (text,)).fetchone()
    if existing:
        con.execute("UPDATE memories SET importance=MAX(importance, ?), updated_at=? WHERE id=?",
                    (importance, now(), existing["id"]))
        con.commit(); con.close()
        return existing["id"]
    cur = con.execute(
        "INSERT INTO memories(text, kind, importance, source, created_at, updated_at) VALUES(?,?,?,?,?,?)",
        (text, kind, max(0.0, min(1.0, importance)), source, now(), now()))
    con.commit(); con.close()
    return cur.lastrowid


def memory_by_id(mid):
    con = db()
    row = con.execute("SELECT * FROM memories WHERE id=?", (mid,)).fetchone()
    con.close()
    return dict(row) if row else None


def memory_list(q="", limit=100, kind=""):
    con = db()
    limit = max(1, min(500, int(limit)))
    if q.strip():
        match = " OR ".join(f'"{w}"' for w in re.findall(r"\w+", q)[:12]) or '""'
        try:
            rows = con.execute(
                "SELECT m.* FROM memories_fts f JOIN memories m ON m.id=f.rowid "
                "WHERE memories_fts MATCH ? ORDER BY bm25(memories_fts) LIMIT ?", (match, limit)).fetchall()
        except sqlite3.OperationalError:
            rows = []
        if not rows:
            like = f"%{q.strip()}%"
            rows = con.execute("SELECT * FROM memories WHERE text LIKE ? ORDER BY updated_at DESC LIMIT ?",
                               (like, limit)).fetchall()
    elif kind:
        rows = con.execute("SELECT * FROM memories WHERE kind=? ORDER BY importance DESC, updated_at DESC LIMIT ?",
                           (kind, limit)).fetchall()
    else:
        rows = con.execute("SELECT * FROM memories ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)).fetchall()
    con.close()
    return [dict(r) for r in rows]


def retrieve(query, k=6):
    words = re.findall(r"\w+", (query or "").lower())
    words = [w for w in words if len(w) > 1][:14]
    con = db()
    found, seen = [], set()
    if words:
        match = " OR ".join(f'"{w}"' for w in words)
        try:
            rows = con.execute(
                "SELECT m.*, bm25(memories_fts) AS rank FROM memories_fts f JOIN memories m ON m.id=f.rowid "
                "WHERE memories_fts MATCH ? ORDER BY rank LIMIT 24", (match,)).fetchall()
            for r in rows:
                if r["id"] in seen:
                    continue
                seen.add(r["id"]); found.append(dict(r))
        except sqlite3.OperationalError:
            pass
    if len(found) < k:
        for r in con.execute(
            "SELECT * FROM memories WHERE kind='correction' ORDER BY updated_at DESC LIMIT 3").fetchall():
            if r["id"] not in seen:
                seen.add(r["id"]); found.append(dict(r))
    if len(found) < k:
        for r in con.execute(
            "SELECT * FROM memories ORDER BY importance DESC, updated_at DESC LIMIT ?", (k,)).fetchall():
            if r["id"] not in seen:
                seen.add(r["id"]); found.append(dict(r))
    con.close()

    def score(m):
        base = -m.get("rank", 0) if m.get("rank") is not None else 0
        return base * 1000 + m.get("importance", 0.5) * 10 + (m.get("kind") == "correction") * 5

    found.sort(key=score, reverse=True)
    out = found[:k]
    if out:
        con = db()
        for m in out:
            con.execute("UPDATE memories SET uses=uses+1, last_used=? WHERE id=?", (now(), m["id"]))
        con.commit(); con.close()
    return out


def build_system_prompt(s, memories):
    parts = [s["persona"].strip()]
    if memories:
        lines = "\n".join(f"- ({m.get('kind', 'fact')}) {m['text']}" for m in memories)
        parts.append("What you remember about me and our work (use it when relevant; never invent):\n" + lines)
    parts.append("Be concise. If you don't know, say so instead of making things up.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- your own model
from ym.trainer import Trainer, TOK_PATH, MODELS  # noqa: E402
from ym.engine import Engine  # noqa: E402

TRAINER = Trainer(lambda: db())
ENGINE = Engine(TRAINER)


def ai_configured(s=None):
    """True when your own trained checkpoint exists. No outside AI is ever called."""
    try:
        return ENGINE.ready()
    except Exception:
        return False


# Rule-based memory capture (no AI needed): explicit teaching phrases become memories.
LEARN_PATTERNS = [
    (re.compile(r"^(?:please\s+)?remember(?:\s+that)?\s+(.{3,400})$", re.I), "fact", 0.8),
    (re.compile(r"^(?:note|fyi)[:,]?\s+(.{3,400})$", re.I), "fact", 0.6),
    (re.compile(r"\b(my (?:name|birthday|email|phone|job|goal|favorite [a-z]+) (?:is|are) .{2,200})", re.I), "fact", 0.8),
    (re.compile(r"\b(i (?:like|love|prefer|hate|don't like|do not like|always|never) .{2,200})", re.I), "preference", 0.7),
    (re.compile(r"\b(i(?:'m| am) (?:working on|building|learning) .{2,200})", re.I), "project", 0.7),
]


def extract_memories(s, user_text, reply_text=""):
    n = 0
    for line in re.split(r"(?<=[.!?])\s+|\n", user_text or ""):
        line = line.strip()
        for rx, kind, imp in LEARN_PATTERNS:
            m = rx.search(line)
            if m:
                text = m.group(1).strip().rstrip(".")
                text = re.sub(r"^(?i:my)\b", "Your", text) if kind == "fact" and text.lower().startswith("my ") else text
                text = re.sub(r"^(?i:i(?:'m| am))\b", "You are", text)
                text = re.sub(r"^(?i:i)\b", "You", text)
                if save_memory(text[0].upper() + text[1:], kind, imp, "chat"):
                    n += 1
                break
    return n


def chunk_text(text, size=700):
    text = re.sub(r"\r\n?", "\n", text or "")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    buf, out = "", []
    for p in paras:
        if buf and len(buf) + len(p) + 2 > size:
            out.append(buf); buf = p
        else:
            buf = (buf + "\n\n" + p).strip() if buf else p
    if buf.strip():
        out.append(buf)
    if not out and text.strip():
        out = [text.strip()[:size]]
    return [c for c in out if len(c) >= 20]


# ---------------------------------------------------------------- training API

def add_sft(prompt, response, source="manual", dataset_id=None):
    prompt, response = (prompt or "").strip(), (response or "").strip()
    if not prompt or not response:
        return None
    con = db()
    cur = con.execute("INSERT INTO sft_examples(dataset_id, prompt, response, source, created_at) VALUES(?,?,?,?,?)",
                      (dataset_id, prompt[:4000], response[:4000], source, now()))
    con.commit(); con.close()
    return cur.lastrowid


def parse_pairs(text):
    """JSONL ({prompt,response} / {instruction,input,response} / {question,answer}) or Q:/A: blocks."""
    pairs = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            j = json.loads(line)
        except Exception:
            continue
        p = j.get("prompt") or j.get("question") or j.get("instruction") or j.get("user") or ""
        if j.get("input") or j.get("context"):
            p = f"{p}\n\n{j.get('input') or j.get('context')}"
        r = j.get("response") or j.get("answer") or j.get("output") or j.get("assistant") or ""
        if p and r:
            pairs.append((str(p), str(r)))
    if not pairs:
        for blk in re.split(r"\n\s*\n", text):
            m = re.match(r"\s*(?:Q|User|Question)\s*:\s*(.+?)\n\s*(?:A|Assistant|Answer)\s*:\s*(.+)", blk, re.S | re.I)
            if m:
                pairs.append((m.group(1).strip(), m.group(2).strip()))
    return pairs


def create_dataset(name, kind, text):
    con = db()
    cur = con.execute("INSERT INTO datasets(name, kind, created_at) VALUES(?,?,?)", (name, kind, now()))
    did = cur.lastrowid
    con.commit(); con.close()
    if kind == "sft":
        pairs = parse_pairs(text)
        con = db()
        con.executemany("INSERT INTO sft_examples(dataset_id, prompt, response, source, created_at) VALUES(?,?,?,?,?)",
                        [(did, p[:4000], r[:4000], "dataset", now()) for p, r in pairs])
        con.execute("UPDATE datasets SET n_items=?, n_chars=? WHERE id=?",
                    (len(pairs), sum(len(p) + len(r) for p, r in pairs), did))
        con.commit(); con.close()
        n = len(pairs)
    else:
        text = re.sub(r"\r\n?", "\n", text)
        docs = [d for d in re.split(r"\n{3,}", text) if d.strip()] or [text]
        con = db()
        con.executemany("INSERT INTO dataset_docs(dataset_id, text) VALUES(?,?)", [(did, d) for d in docs])
        con.execute("UPDATE datasets SET n_items=?, n_chars=? WHERE id=?", (len(docs), len(text), did))
        con.commit(); con.close()
        n = len(docs)
    return {"id": did, "items": n}


def fetch_text(url, limit=30_000_000):
    req = urllib.request.Request(url, headers={"User-Agent": "YourModel/2"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read(limit)
    text = raw.decode("utf-8", "ignore")
    # strip Project Gutenberg boilerplate when present
    a = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", text)
    b = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", text)
    if a:
        text = text[a.end(): b.start() if b else None]
    return text


def register_disk_checkpoints():
    """Weights shipped in models/ (e.g. committed to git) get registered on boot."""
    import torch
    ck_dir = MODELS / "checkpoints"
    if not ck_dir.exists():
        return
    con = db()
    known = {r["path"] for r in con.execute("SELECT path FROM checkpoints")}
    for p in sorted(ck_dir.glob("*.pt"), key=lambda x: x.stat().st_mtime):
        rel = f"checkpoints/{p.name}"
        if rel in known:
            continue
        try:
            blob = torch.load(p, map_location="cpu")
            n = sum(v.numel() for k, v in blob["model"].items() if k != "head.weight")
            con.execute("INSERT INTO checkpoints(name, path, params, step, val_loss, config, notes, created_at) "
                        "VALUES(?,?,?,?,?,?,?,?)", (p.stem, rel, n, blob.get("step", 0), blob.get("val_loss"),
                                                    json.dumps(blob["config"]), "loaded from disk",
                                                    blob.get("created_at", now())))
        except Exception as e:
            print("skip checkpoint", p, e)
    con.commit(); con.close()


def rows(sql, args=()):
    con = db()
    out = [dict(r) for r in con.execute(sql, args).fetchall()]
    con.close()
    return out


def train_get(path, qs):
    if path == "/api/train/status":
        st = dict(TRAINER.state)
        rid = st.get("run_id")
        st["logs"] = rows("SELECT * FROM train_logs WHERE run_id=? ORDER BY id DESC LIMIT 30", (rid,))[::-1] if rid else []
        return st
    if path == "/api/train/runs":
        return rows("SELECT * FROM train_runs ORDER BY id DESC LIMIT 50")
    if path == "/api/train/logs":
        rid = int(qs.get("run", ["0"])[0])
        return rows("SELECT step, loss, val_loss, lr, tok_s, msg, t FROM train_logs WHERE run_id=? ORDER BY id", (rid,))
    if path == "/api/checkpoints":
        act = TRAINER.active_checkpoint()
        out = rows("SELECT * FROM checkpoints ORDER BY id DESC")
        for c in out:
            c["active"] = bool(act and act["id"] == c["id"])
            c["size_mb"] = round((MODELS / c["path"]).stat().st_size / 1e6, 2) if (MODELS / c["path"]).exists() else None
        return out
    if path == "/api/datasets":
        return rows("SELECT * FROM datasets ORDER BY id DESC")
    if path == "/api/sft":
        return rows("SELECT * FROM sft_examples ORDER BY id DESC LIMIT ?", (int(qs.get("limit", ["100"])[0]),))
    if path == "/api/model":
        from ym.model import PRESETS
        tok = TRAINER.tokenizer()
        con = db()
        st = {"sft": con.execute("SELECT COUNT(*) FROM sft_examples WHERE enabled=1").fetchone()[0],
              "text_chars": con.execute("SELECT COALESCE(SUM(n_chars),0) FROM datasets WHERE kind='text' AND enabled=1").fetchone()[0],
              "memories": con.execute("SELECT COUNT(*) FROM memories").fetchone()[0]}
        con.close()
        info = ENGINE.info()
        import torch
        return {**info, "tokenizer": tok and {"vocab_size": tok.vocab_size, "merges": len(tok.merges)},
                "presets": PRESETS, "data": st, "hardware": {
                    "cuda": torch.cuda.is_available(), "threads": torch.get_num_threads(), "cpus": os.cpu_count()},
                "evals": rows("SELECT * FROM evals ORDER BY id DESC LIMIT 30")}
    return {"error": "not found"}


def train_post(path, b):
    if path == "/api/train/start":
        try:
            return {"run_id": TRAINER.start(b)}, 200
        except RuntimeError as e:
            return {"error": str(e)}, 409
    if path == "/api/train/stop":
        TRAINER.stop(); return {"ok": True}, 200
    if path == "/api/checkpoints/activate":
        settings_set_raw("active_ckpt", str(int(b["id"])))
        return {"ok": True}, 200
    if path == "/api/datasets":
        text = b.get("text") or ""
        if b.get("url"):
            try:
                text = fetch_text(b["url"])
            except Exception as e:
                return {"error": f"download failed: {e}"}, 400
        if len(text.strip()) < 20:
            return {"error": "dataset is empty"}, 400
        kind = "sft" if b.get("kind") == "sft" else "text"
        out = create_dataset(b.get("name") or (b.get("url") or "dataset")[-60:], kind, text)
        if kind == "sft" and not out["items"]:
            return {"error": "no Q&A pairs found (use JSONL with prompt/response, or Q:/A: blocks)"}, 400
        return out, 201
    m = re.fullmatch(r"/api/datasets/(\d+)/toggle", path)
    if m:
        con = db(); con.execute("UPDATE datasets SET enabled=1-enabled WHERE id=?", (int(m.group(1)),)); con.commit(); con.close()
        return {"ok": True}, 200
    if path == "/api/sft":
        sid = add_sft(b.get("prompt"), b.get("response"), b.get("source", "manual"))
        return ({"id": sid}, 201) if sid else ({"error": "prompt and response required"}, 400)
    if path == "/api/model/test":
        if not ai_configured():
            return {"error": "no trained checkpoint yet"}, 400
        t0 = time.time()
        prompt = b.get("prompt") or ""
        temp = float(b.get("temperature", 0.8)); n = int(b.get("max_tokens", 120))
        if b.get("mode") == "complete":
            out = ENGINE.complete(prompt, max_new=n, temperature=temp)
        else:
            out = "".join(ENGINE.stream("", [], [{"role": "user", "text": prompt}], max_new=n, temperature=temp))
        ck = TRAINER.active_checkpoint()
        con = db()
        con.execute("INSERT INTO evals(checkpoint_id, prompt, output, created_at) VALUES(?,?,?,?)", (ck["id"], prompt, out, now()))
        con.commit(); con.close()
        return {"output": out, "ms": int((time.time() - t0) * 1000), "checkpoint": ck["name"]}, 200
    if path == "/api/model/eval":
        return run_eval(int(b.get("n", 8))), 200
    if path == "/api/model/tokenize":
        tok = TRAINER.tokenizer()
        if not tok:
            return {"error": "no tokenizer yet"}, 400
        ids = tok.encode(b.get("text", ""), allow_special=False)
        return {"ids": ids[:500], "pieces": [tok.decode([i]) for i in ids[:500]], "count": len(ids)}, 200
    return {"error": "not found"}, 404


def settings_set_raw(k, v):
    con = db()
    con.execute("INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (k, v))
    con.commit(); con.close()


def run_eval(n=8):
    """Honest scoring on your Q&A examples: average loss on the reference answers, plus
    word-overlap between generated and reference answers (0 = nothing in common, 1 = identical words)."""
    import torch
    from ym.trainer import fmt_sft
    if not ai_configured():
        return {"error": "no trained checkpoint yet"}
    pairs = [(p, r) for p, r, _ in TRAINER.sft_pairs()]
    if not pairs:
        return {"error": "add some Q&A examples first"}
    import random as _r
    sample = _r.Random(7).sample(pairs, min(n, len(pairs)))
    model, tok = ENGINE._ensure()
    ctx = model.cfg["ctx"]
    losses, overlaps, items = [], [], []
    for p, r in sample:
        ids, mask = fmt_sft(tok, p, r, ctx)
        x = torch.tensor([ids[:-1]]); y = torch.tensor([ids[1:]]); m = torch.tensor([mask[1:]], dtype=torch.float)
        with torch.no_grad():
            losses.append(model(x, y, m)[1].item())
        out = "".join(ENGINE.stream("", [], [{"role": "user", "text": p}], max_new=60, temperature=0.0))
        a, bb = set(normalize(out).split()), set(normalize(r).split())
        ov = len(a & bb) / max(1, len(a | bb))
        overlaps.append(ov)
        items.append({"prompt": p[:200], "expected": r[:200], "output": out[:300], "overlap": round(ov, 3)})
    ck = TRAINER.active_checkpoint()
    import math
    res = {"checkpoint": ck["name"], "avg_loss": round(sum(losses) / len(losses), 4),
           "perplexity": round(math.exp(min(20, sum(losses) / len(losses))), 2),
           "word_overlap": round(sum(overlaps) / len(overlaps), 4), "n": len(items), "items": items}
    con = db()
    con.execute("INSERT INTO evals(checkpoint_id, prompt, output, score, created_at) VALUES(?,?,?,?,?)",
                (ck["id"], "[eval suite]", json.dumps(res)[:20000], res["word_overlap"], now()))
    con.commit(); con.close()
    return res


def train_delete(kind, i):
    con = db()
    if kind == "datasets":
        con.execute("DELETE FROM dataset_docs WHERE dataset_id=?", (i,))
        con.execute("DELETE FROM sft_examples WHERE dataset_id=?", (i,))
        con.execute("DELETE FROM datasets WHERE id=?", (i,))
    elif kind == "sft":
        con.execute("DELETE FROM sft_examples WHERE id=?", (i,))
    elif kind == "checkpoints":
        act = TRAINER.active_checkpoint()
        if act and act["id"] == i:
            con.close(); return {"error": "can't delete the active checkpoint"}
        row = con.execute("SELECT path FROM checkpoints WHERE id=?", (i,)).fetchone()
        if row and (MODELS / row["path"]).exists():
            (MODELS / row["path"]).unlink()
        con.execute("DELETE FROM checkpoints WHERE id=?", (i,))
    con.commit(); con.close()
    return {"ok": True}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "YourModel/2.0"

    def log_message(self, fmt, *args):
        if os.environ.get("QUIET"):
            return
        sys.stderr.write("%s %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # helpers
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:
            return {}

    def route(self):
        return urlparse(self.path)

    def authed(self):
        """Optional lock: set ACCESS_PASSWORD and open /login?key=... once per device."""
        if not ACCESS_PASSWORD:
            return True
        cookie = self.headers.get("Cookie") or ""
        if f"ymkey={ACCESS_PASSWORD}" in cookie.replace(" ", "").split(";"):
            return True
        return self.headers.get("X-Access-Key") == ACCESS_PASSWORD

    def deny(self):
        if self.route().path.startswith("/api/"):
            return self.send_json({"error": "locked: open /login?key=YOUR_PASSWORD first"}, 401)
        body = (b"<meta name=viewport content='width=device-width'><body style='font:16px system-ui;"
                b"background:#111;color:#eee;padding:40px'><h2>Your Model is locked</h2><form action=/login>"
                b"<input name=key type=password placeholder=Password style='font-size:16px;padding:8px'> "
                b"<button style='font-size:16px;padding:8px'>Open</button></form>")
        self.send_response(401)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def send_file(self, p):
        data = p.read_bytes() if p.exists() else b"<h1>missing</h1>"
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        u = self.route()
        path, qs = u.path, parse_qs(u.query)
        if path == "/login":
            key = qs.get("key", [""])[0]
            if ACCESS_PASSWORD and key == ACCESS_PASSWORD:
                self.send_response(302)
                self.send_header("Set-Cookie", f"ymkey={key}; Path=/; Max-Age=31536000; HttpOnly; SameSite=Lax")
                self.send_header("Location", "/"); self.end_headers(); return
            return self.deny()
        if not self.authed():
            return self.deny()
        try:
            if path in ("/", "/index.html", "/assistant.html"):
                return self.send_file(UI)
            if path in ("/train", "/train.html"):
                return self.send_file(TRAIN_UI)

            if path == "/api/health":
                info = ENGINE.info()
                ck = info["checkpoint"]
                return self.send_json({"ok": True, "ai": {
                    "configured": info["ready"], "base_url": "local (your weights)",
                    "model": ck["name"] if ck else ""}, "training": TRAINER.state.get("running", False)})

            if path == "/api/settings":
                return self.send_json(settings_all())

            if path.startswith("/api/train") or path.startswith("/api/checkpoints") or \
                    path.startswith("/api/datasets") or path.startswith("/api/sft") or path.startswith("/api/model"):
                return self.send_json(train_get(path, qs))

            if path == "/api/chats":
                con = db()
                rows = con.execute("SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.chat_id=c.id) AS n "
                                   "FROM chats c ORDER BY updated_at DESC").fetchall()
                con.close()
                return self.send_json([dict(r) for r in rows])

            if re.fullmatch(r"/api/chats/\d+/messages", path):
                cid = int(path.split("/")[3])
                con = db()
                rows = con.execute("SELECT * FROM messages WHERE chat_id=? ORDER BY id", (cid,)).fetchall()
                con.close()
                return self.send_json([dict(r) for r in rows])

            if path == "/api/memories":
                return self.send_json(memory_list(qs.get("q", [""])[0], qs.get("limit", ["100"])[0],
                                                 qs.get("kind", [""])[0]))

            if path == "/api/stats":
                con = db()
                st = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in ("memories", "chats", "messages", "feedback")}
                st["kinds"] = {r["kind"]: r["n"] for r in con.execute(
                    "SELECT kind, COUNT(*) n FROM memories GROUP BY kind")}
                con.close()
                return self.send_json(st)

            if path == "/api/export":
                con = db()
                chats = []
                for c in con.execute("SELECT * FROM chats ORDER BY id").fetchall():
                    msgs = con.execute("SELECT role, text, created_at FROM messages WHERE chat_id=? ORDER BY id",
                                       (c["id"],)).fetchall()
                    chats.append({"title": c["title"], "created_at": c["created_at"],
                                  "messages": [dict(m) for m in msgs]})
                out = {
                    "version": 2, "exported_at": now(), "kind": "your-model-backup",
                    "settings": settings_all(),
                    "memories": [dict(r) for r in con.execute("SELECT * FROM memories ORDER BY id")],
                    "chats": chats,
                    "feedback": [dict(r) for r in con.execute("SELECT * FROM feedback ORDER BY id")],
                }
                con.close()
                return self.send_json(out)

            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_POST(self):
        path = self.route().path
        if not self.authed():
            return self.deny()
        try:
            if path.startswith("/api/train") or path.startswith("/api/checkpoints") or \
                    path.startswith("/api/datasets") or path.startswith("/api/sft") or path.startswith("/api/model"):
                out, code = train_post(path, self.body())
                return self.send_json(out, code)
            if path == "/api/chat":
                return self.chat(self.body())
            if path == "/api/learn":
                b = self.body()
                chunks = chunk_text(b.get("text", ""))
                ids = [save_memory(c, "knowledge", 0.6, "train") for c in chunks]
                ids = [i for i in ids if i]
                return self.send_json({"saved": len(ids), "ids": ids})
            if path == "/api/memories":
                b = self.body()
                mid = save_memory(b.get("text", ""), b.get("kind", "fact"),
                                  float(b.get("importance", 0.7)), b.get("source", "manual"))
                if not mid:
                    return self.send_json({"error": "text too short"}, 400)
                return self.send_json(memory_by_id(mid), 201)
            if path == "/api/feedback":
                return self.feedback(self.body())
            if path == "/api/settings":
                b = self.body()
                settings_set(b)
                return self.send_json(settings_all())
            if path == "/api/ai/test":
                if not ai_configured():
                    return self.send_json({"ok": False, "error": "no trained checkpoint yet"}, 400)
                t0 = time.time()
                txt = ENGINE.complete("Hello", max_new=12)
                return self.send_json({"ok": True, "reply": txt[:120], "ms": int((time.time() - t0) * 1000)})
            if path == "/api/import":
                return self.import_backup(self.body())
            if path == "/api/reset":
                con = db()
                for t in ("messages", "chats", "memories", "feedback", "sft_examples"):
                    con.execute(f"DELETE FROM {t}")
                con.commit(); con.close()
                return self.send_json({"ok": True})
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_PUT(self):
        if not self.authed():
            return self.deny()
        m = re.fullmatch(r"/api/memories/(\d+)", self.route().path)
        if not m:
            return self.send_json({"error": "not found"}, 404)
        mid = int(m.group(1))
        if not memory_by_id(mid):
            return self.send_json({"error": "no such memory"}, 404)
        b = self.body()
        con = db()
        con.execute("UPDATE memories SET text=?, kind=?, importance=?, updated_at=? WHERE id=?",
                    (b.get("text", ""), b.get("kind", "fact"),
                     float(b.get("importance", 0.5)), now(), mid))
        con.commit(); con.close()
        return self.send_json(memory_by_id(mid))

    def do_DELETE(self):
        path = self.route().path
        if not self.authed():
            return self.deny()
        m = re.fullmatch(r"/api/(datasets|sft|checkpoints)/(\d+)", path)
        if m:
            return self.send_json(train_delete(m.group(1), int(m.group(2))))
        m = re.fullmatch(r"/api/memories/(\d+)", path)
        if m:
            con = db()
            con.execute("DELETE FROM memories WHERE id=?", (int(m.group(1)),))
            con.commit(); con.close()
            return self.send_json({"ok": True})
        m = re.fullmatch(r"/api/chats/(\d+)", path)
        if m:
            cid = int(m.group(1))
            con = db()
            con.execute("DELETE FROM messages WHERE chat_id=?", (cid,))
            con.execute("DELETE FROM chats WHERE id=?", (cid,))
            con.commit(); con.close()
            return self.send_json({"ok": True})
        self.send_json({"error": "not found"}, 404)

    # ------------------------------------------------------------ chat

    def chat(self, b):
        text = (b.get("text") or "").strip()
        if not text:
            return self.send_json({"error": "empty message"}, 400)
        s = settings_all()
        con = db()
        cid = b.get("chat_id")
        if not cid:
            title = text[:48] + ("…" if len(text) > 48 else "")
            cur = con.execute("INSERT INTO chats(title, created_at, updated_at) VALUES(?,?,?)",
                              (title, now(), now()))
            cid = cur.lastrowid
        con.execute("INSERT INTO messages(chat_id, role, text, created_at) VALUES(?,?,?,?)",
                    (cid, "user", text, now()))
        user_mid = con.execute("SELECT last_insert_rowid() AS i").fetchone()["i"]
        con.commit()
        hist = [dict(r) for r in con.execute(
            "SELECT role, text FROM messages WHERE chat_id=? ORDER BY id DESC LIMIT 12", (cid,)).fetchall()][::-1]
        con.close()

        learned = extract_memories(s, text) if s.get("auto_learn") == "1" else 0
        memories = retrieve(text, int(s.get("retrieval_k", "6")))
        mem_list = [{"id": m["id"], "text": m["text"], "kind": m["kind"]} for m in memories]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def emit(obj):
            try:
                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        emit({"type": "meta", "chat_id": cid, "user_message_id": user_mid, "memories": mem_list})
        answer, error = "", None

        if ai_configured(s):
            try:
                for piece in ENGINE.stream(s["persona"], memories, hist,
                                           max_new=int(float(s.get("max_tokens", "200"))),
                                           temperature=float(s.get("temperature", "0.8"))):
                    answer += piece
                    emit({"type": "delta", "text": piece})
            except Exception as e:
                error = f"Model error: {e}"
        elif s.get("offline_fallback") == "1" and memories:
            answer = "No AI is connected, but I found this in memory:\n" + "\n".join(
                f"• {m['text']}" for m in memories[:5])
            emit({"type": "delta", "text": answer})
            emit({"type": "offline"})
        else:
            error = "Your model isn't trained yet. Open the Training dashboard (/train) and start a run."

        if error:
            emit({"type": "error", "message": error})
        if not answer.strip() and not error:
            error = "The model returned an empty answer."
            emit({"type": "error", "message": error})


        con = db()
        con.execute("INSERT INTO messages(chat_id, role, text, used_memories, created_at) VALUES(?,?,?,?,?)",
                    (cid, "assistant", answer, json.dumps([m["id"] for m in memories]), now()))
        amid = con.execute("SELECT last_insert_rowid() AS i").fetchone()["i"]
        con.execute("UPDATE chats SET updated_at=? WHERE id=?", (now(), cid))
        con.commit(); con.close()

        emit({"type": "done", "chat_id": cid, "assistant_message_id": amid,
              "learned": learned, "memories_used": len(mem_list), "error": error})

    def feedback(self, b):
        mid = b.get("message_id")
        value = int(b.get("value", 0))
        note = (b.get("note") or "").strip()
        con = db()
        msg = con.execute("SELECT m.*, c.title FROM messages m JOIN chats c ON c.id=m.chat_id WHERE m.id=?",
                          (mid,)).fetchone()
        con.execute("INSERT INTO feedback(message_id, value, note, created_at) VALUES(?,?,?,?)",
                    (mid, value, note, now()))
        con.commit(); con.close()
        learned = 0
        if value < 0 and note:
            asked = ""
            if msg:
                con = db()
                row = con.execute("SELECT text FROM messages WHERE chat_id=? AND role='user' AND id<? "
                                  "ORDER BY id DESC LIMIT 1", (msg["chat_id"], msg["id"])).fetchone()
                con.close()
                asked = (row["text"] if row else "").strip()
            text = (f'When I asked "{asked[:160]}", you got it wrong. ' if asked else "") + note
            if save_memory(text, "correction", 0.95, "feedback"):
                learned = 1
            if asked and settings_all().get("learn_from_feedback") == "1":
                add_sft(asked, note, "correction")
        elif value > 0 and msg and msg["role"] == "assistant" and settings_all().get("learn_from_feedback") == "1":
            con = db()
            row = con.execute("SELECT text FROM messages WHERE chat_id=? AND role='user' AND id<? "
                              "ORDER BY id DESC LIMIT 1", (msg["chat_id"], msg["id"])).fetchone()
            con.close()
            if row and msg["text"].strip():
                add_sft(row["text"], msg["text"], "liked")
                learned = 1
        return self.send_json({"ok": True, "learned": learned})

    def import_backup(self, b):
        if b.get("kind") not in (None, "your-model-backup"):
            return self.send_json({"error": "not a Your Model backup"}, 400)
        mem_n = chat_n = 0
        for m in b.get("memories", []):
            if isinstance(m, dict) and m.get("text"):
                if save_memory(m["text"], m.get("kind", "fact"), float(m.get("importance", 0.6)), "import"):
                    mem_n += 1
        con = db()
        for c in b.get("chats", []):
            if not isinstance(c, dict) or not c.get("messages"):
                continue
            cur = con.execute("INSERT INTO chats(title, created_at, updated_at) VALUES(?,?,?)",
                              (c.get("title") or "Imported chat", now(), now()))
            cid = cur.lastrowid
            for m in c["messages"]:
                con.execute("INSERT INTO messages(chat_id, role, text, created_at) VALUES(?,?,?,?)",
                            (cid, m.get("role", "user"), m.get("text", ""), now()))
            chat_n += 1
        con.commit(); con.close()
        return self.send_json({"memories": mem_n, "chats": chat_n})


def main():
    init_db()
    register_disk_checkpoints()
    srv = ThreadingHTTPServer(("0.0.0.0" if os.environ.get("HOST") else "127.0.0.1", PORT), Handler)
    print(f"Your Model running: http://localhost:{PORT}")
    print(f"Database: {DB_PATH}")
    s = settings_all()
    info = ENGINE.info()
    print("Model:", info["checkpoint"]["name"] if info["ready"] else "not trained yet (open /train)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
