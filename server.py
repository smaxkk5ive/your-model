#!/usr/bin/env python3
"""
Your Model — backend + database.

    python3 server.py            # http://localhost:8787

Zero dependencies. SQLite for chats, memories, feedback. Talks to any
OpenAI-compatible model endpoint (Ollama, LM Studio, vLLM, OpenAI…).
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

DEFAULTS = {
    "name": "My Assistant",
    "base_url": os.environ.get("AI_BASE", "http://localhost:11434/v1"),
    "model": os.environ.get("AI_MODEL", ""),
    "api_key": "",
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


def ai_configured(s=None):
    s = s or settings_all()
    return bool(s["base_url"] and s["model"])


def completions_url(base):
    b = (base or "").strip().rstrip("/")
    if b.endswith("/chat/completions"):
        return b
    if re.search(r"/v\d+$", b):
        return b + "/chat/completions"
    return b + "/v1/chat/completions"


def ai_request(s, messages, stream=False, max_tokens=1024, timeout=120, temperature=0.7):
    payload = {"model": s["model"], "messages": messages, "stream": stream,
               "temperature": temperature}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    data = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if s["api_key"]:
        headers["Authorization"] = "Bearer " + s["api_key"]
    req = urllib.request.Request(completions_url(s["base_url"]), data=data, headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=timeout)


def ai_text(s, messages, max_tokens=256, timeout=60):
    with ai_request(s, messages, stream=False, max_tokens=max_tokens, timeout=timeout) as r:
        j = json.loads(r.read().decode())
    return (j.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""


def ai_stream(s, messages):
    with ai_request(s, messages, stream=True) as r:
        ctype = r.headers.get("content-type", "")
        if "event-stream" not in ctype:
            j = json.loads(r.read().decode())
            yield (j.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
            return
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
                delta = (j.get("choices") or [{}])[0].get("delta") or {}
                piece = delta.get("content") or ""
            except Exception:
                continue
            if piece:
                yield piece


EXTRACT_PROMPT = """Extract long-term facts about the user from this exchange.
Return ONLY a JSON array (max 5 objects), no prose:
[{"text": "durable fact, first person or neutral", "kind": "fact|preference|project|correction", "importance": 0.0-1.0}]
Only include things worth remembering for weeks. Ignore small talk, guesses and questions.
Return [] if nothing is worth saving."""


def extract_memories(s, user_text, reply_text):
    if not ai_configured(s):
        return 0
    try:
        raw = ai_text(s, [
            {"role": "system", "content": EXTRACT_PROMPT},
            {"role": "user", "content": f"User: {user_text}\nAssistant: {reply_text}"},
        ], max_tokens=400, timeout=45)
    except Exception:
        return 0
    m = re.search(r"\[.*\]", raw, re.S)
    if not m:
        return 0
    try:
        items = json.loads(m.group(0))
    except Exception:
        return 0
    n = 0
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", "")).strip()
        if len(text) < 3 or len(text) > 500:
            continue
        kind = it.get("kind") if it.get("kind") in ("fact", "preference", "project", "correction") else "fact"
        try:
            imp = float(it.get("importance", 0.6))
        except Exception:
            imp = 0.6
        if save_memory(text, kind, imp, "chat"):
            n += 1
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

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        u = self.route()
        path, qs = u.path, parse_qs(u.query)
        try:
            if path in ("/", "/index.html", "/assistant.html"):
                data = UI.read_bytes() if UI.exists() else b"<h1>assistant.html missing</h1>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers(); self.wfile.write(data); return

            if path == "/api/health":
                s = settings_all()
                return self.send_json({"ok": True, "ai": {
                    "configured": ai_configured(s), "base_url": s["base_url"], "model": s["model"]}})

            if path == "/api/settings":
                s = settings_all()
                s.pop("api_key", None)
                s["has_key"] = bool(settings_all().get("api_key"))
                return self.send_json(s)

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
                    "settings": {k: v for k, v in settings_all().items() if k != "api_key"},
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
        try:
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
                s = settings_all()
                if not ai_configured(s):
                    return self.send_json({"ok": False, "error": "no endpoint/model configured"}, 400)
                t0 = time.time()
                try:
                    txt = ai_text(s, [{"role": "user", "content": "Reply with: ok"}], max_tokens=10, timeout=45)
                    return self.send_json({"ok": True, "reply": txt[:120], "ms": int((time.time() - t0) * 1000)})
                except Exception as e:
                    return self.send_json({"ok": False, "error": str(e)[:400]}, 502)
            if path == "/api/import":
                return self.import_backup(self.body())
            if path == "/api/reset":
                con = db()
                for t in ("messages", "chats", "memories", "feedback"):
                    con.execute(f"DELETE FROM {t}")
                con.commit(); con.close()
                return self.send_json({"ok": True})
            self.send_json({"error": "not found"}, 404)
        except Exception as e:
            self.send_json({"error": str(e)}, 500)

    def do_PUT(self):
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

        memories = retrieve(text, int(s.get("retrieval_k", "6")))
        mem_list = [{"id": m["id"], "text": m["text"], "kind": m["kind"]} for m in memories]

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()

        def emit(obj):
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()

        emit({"type": "meta", "chat_id": cid, "user_message_id": user_mid, "memories": mem_list})
        answer, error = "", None

        if ai_configured(s):
            msgs = [{"role": "system", "content": build_system_prompt(s, memories)}]
            msgs += [{"role": h["role"], "content": h["text"]} for h in hist]
            try:
                for piece in ai_stream(s, msgs):
                    answer += piece
                    emit({"type": "delta", "text": piece})
            except Exception as e:
                error = f"AI error: {e}"
        elif s.get("offline_fallback") == "1" and memories:
            answer = "No AI is connected, but I found this in memory:\n" + "\n".join(
                f"• {m['text']}" for m in memories[:5])
            emit({"type": "delta", "text": answer})
            emit({"type": "offline"})
        else:
            error = "No AI connected. Open Settings and add an endpoint + model."

        if error:
            emit({"type": "error", "message": error})
        if not answer.strip() and not error:
            error = "The model returned an empty answer."
            emit({"type": "error", "message": error})

        learned = 0
        if answer.strip() and ai_configured(s) and s.get("auto_learn") == "1" and not error:
            learned = extract_memories(s, text, answer)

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
    srv = ThreadingHTTPServer(("0.0.0.0" if os.environ.get("HOST") else "127.0.0.1", PORT), Handler)
    print(f"Your Model running: http://localhost:{PORT}")
    print(f"Database: {DB_PATH}")
    s = settings_all()
    print("AI:", "connected to " + s["model"] if ai_configured(s) else "not configured (Settings)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
