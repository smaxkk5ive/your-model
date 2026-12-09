"""Your Model inference engine: loads your own checkpoint and streams tokens."""
import threading
import torch

from .trainer import MODELS, TOK_PATH
from .model import YMNet
from .tokenizer import Tokenizer


class Engine:
    def __init__(self, trainer):
        self.trainer = trainer
        self.model = self.tok = None
        self.loaded_id = None
        self.lock = threading.Lock()

    def ready(self):
        return self.trainer.active_checkpoint() is not None and TOK_PATH.exists()

    def info(self):
        ck = self.trainer.active_checkpoint()
        return {"ready": self.ready(), "checkpoint": ck and {k: ck[k] for k in ("id", "name", "params", "step", "val_loss", "created_at")}}

    def _ensure(self):
        ck = self.trainer.active_checkpoint()
        if not ck:
            raise RuntimeError("No trained checkpoint yet. Open the Training dashboard and run training.")
        if self.loaded_id != ck["id"] or self.model is None:
            blob = torch.load(MODELS / ck["path"], map_location="cpu")
            m = YMNet(blob["config"])
            m.load_state_dict({k: v.float() for k, v in blob["model"].items()}, strict=False)
            m.eval()
            self.model, self.tok, self.loaded_id = m, Tokenizer.load(TOK_PATH), ck["id"]
        return self.model, self.tok

    def build_prompt(self, tok, persona, memories, history):
        ids = [tok.id("<|bos|>")]
        if persona:
            ids += [tok.id("<|system|>")] + tok.encode(persona, allow_special=False) + [tok.id("<|end|>")]
        if memories:
            mem = "\n".join(m["text"] for m in memories)
            ids += [tok.id("<|memory|>")] + tok.encode(mem, allow_special=False) + [tok.id("<|end|>")]
        for h in history:
            role = "<|user|>" if h["role"] == "user" else "<|assistant|>"
            ids += [tok.id(role)] + tok.encode(h["text"], allow_special=False) + [tok.id("<|end|>")]
        ids += [tok.id("<|assistant|>")]
        return ids

    def stream(self, persona, memories, history, max_new=200, temperature=0.8, top_k=40):
        with self.lock:
            model, tok = self._ensure()
            ctx = model.cfg["ctx"]
            ids = self.build_prompt(tok, persona, memories, history)
            # keep the newest context that fits, leaving room to answer
            ids = ids[-max(16, ctx - min(max_new, ctx // 2)):]
            idx = torch.tensor([ids])
            out, sent = [], ""
            stops = {tok.id("<|end|>"), tok.id("<|eos|>"), tok.id("<|user|>")}
            for t in model.generate(idx, max_new=max_new, temperature=temperature, top_k=top_k, stop_ids=stops):
                out.append(t)
                text = tok.decode(out)
                if text.endswith("\ufffd"):
                    continue
                if len(text) > len(sent):
                    yield text[len(sent):]
                    sent = text

    def complete(self, prompt, max_new=120, temperature=0.8):
        """Raw continuation for testing (no chat format)."""
        with self.lock:
            model, tok = self._ensure()
            ids = [tok.id("<|bos|>")] + tok.encode(prompt, allow_special=False)
            ids = ids[-(model.cfg["ctx"] - max_new):] if len(ids) > model.cfg["ctx"] - max_new else ids
            out = list(model.generate(torch.tensor([ids]), max_new=max_new, temperature=temperature,
                                      stop_ids={tok.id("<|eos|>")}))
            return tok.decode(out)
