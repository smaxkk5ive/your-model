"""Your Model architecture: a decoder-only transformer written from scratch.

YMNet: token embeddings -> N blocks of (RMSNorm -> causal multi-head attention
with rotary positions -> RMSNorm -> SwiGLU MLP) -> RMSNorm -> tied output head.
Every weight is initialised randomly and learned only from your data.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS = {
    # name: (layers, d_model, heads, context)  approx params at vocab 4096
    "nano":  dict(n_layer=4, d_model=192, n_head=6, ctx=256),    # ~2.6M, trains on a laptop CPU
    "micro": dict(n_layer=6, d_model=288, n_head=6, ctx=384),    # ~7.4M, CPU overnight
    "small": dict(n_layer=8, d_model=512, n_head=8, ctx=512),    # ~27M, wants a GPU
    "base":  dict(n_layer=12, d_model=768, n_head=12, ctx=1024), # ~90M, GPU hours to days
}


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rotary(ctx, hd, device=None):
    inv = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(ctx, device=device).float()
    f = torch.outer(t, inv)
    return torch.cos(f), torch.sin(f)


def apply_rotary(x, cos, sin, pos=0):
    x1, x2 = x[..., ::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[pos:pos + T], sin[pos:pos + T]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg["n_head"]
        self.qkv = nn.Linear(cfg["d_model"], 3 * cfg["d_model"], bias=False)
        self.out = nn.Linear(cfg["d_model"], cfg["d_model"], bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (z.view(B, T, self.h, C // self.h).transpose(1, 2) for z in (q, k, v))
        pos = cache["k"].shape[2] if cache is not None and "k" in cache else 0
        q, k = apply_rotary(q, cos, sin, pos), apply_rotary(k, cos, sin, pos)
        if cache is not None:
            if "k" in cache:
                k = torch.cat([cache["k"], k], dim=2); v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(pos == 0 and T > 1))
        return self.out(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = int(8 * cfg["d_model"] / 3 / 32 + 1) * 32
        self.w1 = nn.Linear(cfg["d_model"], hidden, bias=False)
        self.w3 = nn.Linear(cfg["d_model"], hidden, bias=False)
        self.w2 = nn.Linear(hidden, cfg["d_model"], bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg["d_model"]), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg["d_model"]), MLP(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        return x + self.mlp(self.n2(x))


class YMNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.emb = nn.Embedding(cfg["vocab_size"], cfg["d_model"])
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg["n_layer"]))
        self.norm = RMSNorm(cfg["d_model"])
        self.head = nn.Linear(cfg["d_model"], cfg["vocab_size"], bias=False)
        self.head.weight = self.emb.weight  # tied
        cos, sin = rotary(cfg["ctx"], cfg["d_model"] // cfg["n_head"])
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("out.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * cfg["n_layer"]))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, mask=None, caches=None):
        x = self.emb(idx)
        for i, b in enumerate(self.blocks):
            x = b(x, self.cos, self.sin, caches[i] if caches is not None else None)
        logits = self.head(self.norm(x))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), reduction="none")
        if mask is not None:
            m = mask.view(-1).float()
            loss = (loss * m).sum() / m.sum().clamp(min=1)
        else:
            loss = loss.mean()
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new=200, temperature=0.8, top_k=40, top_p=0.95,
                 repetition_penalty=1.15, stop_ids=()):
        """Yields one token id at a time (streaming)."""
        self.eval()
        ctx = self.cfg["ctx"]
        caches, fed = None, 0
        for _ in range(max_new):
            if caches is None or idx.shape[1] > ctx:
                idx = idx[:, -ctx:]
                caches = [{} for _ in self.blocks]
                logits, _ = self(idx, caches=caches)   # prefill
            else:
                logits, _ = self(idx[:, -1:], caches=caches)  # one new token, reuse cached keys/values
            cond = idx
            logits = logits[:, -1, :].float()
            if repetition_penalty and repetition_penalty != 1.0:
                prev = torch.unique(cond[0, -64:])
                sel = logits[0, prev]
                logits[0, prev] = torch.where(sel > 0, sel / repetition_penalty, sel * repetition_penalty)
            if temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                if top_p and top_p < 1.0:
                    sp, si = torch.sort(probs, descending=True)
                    cum = sp.cumsum(-1)
                    sp[(cum - sp) > top_p] = 0
                    probs = torch.zeros_like(probs).scatter(-1, si, sp)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1)
            t = int(nxt.item())
            if t in stop_ids:
                return
            idx = torch.cat([idx, nxt], dim=1)
            yield t
