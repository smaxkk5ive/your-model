"""Your Model tokenizer: byte-level BPE, trained from your own data.

Every string maps to bytes first, so nothing is ever "unknown". Merges are
learned from your corpus and saved as JSON next to the model weights.
"""
import json, re
from collections import Counter, defaultdict

SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|memory|>", "<|end|>"]
PRETOK = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+""")


class Tokenizer:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]      # list of (a, b) token-id pairs
        self.specials = {s: i for i, s in enumerate(SPECIALS)}
        self.base = len(SPECIALS)                             # ids 0..7 specials, then 256 bytes
        self.vocab = {self.base + i: bytes([i]) for i in range(256)}
        self.ranks = {}
        for i, (a, b) in enumerate(self.merges):
            nid = self.base + 256 + i
            self.vocab[nid] = self.vocab[a] + self.vocab[b]
            self.ranks[(a, b)] = nid
        self._cache = {}
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")

    @property
    def vocab_size(self):
        return self.base + 256 + len(self.merges)

    def id(self, special):
        return self.specials[special]

    # ---------------------------------------------------------- training
    @classmethod
    def train(cls, text, vocab_size=4096, progress=None):
        words = Counter(PRETOK.findall(text))
        base = len(SPECIALS)
        seqs = [[base + b for b in w.encode("utf-8")] for w in words]
        freqs = [words[w] for w in words]
        pair_counts = Counter()
        where = defaultdict(set)
        for wi, s in enumerate(seqs):
            for p in zip(s, s[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)
        merges = []
        n_merges = max(0, vocab_size - base - 256)
        for m in range(n_merges):
            if not pair_counts:
                break
            best, cnt = max(pair_counts.items(), key=lambda kv: kv[1])
            if cnt < 2:
                break
            nid = base + 256 + len(merges)
            merges.append(best)
            for wi in list(where.pop(best, ())):
                s, f = seqs[wi], freqs[wi]
                for p in zip(s, s[1:]):
                    pair_counts[p] -= f
                    if pair_counts[p] <= 0:
                        del pair_counts[p]
                out, i = [], 0
                while i < len(s):
                    if i < len(s) - 1 and (s[i], s[i + 1]) == best:
                        out.append(nid); i += 2
                    else:
                        out.append(s[i]); i += 1
                seqs[wi] = out
                for p in zip(out, out[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
            pair_counts.pop(best, None)
            if progress and m % 200 == 0:
                progress(m, n_merges)
        return cls(merges)

    # ---------------------------------------------------------- encode/decode
    def _bpe(self, word):
        if word in self._cache:
            return self._cache[word]
        s = [self.base + b for b in word.encode("utf-8")]
        while len(s) > 1:
            cands = [(self.ranks.get(p, 1 << 30), i) for i, p in enumerate(zip(s, s[1:]))]
            r, i = min(cands)
            if r == 1 << 30:
                break
            s = s[:i] + [r] + s[i + 2:]
        if len(self._cache) < 200000:
            self._cache[word] = s
        return s

    def encode(self, text, allow_special=True):
        out = []
        parts = self._special_re.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.specials:
                out.append(self.specials[part]); continue
            for w in PRETOK.findall(part):
                out.extend(self._bpe(w))
        return out

    def decode(self, ids, skip_special=True):
        buf = b""
        for i in ids:
            if i < self.base:
                if not skip_special:
                    buf += SPECIALS[i].encode()
                continue
            buf += self.vocab.get(i, b"")
        return buf.decode("utf-8", "replace")

    # ---------------------------------------------------------- io
    def save(self, path):
        with open(path, "w") as f:
            json.dump({"type": "ym-bpe", "specials": SPECIALS, "merges": self.merges}, f)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(json.load(f)["merges"])
