"""BM25 retriever, implemented from scratch so the maths is visible (no vector DB needed)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from .chunker import Chunk

STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it my of on or the to was what when "
    "which who will with you your we our there this that".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase, split to alphanumerics, drop stopwords, crude plural stemming."""
    out = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class BM25Retriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("Need at least one chunk")
        self.chunks, self.k1, self.b = chunks, k1, b
        self._tf = [Counter(tokenize(c.full_text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        self._avg = sum(self._len) / len(chunks) or 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(chunks)
        # +1 inside the log keeps IDF positive for very common terms
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def score(self, query_tokens: list[str], i: int) -> float:
        tf, dl, total = self._tf[i], self._len[i], 0.0
        for t in query_tokens:
            f = tf.get(t, 0)
            if f:
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avg)
                total += self._idf[t] * f * (self.k1 + 1) / denom
        return total

    def search(self, query: str, k: int = 3) -> list[Hit]:
        q = tokenize(query)
        scored = [Hit(c, self.score(q, i)) for i, c in enumerate(self.chunks)]
        scored = [h for h in scored if h.score > 0]
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]
