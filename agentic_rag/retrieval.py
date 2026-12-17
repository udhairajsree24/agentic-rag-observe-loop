"""TF-IDF retrieval in pure Python (stdlib only).

This is the offline fallback retriever: no API key, no downloads, runs
anywhere. Swap in an embedding retriever (sentence-transformers, Azure
OpenAI, OpenAI) behind the same ``search`` interface for production use.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .documents import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or "
    "that the this to was were will with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 2]


class TfidfRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._tf: list[Counter] = []
        df: Counter = Counter()
        for chunk in chunks:
            counts = Counter(tokenize(f"{chunk.section} {chunk.text}"))
            self._tf.append(counts)
            df.update(counts.keys())
        n = max(len(chunks), 1)
        self._idf = {term: math.log((n + 1) / (count + 1)) + 1.0 for term, count in df.items()}
        self._norms = [self._norm(counts) for counts in self._tf]

    def _norm(self, counts: Counter) -> float:
        return math.sqrt(sum((c * self._idf.get(t, 1.0)) ** 2 for t, c in counts.items())) or 1.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q_counts = Counter(tokenize(query))
        if not q_counts:
            return []
        q_norm = self._norm(q_counts)
        scored = []
        for chunk, counts, norm in zip(self.chunks, self._tf, self._norms):
            dot = sum(
                q_counts[t] * counts.get(t, 0) * self._idf.get(t, 1.0) ** 2
                for t in q_counts
            )
            score = dot / (q_norm * norm)
            if score > 0:
                scored.append((chunk, round(score, 4)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]
