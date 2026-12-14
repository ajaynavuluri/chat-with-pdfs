"""Hybrid retrieval: dense vectors + BM25 keywords, merged with Reciprocal Rank Fusion."""
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .ingest import Chunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: merge several ranked lists of ids into one."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _normalise(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


class HybridStore:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self.embeddings = np.zeros((0, 0), dtype=np.float32)
        self._bm25 = None

    def add(self, chunks: list[Chunk], embeddings) -> None:
        if not chunks:
            return
        emb = _normalise(np.asarray(embeddings, dtype=np.float32))
        self.embeddings = emb if not self.chunks else np.vstack([self.embeddings, emb])
        self.chunks.extend(chunks)
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def hybrid_search(self, queries, query_embeddings, top_k=4, candidates=20) -> list[Chunk]:
        """Search with one or more query variants and fuse every ranking with RRF."""
        if not self.chunks:
            return []
        q = _normalise(np.asarray(query_embeddings, dtype=np.float32))
        rankings = []
        for text, vector in zip(queries, q):
            sims = self.embeddings @ vector
            rankings.append([int(i) for i in np.argsort(-sims)[:candidates]])
            scores = self._bm25.get_scores(tokenize(text))
            keyword = [int(i) for i in np.argsort(-scores)[:candidates] if scores[i] > 0]
            if keyword:
                rankings.append(keyword)
        return [self.chunks[i] for i in rrf(rankings)[:top_k]]

    def sources(self) -> list[str]:
        return sorted({c.source for c in self.chunks})

    def save(self, folder: str) -> None:
        path = Path(folder)
        path.mkdir(parents=True, exist_ok=True)
        (path / "chunks.json").write_text(json.dumps([c.to_dict() for c in self.chunks]), encoding="utf-8")
        np.save(path / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, folder: str) -> "HybridStore":
        path = Path(folder)
        store = cls()
        chunks = [Chunk(**d) for d in json.loads((path / "chunks.json").read_text(encoding="utf-8"))]
        store.add(chunks, np.load(path / "embeddings.npy"))
        return store
