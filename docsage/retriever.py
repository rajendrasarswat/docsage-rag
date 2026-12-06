"""Hybrid retrieval: BM25 + dense vectors, fused with RRF or calibrated weights."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .chunking import Chunk
from .config import Settings
from .encoders import Encoder
from .lexical import BM25Index


@dataclass
class Hit:
    idx: int
    score: float = 0.0          # current ranking score (fused, then rerank)
    bm25: float = 0.0
    dense: float = 0.0
    bm25_rank: int = 10_000
    dense_rank: int = 10_000
    fused: float = 0.0
    rerank: float | None = None
    features: dict = field(default_factory=dict)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], encoder: Encoder, settings: Settings | None = None,
                 embeddings: np.ndarray | None = None):
        self.s = settings or Settings()
        self.chunks = chunks
        self.texts = [c.index_text for c in chunks]
        self.bm25 = BM25Index(self.texts, self.s.bm25_k1, self.s.bm25_b)
        self.encoder = encoder
        if encoder.needs_fit:
            encoder.fit(self.texts)
        self.emb = embeddings if embeddings is not None else (
            encoder.encode(self.texts) if self.texts else np.zeros((0, 1), np.float32))

    # ------------------------------------------------------------------ primitives
    def bm25_scores(self, query: str, expansions: dict[str, float] | None = None) -> np.ndarray:
        return self.bm25.scores(query, expansions)

    def dense_scores(self, query: str | None = None, qvec: np.ndarray | None = None) -> np.ndarray:
        if qvec is None:
            qvec = self.encoder.encode([query], is_query=True)[0]
        return self.emb @ qvec

    # ------------------------------------------------------------------ search
    def search(self, query: str, k: int | None = None, mode: str = "hybrid",
               expansions: dict[str, float] | None = None, qvec: np.ndarray | None = None,
               fusion: str | None = None) -> list[Hit]:
        n = len(self.chunks)
        if n == 0:
            return []
        ck = min(self.s.candidate_k, n)
        k = min(k or ck, n)
        fusion = fusion or self.s.fusion
        bm = self.bm25_scores(query, expansions) if mode in ("hybrid", "bm25") else np.zeros(n, np.float32)
        de = self.dense_scores(query, qvec) if mode in ("hybrid", "dense") else np.zeros(n, np.float32)

        bm_order = np.argsort(-bm, kind="stable")
        de_order = np.argsort(-de, kind="stable")
        bm_rank = np.empty(n, np.int32); bm_rank[bm_order] = np.arange(1, n + 1)
        de_rank = np.empty(n, np.int32); de_rank[de_order] = np.arange(1, n + 1)

        if mode == "bm25":
            fused = bm.astype(np.float64)
        elif mode == "dense":
            fused = de.astype(np.float64)
        elif fusion == "rrf":
            fused = 1.0 / (self.s.rrf_k + bm_rank) + 1.0 / (self.s.rrf_k + de_rank)
        else:  # weighted, per-query normalised
            bmax = float(bm.max()) or 1.0
            dmed = float(np.median(de))
            dmax = float(de.max())
            dn = (de - dmed) / max(dmax - dmed, 1e-6)
            w = self.s.dense_weight
            fused = (1 - w) * (bm / bmax) + w * dn

        if mode == "hybrid":
            pool = np.union1d(bm_order[:ck], de_order[:ck])
            pool = pool[np.argsort(-fused[pool], kind="stable")][:max(k, ck)]
        else:
            pool = np.argsort(-fused, kind="stable")[:max(k, ck)]
        hits = [
            Hit(idx=int(i), score=float(fused[i]), bm25=float(bm[i]), dense=float(de[i]),
                bm25_rank=int(bm_rank[i]), dense_rank=int(de_rank[i]), fused=float(fused[i]))
            for i in pool
        ]
        # query-level statistics are attached for the reranker / confidence model
        stats = {"bm25_max": float(bm.max()), "dense_max": float(de.max()),
                 "dense_med": float(np.median(de)), "idf_mass": self.bm25.idf_mass(query),
                 "oov": self.bm25.oov_rate(query)}
        for h in hits:
            h.features["_q"] = stats
        return hits[:k]

    def multi_search(self, queries: list[str], k: int | None = None, **kw) -> list[Hit]:
        """Reciprocal-rank merge of several query formulations (decomposition / rewrites)."""
        if len(queries) == 1:
            return self.search(queries[0], k=k, **kw)
        merged: dict[int, Hit] = {}
        rrf: dict[int, float] = {}
        for q in queries:
            for r, h in enumerate(self.search(q, k=self.s.candidate_k, **kw), start=1):
                rrf[h.idx] = rrf.get(h.idx, 0.0) + 1.0 / (self.s.rrf_k + r)
                old = merged.get(h.idx)
                if old is None or h.fused > old.fused:
                    merged[h.idx] = h
        order = sorted(rrf, key=rrf.get, reverse=True)[: (k or self.s.candidate_k)]
        out = []
        for i in order:
            h = merged[i]
            h.score = rrf[i]
            out.append(h)
        return out


def mmr_select(hits: list[Hit], emb: np.ndarray, k: int, lam: float = 0.75) -> list[Hit]:
    """Maximal marginal relevance over the reranked list – avoids near-duplicate context."""
    if len(hits) <= k:
        return hits
    scores = np.array([h.score for h in hits], dtype=np.float64)
    rel = (scores - scores.min()) / max(scores.max() - scores.min(), 1e-9)
    vecs = emb[[h.idx for h in hits]]
    chosen = [0]
    while len(chosen) < k:
        sim = vecs @ vecs[chosen].T
        best, best_val = None, -1e9
        for i in range(len(hits)):
            if i in chosen:
                continue
            val = lam * rel[i] - (1 - lam) * float(sim[i].max())
            if val > best_val:
                best, best_val = i, val
        chosen.append(best)
    return [hits[i] for i in chosen]
