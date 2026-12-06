"""Okapi BM25 on a sparse term matrix (fast enough for 100k+ chunks on CPU)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
from scipy import sparse

from .text import analyze


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        self.doc_len = np.zeros(len(texts), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = analyze(t)
            self.doc_len[i] = len(toks)
            for term, c in Counter(toks).items():
                j = self.vocab.setdefault(term, len(self.vocab))
                rows.append(i)
                cols.append(j)
                vals.append(c)
        self.n_docs = len(texts)
        self.tf = sparse.csr_matrix((vals, (rows, cols)), shape=(self.n_docs, max(1, len(self.vocab))), dtype=np.float32)
        df = np.bincount(self.tf.indices, minlength=self.tf.shape[1]).astype(np.float32)
        self.df = df
        self.idf = np.log(1 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.avgdl = float(self.doc_len.mean()) if self.n_docs else 1.0
        self._build_weights()

    def _build_weights(self):
        tf = self.tf.tocoo()
        norm = self.k1 * (1 - self.b + self.b * self.doc_len[tf.row] / max(self.avgdl, 1e-6))
        w = tf.data * (self.k1 + 1) / (tf.data + norm) * self.idf[tf.col]
        self.weights = sparse.csc_matrix((w, (tf.row, tf.col)), shape=self.tf.shape, dtype=np.float32)

    def set_params(self, k1: float, b: float):
        self.k1, self.b = k1, b
        self._build_weights()

    def query_ids(self, query: str) -> list[int]:
        return [self.vocab[t] for t in analyze(query) if t in self.vocab]

    def scores(self, query: str, weights: dict[str, float] | None = None) -> np.ndarray:
        """BM25 score of every chunk. ``weights`` optionally down-weights expansion terms."""
        terms = Counter(analyze(query))
        if weights:
            for t, w in weights.items():
                for st in analyze(t):
                    terms[st] = terms.get(st, 0) + w
        cols = [(self.vocab[t], w) for t, w in terms.items() if t in self.vocab]
        if not cols:
            return np.zeros(self.n_docs, dtype=np.float32)
        idx = [c for c, _ in cols]
        qw = np.array([w for _, w in cols], dtype=np.float32)
        return np.asarray(self.weights[:, idx] @ qw).ravel()

    def idf_mass(self, query: str) -> float:
        """Sum of IDF of in-vocabulary query terms – the best score a chunk could approach."""
        return float(sum(self.idf[j] for j in set(self.query_ids(query))))

    def oov_rate(self, query: str) -> float:
        toks = analyze(query)
        if not toks:
            return 1.0
        return sum(t not in self.vocab for t in toks) / len(toks)

    def term_idf(self, term: str) -> float:
        j = self.vocab.get(term)
        return float(self.idf[j]) if j is not None else math.log(1 + self.n_docs + 0.5)
