"""Second-stage reranking.

``LTRReranker`` – a LightGBM LambdaRank model over ~25 *domain-agnostic*
query–chunk features (lexical scores, ranks, term coverage, proximity, best
matching sentence, answer-type cues). It replaces the hand-tuned credit-policy
keyword weights of the client build and is trained once on public QA data
(see ``experiments/train_reranker.py``); because no feature names a word or a
domain it transfers to any corpus.

``CrossEncoderReranker`` – optional sentence-transformers cross-encoder.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .retriever import Hit, HybridRetriever
from .text import analyze, raw_tokens, split_sentences

_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
_MONTH = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.I)
_NUM = re.compile(r"\d")
_CAPSEQ = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+")

FEATURES = [
    "bm25", "bm25_rel", "bm25_idf_norm", "log_bm25_rank", "dense", "dense_gap", "dense_rel",
    "log_dense_rank", "fused_pos", "cov", "idf_cov", "bigram", "prox", "sent_idf_cov",
    "sent_dense", "sent_dense_gap", "ctx_cov", "log_len", "is_table", "num_match",
    "ans_when", "ans_howmany", "ans_who", "q_len", "oov",
]


def _qtype(q: str) -> str:
    ql = q.lower()
    if re.search(r"\b(when|what year|which year|what date|what century)\b", ql):
        return "when"
    if re.search(r"\b(how many|how much|what percentage|what percent|how long|how old|how far|what amount|what is the (minimum|maximum|limit))\b", ql):
        return "howmany"
    if re.search(r"\b(who|whom|whose)\b", ql):
        return "who"
    return "other"


class FeatureExtractor:
    def __init__(self, retriever: HybridRetriever, sentence_dense: bool = True):
        self.r = retriever
        self.sentence_dense = sentence_dense
        self._tok_cache: dict[int, list[str]] = {}
        self._sent_cache: dict[int, list[str]] = {}
        self._sent_emb: dict[int, np.ndarray] = {}

    def tokens(self, i: int) -> list[str]:
        t = self._tok_cache.get(i)
        if t is None:
            t = analyze(self.r.chunks[i].text)
            self._tok_cache[i] = t
        return t

    def sentences(self, i: int) -> list[str]:
        s = self._sent_cache.get(i)
        if s is None:
            s = split_sentences(self.r.chunks[i].text) or [self.r.chunks[i].text]
            self._sent_cache[i] = s
        return s

    def sentence_vectors(self, idxs: list[int]) -> None:
        todo = [i for i in idxs if i not in self._sent_emb]
        if not todo or not self.sentence_dense:
            return
        flat, owners = [], []
        for i in todo:
            for s in self.sentences(i):
                flat.append(s)
                owners.append(i)
        vecs = self.r.encoder.encode(flat)
        pos = 0
        for i in todo:
            n = len(self.sentences(i))
            self._sent_emb[i] = vecs[pos:pos + n]
            pos += n

    def extract(self, query: str, hits: list[Hit], qvec: np.ndarray | None = None) -> np.ndarray:
        if not hits:
            return np.zeros((0, len(FEATURES)), np.float32)
        q = hits[0].features.get("_q", {})
        bm25_max = q.get("bm25_max", 0.0) or 1e-6
        dense_max = q.get("dense_max", 0.0)
        dense_med = q.get("dense_med", 0.0)
        idf_mass = q.get("idf_mass", 0.0) or 1e-6
        qterms = list(dict.fromkeys(analyze(query)))
        qidf = {t: self.r.bm25.term_idf(t) for t in qterms}
        qidf_sum = sum(qidf.values()) or 1e-6
        qbigrams = set(zip(qterms, qterms[1:]))
        qnums = set(re.findall(r"\d+(?:\.\d+)?", query))
        qt = _qtype(query)
        if self.sentence_dense and qvec is None:
            qvec = self.r.encoder.encode([query], is_query=True)[0]
        if self.sentence_dense:
            self.sentence_vectors([h.idx for h in hits])

        rows = []
        for pos, h in enumerate(hits):
            chunk = self.r.chunks[h.idx]
            toks = self.tokens(h.idx)
            tset = set(toks)
            matched = [t for t in qterms if t in tset]
            cov = len(matched) / max(len(qterms), 1)
            idf_cov = sum(qidf[t] for t in matched) / qidf_sum
            bigr = len(qbigrams & set(zip(toks, toks[1:])))
            prox = _proximity(toks, set(matched))
            # best sentence
            best_sc, best_dense = 0.0, 0.0
            sents = self.sentences(h.idx)
            for si, s in enumerate(sents):
                st = set(analyze(s))
                sc = sum(qidf[t] for t in qterms if t in st) / qidf_sum
                best_sc = max(best_sc, sc)
            if self.sentence_dense and h.idx in self._sent_emb:
                sv = self._sent_emb[h.idx] @ qvec
                best_dense = float(sv.max()) if len(sv) else 0.0
            ctx = set(analyze(chunk.context))
            ctx_cov = sum(t in ctx for t in qterms) / max(len(qterms), 1)
            text = chunk.text
            rows.append([
                h.bm25, h.bm25 / bm25_max, h.bm25 / idf_mass, math.log1p(h.bm25_rank),
                h.dense, h.dense - dense_max, (h.dense - dense_med) / max(dense_max - dense_med, 1e-6),
                math.log1p(h.dense_rank), math.log1p(pos), cov, idf_cov, bigr, prox, best_sc,
                best_dense, best_dense - h.dense, ctx_cov, math.log1p(len(toks)),
                float(chunk.kind == "table"),
                float(bool(qnums) and any(n in text for n in qnums)),
                float(qt == "when" and bool(_YEAR.search(text) or _MONTH.search(text))),
                float(qt == "howmany" and bool(_NUM.search(text))),
                float(qt == "who" and bool(_CAPSEQ.search(text))),
                float(len(qterms)), q.get("oov", 0.0),
            ])
        return np.asarray(rows, dtype=np.float32)


def _proximity(tokens: list[str], targets: set[str]) -> float:
    """matched-terms / shortest window that contains all of them (1.0 = adjacent)."""
    if len(targets) <= 1:
        return float(len(targets))
    need, have = len(targets), {}
    best = None
    left = 0
    for right, t in enumerate(tokens):
        if t in targets:
            have[t] = have.get(t, 0) + 1
        while len(have) == need:
            w = right - left + 1
            best = w if best is None or w < best else best
            lt = tokens[left]
            if lt in have:
                have[lt] -= 1
                if have[lt] == 0:
                    del have[lt]
            left += 1
    return need / best if best else 0.0


class LTRReranker:
    def __init__(self, model=None, feature_names: list[str] | None = None, meta: dict | None = None):
        self.model = model
        self.feature_names = feature_names or FEATURES
        self.meta = meta or {}

    @classmethod
    def load(cls, path: str | Path) -> "LTRReranker | None":
        path = Path(path)
        if not path.exists():
            return None
        import joblib

        d = joblib.load(path)
        return cls(d["model"], d.get("features"), d.get("meta"))

    def save(self, path: str | Path):
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_names, "meta": self.meta}, path)

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict(X), dtype=np.float64)

    def rerank(self, fx: FeatureExtractor, query: str, hits: list[Hit], qvec=None) -> list[Hit]:
        if not hits:
            return hits
        X = fx.extract(query, hits, qvec)
        s = self.score(X)
        for h, v, row in zip(hits, s, X):
            h.rerank = float(v)
            h.score = float(v)
            h.features["x"] = row
        return sorted(hits, key=lambda h: h.score, reverse=True)


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device="cpu")

    def rerank(self, fx: FeatureExtractor, query: str, hits: list[Hit], qvec=None) -> list[Hit]:
        pairs = [(query, fx.r.chunks[h.idx].index_text) for h in hits]
        s = self.model.predict(pairs, show_progress_bar=False)
        for h, v in zip(hits, s):
            h.rerank = h.score = float(v)
        return sorted(hits, key=lambda h: h.score, reverse=True)
