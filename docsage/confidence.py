"""Answerability / abstention.

A small calibrated classifier decides whether the retrieved evidence can
actually answer the question. Below the threshold the assistant says it could
not find the answer in the documents instead of letting the LLM improvise –
the single most important guard-rail for policy / compliance style RAG.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .reranker import FEATURES
from .retriever import Hit

CONF_FEATURES = [
    "top_rerank", "margin", "top_bm25_idf_norm", "top_dense", "dense_spread", "oov",
    "top_idf_cov", "top_sent_idf_cov", "top_sent_dense", "n_strong", "q_len",
]
_F = {n: i for i, n in enumerate(FEATURES)}


def confidence_features(hits: list[Hit]) -> np.ndarray:
    if not hits:
        return np.zeros(len(CONF_FEATURES), np.float32)
    q = hits[0].features.get("_q", {})
    x0 = hits[0].features.get("x")
    if x0 is None:
        x0 = np.zeros(len(FEATURES), np.float32)
    top = hits[0].score
    second = hits[1].score if len(hits) > 1 else top - 1.0
    n_strong = sum(1 for h in hits[:10] if h.features.get("x") is not None and h.features["x"][_F["idf_cov"]] >= 0.6)
    return np.array([
        top, top - second, x0[_F["bm25_idf_norm"]], hits[0].dense,
        q.get("dense_max", 0.0) - q.get("dense_med", 0.0), q.get("oov", 0.0),
        x0[_F["idf_cov"]], x0[_F["sent_idf_cov"]], x0[_F["sent_dense"]], n_strong, x0[_F["q_len"]],
    ], dtype=np.float32)


class AnswerabilityModel:
    def __init__(self, model=None):
        self.model = model

    @classmethod
    def load(cls, path: str | Path) -> "AnswerabilityModel":
        path = Path(path)
        if path.exists():
            import joblib

            return cls(joblib.load(path))
        return cls(None)

    def save(self, path: str | Path):
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)

    def prob(self, hits: list[Hit]) -> float:
        return self.prob_from(confidence_features(hits))

    def prob_from(self, f: np.ndarray) -> float:
        if self.model is not None:
            return float(self.model.predict_proba(np.asarray(f).reshape(1, -1))[0, 1])
        # heuristic fallback: evidence covers the important query terms in one sentence
        z = 4.0 * (f[7] - 0.55) + 2.0 * (f[6] - 0.6) - 3.0 * f[5]
        return float(1 / (1 + np.exp(-z)))
