"""Dense text encoders behind one interface.

* ``st:<model>``  – any sentence-transformers model (default ``BAAI/bge-small-en-v1.5``).
* ``wordllama``   – WordLlama static embeddings (16 MB, pure numpy, very fast on CPU).
* ``lsa``         – TF-IDF + truncated SVD fitted on the indexed corpus; needs no download.

``auto`` picks the best one that is installed. All encoders return
L2-normalised float32 matrices so a dot product is cosine similarity.
"""
from __future__ import annotations

import numpy as np


class Encoder:
    name = "base"
    needs_fit = False

    def fit(self, texts: list[str]) -> "Encoder":
        return self

    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
        raise NotImplementedError


def _normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class SentenceTransformerEncoder(Encoder):
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.name = f"st:{model_name}"
        self.query_prefix = ""
        low = model_name.lower()
        if "bge" in low and "-en" in low:
            self.query_prefix = "Represent this sentence for searching relevant passages: "
        elif "e5" in low:
            self.query_prefix = "query: "

    def encode(self, texts, is_query=False, batch_size=64):
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        elif not is_query and "e5" in self.name.lower():
            texts = ["passage: " + t for t in texts]
        return _normalize(self.model.encode(list(texts), batch_size=batch_size, show_progress_bar=False))


class WordLlamaEncoder(Encoder):
    name = "wordllama"

    def __init__(self, dim: int = 256):
        from wordllama import WordLlama

        self.model = WordLlama.load(dim=dim)

    def encode(self, texts, is_query=False, batch_size=256):
        return _normalize(self.model.embed(list(texts), norm=False, batch_size=batch_size))


class LSAEncoder(Encoder):
    """Latent semantic analysis: a corpus-specific dense space with zero downloads."""

    name = "lsa"
    needs_fit = True

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.vec = None
        self.svd = None

    def fit(self, texts):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        from .text import analyze

        self.vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(texts)
        k = max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        return self

    def encode(self, texts, is_query=False, batch_size=0):
        if self.vec is None:
            raise RuntimeError("LSAEncoder must be fitted on the corpus first")
        return _normalize(self.svd.transform(self.vec.transform(list(texts))))


def get_encoder(spec: str = "auto", st_model: str = "BAAI/bge-small-en-v1.5") -> Encoder:
    spec = (spec or "auto").strip()
    if spec.startswith("st:"):
        return SentenceTransformerEncoder(spec[3:])
    if spec == "wordllama":
        return WordLlamaEncoder()
    if spec == "lsa":
        return LSAEncoder()
    if spec == "auto":
        for factory in (lambda: SentenceTransformerEncoder(st_model), WordLlamaEncoder):
            try:
                return factory()
            except Exception:
                continue
        return LSAEncoder()
    raise ValueError(f"Unknown encoder spec: {spec}")
