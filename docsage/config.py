"""Runtime settings.

Everything that the original client build hard-coded for one domain (keyword
weights, concept maps, section priors) is either learned from the indexed
corpus or exposed here, so the same pipeline works for any document set.

Values are read, in order of precedence, from environment variables
(``DOCSAGE_<FIELD>``), an optional ``config.json`` and the defaults below.
API keys are only ever read from the environment / ``.env`` – never stored.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class Settings:
    # storage
    db_path: str = "data/docsage.db"

    # chunking
    chunk_size: int = 900          # characters
    chunk_overlap: int = 150       # characters carried into the next chunk

    # encoders: auto | st:<model-name> | wordllama | lsa
    encoder: str = "auto"
    st_model: str = "BAAI/bge-small-en-v1.5"

    # lexical retrieval
    bm25_k1: float = 0.6            # tuned on SQuAD tune split (see experiments/)
    bm25_b: float = 0.1             # chunker equalises lengths, so little length norm

    # fusion: rrf | weighted
    fusion: str = "weighted"
    rrf_k: int = 60
    dense_weight: float = 0.2      # weighted fusion; re-tune for stronger encoders
    candidate_k: int = 50          # candidates pulled from each retriever
    top_k: int = 5                 # chunks passed to the generator

    # reranking / query processing
    use_reranker: bool = True
    reranker_path: str = "models/ltr_reranker.joblib"
    use_glossary_expansion: bool = True
    use_mmr: bool = True
    mmr_lambda: float = 0.75

    # answerability
    use_abstention: bool = True
    abstention_path: str = "models/answerability.joblib"
    abstain_threshold: float = 0.15  # see README: 0.35 = strict mode (SQuAD-calibrated)

    # generation: auto | openai | groq | ollama | none
    llm_provider: str = "auto"
    llm_model: str = ""
    temperature: float = 0.1
    max_context_chars: int = 6000
    history_turns: int = 4

    @classmethod
    def load(cls, path: str | os.PathLike | None = "config.json") -> "Settings":
        s = cls()
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for f in fields(cls):
                if f.name in data:
                    setattr(s, f.name, data[f.name])
        for f in fields(cls):
            env = os.getenv(f"DOCSAGE_{f.name.upper()}")
            if env is None:
                continue
            typ = type(getattr(s, f.name))
            if typ is bool:
                setattr(s, f.name, env.strip().lower() in {"1", "true", "yes", "on"})
            else:
                setattr(s, f.name, typ(env))
        return s

    def to_dict(self) -> dict:
        return asdict(self)


def load_dotenv(path: str = ".env") -> None:
    """Tiny .env loader so python-dotenv is not a hard dependency."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
