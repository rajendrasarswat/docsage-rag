"""Shared helpers for the SQuAD-based retrieval experiments.

Setup
-----
SQuAD v1.1 dev = 48 Wikipedia articles, 2,067 paragraphs, 10,570 questions.
Each article becomes one *document* (title heading + paragraphs) and is run
through the same chunker the app uses, so the benchmark measures the real
pipeline rather than pre-cut gold passages.

Articles are split deterministically: even positions → ``tune`` (used to train
the reranker / tune hyper-parameters), odd positions → ``test`` (reported).
All 48 articles stay in the index, so test questions must be found among
distractors from every other article.

A chunk is relevant for a question if it was built from the gold paragraph
*and* contains one of the gold answer strings.
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docsage.chunking import Chunk, chunk_document  # noqa: E402
from docsage.ingest import Block, Document  # noqa: E402

DATA = ROOT / "experiments" / "data"
SQUAD_URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json"


@dataclass
class QA:
    qid: str
    question: str
    answers: list[str]
    doc_id: str
    block: int
    split: str
    relevant: set | None = None


def load_squad() -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    f = DATA / "squad-dev-v1.1.json"
    if not f.exists():
        urllib.request.urlretrieve(SQUAD_URL, f)
    return json.loads(f.read_text(encoding="utf-8"))


def build_corpus(chunk_size=900, overlap=150, articles: str = "all"):
    raw = load_squad()["data"]
    docs, qas = [], []
    for ai, art in enumerate(raw):
        split = "tune" if ai % 2 == 0 else "test"
        if articles != "all" and split != articles:
            continue
        title = art["title"].replace("_", " ")
        doc_id = re.sub(r"\W+", "_", art["title"]).lower()
        blocks: list[Block] = []
        for pi, p in enumerate(art["paragraphs"]):
            blocks.append(Block("text", p["context"], 1))
            for q in p["qas"]:
                qas.append(QA(q["id"], q["question"], [a["text"] for a in q["answers"]], doc_id, len(blocks) - 1, split))
        docs.append(Document(doc_id, title, "", blocks))
    chunks: list[Chunk] = []
    for d in docs:
        for c in chunk_document(d, chunk_size, overlap):
            c.ord = len(chunks)
            chunks.append(c)
    by_doc: dict[str, list[int]] = {}
    for i, c in enumerate(chunks):
        by_doc.setdefault(c.doc_id, []).append(i)
    for qa in qas:
        rel = set()
        for i in by_doc[qa.doc_id]:
            c = chunks[i]
            if qa.block in c.meta["sources"] and any(a.lower() in c.text.lower() for a in qa.answers):
                rel.add(i)
        if not rel:
            rel = {i for i in by_doc[qa.doc_id] if qa.block in chunks[i].meta["sources"]}
        qa.relevant = rel
    return docs, chunks, qas


def rank_metrics(ranked: list[list[int]], qas: list[QA], ks=(1, 3, 5, 10)) -> dict:
    out = {f"R@{k}": 0.0 for k in ks}
    mrr = 0.0
    for r, qa in zip(ranked, qas):
        for k in ks:
            out[f"R@{k}"] += float(any(i in qa.relevant for i in r[:k]))
        for pos, i in enumerate(r[:10], start=1):
            if i in qa.relevant:
                mrr += 1.0 / pos
                break
    n = max(len(qas), 1)
    out = {k: round(v / n, 4) for k, v in out.items()}
    out["MRR@10"] = round(mrr / n, 4)
    out["n"] = len(qas)
    return out


def answer_in_budget(ranked: list[list[int]], qas: list[QA], chunks: list[Chunk], budget: int = 2000) -> float:
    """Fraction of questions whose gold answer appears in the first ``budget`` characters of context."""
    hit = 0
    for r, qa in zip(ranked, qas):
        used, ctx = 0, []
        for i in r:
            t = chunks[i].text
            if used and used + len(t) > budget:
                break
            ctx.append(t)
            used += len(t)
        blob = " ".join(ctx).lower()
        hit += any(a.lower() in blob for a in qa.answers)
    return round(hit / max(len(qas), 1), 4)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% CI for mean(a - b) by paired bootstrap over questions."""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n, len(d)))
    means = d[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
