"""End-to-end RAG pipeline: ingest → index → route → retrieve → rerank → abstain? → generate → cite."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from .chunking import Chunk, chunk_document
from .confidence import AnswerabilityModel
from .config import Settings
from .encoders import Encoder, get_encoder
from .glossary import Glossary
from .ingest import Block, Document, load_document, text_to_blocks
from .llm import ExtractiveAnswerer, LLMClient, make_llm
from .prompts import DECOMPOSE, REWRITE, SYSTEM, build_context
from .reranker import FeatureExtractor, LTRReranker
from .retriever import Hit, HybridRetriever, mmr_select
from .router import Route, route
from .store import Store
from .text import STOPWORDS, raw_tokens

NOT_FOUND = "I could not find this in the indexed documents."
_REPO = Path(__file__).resolve().parents[1]


def _resolve(path: str) -> Path:
    """Model paths work both from the repo root and from any other working directory."""
    p = Path(path)
    return p if p.is_absolute() or p.exists() else _REPO / p


@dataclass
class Prepared:
    question: str
    search_query: str
    route: Route
    passages: list[dict]
    confidence: float
    abstain: bool
    messages: list[dict]
    trace: dict = field(default_factory=dict)


@dataclass
class Answer:
    text: str
    passages: list[dict]
    confidence: float
    abstained: bool
    cited: list[int]
    trace: dict


class DocSage:
    def __init__(self, settings: Settings | None = None, encoder: Encoder | None = None,
                 llm: LLMClient | None | str = "auto"):
        self.s = settings or Settings.load()
        self.store = Store(self.s.db_path)
        self.encoder = encoder or get_encoder(self.s.encoder, self.s.st_model)
        self.llm = make_llm(self.s.llm_provider, self.s.llm_model, self.s.temperature) if llm == "auto" else llm
        self.reranker = LTRReranker.load(_resolve(self.s.reranker_path)) if self.s.use_reranker else None
        self.answerability = AnswerabilityModel.load(_resolve(self.s.abstention_path))
        self.retriever: HybridRetriever | None = None
        self.fx: FeatureExtractor | None = None
        self.glossary = Glossary()
        self.build()

    # ------------------------------------------------------------------ indexing
    def add_file(self, path: str | Path, title: str | None = None) -> dict:
        doc = load_document(path, title)
        return self._add(doc)

    def add_text(self, text: str, title: str, doc_id: str | None = None) -> dict:
        import hashlib

        did = doc_id or hashlib.sha1(text.encode()).hexdigest()[:16]
        return self._add(Document(did, title, "", text_to_blocks(text)))

    def add_blocks(self, blocks: list[Block], title: str, doc_id: str) -> dict:
        return self._add(Document(doc_id, title, "", blocks))

    def _add(self, doc: Document, rebuild: bool = True) -> dict:
        chunks = chunk_document(doc, self.s.chunk_size, self.s.chunk_overlap)
        self.store.add_document(doc, chunks)
        if rebuild:
            self.build()
        return {"doc_id": doc.doc_id, "title": doc.title, "pages": doc.n_pages, "chunks": len(chunks),
                "tables": sum(c.kind == "table" for c in chunks)}

    def remove(self, doc_id: str):
        self.store.remove_document(doc_id)
        self.build()

    def build(self):
        chunks = self.store.chunks()
        if not chunks:
            self.retriever, self.fx = None, None
            return
        emb = None
        if not self.encoder.needs_fit:
            ids = [c.chunk_id for c in chunks]
            cached = self.store.get_embeddings(ids, self.encoder.name)
            missing = [c for c in chunks if c.chunk_id not in cached]
            if missing:
                vecs = self.encoder.encode([c.index_text for c in missing])
                self.store.put_embeddings([c.chunk_id for c in missing], self.encoder.name, vecs)
                cached.update({c.chunk_id: v for c, v in zip(missing, vecs)})
            emb = np.stack([cached[i] for i in ids]).astype(np.float32)
        self.retriever = HybridRetriever(chunks, self.encoder, self.s, emb)
        self.fx = FeatureExtractor(self.retriever)
        self.glossary = Glossary.build([c.text for c in chunks])

    @property
    def chunks(self) -> list[Chunk]:
        return self.retriever.chunks if self.retriever else []

    # ------------------------------------------------------------------ query side
    def _rewrite(self, q: str, history: list[dict]) -> str:
        turns = history[-2 * self.s.history_turns:]
        if self.llm is not None:
            hist = "\n".join(f"{t['role']}: {t['content'][:600]}" for t in turns)
            try:
                out = self.llm.chat([{"role": "user", "content": REWRITE.format(history=hist, question=q)}], 120).strip()
                if out:
                    return out.splitlines()[0].strip()
            except Exception:
                pass
        last_user = next((t["content"] for t in reversed(turns) if t["role"] == "user"), "")
        carry = [w for w in raw_tokens(last_user) if w not in STOPWORDS and len(w) > 2][:8]
        return f"{q} {' '.join(carry)}".strip()

    def _decompose(self, q: str, rt: Route) -> list[str]:
        if rt.sub_queries:
            return rt.sub_queries
        if self.llm is not None and rt.intent in ("multi_hop", "comparison"):
            try:
                out = self.llm.chat([{"role": "user", "content": DECOMPOSE.format(question=q)}], 200)
                subs = [re.sub(r"^[\-\d\.\)\s]+", "", line).strip() for line in out.splitlines() if line.strip()]
                return subs[:4]
            except Exception:
                pass
        return []

    def retrieve(self, question: str, history: list[dict] | None = None) -> tuple[list[Hit], Route, str, dict]:
        t0 = time.time()
        trace: dict = {}
        rt = route(question, history)
        q = self._rewrite(question, history or []) if rt.is_followup else question
        trace.update(intent=rt.intent, followup=rt.is_followup, search_query=q)
        expansions = self.glossary.expansions(q) if self.s.use_glossary_expansion else {}
        trace["expansions"] = expansions
        subs = self._decompose(q, rt)
        queries = [q] + [s for s in subs if s.lower() != q.lower()]
        trace["queries"] = queries
        k_cand = int(self.s.candidate_k * rt.k_multiplier)
        hits = self.retriever.multi_search(queries, k=k_cand, expansions=expansions) if len(queries) > 1 else \
            self.retriever.search(q, k=k_cand, expansions=expansions)
        if self.reranker is not None and hits:
            qvec = self.encoder.encode([q], is_query=True)[0]
            hits = self.reranker.rerank(self.fx, q, hits, qvec)
        elif hits:
            # still compute features for the confidence model
            X = self.fx.extract(q, hits)
            for h, row in zip(hits, X):
                h.features["x"] = row
        if rt.intent == "numeric":
            hits.sort(key=lambda h: h.score + (0.15 * abs(h.score) if self.chunks[h.idx].kind == "table" else 0),
                      reverse=True)
        trace["retrieval_ms"] = round(1000 * (time.time() - t0))
        return hits, rt, q, trace

    def prepare(self, question: str, history: list[dict] | None = None) -> Prepared:
        if self.retriever is None:
            return Prepared(question, question, route(question), [], 0.0, True, [], {"error": "no documents indexed"})
        hits, rt, q, trace = self.retrieve(question, history)
        conf = self.answerability.prob(hits) if hits else 0.0
        k = int(round(self.s.top_k * rt.k_multiplier))
        chosen = mmr_select(hits[: 4 * k], self.retriever.emb, k, self.s.mmr_lambda) if self.s.use_mmr else hits[:k]
        passages = []
        for h in chosen:
            c = self.chunks[h.idx]
            passages.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_title": c.doc_title,
                             "section": c.section, "page": c.page_start, "text": c.text, "kind": c.kind,
                             "score": round(h.score, 4), "bm25": round(h.bm25, 3), "dense": round(h.dense, 3)})
        defn = self.glossary.definition_for(q) if rt.intent == "definition" else None
        if defn:
            trace["glossary_definition"] = defn
        abstain = self.s.use_abstention and conf < self.s.abstain_threshold
        trace.update(confidence=round(conf, 3), abstain=abstain)
        ctx = build_context(passages, self.s.max_context_chars)
        user = f"Context:\n{ctx}\n\nQuestion: {question}" + (f"\n(Search query used: {q})" if q != question else "")
        msgs = [{"role": "system", "content": SYSTEM}]
        for t in (history or [])[-2 * self.s.history_turns:]:
            msgs.append({"role": t["role"], "content": t["content"][:1500]})
        msgs.append({"role": "user", "content": user})
        return Prepared(question, q, rt, passages, conf, abstain, msgs, trace)

    def generate(self, p: Prepared, stream: bool = False) -> Iterator[str] | str:
        if p.abstain or not p.passages:
            out = NOT_FOUND + (" The closest passages are listed under Sources." if p.passages else "")
            return iter([out]) if stream else out
        if self.llm is None:
            ex = ExtractiveAnswerer(self.retriever.bm25.term_idf, self.encoder)
            out = ex.answer(p.search_query, [x["text"] for x in p.passages])
            return iter([out]) if stream else out
        return self.llm.stream(p.messages) if stream else self.llm.chat(p.messages)

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        p = self.prepare(question, history)
        text = self.generate(p)
        return finalize(text, p)


def finalize(text: str, p: Prepared) -> Answer:
    """Validate citations: keep only [n] that point to a passage that was actually given."""
    n = len(p.passages)
    cited = sorted({int(m) for m in re.findall(r"\[(\d+)\]", text) if 1 <= int(m) <= n})
    text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if 1 <= int(m.group(1)) <= n else "", text)
    return Answer(text.strip(), p.passages, p.confidence, p.abstain or text.startswith(NOT_FOUND), cited, p.trace)
