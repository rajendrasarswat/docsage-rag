"""Section-aware chunking.

* Text inside one section is packed into ~``size`` character chunks, splitting
  on paragraph → sentence → word boundaries (never mid-sentence unless a single
  sentence is longer than the budget).
* ``overlap`` characters of trailing *sentences* are carried into the next chunk.
* A chunk never spans two sections, so its heading path is unambiguous.
* Tables become their own chunks; long tables are split by rows and the header
  row is repeated in every piece so each piece is self-describing.
* Each chunk stores a ``context`` prefix (``title › section``) that is indexed
  together with the text – a cheap form of contextual retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .ingest import Block, Document
from .text import split_sentences


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    text: str
    section: str = ""
    page_start: int = 1
    page_end: int = 1
    kind: str = "text"
    ord: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def context(self) -> str:
        parts = [self.doc_title] + ([self.section] if self.section else [])
        return " › ".join(p for p in parts if p)

    @property
    def index_text(self) -> str:
        """Text used for BM25 / embeddings (context header + body)."""
        return f"{self.context}\n{self.text}"


def _split_long(sentence: str, size: int) -> list[str]:
    words, out, cur = sentence.split(), [], ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > size:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def _table_pieces(md: str, size: int) -> list[str]:
    lines = md.splitlines()
    if len(md) <= size or len(lines) <= 3:
        return [md]
    header, rows = lines[:2], lines[2:]
    pieces, cur = [], []
    for r in rows:
        if cur and len("\n".join(header + cur + [r])) > size:
            pieces.append("\n".join(header + cur))
            cur = []
        cur.append(r)
    if cur:
        pieces.append("\n".join(header + cur))
    return pieces


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    heading_stack: list[tuple[int, str]] = []
    # units: (sentence, page, source block index)
    units: list[tuple[str, int, int]] = []

    def section_path() -> str:
        return " › ".join(h for _, h in heading_stack)

    def emit(text: str, pages: list[int], kind: str, sources: list[int]):
        text = text.strip()
        if not text:
            return
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}:{len(chunks)}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                text=text,
                section=section_path(),
                page_start=min(pages),
                page_end=max(pages),
                kind=kind,
                ord=len(chunks),
                meta={"sources": sorted(set(sources))},
            )
        )

    def flush_units():
        if not units:
            return
        cur: list[tuple[str, int, int]] = []
        cur_len = 0
        for u in units:
            if cur and cur_len + len(u[0]) + 1 > size:
                emit(" ".join(s for s, _, _ in cur), [p for _, p, _ in cur], "text", [b for _, _, b in cur])
                # carry trailing sentences as overlap
                carry, clen = [], 0
                for s in reversed(cur):
                    if clen + len(s[0]) > overlap:
                        break
                    carry.insert(0, s)
                    clen += len(s[0]) + 1
                cur, cur_len = carry, clen
            cur.append(u)
            cur_len += len(u[0]) + 1
        emit(" ".join(s for s, _, _ in cur), [p for _, p, _ in cur], "text", [b for _, _, b in cur])
        units.clear()

    for bi, b in enumerate(doc.blocks):
        if b.kind == "heading":
            flush_units()
            lvl = b.level or 1
            while heading_stack and heading_stack[-1][0] >= lvl:
                heading_stack.pop()
            heading_stack.append((lvl, b.text.strip()))
        elif b.kind == "table":
            flush_units()
            for piece in _table_pieces(b.text, max(size, 600)):
                emit(piece, [b.page], "table", [bi])
        else:
            for s in split_sentences(b.text):
                if len(s) > size:
                    units.extend((p, b.page, bi) for p in _split_long(s, size))
                else:
                    units.append((s, b.page, bi))
    flush_units()
    return chunks
