"""Document loading: PDF (text + tables + headings), DOCX, Markdown and plain text.

Every loader returns a flat list of :class:`Block` objects (heading / text /
table) tagged with a page number. The chunker turns these blocks into
section-aware chunks, so retrieval keeps track of *where* a passage came from.

PDF handling (pdfplumber):
* tables are detected per page and rendered as Markdown, and their area is
  removed from the running text so numbers are not indexed twice;
* headings are detected from font size / weight relative to the page body
  text, or from numbered patterns such as ``4.2 Eligibility``;
* repeated page headers/footers are stripped.
"""
from __future__ import annotations

import hashlib
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from .text import normalize_space


@dataclass
class Block:
    kind: str            # "heading" | "text" | "table"
    text: str
    page: int = 1
    level: int = 0       # heading depth (1 = top)
    meta: dict = field(default_factory=dict)


@dataclass
class Document:
    doc_id: str
    title: str
    path: str
    blocks: list[Block]
    n_pages: int = 1

    @property
    def text(self) -> str:
        return "\n\n".join(b.text for b in self.blocks)


SUPPORTED = {".pdf", ".txt", ".md", ".markdown", ".docx"}
_NUMBERED_HEADING = re.compile(r"^(?:\d+(?:\.\d+){0,3}|[A-Z]\.|[IVXLC]+\.)\s+[A-Z][^.!?]{2,90}$")


def file_id(path: str | Path) -> str:
    h = hashlib.sha1(Path(path).read_bytes()).hexdigest()
    return h[:16]


def load_document(path: str | Path, title: str | None = None) -> Document:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext == ".pdf":
        blocks, n_pages = _load_pdf(path)
    elif ext == ".docx":
        blocks, n_pages = _load_docx(path), 1
    else:
        blocks, n_pages = text_to_blocks(path.read_text(encoding="utf-8", errors="ignore")), 1
    if title is None and blocks and blocks[0].kind == "heading" and blocks[0].level == 1 and len(blocks[0].text) <= 120:
        title = blocks.pop(0).text          # a document title heading becomes the doc title
    return Document(file_id(path), title or path.stem.replace("_", " "), str(path), blocks, n_pages)


# --------------------------------------------------------------------------- text / markdown
def text_to_blocks(text: str, page: int = 1) -> list[Block]:
    blocks: list[Block] = []
    for para in re.split(r"\n\s*\n", text or ""):
        para = para.strip()
        if not para:
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", para)
        if m and "\n" not in para:
            blocks.append(Block("heading", m.group(2).strip(), page, len(m.group(1))))
        elif para.startswith("|") and para.count("\n") >= 1:
            blocks.append(Block("table", para, page))
        else:
            blocks.append(Block("text", normalize_space(para), page))
    return blocks


# --------------------------------------------------------------------------- docx
def _load_docx(path: Path) -> list[Block]:
    import docx  # python-docx, optional

    d = docx.Document(str(path))
    blocks: list[Block] = []
    for p in d.paragraphs:
        txt = p.text.strip()
        if not txt:
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        if style.startswith("heading"):
            lvl = int(re.sub(r"\D", "", style) or 1)
            blocks.append(Block("heading", txt, 1, lvl))
        else:
            blocks.append(Block("text", txt, 1))
    for t in d.tables:
        rows = [[c.text.strip() for c in r.cells] for r in t.rows]
        md = rows_to_markdown(rows)
        if md:
            blocks.append(Block("table", md, 1))
    return blocks


# --------------------------------------------------------------------------- pdf
def rows_to_markdown(rows: list[list]) -> str:
    rows = [[normalize_space(str(c or "")).replace("|", "/").replace("\n", " ") for c in r] for r in rows]
    rows = [r for r in rows if any(c for c in r)]
    if len(rows) < 2:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    # forward-fill merged header cells
    header = rows[0]
    for i in range(1, width):
        if not header[i] and header[i - 1]:
            header[i] = header[i - 1]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    lines += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(lines)


def _inside(obj: dict, bboxes: list[tuple]) -> bool:
    x = (obj["x0"] + obj["x1"]) / 2
    y = (obj["top"] + obj["bottom"]) / 2
    return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in bboxes)


def _load_pdf(path: Path) -> tuple[list[Block], int]:
    import pdfplumber

    pages_lines: list[list[dict]] = []
    page_tables: list[list[str]] = []
    with pdfplumber.open(str(path)) as pdf:
        n_pages = len(pdf.pages)
        for page in pdf.pages:
            tables, bboxes = [], []
            try:
                for t in page.find_tables():
                    md = rows_to_markdown(t.extract())
                    if md:
                        tables.append(md)
                        bboxes.append(t.bbox)
            except Exception:
                pass
            body = page.filter(lambda o: o.get("object_type") != "char" or not _inside(o, bboxes)) if bboxes else page
            words = body.extract_words(extra_attrs=["size", "fontname"], keep_blank_chars=False, use_text_flow=True)
            pages_lines.append(_words_to_lines(words))
            page_tables.append(tables)

    boiler = _boilerplate_lines(pages_lines)
    sizes = [ln["size"] for lines in pages_lines for ln in lines]
    body_size = statistics.median(sizes) if sizes else 10.0

    head_sizes = sorted({round(ln["size"] * 2) / 2 for lines in pages_lines for ln in lines
                         if _is_heading(ln, ln["text"].strip(), body_size)}, reverse=True)
    size_level = {sz: i + 1 for i, sz in enumerate(head_sizes)}

    blocks: list[Block] = []
    for pno, (lines, tables) in enumerate(zip(pages_lines, page_tables), start=1):
        para: list[str] = []
        last_bottom = None
        prev_heading = False

        def flush():
            if para:
                blocks.append(Block("text", normalize_space(" ".join(para)), pno))
                para.clear()

        for ln in lines:
            txt = ln["text"].strip()
            if not txt or txt in boiler or re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", txt, re.I):
                continue
            is_heading = _is_heading(ln, txt, body_size)
            gap = (ln["top"] - last_bottom) if last_bottom is not None else 0
            last_bottom = ln["bottom"]
            if is_heading:
                flush()
                level = size_level.get(round(ln["size"] * 2) / 2, len(size_level) + 1)
                m = re.match(r"^(\d+(?:\.\d+)+)\s", txt)
                if m:
                    level = max(level, 1 + m.group(1).count("."))
                if prev_heading and blocks and blocks[-1].kind == "heading" and blocks[-1].level == level \
                        and gap < ln["size"] * 0.9:
                    blocks[-1].text += " " + txt        # heading wrapped onto a second line
                else:
                    blocks.append(Block("heading", txt, pno, level))
                prev_heading = True
                continue
            prev_heading = False
            if gap > ln["size"] * 0.9:      # vertical gap → new paragraph
                flush()
            para.append(txt)
        flush()
        for md in tables:
            blocks.append(Block("table", md, pno))
    return blocks, n_pages


def _words_to_lines(words: list[dict]) -> list[dict]:
    lines: list[dict] = []
    for w in words:
        if lines and abs(w["top"] - lines[-1]["top"]) <= 2.5:
            ln = lines[-1]
            ln["words"].append(w)
            ln["bottom"] = max(ln["bottom"], w["bottom"])
        else:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    for ln in lines:
        ln["text"] = " ".join(w["text"] for w in ln["words"])
        ln["size"] = statistics.median(w["size"] for w in ln["words"])
        ln["bold"] = sum("bold" in (w.get("fontname") or "").lower() for w in ln["words"]) > len(ln["words"]) / 2
    return lines


def _is_heading(ln: dict, txt: str, body_size: float) -> bool:
    if len(txt) > 120 or len(txt) < 3 or txt.endswith((",", ";")):
        return False
    words = txt.split()
    if len(words) > 14:
        return False
    if ln["size"] >= body_size * 1.15:
        return True
    if ln["bold"] and not txt.endswith(".") and len(words) <= 10:
        return True
    return bool(_NUMBERED_HEADING.match(txt))


def _boilerplate_lines(pages_lines: list[list[dict]]) -> set[str]:
    """Lines that repeat at the top/bottom of most pages (running headers/footers)."""
    if len(pages_lines) < 3:
        return set()
    edge = Counter()
    for lines in pages_lines:
        seen = {ln["text"].strip() for ln in lines[:2] + lines[-2:]}
        edge.update(re.sub(r"\d+", "#", s) for s in seen)
    common = {k for k, v in edge.items() if v >= 0.6 * len(pages_lines)}
    out = set()
    for lines in pages_lines:
        for ln in lines[:2] + lines[-2:]:
            if re.sub(r"\d+", "#", ln["text"].strip()) in common:
                out.add(ln["text"].strip())
    return out
