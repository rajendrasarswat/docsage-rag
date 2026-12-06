"""Shared text utilities: tokenisation, stemming, sentence splitting."""
from __future__ import annotations

import re
from functools import lru_cache

try:
    import snowballstemmer

    _STEMMER = snowballstemmer.stemmer("english")
except Exception:  # pragma: no cover - optional dependency
    _STEMMER = None

STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers herself him himself his how i if in into is it its itself just
    me more most my myself no nor not now of off on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then there these they this
    those through to too under until up very was we were what when where which while who whom why will
    with would you your yours yourself yourselves also may might must shall within without upon per via
    whose whatever whichever s t""".split()
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[.'][A-Za-z0-9]+)*%?")
_SENT_RE = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")
_ABBREV = re.compile(r"\b(?:e\.g|i\.e|etc|vs|Mr|Mrs|Ms|Dr|No|Rs|St|Jr|Sr|approx|Fig|Sec|Inc|Ltd|Co)\.$", re.I)


def raw_tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


@lru_cache(maxsize=200_000)
def stem(word: str) -> str:
    if _STEMMER is None:
        for suf in ("ingly", "edly", "ing", "ies", "ed", "es", "s"):
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                return word[: -len(suf)]
        return word
    return _STEMMER.stemWord(word)


def analyze(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lower-case, drop stopwords, stem. Used by BM25 and all lexical features."""
    out = []
    for t in raw_tokens(text):
        if not keep_stopwords and t in STOPWORDS:
            continue
        out.append(stem(t))
    return out


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter that respects common abbreviations."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    parts, buf = [], ""
    for piece in _SENT_RE.split(text):
        buf = f"{buf} {piece}".strip() if buf else piece
        if _ABBREV.search(buf):
            continue
        parts.append(buf)
        buf = ""
    if buf:
        parts.append(buf)
    return [p for p in parts if p.strip()]


def normalize_space(text: str) -> str:
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text or "")).strip()
