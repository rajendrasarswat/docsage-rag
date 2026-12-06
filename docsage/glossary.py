"""Corpus-induced glossary.

The client build shipped a hand-written credit-policy concept map and keyword
weights (FOIR, LTV, CIBIL …). Here the equivalent knowledge is *mined from the
indexed documents* so it works for any domain:

* acronym ⇄ long form pairs: ``Loan to Value (LTV)`` / ``LTV (Loan to Value)``
* defined terms: ``"Net Income" means …`` / ``X is defined as …``

At query time an acronym in the question is expanded with its long form (and
vice-versa) as down-weighted extra BM25 terms; definitions are surfaced to the
router for "what is X" questions.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

_LONG_THEN_SHORT = re.compile(r"\b((?:[A-Za-z][\w\-&']*\s+){0,7}[A-Za-z][\w\-&']*)\s*\(\s*([A-Z][A-Za-z0-9&]{1,9}s?)\s*\)")
_SHORT_THEN_LONG = re.compile(r"\b([A-Z][A-Z0-9&]{1,9}s?)\s*\(\s*([A-Za-z][\w\-&' ]{3,80}?)\s*\)")
_DEFINITION = re.compile(
    r"[\"“']?([A-Z][\w\- ]{1,50}?)[\"”']?\s+(?:means|shall mean|is defined as|refers to|is referred to as)\s+([^.]{10,300}\.)"
)
_SMALL = {"of", "and", "the", "for", "to", "in", "on", "a", "an", "&", "or", "by", "with"}


def _initials_match(acronym: str, words: list[str]) -> list[str] | None:
    """Return the shortest suffix of ``words`` whose initials spell ``acronym``."""
    acro = acronym.rstrip("s").lower() if acronym.endswith("s") and acronym[:-1].isupper() else acronym.lower()
    acro = re.sub(r"[^a-z0-9]", "", acro)
    for start in range(len(words) - 1, -1, -1):
        cand = words[start:]
        letters = "".join(w[0].lower() for w in cand if w.lower() not in _SMALL)
        letters_all = "".join(w[0].lower() for w in cand)
        if cand[0].lower() in _SMALL:
            continue
        if acro in (letters, letters_all):
            return cand
        # allow multi-letter matches like "Know Your Customer" -> KYC
        if len(letters) > len(acro) + 2:
            break
    return None


class Glossary:
    def __init__(self):
        self.acronyms: dict[str, str] = {}
        self.long_to_short: dict[str, str] = {}
        self.definitions: dict[str, str] = {}

    @classmethod
    def build(cls, texts: list[str]) -> "Glossary":
        g = cls()
        votes: dict[str, Counter] = defaultdict(Counter)
        for t in texts:
            for long, short in _LONG_THEN_SHORT.findall(t):
                words = long.split()
                m = _initials_match(short, words)
                if m:
                    votes[short][" ".join(m)] += 1
            for short, long in _SHORT_THEN_LONG.findall(t):
                words = long.split()
                if _initials_match(short, words) == words:
                    votes[short][long.strip()] += 1
            for term, definition in _DEFINITION.findall(t):
                term = term.strip()
                if 1 <= len(term.split()) <= 6 and term.lower() not in g.definitions:
                    g.definitions[term.lower()] = f"{term}: {definition.strip()}"
        for short, c in votes.items():
            long = c.most_common(1)[0][0]
            g.acronyms[short] = long
            g.long_to_short[long.lower()] = short
        return g

    def expansions(self, query: str, weight: float = 0.5) -> dict[str, float]:
        """Extra query terms (with BM25 weights) implied by the glossary."""
        out: dict[str, float] = {}
        for tok in re.findall(r"\b[A-Z][A-Za-z0-9&]{1,9}s?\b", query):
            if tok in self.acronyms:
                out[self.acronyms[tok]] = weight
        low = query.lower()
        for long, short in self.long_to_short.items():
            if long in low:
                out[short] = weight
        return out

    def definition_for(self, query: str) -> str | None:
        low = query.lower()
        for term, d in self.definitions.items():
            if re.search(rf"\b{re.escape(term)}\b", low):
                return d
        for short, long in self.acronyms.items():
            if re.search(rf"\b{re.escape(short)}\b", query):
                return f"{short} stands for {long}."
        return None

    def to_dict(self) -> dict:
        return {"acronyms": self.acronyms, "definitions": self.definitions}

    @classmethod
    def from_dict(cls, d: dict) -> "Glossary":
        g = cls()
        g.acronyms = dict(d.get("acronyms", {}))
        g.long_to_short = {v.lower(): k for k, v in g.acronyms.items()}
        g.definitions = dict(d.get("definitions", {}))
        return g
