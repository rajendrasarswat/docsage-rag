"""Evaluate a DocSage index against your own question set.

Input: JSON list (or CSV) of items. Recognised fields (all optional except question):
  question, answer | ground_truth, key_facts ("a | b | c"), source_page, source_doc
Per item we record:
  * page_hit / doc_hit  – did a top-k passage come from the expected page / document
  * fact_recall         – share of key facts (or answer tokens) present in the retrieved context
  * abstained, confidence, latency
  * optional LLM-as-judge: faithfulness, correctness (1–5) and citation validity
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .prompts import JUDGE, build_context
from .text import analyze


def load_items(path: str | Path) -> list[dict]:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        import pandas as pd

        return pd.read_csv(path).fillna("").to_dict("records")
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) and "items" in data else data


def _facts(item: dict) -> list[str]:
    kf = str(item.get("key_facts") or "").strip()
    if kf:
        return [f.strip() for f in re.split(r"\||;|\n", kf) if f.strip()]
    ans = str(item.get("answer") or item.get("ground_truth") or "").strip()
    return [ans] if ans else []


def fact_recall(facts: list[str], context: str) -> float | None:
    if not facts:
        return None
    ctx = set(analyze(context))
    scores = []
    for f in facts:
        toks = set(analyze(f))
        scores.append(len(toks & ctx) / len(toks) if toks else 0.0)
    return sum(scores) / len(scores)


def evaluate(app, items: list[dict], k: int = 5, generate: bool = False, judge: bool = False,
             progress=None) -> tuple[list[dict], dict]:
    rows = []
    for n, item in enumerate(items):
        q = str(item.get("question", "")).strip()
        if not q:
            continue
        t0 = time.time()
        p = app.prepare(q)
        latency = time.time() - t0
        top = p.passages[:k]
        ctx = "\n".join(x["text"] for x in top)
        row = {"question": q, "confidence": round(p.confidence, 3), "abstained": p.abstain,
               "latency_ms": round(1000 * latency), "intent": p.route.intent,
               "top_pages": [x["page"] for x in top], "top_docs": [x["doc_title"] for x in top]}
        page = str(item.get("source_page") or "").strip()
        if page:
            want = {int(x) for x in re.findall(r"\d+", page)}
            row["page_hit"] = any(x["page"] in want for x in top)
        doc = str(item.get("source_doc") or "").strip().lower()
        if doc:
            row["doc_hit"] = any(doc in x["doc_title"].lower() for x in top)
        fr = fact_recall(_facts(item), ctx)
        if fr is not None:
            row["fact_recall"] = round(fr, 3)
        if generate and app.llm is not None:
            from .pipeline import finalize

            ans = finalize(app.generate(p), p)
            row["answer"] = ans.text
            row["n_citations"] = len(ans.cited)
            if judge:
                row.update(_judge(app, q, item, ans.text, top))
        rows.append(row)
        if progress:
            progress((n + 1) / len(items))
    return rows, summarize(rows)


def _judge(app, q, item, answer, passages) -> dict:
    prompt = JUDGE.format(context=build_context(passages, 6000), question=q,
                          reference=item.get("answer") or item.get("ground_truth") or "", answer=answer)
    try:
        out = app.llm.chat([{"role": "user", "content": prompt}], 120)
        d = json.loads(re.search(r"\{.*\}", out, re.S).group(0))
        return {f"judge_{k}": d.get(k) for k in ("faithfulness", "correctness", "citation_ok")}
    except Exception:
        return {}


def summarize(rows: list[dict]) -> dict:
    def mean(key):
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    s = {"n": len(rows)}
    for key in ("page_hit", "doc_hit", "fact_recall", "abstained", "confidence", "latency_ms",
                "judge_faithfulness", "judge_correctness", "judge_citation_ok"):
        v = mean(key)
        if v is not None:
            s[key] = v
    return s
