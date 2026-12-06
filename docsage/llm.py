"""Provider-agnostic chat client (OpenAI, Groq, Ollama – all OpenAI-compatible)
plus an extractive fallback so the app is usable with no API key at all."""
from __future__ import annotations

import os
from typing import Iterator

import numpy as np

from .text import analyze, split_sentences

PROVIDERS = {
    "openai": {"base_url": None, "key_env": "OPENAI_API_KEY", "model": "gpt-4o-mini"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "model": "llama-3.1-8b-instant"},
    "ollama": {"base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"), "key_env": None, "model": "llama3.1"},
}


class LLMClient:
    def __init__(self, provider: str, model: str = "", temperature: float = 0.1, api_key: str | None = None):
        from openai import OpenAI

        cfg = PROVIDERS[provider]
        key = api_key or (os.getenv(cfg["key_env"]) if cfg["key_env"] else "ollama")
        if not key:
            raise RuntimeError(f"No API key for {provider} (set {cfg['key_env']})")
        self.provider = provider
        self.model = model or cfg["model"]
        self.temperature = temperature
        self.client = OpenAI(api_key=key, base_url=cfg["base_url"]) if cfg["base_url"] else OpenAI(api_key=key)

    def chat(self, messages: list[dict], max_tokens: int = 700) -> str:
        r = self.client.chat.completions.create(model=self.model, messages=messages,
                                                temperature=self.temperature, max_tokens=max_tokens)
        return r.choices[0].message.content or ""

    def stream(self, messages: list[dict], max_tokens: int = 900) -> Iterator[str]:
        r = self.client.chat.completions.create(model=self.model, messages=messages, temperature=self.temperature,
                                                max_tokens=max_tokens, stream=True)
        for ev in r:
            if ev.choices and ev.choices[0].delta and ev.choices[0].delta.content:
                yield ev.choices[0].delta.content


def make_llm(provider: str = "auto", model: str = "", temperature: float = 0.1, api_key: str | None = None) -> LLMClient | None:
    order = ["openai", "groq"] if provider == "auto" else [provider]
    if provider in ("none", ""):
        return None
    for p in order:
        try:
            return LLMClient(p, model if provider != "auto" else "", temperature, api_key)
        except Exception:
            continue
    return None


class ExtractiveAnswerer:
    """No-LLM mode: return the best supporting sentences, each with its citation.

    Sentences are scored by IDF-weighted query-term coverage plus dense
    similarity (when an encoder is supplied)."""

    def __init__(self, idf_lookup, encoder=None):
        self.idf = idf_lookup
        self.encoder = encoder

    def rank_sentences(self, query: str, passages: list[str]) -> list[tuple[float, int, str]]:
        qterms = set(analyze(query))
        w = {t: self.idf(t) for t in qterms}
        tot = sum(w.values()) or 1.0
        cands = []
        for pi, p in enumerate(passages):
            for s in split_sentences(p):
                st = set(analyze(s))
                cands.append([sum(w[t] for t in qterms if t in st) / tot, pi, s])
        if not cands:
            return []
        if self.encoder is not None:
            qv = self.encoder.encode([query], is_query=True)[0]
            sv = self.encoder.encode([c[2] for c in cands])
            for c, d in zip(cands, sv @ qv):
                c[0] = 0.7 * c[0] + 0.3 * float(d)
        # mild prior for earlier passages (they are better ranked)
        for c in cands:
            c[0] -= 0.02 * c[1]
        return sorted((tuple(c) for c in cands), key=lambda c: c[0], reverse=True)

    def answer(self, query: str, passages: list[str], n: int = 2) -> str:
        ranked = self.rank_sentences(query, passages)
        if not ranked:
            return ""
        lines = [f"{s} [{pi + 1}]" for _, pi, s in ranked[:n]]
        return "**Most relevant passages** (extractive mode – set an LLM provider for a written answer):\n\n" + \
            "\n\n".join(f"- {line}" for line in lines)
