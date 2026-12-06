SYSTEM = """You are a careful document assistant. Answer ONLY from the numbered context passages.
Rules:
1. Cite every factual sentence with the passage number(s) in square brackets, e.g. [2] or [1][3].
2. Quote figures, limits, dates and conditions exactly as written; keep their units and qualifiers.
3. If passages disagree, say so and cite both.
4. If the context does not contain the answer, reply exactly: "I could not find this in the indexed documents."
   Do not use outside knowledge.
5. Start with a one or two sentence direct answer, then supporting detail as short bullets if needed."""

REWRITE = """Rewrite the user's last message into a standalone search question, resolving pronouns and
references using the conversation. Keep all names, numbers and constraints. Output only the question.

Conversation:
{history}

Last message: {question}
Standalone question:"""

DECOMPOSE = """Break the question into at most 4 short, self-contained sub-questions that together are
needed to answer it. One per line, no numbering. If it is already atomic, output it unchanged.

Question: {question}"""

JUDGE = """You are grading a RAG answer. Context passages, question, reference answer (may be empty) and the
model answer are given. Return JSON with integer fields:
  "faithfulness": 1-5 (5 = every claim is supported by the context),
  "correctness": 1-5 (5 = matches the reference / fully answers the question),
  "citation_ok": 0 or 1 (citations point to passages that support the claims).
Context:
{context}

Question: {question}
Reference: {reference}
Answer: {answer}
JSON:"""


def build_context(passages: list[dict], max_chars: int) -> str:
    parts, used = [], 0
    for i, p in enumerate(passages, start=1):
        head = f"[{i}] {p['doc_title']}" + (f" › {p['section']}" if p.get("section") else "") + f" (p. {p['page']})"
        body = p["text"]
        if used + len(body) > max_chars and parts:
            break
        parts.append(f"{head}\n{body}")
        used += len(body)
    return "\n\n".join(parts)
