"""DocSage – Streamlit UI.

    streamlit run app.py
"""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from docsage.config import Settings, load_dotenv
from docsage.evaluation import evaluate, load_items
from docsage.ingest import SUPPORTED
from docsage.llm import make_llm
from docsage.pipeline import DocSage, finalize

load_dotenv()
st.set_page_config(page_title="DocSage – chat with your documents", page_icon="📚", layout="wide")
UPLOADS = Path("data/uploads")


@st.cache_resource(show_spinner="Loading index and models…")
def get_app(encoder: str) -> DocSage:
    s = Settings.load()
    s.encoder = encoder
    return DocSage(s, llm=None)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("📚 DocSage")
    encoder = st.selectbox("Embedding model", ["auto", "wordllama", "lsa", "st:BAAI/bge-small-en-v1.5",
                                               "st:sentence-transformers/all-MiniLM-L6-v2"],
                           help="Changing this re-embeds the corpus once (cached in SQLite).")
    app = get_app(encoder)

    st.subheader("Answer generation")
    provider = st.selectbox("LLM provider", ["auto", "openai", "groq", "ollama", "none"])
    model = st.text_input("Model (blank = provider default)", "")
    key = st.text_input("API key (kept in this session only)", type="password")
    try:
        app.llm = make_llm(provider, model, app.s.temperature, key or None)
    except Exception as e:  # pragma: no cover
        app.llm = None
        st.warning(str(e))
    st.caption(f"Generator: **{app.llm.provider}/{app.llm.model}**" if app.llm else
               "Generator: **extractive** (no LLM configured)")

    st.subheader("Retrieval")
    app.s.top_k = st.slider("Passages sent to the LLM", 2, 12, app.s.top_k)
    app.s.use_glossary_expansion = st.toggle("Glossary query expansion", app.s.use_glossary_expansion)
    app.s.use_mmr = st.toggle("Diversify context (MMR)", app.s.use_mmr)
    use_rr = st.toggle("Learning-to-rank reranker", app.reranker is not None)
    if not use_rr:
        app.reranker = None
    elif app.reranker is None:
        from docsage.pipeline import _resolve
        from docsage.reranker import LTRReranker

        app.reranker = LTRReranker.load(_resolve(app.s.reranker_path))
    app.s.use_abstention = st.toggle("Refuse when evidence is weak", app.s.use_abstention)
    app.s.abstain_threshold = st.slider("Abstention threshold", 0.0, 0.9, float(app.s.abstain_threshold), 0.05)

    st.subheader("Documents")
    files = st.file_uploader("Add documents", type=[e.strip(".") for e in SUPPORTED], accept_multiple_files=True)
    if files and st.button("Index uploaded files", type="primary"):
        UPLOADS.mkdir(parents=True, exist_ok=True)
        bar = st.progress(0.0)
        for i, f in enumerate(files):
            dest = UPLOADS / f.name
            dest.write_bytes(f.getbuffer())
            info = app.add_file(dest)
            st.success(f"{info['title']}: {info['pages']} pages → {info['chunks']} chunks ({info['tables']} tables)")
            bar.progress((i + 1) / len(files))
    for d in app.store.documents():
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**{d['title']}**  \n{d['n_pages']} pages · {d['n_chunks']} chunks")
        if c2.button("✕", key=f"rm_{d['doc_id']}", help="Remove from index"):
            app.remove(d["doc_id"])
            st.rerun()


def page_image(path: str, page: int, needle: str):
    import fitz  # PyMuPDF

    doc = fitz.open(path)
    pg = doc[page - 1]
    for frag in (needle[:80], needle[:40]):
        rects = pg.search_for(frag) if frag else []
        if rects:
            for r in rects:
                pg.add_highlight_annot(r)
            break
    return pg.get_pixmap(dpi=110).tobytes("png")


def show_sources(passages, cited, key_prefix):
    docs = {d["doc_id"]: d for d in app.store.documents()}
    for i, p in enumerate(passages, start=1):
        mark = "✅" if i in cited else "▫️"
        with st.expander(f"{mark} [{i}] {p['doc_title']} › {p['section'] or '—'} · p.{p['page']} · score {p['score']}"):
            st.markdown(p["text"] if p["kind"] == "table" else p["text"].replace("\n", "  \n"))
            path = docs.get(p["doc_id"], {}).get("path", "")
            if path.lower().endswith(".pdf") and Path(path).exists():
                if st.button("Open page", key=f"{key_prefix}_{i}"):
                    st.image(page_image(path, p["page"], p["text"].split(". ")[0]))


tab_chat, tab_eval, tab_index = st.tabs(["💬 Chat", "🧪 Evaluate", "🔎 Index"])

with tab_chat:
    if "history" not in st.session_state:
        st.session_state.history = []
    for t_i, turn in enumerate(st.session_state.history):
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn["role"] == "assistant" and turn.get("passages"):
                show_sources(turn["passages"], turn.get("cited", []), f"h{t_i}")
    q = st.chat_input("Ask a question about your documents")
    if q:
        if app.retriever is None:
            st.info("Upload and index at least one document first.")
        else:
            hist = [{"role": t["role"], "content": t["content"]} for t in st.session_state.history]
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                prep = app.prepare(q, hist)
                text = st.write_stream(app.generate(prep, stream=True))
                ans = finalize(text if isinstance(text, str) else "".join(text), prep)
                conf = ans.confidence
                colour = "green" if conf >= 0.6 else "orange" if conf >= app.s.abstain_threshold else "red"
                st.markdown(f":{colour}[evidence confidence {conf:.2f}] · intent `{prep.route.intent}` · "
                            f"{prep.trace.get('retrieval_ms')} ms retrieval")
                show_sources(ans.passages, ans.cited, f"new{len(st.session_state.history)}")
                with st.expander("Retrieval trace"):
                    st.json(prep.trace)
            st.session_state.history += [{"role": "user", "content": q},
                                         {"role": "assistant", "content": ans.text, "passages": ans.passages,
                                          "cited": ans.cited}]
    if st.session_state.history and st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

with tab_eval:
    st.markdown("Upload a JSON/CSV question set with `question` and any of `answer`, `key_facts`, "
                "`source_page`, `source_doc`.")
    ef = st.file_uploader("Evaluation set", type=["json", "csv"], key="evalset")
    k = st.slider("k (passages checked)", 1, 10, 5)
    gen = st.checkbox("Also generate answers", value=False, disabled=app.llm is None)
    jud = st.checkbox("LLM-as-judge (faithfulness / correctness)", value=False, disabled=not gen)
    if ef and st.button("Run evaluation"):
        tmp = Path("data") / f"_eval{Path(ef.name).suffix}"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(ef.getbuffer())
        bar = st.progress(0.0)
        rows, summary = evaluate(app, load_items(tmp), k=k, generate=gen, judge=jud, progress=bar.progress)
        st.json(summary)
        st.dataframe(rows, width="stretch")

with tab_index:
    st.write(f"Encoder: `{app.encoder.name}` · chunks: {len(app.chunks)} · "
             f"reranker: {'on' if app.reranker else 'off'} · answerability model: "
             f"{'trained' if app.answerability.model is not None else 'heuristic'}")
    if app.glossary.acronyms:
        st.markdown("**Mined glossary** (used for query expansion)")
        st.dataframe([{"term": k, "expansion": v} for k, v in sorted(app.glossary.acronyms.items())],
                     width="stretch", height=240)
    probe = st.text_input("Probe retrieval (no generation)")
    if probe and app.retriever is not None:
        hits, rt, qq, tr = app.retrieve(probe)
        st.caption(f"intent={rt.intent} · query={qq}")
        st.dataframe([{"rank": i + 1, "doc": app.chunks[h.idx].doc_title, "page": app.chunks[h.idx].page_start,
                       "score": round(h.score, 3), "bm25": round(h.bm25, 2), "dense": round(h.dense, 3),
                       "text": app.chunks[h.idx].text[:200]} for i, h in enumerate(hits[:15])],
                     width="stretch")
