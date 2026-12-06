from pathlib import Path

import pytest

from docsage.chunking import chunk_document
from docsage.config import Settings
from docsage.glossary import Glossary
from docsage.ingest import Block, Document, load_document
from docsage.lexical import BM25Index
from docsage.pipeline import NOT_FOUND, DocSage, Prepared, finalize
from docsage.router import classify, looks_like_followup, route
from docsage.text import split_sentences

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "sample_policy.pdf"


def test_sentence_split_keeps_abbreviations():
    s = split_sentences("Fees are approx. Rs 500. See Sec. 4 for details. Done!")
    assert s == ["Fees are approx. Rs 500.", "See Sec. 4 for details.", "Done!"]


def test_chunks_never_cross_sections_and_overlap():
    long = " ".join(f"Sentence number {i} talks about topic alpha." for i in range(40))
    doc = Document("d", "Doc", "", [Block("heading", "A", 1, 1), Block("text", long, 1),
                                    Block("heading", "B", 2, 1), Block("text", "Beta text only.", 2)])
    chunks = chunk_document(doc, size=300, overlap=60)
    assert {c.section for c in chunks} == {"A", "B"}
    a = [c for c in chunks if c.section == "A"]
    assert all(len(c.text) <= 360 for c in a)
    assert a[0].text.split(". ")[-1] in a[1].text  # trailing sentence carried over
    assert chunks[-1].page_start == 2


def test_bm25_ranks_matching_doc_first():
    idx = BM25Index(["the cat sat on the mat", "dogs chase cats", "stock markets fell sharply"])
    s = idx.scores("market crash")
    assert s.argmax() == 2
    assert idx.oov_rate("zebra unicorn") == 1.0


def test_glossary_mining_and_expansion():
    g = Glossary.build(["The Loan to Value (LTV) ratio is capped. Know Your Customer (KYC) is mandatory. "
                        "The Office of Alien Property (OAP) closed."])
    assert g.acronyms["LTV"] == "Loan to Value"
    assert g.acronyms["OAP"] == "Office of Alien Property"
    assert "Loan to Value" in g.expansions("max LTV?")
    assert "KYC" in g.expansions("is know your customer needed")


def test_router():
    assert classify("Compare the fees for salaried vs self-employed") == "comparison"
    assert classify("What is the maximum LTV for a 50 lakh loan?") == "numeric"
    assert looks_like_followup("and for self-employed?")
    r = route("What is the difference between FOIR and LTV?")
    assert r.intent == "comparison" and len(r.sub_queries) == 2


def test_pdf_ingestion_finds_headings_and_table():
    doc = load_document(SAMPLE)
    assert "Northwind" in doc.title and doc.n_pages == 2
    assert any(b.kind == "table" and "Maximum LTV" in b.text for b in doc.blocks)
    assert any(b.kind == "heading" and "Eligibility" in b.text for b in doc.blocks)


def test_finalize_drops_invalid_citations():
    p = Prepared("q", "q", route("q"), [{"text": "a"}, {"text": "b"}], 0.9, False, [])
    ans = finalize("Fact one [1]. Fact two [7].", p)
    assert ans.cited == [1] and "[7]" not in ans.text


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    db = tmp_path_factory.mktemp("db") / "t.db"
    s = Settings(db_path=str(db), encoder="lsa", chunk_size=500, chunk_overlap=80)
    a = DocSage(s, llm=None)
    a.add_file(SAMPLE)
    return a


def test_end_to_end_extractive(app):
    ans = app.ask("What is the maximum LTV for a loan above Rs 75 lakh?")
    assert any("75%" in p["text"] for p in ans.passages[:3])
    assert not ans.abstained


def test_followup_uses_history(app):
    hist = [{"role": "user", "content": "What is the processing fee?"},
            {"role": "assistant", "content": "0.50% of the loan amount [1]"}]
    p = app.prepare("and the late payment charge?", hist)
    assert p.route.is_followup
    assert any("late payment" in x["text"] for x in p.passages[:2])


def test_out_of_scope_question_abstains(app):
    ans = app.ask("Who won the football world cup in 1998?")
    assert ans.abstained and ans.text.startswith(NOT_FOUND)
