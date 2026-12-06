# DocSage — domain-agnostic RAG for document Q&A

Ask questions about any set of PDFs / DOCX / Markdown files and get **cited answers** — or an honest
*"I could not find this in the indexed documents"* when the evidence is not there.

Most RAG demos stop at "embed chunks, retrieve top-k, ask the LLM". DocSage is built around the parts that
decide whether such a system can be trusted on real documents. **Nothing in it is specific to one domain.**
Ranking is learned and domain vocabulary is mined from the corpus, so it works on any document set.

| Problem in typical RAG                            | What DocSage does                                                         |
|---------------------------------------------------|---------------------------------------------------------------------------|
| top-k by one similarity score                     | **hybrid BM25 + dense retrieval**, tuned fusion, **LightGBM LambdaRank reranker** on 25 domain-agnostic features |
| acronyms / jargon the retriever doesn't know      | **glossary mined from the corpus** (acronym ⇄ long form, definitions) for query expansion |
| the LLM answers even when the evidence is missing | **calibrated answerability model** that abstains on out-of-scope questions |
| tables and headings lost during PDF parsing       | layout-aware parsing: tables → Markdown, heading hierarchy → section-aware chunks |
| locked to one LLM vendor / needs a paid key       | OpenAI, Groq or local Ollama — or **extractive mode with no API key**     |
| "it looks right" as the only evaluation           | reproducible benchmark + eval harness for **any** JSON/CSV question set   |

## Pipeline

```mermaid
flowchart LR
  A[PDF / DOCX / MD] --> B[Layout-aware parsing<br/>headings · tables → Markdown<br/>header/footer removal]
  B --> C[Section-aware chunking<br/>sentence boundaries · overlap<br/>title › section context]
  C --> D[(SQLite: chunks +<br/>cached embeddings)]
  C --> G[Glossary mining]
  Q[Question + chat history] --> R[Router: intent · follow-up rewrite<br/>comparison / multi-hop decomposition]
  R --> E[Hybrid retrieval<br/>BM25 ⊕ dense, weighted or RRF fusion]
  G -. query expansion .-> E
  D --> E
  E --> F[LTR reranker<br/>LightGBM LambdaRank]
  F --> H{Answerability<br/>model}
  H -- weak evidence --> N[Abstain + show closest sources]
  H -- ok --> M[MMR context selection] --> L[LLM with citation rules<br/>or extractive answer]
  L --> V[Citation validation<br/>+ PDF page highlight]
```

Main modules (`docsage/`): `ingest.py` (pdfplumber parsing, heading detection from font size, tables),
`chunking.py`, `lexical.py` (sparse-matrix BM25), `encoders.py` (sentence-transformers / WordLlama / LSA),
`retriever.py` (fusion, multi-query RRF, MMR), `reranker.py` (features + LTR / optional cross-encoder),
`confidence.py` (abstention), `router.py`, `glossary.py`, `llm.py`, `pipeline.py`, `evaluation.py`.

## Results (SQuAD v1.1 dev as a retrieval benchmark)

To measure retrieval honestly I used a public dataset instead of hand-picked examples.
The 48 SQuAD dev articles are turned into documents and run through **the same chunker the app uses**
(2,169 chunks of ~800 characters). Articles are split by position: 24 **tune** articles (5,397 questions)
for grid search and reranker training, 24 **test** articles (5,173 questions) for the numbers below.
All 48 articles stay in the index, so every test question competes with distractors from the whole corpus.
Dense numbers use **WordLlama** (a 16 MB static embedding that runs on any CPU); see "Limitations".

| Retriever (test articles, 5,173 questions)          | R@1   | R@3   | R@5   | R@10  | MRR@10 |
|------------------------------------------------------|-------|-------|-------|-------|--------|
| BM25 (default k1 = 1.2, b = 0.75)                    | 0.790 | 0.910 | 0.936 | 0.961 | 0.854  |
| Dense only (WordLlama)                               | 0.491 | 0.681 | 0.754 | 0.833 | 0.604  |
| Hybrid, RRF (tuned)                                  | 0.674 | 0.884 | 0.934 | 0.966 | 0.783  |
| BM25 (tuned k1 = 0.6, b = 0.1)                       | 0.799 | 0.911 | 0.938 | 0.964 | 0.860  |
| Hybrid, weighted fusion (tuned, w_dense = 0.2)       | 0.806 | 0.920 | 0.947 | 0.969 | 0.868  |
| **Hybrid + LightGBM LambdaRank reranker**            | **0.839** | **0.936** | **0.954** | **0.974** | **0.890** |

* The reranker improves MRR@10 by **+3.0 points over BM25** (paired bootstrap 95% CI: +2.6 to +3.4) and by
  +2.2 points over tuned hybrid retrieval (CI +1.9 to +2.6). R@1 goes from 79.0% to **83.9%**.
* With a fixed 2,000-character context budget the gold answer is in the context for 92.4% of questions
  (BM25: 90.0%).
* RRF *hurt* here: a weak dense list gets the same vote as a strong lexical list. Score-weighted fusion with a
  tuned weight does not have that problem — a good reason to tune fusion instead of assuming RRF.
* The most useful reranker features were BM25 relative to the best hit for that query, first-stage position, and
  best-sentence features (dense similarity / IDF coverage of the single best sentence).

**Abstention** (`experiments/answerability.py`). Index only the 24 test articles; questions about the other 24
articles are out of scope. The model is trained on the mirror setting (tune index), so no question is scored by a
model that saw it.

| Answerability model (logistic regression on 11 retrieval-evidence features) | value |
|---|---|
| AUROC, in-scope vs out-of-scope (10,346 questions)                       | **0.980** |
| threshold fixed on train to keep 95% of answerable questions → answered on eval | 94.7% |
| … out-of-scope questions refused at that threshold                     | **90.7%** |
| best single feature (IDF coverage of the best sentence), AUROC          | 0.960 |
| app default threshold 0.15 → answered / refused                          | 97.8% / 81.7% |

**No-LLM extractive mode**: the best sentence picked from the top-5 reranked chunks contains the gold answer for
75.2% of test questions (top-2 sentences: 83.1%; any of the top-5 chunks: 96.5%).

**Ablations**: glossary expansion only affects questions that use a mined acronym or its long form (112 test
questions; 100 acronyms mined automatically, e.g. NFL → National Football League). On those, R@5 went from
93.8% to 97.3%; that sample is too small for a firm claim. Smaller chunks fit more distinct evidence into a fixed
budget (answer in the first 2,000 characters: 400-char chunks 93.9%, 900: 91.1%, 1,500: 83.9%), while larger
chunks win at fixed *k*. The default (900) is a compromise for LLM context.

Reproduce (about 5 minutes on a 2-core CPU):

```bash
python -m experiments.run_benchmark --encoder wordllama   # tables above + trains models/ltr_reranker.joblib
python -m experiments.answerability --encoder wordllama   # abstention + extractive numbers, trains models/answerability.joblib
```

Raw outputs are in `experiments/results/`.

## Quick start

```bash
pip install -e ".[st,docx]"          # sentence-transformers is optional; without it WordLlama is used
python examples/make_sample_pdf.py   # a small fictional lending-policy PDF to play with

# UI
streamlit run app.py

# CLI
docsage index examples/sample_policy.pdf
docsage ask "What is the maximum LTV for a Rs 50 lakh loan?"
docsage chat
docsage eval examples/sample_eval.json --k 5
```

LLM generation is optional. Put one of `OPENAI_API_KEY` or `GROQ_API_KEY` in `.env` (see `.env.example`), or run
Ollama locally and choose `ollama` in the sidebar. With no provider, DocSage answers extractively, quoting the
best supporting sentences with citations.

Settings live in `docsage/config.py` and can be overridden with `config.json` or `DOCSAGE_<FIELD>` environment
variables (for example `DOCSAGE_ENCODER=st:BAAI/bge-small-en-v1.5`).

## Evaluating on your own documents

`docsage eval` and the **Evaluate** tab accept a JSON/CSV list with `question` plus any of
`answer`, `key_facts` (`"21 years | 18 years"`), `source_page` and `source_doc`. They report page/document hit@k,
key-fact recall in the retrieved context, abstention rate and latency. If an LLM is configured, they can also
generate answers and score faithfulness, correctness and citation validity with an LLM judge.

## Limitations

* SQuAD questions were written by people looking at the paragraph, so they share many words with it. That
  favours BM25. On paraphrased questions a stronger encoder such as `bge-small` (`DOCSAGE_ENCODER=st:...`)
  matters more. Re-tune `dense_weight` and retrain the reranker with that encoder.
* The answerability model was calibrated on SQuAD-style questions, which share many words with the text. The
  app uses a looser default threshold (0.15). 0.35 is the strict setting from the table above. Calibrate on your
  own question set using the confidence column in the Evaluate tab.
* End-to-end answer quality with an LLM is not benchmarked here because the numbers depend on the model. The
  evaluation harness supports an LLM-as-judge for that.

## Tests

```bash
pytest -q
```

## License

MIT
