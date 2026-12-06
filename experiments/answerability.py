"""Abstention (out-of-scope detection) and no-LLM extractive answer quality.

    python -m experiments.answerability --encoder wordllama

Abstention protocol – no question is ever scored by a model trained on it:
* train index = tune articles only; in-scope = tune questions, out-of-scope = test questions
* eval  index = test articles only; in-scope = test questions, out-of-scope = tune questions
A logistic-regression answerability model is fitted on the train setting and
its threshold fixed there (keep 95% of in-scope questions); AUROC and the share
of out-of-scope questions refused are then measured on the eval setting.

Extractive answers: with the full 48-article index, the top sentence chosen by
``ExtractiveAnswerer`` from the top-5 reranked chunks is checked for the gold answer.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.common import ROOT, build_corpus, save_json
from docsage.confidence import CONF_FEATURES, AnswerabilityModel, confidence_features
from docsage.config import Settings
from docsage.encoders import get_encoder
from docsage.llm import ExtractiveAnswerer
from docsage.reranker import FeatureExtractor, LTRReranker
from docsage.retriever import HybridRetriever


def settings_from_benchmark(encoder: str) -> Settings:
    b = json.loads((ROOT / "experiments" / "results" / f"benchmark_{encoder}.json").read_text())
    p = b["best_params"]
    return Settings(bm25_k1=p["k1"], bm25_b=p["b"], dense_weight=p["dense_weight"], rrf_k=p["rrf_k"],
                    fusion=b["fusion_choice"], candidate_k=50)


def reranked(retr, fx, rr, qs, enc):
    qv = enc.encode([q.question for q in qs], is_query=True)
    return [rr.rerank(fx, q.question, retr.search(q.question, k=50, qvec=v), v) for q, v in zip(qs, qv)]


def conf_matrix(retr, fx, rr, enc, inscope, oos):
    hl = reranked(retr, fx, rr, inscope + oos, enc)
    X = np.stack([confidence_features(h) for h in hl])
    y = np.array([1] * len(inscope) + [0] * len(oos))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="wordllama")
    args = ap.parse_args()
    s = settings_from_benchmark(args.encoder)
    enc = get_encoder(args.encoder)
    rr = LTRReranker.load(ROOT / "models" / "ltr_reranker.joblib")
    res = {"encoder": args.encoder}

    # ---------------------------------------------------------------- abstention
    _, ch_tune, qa_tune = build_corpus(900, 150, articles="tune")
    _, ch_test, qa_test = build_corpus(900, 150, articles="test")
    rng = np.random.default_rng(0)

    r_u = HybridRetriever(ch_tune, enc, s)
    fx_u = FeatureExtractor(r_u)
    oos_u = list(rng.choice(np.array(qa_test, dtype=object), size=len(qa_tune), replace=len(qa_test) < len(qa_tune)))
    Xtr, ytr = conf_matrix(r_u, fx_u, rr, enc, qa_tune, oos_u)

    r_t = HybridRetriever(ch_test, enc, s)
    fx_t = FeatureExtractor(r_t)
    oos_t = list(rng.choice(np.array(qa_tune, dtype=object), size=len(qa_test), replace=False))
    Xte, yte = conf_matrix(r_t, fx_t, rr, enc, qa_test, oos_t)

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    p_tr = clf.predict_proba(Xtr)[:, 1]
    thr = float(np.percentile(p_tr[ytr == 1], 5))           # keep 95% of answerable questions
    p_te = clf.predict_proba(Xte)[:, 1]
    res["abstention"] = {
        "features": CONF_FEATURES,
        "train_n": int(len(ytr)), "eval_n": int(len(yte)),
        "auroc_eval": round(float(roc_auc_score(yte, p_te)), 4),
        "threshold": round(thr, 4),
        "inscope_answered_eval": round(float((p_te[yte == 1] >= thr).mean()), 4),
        "oos_refused_eval": round(float((p_te[yte == 0] < thr).mean()), 4),
        "heuristic_auroc_eval": round(float(roc_auc_score(yte, [AnswerabilityModel(None).prob_from(x) for x in Xte])), 4),
    }
    res["abstention"]["threshold_curve"] = {
        str(t): {"inscope_answered": round(float((p_te[yte == 1] >= t).mean()), 4),
                 "oos_refused": round(float((p_te[yte == 0] < t).mean()), 4)}
        for t in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, round(thr, 2), 0.5)}
    for name, col in [("top_rerank", 0), ("oov", 5), ("top_sent_idf_cov", 7)]:
        res["abstention"][f"auroc_single_{name}"] = round(float(roc_auc_score(yte, Xte[:, col] * (-1 if name == "oov" else 1))), 4)
    AnswerabilityModel(clf).save(ROOT / "models" / "answerability.joblib")
    print(res["abstention"])

    # ---------------------------------------------------------------- extractive answer quality
    _, chunks, qas = build_corpus(900, 150)
    test = [q for q in qas if q.split == "test"]
    retr = HybridRetriever(chunks, enc, s)
    fx = FeatureExtractor(retr)
    hl = reranked(retr, fx, rr, test, enc)
    ex = ExtractiveAnswerer(retr.bm25.term_idf, enc)
    top1 = top2 = ctx = 0
    for q, h in zip(test, hl):
        passages = [chunks[x.idx].text for x in h[:5]]
        ranked = ex.rank_sentences(q.question, passages)
        ans = [a.lower() for a in q.answers]
        top1 += any(a in ranked[0][2].lower() for a in ans) if ranked else 0
        top2 += any(a in " ".join(r[2] for r in ranked[:2]).lower() for a in ans) if ranked else 0
        ctx += any(a in " ".join(passages).lower() for a in ans)
    n = len(test)
    res["extractive"] = {"n": n, "answer_in_top5_context": round(ctx / n, 4),
                         "answer_in_top1_sentence": round(top1 / n, 4),
                         "answer_in_top2_sentences": round(top2 / n, 4)}
    print(res["extractive"])
    save_json(res, ROOT / "experiments" / "results" / f"answerability_{args.encoder}.json")


if __name__ == "__main__":
    main()
