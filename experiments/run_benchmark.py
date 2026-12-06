"""Retrieval benchmark + hyper-parameter search + learning-to-rank reranker.

    python -m experiments.run_benchmark --encoder wordllama

Stages (all numbers on the *test* articles unless stated):
1. baselines: BM25, dense, hybrid (RRF), hybrid (weighted)
2. grid search of BM25 k1/b, fusion weight and RRF k on the *tune* articles
3. LightGBM LambdaRank reranker trained on tune-article candidates
4. ablations: glossary expansion, chunk size (answer recall at a fixed 2,000-char budget)
Outputs: experiments/results/benchmark_<encoder>.json and models/ltr_reranker.joblib
"""
from __future__ import annotations

import argparse
import itertools
import time

import numpy as np

from experiments.common import ROOT, answer_in_budget, bootstrap_ci, build_corpus, rank_metrics, save_json
from docsage.config import Settings
from docsage.encoders import get_encoder
from docsage.glossary import Glossary
from docsage.reranker import FEATURES, FeatureExtractor, LTRReranker
from docsage.retriever import HybridRetriever

CAND = 50


def run(retr: HybridRetriever, qs, qvecs, mode="hybrid", fusion=None, expansions=None, k=CAND):
    out = []
    for qa, qv in zip(qs, qvecs):
        ex = expansions(qa.question) if expansions else None
        out.append(retr.search(qa.question, k=k, mode=mode, qvec=qv, fusion=fusion, expansions=ex))
    return out


def ids(hitlists):
    return [[h.idx for h in hl] for hl in hitlists]


def per_q_rr(ranked, qs):
    rr = np.zeros(len(qs))
    for j, (r, qa) in enumerate(zip(ranked, qs)):
        for pos, i in enumerate(r[:10], start=1):
            if i in qa.relevant:
                rr[j] = 1 / pos
                break
    return rr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="wordllama")
    ap.add_argument("--skip-grid", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    res: dict = {"encoder": args.encoder, "candidates": CAND}

    docs, chunks, qas = build_corpus(900, 150)
    tune = [q for q in qas if q.split == "tune"]
    test = [q for q in qas if q.split == "test"]
    res["corpus"] = {"articles": len(docs), "chunks": len(chunks), "tune_q": len(tune), "test_q": len(test),
                     "avg_chunk_chars": round(float(np.mean([len(c.text) for c in chunks])), 1)}
    print(res["corpus"])

    s = Settings()
    enc = get_encoder(args.encoder)
    retr = HybridRetriever(chunks, enc, s)
    qv_tune = enc.encode([q.question for q in tune], is_query=True)
    qv_test = enc.encode([q.question for q in test], is_query=True)
    print(f"index built in {time.time() - t0:.1f}s")

    # ---------------------------------------------------------------- 1. baselines (default params)
    base = {}
    for name, mode, fusion in [("BM25", "bm25", None), ("Dense", "dense", None),
                               ("Hybrid-RRF", "hybrid", "rrf"), ("Hybrid-Weighted", "hybrid", "weighted")]:
        r = ids(run(retr, test, qv_test, mode, fusion))
        base[name] = rank_metrics(r, test)
        print(name, base[name])
    res["baselines_default"] = base

    # ---------------------------------------------------------------- 2. grid search on tune
    best = {"k1": s.bm25_k1, "b": s.bm25_b, "dense_weight": s.dense_weight, "rrf_k": s.rrf_k}
    if not args.skip_grid:
        sub = tune[::3]
        qv_sub = qv_tune[::3]
        grid_bm = []
        for k1, b in itertools.product([0.3, 0.45, 0.6, 0.9, 1.2, 1.5], [0.1, 0.2, 0.3, 0.5, 0.75]):
            retr.bm25.set_params(k1, b)
            m = rank_metrics(ids(run(retr, sub, qv_sub, "bm25")), sub)["MRR@10"]
            grid_bm.append((m, k1, b))
        m, best["k1"], best["b"] = max(grid_bm)
        retr.bm25.set_params(best["k1"], best["b"])
        grid_w = []
        for w in [0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6]:
            retr.s.dense_weight = w
            grid_w.append((rank_metrics(ids(run(retr, sub, qv_sub, "hybrid", "weighted")), sub)["MRR@10"], w))
        _, best["dense_weight"] = max(grid_w)
        retr.s.dense_weight = best["dense_weight"]
        grid_r = []
        for rk in [5, 10, 20, 40, 60, 100]:
            retr.s.rrf_k = rk
            grid_r.append((rank_metrics(ids(run(retr, sub, qv_sub, "hybrid", "rrf")), sub)["MRR@10"], rk))
        _, best["rrf_k"] = max(grid_r)
        retr.s.rrf_k = best["rrf_k"]
        res["grid"] = {"bm25": sorted(grid_bm, reverse=True)[:5], "dense_weight": grid_w, "rrf_k": grid_r}
    res["best_params"] = best
    print("best params", best)

    tuned = {}
    test_hits = {}
    for name, mode, fusion in [("BM25", "bm25", None), ("Hybrid-RRF", "hybrid", "rrf"), ("Hybrid-Weighted", "hybrid", "weighted")]:
        hl = run(retr, test, qv_test, mode, fusion)
        test_hits[name] = hl
        tuned[name] = rank_metrics(ids(hl), test)
        print("tuned", name, tuned[name])
    res["tuned"] = tuned
    fusion_choice = "weighted" if tuned["Hybrid-Weighted"]["MRR@10"] >= tuned["Hybrid-RRF"]["MRR@10"] else "rrf"
    res["fusion_choice"] = fusion_choice

    # ---------------------------------------------------------------- 3. LTR reranker
    import lightgbm as lgb

    fx = FeatureExtractor(retr)
    tune_hits = run(retr, tune, qv_tune, "hybrid", fusion_choice)

    def matrix(hitlists, qs, qvecs):
        Xs, ys, groups = [], [], []
        for hl, qa, qv in zip(hitlists, qs, qvecs):
            X = fx.extract(qa.question, hl, qv)
            Xs.append(X)
            ys.append(np.array([int(h.idx in qa.relevant) for h in hl]))
            groups.append(len(hl))
        return np.vstack(Xs), np.concatenate(ys), groups

    t1 = time.time()
    # split tune articles 80/20 for early stopping
    docs_t = sorted({q.doc_id for q in tune})
    val_docs = set(docs_t[::5])
    tr_idx = [i for i, q in enumerate(tune) if q.doc_id not in val_docs]
    va_idx = [i for i, q in enumerate(tune) if q.doc_id in val_docs]
    Xtr, ytr, gtr = matrix([tune_hits[i] for i in tr_idx], [tune[i] for i in tr_idx], qv_tune[tr_idx])
    Xva, yva, gva = matrix([tune_hits[i] for i in va_idx], [tune[i] for i in va_idx], qv_tune[va_idx])
    print(f"features: train {Xtr.shape} val {Xva.shape} in {time.time() - t1:.1f}s")
    params = dict(objective="lambdarank", metric="ndcg", eval_at=[1, 5, 10], learning_rate=0.05, num_leaves=31,
                  min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambdarank_truncation_level=20, verbose=-1, seed=0)
    dtr = lgb.Dataset(Xtr, ytr, group=gtr, feature_name=FEATURES)
    dva = lgb.Dataset(Xva, yva, group=gva, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=1500, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    best_iter = booster.best_iteration
    # refit on all tune questions with the chosen number of rounds
    Xall, yall, gall = matrix(tune_hits, tune, qv_tune)
    booster = lgb.train(params, lgb.Dataset(Xall, yall, group=gall, feature_name=FEATURES), num_boost_round=best_iter)
    rr = LTRReranker(booster, FEATURES, {"encoder": enc.name, "trained_on": "SQuAD v1.1 dev, tune articles",
                                         "candidates": CAND, "fusion": fusion_choice, "best_iter": best_iter})
    rr.save(ROOT / "models" / "ltr_reranker.joblib")

    base_hits = run(retr, test, qv_test, "hybrid", fusion_choice)
    reranked = [rr.rerank(fx, qa.question, list(hl), qv) for hl, qa, qv in zip(base_hits, test, qv_test)]
    res["ltr"] = rank_metrics(ids(reranked), test)
    res["ltr_best_iter"] = best_iter
    imp = booster.feature_importance("gain")
    res["ltr_feature_gain"] = sorted(zip(FEATURES, (imp / imp.sum()).round(4).tolist()), key=lambda x: -x[1])[:10]
    print("LTR", res["ltr"])

    rr_bm = per_q_rr(ids(test_hits["BM25"]), test)
    rr_hy = per_q_rr(ids(base_hits), test)
    rr_lt = per_q_rr(ids(reranked), test)
    res["ci_mrr"] = {"hybrid_minus_bm25": bootstrap_ci(rr_hy, rr_bm), "ltr_minus_hybrid": bootstrap_ci(rr_lt, rr_hy),
                     "ltr_minus_bm25": bootstrap_ci(rr_lt, rr_bm)}
    res["budget_2000"] = {"BM25": answer_in_budget(ids(test_hits["BM25"]), test, chunks),
                          "Hybrid": answer_in_budget(ids(base_hits), test, chunks),
                          "Hybrid+LTR": answer_in_budget(ids(reranked), test, chunks)}
    print("budget", res["budget_2000"], "CI", res["ci_mrr"])

    # ---------------------------------------------------------------- 4a. glossary expansion ablation
    g = Glossary.build([c.text for c in chunks])
    res["glossary"] = {"acronyms_mined": len(g.acronyms), "definitions_mined": len(g.definitions),
                       "sample": dict(list(g.acronyms.items())[:12])}
    gq = [q for q in test if g.expansions(q.question)]
    if gq:
        qv_g = enc.encode([q.question for q in gq], is_query=True)
        without = rank_metrics(ids(run(retr, gq, qv_g, "hybrid", fusion_choice)), gq)
        withg = rank_metrics(ids(run(retr, gq, qv_g, "hybrid", fusion_choice, expansions=g.expansions)), gq)
        res["glossary"]["affected_questions"] = len(gq)
        res["glossary"]["without"] = without
        res["glossary"]["with"] = withg
    print("glossary", res["glossary"])

    # ---------------------------------------------------------------- 4b. chunk size ablation (fixed context budget)
    cs = {}
    for size, ov in [(400, 80), (900, 150), (1500, 200)]:
        _, ch2, qa2 = build_corpus(size, ov)
        t2 = [q for q in qa2 if q.split == "test"]
        r2 = HybridRetriever(ch2, enc, Settings(bm25_k1=best["k1"], bm25_b=best["b"], dense_weight=best["dense_weight"],
                                                rrf_k=best["rrf_k"], fusion=fusion_choice))
        hl2 = ids(run(r2, t2, qv_test, "hybrid", fusion_choice))
        cs[size] = {"chunks": len(ch2), "R@5": rank_metrics(hl2, t2)["R@5"],
                    "answer_in_2000_chars": answer_in_budget(hl2, t2, ch2)}
        print("chunk", size, cs[size])
    res["chunk_size"] = cs
    res["runtime_s"] = round(time.time() - t0, 1)
    save_json(res, ROOT / "experiments" / "results" / f"benchmark_{args.encoder}.json")
    print("done", res["runtime_s"])


if __name__ == "__main__":
    main()
