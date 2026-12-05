"""Temporal evaluation: train on time steps 1-34, test on 35-49 (the split of Weber et al. 2019).

Reported: illicit-class precision, recall and F1 at a threshold chosen on the last training steps (30-34), PR-AUC,
F1 per test time step, and a review queue: if analysts can review k transactions per time step, what share of the
queue is illicit, and what share of illicit transactions is reviewed?
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from .data import LOCAL, Elliptic
from .models import gcn_scores, tabular

TRAIN_END, VAL_START = 34, 30
BUDGETS = (10, 25, 50)


def _threshold(y, p) -> float:
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid])])


def evaluate(d: Elliptic, scores: np.ndarray, thr: float) -> Dict:
    test = (d.step > TRAIN_END) & (d.y >= 0)
    y, p = d.y[test], scores[test]
    pred = p >= thr
    out = {"threshold": thr, "precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
           "pr_auc": average_precision_score(y, p),
           "f1_by_step": {int(s): float(f1_score(d.y[(d.step == s) & (d.y >= 0)],
                                                   scores[(d.step == s) & (d.y >= 0)] >= thr, zero_division=0))
                          for s in range(TRAIN_END + 1, int(d.step.max()) + 1)}}
    queue = {}
    for k in BUDGETS:
        hit = tot = found = 0
        for s in range(TRAIN_END + 1, int(d.step.max()) + 1):
            m = (d.step == s) & (d.y >= 0)          # labelled transactions only, so hits can be counted
            order = np.argsort(-scores[m])[:k]
            hit += int(d.y[m][order].sum()); tot += len(order); found += int(d.y[m].sum())
        queue[k] = {"precision": hit / max(tot, 1), "share_of_illicit_reviewed": hit / max(found, 1)}
    out["review_queue"] = queue
    return out


def run(d: Elliptic, out: str, seeds=(0, 1, 2), gcn: bool = True) -> Dict:
    o = Path(out); o.mkdir(parents=True, exist_ok=True)
    tr = (d.step <= TRAIN_END) & (d.y >= 0)
    fit = tr & (d.step < VAL_START)
    val = tr & (d.step >= VAL_START)
    res: Dict[str, Dict] = {}
    configs = [(m, f) for m in ("logistic", "random_forest", "gradient_boosting") for f in ("local", "all")]
    for model, feats in configs:
        cols = LOCAL if feats == "local" else slice(None)
        runs = []
        for seed in seeds:
            clf = tabular(model, seed).fit(d.X[fit][:, cols], d.y[fit])
            thr = _threshold(d.y[val], clf.predict_proba(d.X[val][:, cols])[:, 1])
            clf = tabular(model, seed).fit(d.X[tr][:, cols], d.y[tr])          # refit on all training steps
            runs.append(evaluate(d, clf.predict_proba(d.X[:, cols])[:, 1], thr))
            if model == "logistic":
                break                                                         # deterministic
        res[f"{model} ({feats})"] = _mean(runs)
    if gcn:
        for feats in ("local", "all"):
            cols = LOCAL if feats == "local" else slice(None)
            runs = []
            for seed in seeds:
                sc_fit = gcn_scores(d.X[:, cols], d.edges, d.y, fit, seed)
                thr = _threshold(d.y[val], sc_fit[val])
                runs.append(evaluate(d, gcn_scores(d.X[:, cols], d.edges, d.y, tr, seed), thr))
            res[f"gcn ({feats})"] = _mean(runs)
    info = {"n_tx": int(len(d.tx)), "n_edges": int(len(d.edges)), "labelled_illicit": int((d.y == 1).sum()),
            "labelled_licit": int((d.y == 0).sum()), "test_steps": [TRAIN_END + 1, int(d.step.max())]}
    full = {"data": info, "models": res}
    (o / "summary.json").write_text(json.dumps(full, indent=1))
    (o / "summary.md").write_text(markdown(full))
    return full


def _mean(runs: List[Dict]) -> Dict:
    keys = ("precision", "recall", "f1", "pr_auc", "threshold")
    m = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    m["f1_sd"] = float(np.std([r["f1"] for r in runs]))
    m["seeds"] = len(runs)
    m["f1_by_step"] = {s: float(np.mean([r["f1_by_step"][s] for r in runs])) for s in runs[0]["f1_by_step"]}
    m["review_queue"] = {k: {q: float(np.mean([r["review_queue"][k][q] for r in runs])) for q in runs[0]["review_queue"][k]}
                         for k in runs[0]["review_queue"]}
    return m


def markdown(full: Dict) -> str:
    d = full["data"]
    L = [f"Elliptic: {d['n_tx']:,} transactions, {d['n_edges']:,} edges, {d['labelled_illicit']:,} illicit and "
         f"{d['labelled_licit']:,} licit labels; test time steps {d['test_steps'][0]}-{d['test_steps'][1]}.", "",
         "| Model (features) | illicit precision | recall | F1 (± SD over seeds) | PR-AUC | review 25/step: precision | share of illicit reviewed |",
         "|---|---|---|---|---|---|---|"]
    for k, v in full["models"].items():
        q = v["review_queue"][25]
        L.append(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} ± {v['f1_sd']:.3f} | {v['pr_auc']:.3f} | "
                 f"{q['precision']:.3f} | {q['share_of_illicit_reviewed']:.3f} |")
    L += ["", "Illicit F1 per test time step:", "", "| Model | " + " | ".join(str(s) for s in next(iter(full["models"].values()))["f1_by_step"]) + " |",
          "|---|" + "---|" * len(next(iter(full["models"].values()))["f1_by_step"])]
    for k, v in full["models"].items():
        L.append(f"| {k} | " + " | ".join(f"{x:.2f}" for x in v["f1_by_step"].values()) + " |")
    return "\n".join(L) + "\n"
