"""The analyst's review queue: score new transactions, pick the top N per time step, and warn when the data has
moved away from what the model was trained on.

    python -m txrisk.queue --features elliptic_txs_features.csv --budget 25 --out queue.csv \\
        [--reference past_features.csv] [--model model.skops --config config.json]

Input is the Elliptic feature file format (no header: txId, time step, 165 features). The model is the released
gradient-boosting model (Hugging Face MHkhan50/elliptic-bitcoin-risk-ranker-gbm, downloaded once) with its
threshold. Why a budget: in the study, review capacity, not the model, limited what was caught.

Why the drift check: every model in the study collapsed after step 43, when a large dark market closed, and the
scores gave no sign of it. With --reference (features from a period the model handled well), the population
stability index (PSI) is computed for each feature; when many features have moved (PSI above 0.25), the queue is
marked "model may be blind here" so the analyst does not trust an empty-looking queue.

A flag is a reason to look, not evidence of wrongdoing. Nothing is blocked or reported by this tool.
"""

from __future__ import annotations

import argparse
import csv
import json
from typing import Dict, List

import numpy as np

HF = "MHkhan50/elliptic-bitcoin-risk-ranker-gbm"


def read_features(path):
    raw = np.loadtxt(path, delimiter=",", dtype=float)
    raw = np.atleast_2d(raw)
    return raw[:, 0].astype(np.int64), raw[:, 1].astype(int), raw[:, 2:]


def psi(ref: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """Population stability index of one feature, on deciles of the reference."""
    qs = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    edges = np.concatenate([[-np.inf], qs[1:-1], [np.inf]])
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(new, edges)[0] / len(new)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)
    return float(np.sum((b - a) * np.log(b / a)))


def drift(ref_X: np.ndarray, X: np.ndarray, limit: float = 0.25) -> Dict:
    vals = np.array([psi(ref_X[:, j], X[:, j]) for j in range(X.shape[1])])
    share = float((vals > limit).mean())
    return {
        "share_features_shifted": round(share, 3),
        "max_psi": round(float(vals.max()), 3),
        "warning": share >= 0.2,
    }


def build_queue(tx, step, score, thr: float, budget: int) -> List[Dict]:
    rows = []
    for s in np.unique(step):
        idx = np.where(step == s)[0]
        top = idx[np.argsort(-score[idx])][:budget]
        for r, i in enumerate(top, 1):
            rows.append(
                {
                    "txId": int(tx[i]),
                    "time_step": int(s),
                    "rank_in_step": r,
                    "score": round(float(score[i]), 4),
                    "above_threshold": bool(score[i] >= thr),
                }
            )
    return rows


def load_model(model: str = None, config: str = None):
    import skops.io as sio

    if not model:
        from huggingface_hub import hf_hub_download

        model, config = (
            hf_hub_download(HF, "model.skops"),
            hf_hub_download(HF, "config.json"),
        )
    clf = sio.load(model, trusted=sio.get_untrusted_types(file=model))
    return clf, json.load(open(config))["threshold"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="txrisk.queue")
    ap.add_argument("--features", required=True)
    ap.add_argument("--budget", type=int, default=25, help="reviews per time step")
    ap.add_argument(
        "--reference",
        help="features from a period the model handled well, for the drift check",
    )
    ap.add_argument("--model")
    ap.add_argument("--config")
    ap.add_argument("--out", default="queue.csv")
    a = ap.parse_args(argv)
    tx, step, X = read_features(a.features)
    clf, thr = load_model(a.model, a.config)
    score = clf.predict_proba(X)[:, 1]
    rows = build_queue(tx, step, score, thr, a.budget)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        f"{len(rows)} transactions to review ({a.budget} per step, {len(np.unique(step))} step(s)) -> {a.out}"
    )
    print(
        f"{int((score >= thr).sum())} of {len(score)} are above the model's threshold ({thr:.3f})."
    )
    if a.reference:
        _, _, R = read_features(a.reference)
        d = drift(R, X)
        print(
            f"Drift: {d['share_features_shifted']:.0%} of features shifted (PSI > 0.25), max PSI {d['max_psi']}."
        )
        if d["warning"]:
            print(
                "WARNING: the data has moved a lot since the reference period. The model may be blind here "
                "(as after step 43 in the study); review a random sample too, not only the top of the queue."
            )
    else:
        print("No --reference given: drift was not checked.")
    print("A flag is a reason to look, not evidence of wrongdoing.")
    return rows


if __name__ == "__main__":
    main()
