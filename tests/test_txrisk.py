import numpy as np
import pandas as pd

from txrisk.data import load
from txrisk.experiment import run


def synth(tmp_path, n=1200, steps=49, seed=0):
    r = np.random.default_rng(seed)
    step = np.sort(r.integers(1, steps + 1, n))
    X = r.normal(size=(n, 165)).astype(np.float32)
    y = (X[:, 0] + 0.5 * X[:, 100] + r.normal(0, .5, n) > 1.6).astype(int)
    cls = np.where(r.random(n) < 0.5, "unknown", np.where(y == 1, "1", "2"))
    tx = np.arange(1000, 1000 + n)
    pd.DataFrame(np.c_[tx, step, X]).to_csv(tmp_path / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame({"txId": tx, "class": cls}).to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)
    e = [(tx[i], tx[j]) for i, j in r.integers(0, n, (2000, 2)) if step[i] == step[j] and i != j]
    pd.DataFrame(e, columns=["txId1", "txId2"]).to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)


def test_load_and_run(tmp_path):
    synth(tmp_path)
    d = load(str(tmp_path))
    assert d.X.shape[1] == 165 and set(np.unique(d.y)) <= {-1, 0, 1} and d.edges.shape[1] == 2
    res = run(d, str(tmp_path / "out"), seeds=(0,), gcn=False)
    m = res["models"]["random_forest (all)"]
    assert 0 <= m["f1"] <= 1 and 25 in m["review_queue"] and len(m["f1_by_step"]) == 15
    assert (tmp_path / "out" / "summary.md").exists()


def _elliptic(n=400, seed=1):
    from txrisk.data import Elliptic

    r = np.random.default_rng(seed)
    step = np.sort(r.integers(1, 50, n))
    X = r.normal(size=(n, 165)).astype(np.float32)
    y = (X[:, 0] > 1.0).astype(int)
    y[r.random(n) < 0.3] = -1
    return Elliptic(tx=np.arange(n), step=step, X=X, y=y, edges=np.zeros((0, 2), int))


def test_threshold_maximises_f1():
    from txrisk.experiment import _threshold

    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = _threshold(y, p)
    assert 0.3 <= t <= 0.8


def test_evaluate_scores_only_labelled_test_steps_and_queue_is_consistent():
    from txrisk.experiment import TRAIN_END, evaluate

    d = _elliptic()
    perfect = np.where(d.y == 1, 0.99, 0.01).astype(float)
    m = evaluate(d, perfect, 0.5)
    assert m["f1"] == 1.0 and m["pr_auc"] == 1.0
    assert set(m["f1_by_step"]) == set(range(TRAIN_END + 1, int(d.step.max()) + 1))
    for k, q in m["review_queue"].items():
        assert 0 <= q["precision"] <= 1 and 0 <= q["share_of_illicit_reviewed"] <= 1
    big = max(m["review_queue"])
    assert m["review_queue"][big]["share_of_illicit_reviewed"] >= m["review_queue"][min(m["review_queue"])][
        "share_of_illicit_reviewed"]


def test_test_labels_never_reach_training():
    """Scores for test steps must not change when test labels are scrambled."""
    from txrisk.experiment import TRAIN_END
    from txrisk.models import tabular

    d = _elliptic()
    tr = (d.step <= TRAIN_END) & (d.y >= 0)
    a = tabular("logistic").fit(d.X[tr], d.y[tr]).predict_proba(d.X)[:, 1]
    y2 = d.y.copy()
    test = d.step > TRAIN_END
    y2[test & (y2 >= 0)] = 1 - y2[test & (y2 >= 0)]
    b = tabular("logistic").fit(d.X[tr], y2[tr]).predict_proba(d.X)[:, 1]
    assert np.allclose(a, b)


def test_unknown_model():
    import pytest

    from txrisk.models import tabular

    with pytest.raises(ValueError):
        tabular("svm")
