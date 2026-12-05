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
