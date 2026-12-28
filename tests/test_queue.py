import numpy as np

from txrisk.queue import build_queue, drift, main, psi


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(2, 1, 5000)) > 1.0


def test_drift_warning_needs_many_features():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(3000, 10))
    one = ref.copy()
    one[:, 0] += 3
    assert not drift(ref, one)["warning"]
    many = ref + np.r_[[3] * 5, [0] * 5]
    d = drift(ref, many)
    assert d["warning"] and d["share_features_shifted"] == 0.5


def test_queue_takes_top_n_per_step():
    tx = np.arange(6)
    step = np.array([1, 1, 1, 2, 2, 2])
    score = np.array([0.1, 0.9, 0.5, 0.3, 0.2, 0.8])
    q = build_queue(tx, step, score, thr=0.6, budget=2)
    assert [(r["txId"], r["rank_in_step"]) for r in q] == [
        (1, 1),
        (2, 2),
        (5, 1),
        (3, 2),
    ]
    assert [r["above_threshold"] for r in q] == [True, False, True, False]


class Fake:
    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X[:, 0]))
        return np.c_[1 - p, p]


def test_cli_with_reference(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(2)

    def write(p, shift):
        X = rng.normal(size=(200, 165)) + shift
        np.savetxt(p, np.c_[np.arange(200), np.repeat([44, 45], 100), X], delimiter=",")

    write(tmp_path / "new.csv", 2.0)
    write(tmp_path / "ref.csv", 0.0)
    import txrisk.queue as q

    monkeypatch.setattr(q, "load_model", lambda m, c: (Fake(), 0.5))
    rows = main(
        [
            "--features",
            str(tmp_path / "new.csv"),
            "--reference",
            str(tmp_path / "ref.csv"),
            "--budget",
            "10",
            "--out",
            str(tmp_path / "q.csv"),
        ]
    )
    out = capsys.readouterr().out
    assert len(rows) == 20 and "WARNING" in out and "not evidence of wrongdoing" in out
