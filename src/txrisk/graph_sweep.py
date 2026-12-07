"""A fair chance for graph models. The main run used one untuned GCN (F1 0.51, below the 0.63 that Weber et al.
report). This sweep tunes three graph networks on the same temporal split, choosing every setting on the validation
steps (fit on 1-29, validate on 30-34) and only then testing on 35-49:

  gcn       two-layer GCN (Kipf and Welling, 2017), as in the main run
  gcn_skip  the same, with the node's own features concatenated before the output layer (keeps local evidence that
            neighbourhood averaging blurs)
  sage      two-layer GraphSAGE with mean aggregation (Hamilton et al., 2017): separate weights for self and neighbours

Grid per model and feature set: hidden 64/256, learning rate 0.001/0.01, epochs 300/1000, dropout 0/0.3 (16 settings).
The best setting is refitted on steps 1-34 with three seeds. CPU, several hours; resumable (results/graph_sweep/)."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from .data import LOCAL, load
from .experiment import TRAIN_END, VAL_START, _mean, _threshold, evaluate

GRID = list(itertools.product((64, 256), (1e-3, 1e-2), (300, 1000), (0.0, 0.3)))


def _adj(edges, n, norm):
    import torch
    if norm == "sym":
        src = np.r_[edges[:, 0], edges[:, 1], np.arange(n)]; dst = np.r_[edges[:, 1], edges[:, 0], np.arange(n)]
        deg = np.bincount(src, minlength=n).astype(np.float32); w = 1.0 / np.sqrt(deg[src] * deg[dst])
    else:                                                       # mean over neighbours, no self loop
        src = np.r_[edges[:, 0], edges[:, 1]]; dst = np.r_[edges[:, 1], edges[:, 0]]
        deg = np.bincount(src, minlength=n).astype(np.float32); w = 1.0 / np.maximum(deg[src], 1)
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([src, dst])), torch.tensor(w, dtype=torch.float32), (n, n)).coalesce()


def scores(arch, X, edges, y, train_mask, hidden, lr, epochs, dropout, seed=0, cache={}):
    import torch
    torch.manual_seed(seed)
    n = X.shape[0]
    key = ("sym" if arch != "sage" else "mean", len(edges), n)
    if key not in cache:
        cache.clear(); cache[key] = _adj(edges, n, key[0])
    A = cache[key]
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    d = X.shape[1]; L = torch.nn.Linear
    if arch == "sage":
        layers = torch.nn.ModuleList([L(d, hidden), L(d, hidden), L(hidden, 2), L(hidden, 2)])
    elif arch == "gcn_skip":
        layers = torch.nn.ModuleList([L(d, hidden), L(hidden + d, 2)])
    else:
        layers = torch.nn.ModuleList([L(d, hidden), L(hidden, 2)])
    drop = torch.nn.Dropout(dropout)
    opt = torch.optim.Adam(layers.parameters(), lr=lr, weight_decay=5e-4)
    idx = torch.tensor(np.where(train_mask & (y >= 0))[0]); yt = torch.tensor(y.clip(0))
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.3, 0.7]))

    def forward():
        x = drop(Xt)
        if arch == "sage":
            h = torch.relu(layers[0](x) + torch.sparse.mm(A, layers[1](x)))
            h = drop(h)
            return layers[2](h) + torch.sparse.mm(A, layers[3](h))
        h = drop(torch.relu(torch.sparse.mm(A, layers[0](x))))
        if arch == "gcn_skip":
            return layers[1](torch.cat([torch.sparse.mm(A, h), Xt], 1))
        return torch.sparse.mm(A, layers[1](h))

    for _ in range(epochs):
        layers.train(); drop.train(); opt.zero_grad()
        loss = lossf(forward()[idx], yt[idx]); loss.backward(); opt.step()
    layers.eval(); drop.eval()
    with torch.no_grad():
        return torch.softmax(forward(), 1)[:, 1].numpy()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/elliptic")
    ap.add_argument("--out", default="results/graph_sweep"); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--archs", default="gcn,gcn_skip,sage", help="comma-separated subset of gcn, gcn_skip, sage")
    ap.add_argument("--small-grid", action="store_true",
                    help="only hidden 64/256 with lr 0.01, 1000 epochs, dropout 0.3 (the best region for GCN)")
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    d = load(a.data); o = Path(a.out); o.mkdir(parents=True, exist_ok=True)
    tr = (d.step <= TRAIN_END) & (d.y >= 0); fit = tr & (d.step < VAL_START); val = tr & (d.step >= VAL_START)
    log = o / "validation.jsonl"
    done = {(r["arch"], r["features"], tuple(r["setting"])) for r in map(json.loads, log.open())} if log.exists() else set()
    final = json.loads((o / "summary.json").read_text()) if (o / "summary.json").exists() else {}
    grid = [g for g in GRID if g[1:] == (1e-2, 1000, 0.3)] if a.small_grid else GRID
    for arch, feats in itertools.product(a.archs.split(","), ("local", "all")):
        if f"{arch} ({feats})" in final:
            continue
        X = d.X[:, LOCAL] if feats == "local" else d.X
        for g in grid:
            if (arch, feats, tuple(g)) in done:
                continue
            s = scores(arch, X, d.edges, d.y, fit, *g)
            thr = _threshold(d.y[val], s[val])
            f1 = f1_score(d.y[val], s[val] >= thr, zero_division=0)
            with log.open("a") as f:
                f.write(json.dumps({"arch": arch, "features": feats, "setting": list(g), "val_f1": float(f1), "thr": thr}) + "\n")
            print(f"{arch} {feats} {g}: validation F1 {f1:.3f}", flush=True)
        rows = [r for r in map(json.loads, log.open()) if r["arch"] == arch and r["features"] == feats
                and tuple(r["setting"]) in set(map(tuple, grid))]
        best = max(rows, key=lambda r: r["val_f1"])
        runs = []
        for seed in (0, 1, 2):
            s_fit = scores(arch, X, d.edges, d.y, fit, *best["setting"], seed=seed)
            thr = _threshold(d.y[val], s_fit[val])
            runs.append(evaluate(d, scores(arch, X, d.edges, d.y, tr, *best["setting"], seed=seed), thr))
        final[f"{arch} ({feats})"] = {"setting": dict(zip(("hidden", "lr", "epochs", "dropout"), best["setting"])),
                                      "val_f1": best["val_f1"], **_mean(runs)}
        print(f"== {arch} ({feats}) test F1 {final[f'{arch} ({feats})']['f1']:.3f}", flush=True)
        (o / "summary.json").write_text(json.dumps(final, indent=1, default=float))
    L = ["| Model (features) | Chosen setting | Validation F1 | Test F1 | PR-AUC |", "|---|---|---|---|---|"]
    for k, v in final.items():
        st = v["setting"]
        L.append(f"| {k} | hidden {st['hidden']}, lr {st['lr']}, {st['epochs']} epochs, dropout {st['dropout']} | "
                 f"{v['val_f1']:.3f} | {v['f1']:.3f} ± {v['f1_sd']:.3f} | {v['pr_auc']:.3f} |")
    (o / "summary.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
