from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def tabular(name: str, seed: int = 0):
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, max_features=50, n_jobs=-1, random_state=seed)
    if name == "gradient_boosting":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    raise ValueError(name)


def gcn_scores(X, edges, y, train_mask, seed: int = 0, epochs: int = 300, hidden: int = 100, device: str = None):
    """Two-layer graph convolutional network (Kipf and Welling 2017) on the whole transaction graph; trained on the
    labelled training nodes with the illicit class weighted 0.7 (as in Weber et al. 2019). Returns P(illicit)."""
    import torch
    torch.manual_seed(seed)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = X.shape[0]
    src = np.r_[edges[:, 0], edges[:, 1], np.arange(n)]
    dst = np.r_[edges[:, 1], edges[:, 0], np.arange(n)]
    deg = np.bincount(src, minlength=n).astype(np.float32)
    w = 1.0 / np.sqrt(deg[src] * deg[dst])
    A = torch.sparse_coo_tensor(torch.tensor(np.vstack([src, dst])), torch.tensor(w, dtype=torch.float32), (n, n)).coalesce().to(dev)
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32, device=dev)
    W1 = torch.nn.Linear(X.shape[1], hidden).to(dev)
    W2 = torch.nn.Linear(hidden, 2).to(dev)
    opt = torch.optim.Adam(list(W1.parameters()) + list(W2.parameters()), lr=1e-3)
    idx = torch.tensor(np.where(train_mask & (y >= 0))[0], device=dev)
    yt = torch.tensor(y.clip(0), device=dev)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor([0.3, 0.7], device=dev))
    for _ in range(epochs):
        opt.zero_grad()
        h = torch.relu(torch.sparse.mm(A, W1(Xt)))
        out = torch.sparse.mm(A, W2(h))
        loss = lossf(out[idx], yt[idx])
        loss.backward(); opt.step()
    with torch.no_grad():
        h = torch.relu(torch.sparse.mm(A, W1(Xt)))
        return torch.softmax(torch.sparse.mm(A, W2(h)), 1)[:, 1].cpu().numpy()
