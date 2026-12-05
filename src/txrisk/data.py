"""Elliptic Bitcoin dataset (Weber et al., KDD Workshop on Anomaly Detection in Finance, 2019).

203,769 transactions in 49 time steps (about two weeks apart), 234,355 payment-flow edges, 166 anonymised
features (time step, 93 local features, 72 aggregated neighbourhood features); 4,545 labelled illicit,
42,019 licit, the rest unknown. Available on Kaggle (ellipticco/elliptic-data-set); not redistributed here.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Elliptic:
    tx: np.ndarray        # transaction ids
    step: np.ndarray      # time step 1..49
    X: np.ndarray         # features (n, 165) without the time step
    y: np.ndarray         # 1 illicit, 0 licit, -1 unknown
    edges: np.ndarray     # (m, 2) row indices


def _find(root: str, name: str) -> str:
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return hits[0]


def load(root: str) -> Elliptic:
    feats = pd.read_csv(_find(root, "elliptic_txs_features.csv"), header=None)
    classes = pd.read_csv(_find(root, "elliptic_txs_classes.csv"))
    edges = pd.read_csv(_find(root, "elliptic_txs_edgelist.csv"))
    tx = feats[0].to_numpy()
    pos = pd.Series(np.arange(len(tx)), index=tx)
    lab = classes.set_index("txId")["class"].astype(str).reindex(tx)
    y = np.where(lab == "1", 1, np.where(lab == "2", 0, -1))
    e = np.c_[pos.reindex(edges.iloc[:, 0]).to_numpy(), pos.reindex(edges.iloc[:, 1]).to_numpy()]
    e = e[~np.isnan(e).any(axis=1)].astype(np.int64)
    return Elliptic(tx, feats[1].to_numpy().astype(int), feats.iloc[:, 2:].to_numpy(np.float32), y, e)


LOCAL = slice(0, 93)        # the 93 local features (after dropping time step); the rest are neighbourhood aggregates
