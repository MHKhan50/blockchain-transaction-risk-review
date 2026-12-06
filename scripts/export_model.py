"""Train the best setting (gradient boosting, all 165 features, seed 0) with the repository's protocol, check it
against the reported test numbers, and save it with skops (no pickle) plus its threshold for Hugging Face."""
import json
import sys
from pathlib import Path

import numpy as np
import skops.io as sio

from txrisk.data import load
from txrisk.experiment import TRAIN_END, VAL_START, _threshold, evaluate
from txrisk.models import tabular

data_dir, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
d = load(data_dir)
tr = (d.step <= TRAIN_END) & (d.y >= 0); fit = tr & (d.step < VAL_START); val = tr & (d.step >= VAL_START)
clf = tabular("gradient_boosting", 0).fit(d.X[fit], d.y[fit])
thr = _threshold(d.y[val], clf.predict_proba(d.X[val])[:, 1])
clf = tabular("gradient_boosting", 0).fit(d.X[tr], d.y[tr])
r = evaluate(d, clf.predict_proba(d.X)[:, 1], thr)
sio.dump(clf, out / "model.skops")
info = {"model": "HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)",
        "features": "the 165 Elliptic features after dropping the time step, in the dataset's column order",
        "trained_on_steps": [1, TRAIN_END], "threshold": thr,
        "test_steps_35_49": {k: float(r[k]) for k in ("precision", "recall", "f1", "pr_auc")},
        "f1_by_step": r["f1_by_step"], "review_queue": r["review_queue"]}
(out / "config.json").write_text(json.dumps(info, indent=1, default=float))
print(json.dumps(info["test_steps_35_49"]), "threshold", thr)
