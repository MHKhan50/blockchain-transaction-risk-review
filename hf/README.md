---
license: other
license_name: research-non-commercial
tags: [tabular-classification, anti-money-laundering, bitcoin, elliptic, distribution-shift, human-in-the-loop]
pipeline_tag: tabular-classification
---
# Elliptic Bitcoin Transaction Risk Ranker (gradient boosting)

A gradient-boosting model that ranks Bitcoin transactions from the Elliptic dataset for **human review**. It is the
best setting of the study *Blockchain Transaction Risk Review*: illicit-class F1 **0.80** on test time steps 35-49
(3-seed mean; this seed's numbers are in `config.json`), against 0.51 for a plain graph convolutional network.

**Code, full results and the review-queue analysis:** https://github.com/MHKhan50/blockchain-transaction-risk-review

## Read this first
- **A flag is not evidence of wrongdoing.** The model ranks transactions for an analyst to look at; it must not be used
  to block, freeze or report anyone on its own.
- **It stops working when the market changes.** From time step 43, after a large dark market closed, F1 falls to
  about zero for every model tested and does not recover. Expect the same on any new pattern of activity.
- It only works on the anonymised Elliptic features. It is not a general Bitcoin or crypto risk model.

## Files
- `model.skops`: scikit-learn `HistGradientBoostingClassifier`, saved with skops (no pickle).
- `config.json`: the decision threshold (chosen on training steps 30-34), test precision, recall, F1, PR-AUC, F1 per
  time step and the review-queue numbers.

## Use
```python
import json, os, skops.io as sio
from huggingface_hub import snapshot_download
d = snapshot_download("MHkhan50/elliptic-bitcoin-risk-ranker-gbm")
f = os.path.join(d, "model.skops")
clf = sio.load(f, trusted=sio.get_untrusted_types(file=f))
thr = json.load(open(os.path.join(d, "config.json")))["threshold"]
scores = clf.predict_proba(X)[:, 1]   # X: the 165 Elliptic features (time step column dropped)
review_first = scores.argsort()[::-1]
```

## Training
Temporal split as in Weber et al. (2019): fit on steps 1-29, choose the threshold on 30-34, refit on 1-34; test on
35-49. Labelled transactions only (4,545 illicit, 42,019 licit). The Elliptic data is not included; get it from
Kaggle (`ellipticco/elliptic-data-set`, CC BY-NC-ND 4.0).

## Licence
The Elliptic data is licensed **CC BY-NC-ND 4.0** (non-commercial, no derivatives). These weights were learned from
it, so they are shared **for non-commercial research only**, with attribution to Elliptic and Weber et al. (2019);
they must not be used commercially. If the data owner considers trained weights a derivative, the weights will be
withdrawn. The code in the GitHub repository is MIT.

## References
- Weber, M. et al. (2019). Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for
  financial forensics. KDD Workshop on Anomaly Detection in Finance.
