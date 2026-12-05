# Blockchain Transaction Risk Review

**Which Bitcoin transactions should a human analyst look at first, and how well do flagging models hold up as the
market changes over time?**

Version `0.1.0` · Python 3.9+ · numpy, pandas, scikit-learn (PyTorch for the GCN) · Kaggle GPU

A flag from a model is not proof of wrongdoing. This project ranks transactions for **human review**. It never
blocks, freezes or reports anything by itself.

## Data
The **Elliptic dataset** (Weber et al., 2019; Kaggle `ellipticco/elliptic-data-set`) has:
- 203,769 Bitcoin transactions in 49 time steps, roughly two weeks apart;
- 234,355 payment edges;
- 166 anonymised features: time step, 93 local features and 72 aggregated neighbourhood features;
- labels: 4,545 illicit, 42,019 licit, the rest unknown.

The data is read from Kaggle and is not redistributed here.

## Design
- **Temporal split, as in Weber et al.:** train on steps 1–34, test on 35–49. The decision threshold is chosen on
  steps 30–34 and the model is then refitted on 1–34. Nothing from the test period is used.
- **Models:** logistic regression (class-balanced), random forest, gradient boosting, and a two-layer **GCN**
  (Kipf and Welling, 2017) on the whole transaction graph. Each model is trained on local features only and on all
  features. Random forest, boosting and the GCN use 3 seeds.
- **Measures:** illicit-class precision, recall, F1 and PR-AUC, and F1 per test time step. Step 43 is when a large
  dark market closed, which Weber et al. found no model survives. There is also a **review queue**: with 10, 25 or 50
  reviews per time step, what share of the queue is illicit, and what share of all illicit transactions gets
  reviewed?

## Results
To be filled after the Kaggle run (`notebooks/kaggle_elliptic_risk_review.ipynb`, notebook name **Bitcoin
Transaction Risk Review (GPU)**).

## Run
```bash
python3 -m pytest -q
PYTHONPATH=src python3 -m txrisk.cli --data path/to/elliptic_bitcoin_dataset --out results --seeds 3
```

## References
- Weber, M. et al. (2019). Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for
  financial forensics. KDD Workshop on Anomaly Detection in Finance.
- Kipf, T. N. and Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR.

## Licence and citation
Code: MIT. See `CITATION.cff`. The Elliptic data keeps its own terms (see the Kaggle page).
