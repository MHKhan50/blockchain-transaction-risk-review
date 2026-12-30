# Blockchain Transaction Risk Review

[![CI](https://github.com/MHKhan50/blockchain-transaction-risk-review/actions/workflows/ci.yml/badge.svg)](https://github.com/MHKhan50/blockchain-transaction-risk-review/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25128639.svg)](https://doi.org/10.5281/zenodo.25128639)

**Which Bitcoin transactions should a human analyst look at first, and how well do flagging models hold up as the
market changes over time?**

Version `0.1.0` · Python 3.9+ · numpy, pandas, scikit-learn (PyTorch for the GCN) · Kaggle (CPU is enough)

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
Kaggle CPU run of 6 December 2026, test steps 35–49, 3 seeds; full tables in `results/kaggle-2026-12-06/report.md`.

| Model (features) | Illicit F1 (± SD over seeds) | Precision | Recall | PR-AUC | Review queue, 25 per step: share illicit / share of all illicit reviewed |
|---|---|---|---|---|---|
| **Gradient boosting (all)** | **0.800 ± 0.006** | 0.894 | 0.725 | **0.805** | **0.56 / 0.19** |
| Random forest (local) | 0.764 ± 0.001 | 0.844 | 0.698 | 0.772 | 0.55 / 0.19 |
| Gradient boosting (local) | 0.754 ± 0.009 | 0.803 | 0.712 | 0.788 | 0.55 / 0.19 |
| Random forest (all) | 0.738 ± 0.056 | 0.757 | 0.732 | 0.785 | 0.54 / 0.19 |
| GCN (local) | 0.510 ± 0.004 | 0.515 | 0.504 | 0.507 | 0.39 / 0.14 |
| Logistic (local) | 0.484 | 0.390 | 0.640 | 0.253 | 0.14 / 0.05 |
| GCN (all) | 0.469 ± 0.006 | 0.528 | 0.423 | 0.468 | 0.37 / 0.13 |
| Logistic (all) | 0.434 | 0.376 | 0.512 | 0.291 | 0.24 / 0.08 |

![Illicit F1 and PR-AUC by model](figures/results_f1.png)

Illicit F1 per test step, gradient boosting (all): 0.97, 0.89, 0.78, 0.93, 0.94, 0.77, 0.95, 0.86 for steps 35–42,
then **0.00, 0.05, 0.00, 0.18, 0.00, 0.00, 0.03** for steps 43–49.

**What the numbers say**
1. **Tree ensembles beat every graph network, even tuned** (F1 0.80 against at most 0.68; see *Tuned graph networks*
   below), as Weber et al. found. GraphSAGE, which keeps a node's own features separate from its neighbours', is the
   best graph model; plain GCN stays near 0.5 however it is tuned.
2. **Every model collapses at step 43 and does not recover.** After the dark-market closure, F1 drops to about zero for
   all eight settings. A model trained on the past cannot flag a new pattern of illicit activity; the headline F1 hides
   this, because most of it comes from the first eight test steps.
3. **Review capacity, not the model, limits what gets caught.** With 25 reviews per time step, more than half of the
   reviewed transactions are illicit, but only about a fifth of all illicit transactions are ever reviewed. Better
   ranking helps little once the queue is full; the trade-off is analyst time.
4. **The aggregated neighbourhood features help boosting but not the forest** (0.800 against 0.754 for boosting;
   0.738 ± 0.056 against 0.764 for the forest, which also becomes unstable across seeds).

## Use it: the analyst's review queue

```bash
pip install -e ".[queue]"
python -m txrisk.queue --features new_period.csv --budget 25 --out queue.csv --reference good_period.csv
```

Scores new transactions (Elliptic feature format) with the released gradient-boosting model and its threshold
(Hugging Face `MHkhan50/elliptic-bitcoin-risk-ranker-gbm`), and writes the top `--budget` per time step: finding 3
says review capacity, not the model, limits what gets caught, so the queue is sized to the team.

Finding 2 says every model went blind after step 43 and the scores gave no sign of it. So, given `--reference`
features from a period the model handled well, the tool computes the population stability index of every feature
and, when 20% or more of the features have shifted (PSI above 0.25), warns that the model may be blind and that a
random sample should be reviewed too. The drift check needs no labels.

Limits: it reads only the Elliptic feature layout (anonymised features), so it is a research and training tool
for analysts, not a scorer for raw blockchain data; the PSI limits are common rules of thumb, not tuned here.

## Run
```bash
python3 -m pytest -q
PYTHONPATH=src python3 -m txrisk.cli --data path/to/elliptic_bitcoin_dataset --out results --seeds 3
```

## Tuned graph networks (v0.2)
The main run used one untuned GCN. `python -m txrisk.graph_sweep` tunes three graph networks on the same temporal
split: GCN, GCN with a skip connection of the node's own features, and GraphSAGE with mean aggregation (Hamilton et
al., 2017). Every setting is chosen on validation steps 30-34, then the best one is refitted on steps 1-34 with three
seeds and tested once on 35-49. GCN used the full grid (hidden 64/256, learning rate 0.001/0.01, 300/1000 epochs,
dropout 0/0.3). The other two used the region where GCN did best (learning rate 0.01, 1000 epochs, dropout 0.3).
Results are in `results/graph_sweep/`.

| Model (features) | Validation F1 (steps 30-34) | Test F1 (steps 35-49) |
|---|---|---|
| GCN, tuned (local) | 0.81 | 0.476 |
| GCN, tuned (all) | 0.84 | 0.510 |
| GCN with skip (local) | 0.75 | 0.537 ± 0.016 |
| GCN with skip (all) | 0.87 | 0.602 ± 0.031 |
| **GraphSAGE (local)** | 0.91 | **0.684 ± 0.007** |
| GraphSAGE (all) | 0.92 | 0.667 ± 0.040 |
| Gradient boosting (all), main run | | **0.800 ± 0.006** |

- **Tuning a plain GCN does not help.** It scores 0.84 on validation but 0.51 on test. GCN averages a node's features
  with its neighbours' and loses the node's own evidence.
- **Keeping the node's own features helps.** The skip connection adds 0.06-0.09, and GraphSAGE adds 0.17. Its 0.68 is
  above the 0.63 that Weber et al. report for their GCN.
- **Every graph model still falls well short of gradient boosting**, and every one drops sharply from validation to
  test. The temporal shift around step 43 hurts all of them.

## Limitations

- One dataset and one temporal split (train 1–34, test 35–49), as in Weber et al. Results after the dark-market
  closure at step 43 show that no model here generalises to a new pattern of illicit activity.
- The 166 features are anonymised, so the error analysis cannot say *why* a transaction looks illicit. That limits
  what an analyst can do with a flag.
- Labels cover about 23% of transactions (4,545 illicit, 42,019 licit). The review-queue numbers count only labelled
  transactions, so they say nothing about the unknown majority.
- The graph sweep tunes three architectures on one validation window. Newer temporal graph models are not compared.

## References
- Weber, M. et al. (2019). Anti-money laundering in Bitcoin: experimenting with graph convolutional networks for
  financial forensics. KDD Workshop on Anomaly Detection in Finance.
- Kipf, T. N. and Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR.
- Hamilton, W. L., Ying, R. and Leskovec, J. (2017). Inductive representation learning on large graphs. NeurIPS.

## Datasets, models and demos

- Model (Hugging Face): <https://huggingface.co/MHkhan50/elliptic-bitcoin-risk-ranker-gbm>

## Licence and citation
Code: MIT. See `CITATION.cff`. The Elliptic data is CC BY-NC-ND 4.0 (see the Kaggle page) and is not redistributed; the trained model on Hugging Face is for non-commercial research only.

## Authors

**Muzammal Hussain**

Software engineer, data scientist and AI researcher based in Glasgow, United Kingdom (ORCID: [0009-0001-2570-5686](https://orcid.org/0009-0001-2570-5686)).
