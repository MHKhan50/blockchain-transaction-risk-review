#!/bin/bash
# Overnight CPU job: tune three graph networks on the Elliptic temporal split (about 4-7 hours). Resumable.
# Needs the data from scripts/upload_hf_model.sh (data/elliptic). Pushes results/graph_sweep when done.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q torch scikit-learn pandas
PYTHONPATH=src python3 -m txrisk.graph_sweep --data data/elliptic --threads 6
git add results/graph_sweep && git commit -qm "Results: tuned graph networks (GCN, GCN with skip, GraphSAGE)" && (git push -q || (git pull --rebase -q && git push -q)) && echo done
