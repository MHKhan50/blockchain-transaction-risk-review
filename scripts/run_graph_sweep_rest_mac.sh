#!/bin/bash
# Finish the graph sweep quickly: GraphSAGE and GCN-with-skip on the small grid (the region where GCN did best),
# about 2-3 hours on CPU. Keeps the finished GCN results; pushes results/graph_sweep.
set -e
cd "$(dirname "$0")/.."
PYTHONPATH=src python3 -m txrisk.graph_sweep --data data/elliptic --threads 8 --archs sage,gcn_skip --small-grid
git add results/graph_sweep && git commit -qm "Results: tuned graph networks (GCN full grid; GraphSAGE and GCN with skip on the small grid)" && (git push -q || (git pull --rebase -q && git push -q)) && echo done
