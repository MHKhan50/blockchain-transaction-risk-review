from __future__ import annotations

import argparse

from .data import load
from .experiment import run


def main(argv=None):
    ap = argparse.ArgumentParser(description="Elliptic transaction risk review benchmark")
    ap.add_argument("--data", required=True, help="folder containing the three elliptic_txs_*.csv files")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--no-gcn", action="store_true")
    a = ap.parse_args(argv)
    d = load(a.data)
    run(d, a.out, tuple(range(a.seeds)), gcn=not a.no_gcn)
    print(open(f"{a.out}/summary.md").read())


if __name__ == "__main__":
    main()
