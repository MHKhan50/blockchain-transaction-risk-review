#!/bin/bash
# Download Elliptic from Kaggle (needs ~/.kaggle/kaggle.json), train the best model, upload to Hugging Face
# (needs `hf auth login`). Tokens stay with their CLIs, never in this repo. About 5-10 minutes on CPU.
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q kaggle skops huggingface_hub scikit-learn pandas
[ -f data/elliptic/elliptic_bitcoin_dataset/elliptic_txs_features.csv ] || [ -n "$(find data/elliptic -name elliptic_txs_features.csv 2>/dev/null)" ] || \
  python3 -c "import sys; from kaggle.cli import main; sys.argv = ['kaggle', 'datasets', 'download', '-d', 'ellipticco/elliptic-data-set', '-p', 'data/elliptic', '--unzip']; main()"
PYTHONPATH=src python3 scripts/export_model.py data/elliptic hf_model
cp hf/README.md hf_model/README.md
python3 - <<'P'
from huggingface_hub import HfApi
api = HfApi(); repo = "MHkhan50/elliptic-bitcoin-risk-ranker-gbm"
api.create_repo(repo, exist_ok=True)
api.upload_folder(folder_path="hf_model", repo_id=repo)
print("https://huggingface.co/" + repo)
P
