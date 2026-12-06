#!/bin/bash
# Re-upload only the model card (README.md).
cd "$(dirname "$0")/.." && python3 -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='hf/README.md', path_in_repo='README.md', repo_id='MHkhan50/elliptic-bitcoin-risk-ranker-gbm', commit_message='Licence: non-commercial research, following the data licence')" && echo updated
