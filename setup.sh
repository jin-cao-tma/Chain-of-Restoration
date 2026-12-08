#!/usr/bin/env bash
# Builds ./OneRestore: upstream OneRestore at a pinned commit + this repo's patch + the CoR scripts.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE"
if [ ! -d OneRestore ]; then
  git clone https://github.com/gy65896/OneRestore.git
  git -C OneRestore checkout -q 23a2e6a
  # upstream files use CRLF line endings; the patch is against LF
  (cd OneRestore && sed -i 's/\r$//' app.py makedataset.py model/Embedder.py model/OneRestore.py model/loss.py \
     remove_optim.py test.py train_Embedder.py train_OneRestore_multi-gpu.py train_OneRestore_single-gpu.py utils/utils.py)
  git -C OneRestore apply "$HERE/onerestore.patch"
fi
cp cor/*.py OneRestore/
echo "OneRestore is ready. Put onerestore_cdd-11.tar and embedder_model.tar in OneRestore/ckpts/ (see README)."
echo "Run with: export PYTHONPATH=$HERE/stubs:\${PYTHONPATH:-}; cd OneRestore"
