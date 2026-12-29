#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
exec python3 -m torch.distributed.run --standalone \
    --nproc-per-node="${NPROC_PER_NODE:-4}" train.py "$@"
