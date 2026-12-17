#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)";cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 -u scripts/job_entry.py lorif-b300-trajectory-rank lorif_b300_store_check.py compute 2>&1 | tee "runs/lorif-b300-trajectory-rank/attempts/$(hostname).log"
