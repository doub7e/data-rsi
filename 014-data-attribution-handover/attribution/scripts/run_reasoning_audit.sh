#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
stage="$1"
mkdir -p "runs/$stage/attempts"
/opt/sft/bin/python -u scripts/job_entry.py "$@" 2>&1 | tee "runs/$stage/attempts/$(hostname).log"
