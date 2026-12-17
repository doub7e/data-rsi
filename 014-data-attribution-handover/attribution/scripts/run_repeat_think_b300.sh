#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json
stage=think-repeat-controlled-b300
mkdir -p "runs/$stage/attempts"
python3 -u scripts/job_entry.py "$stage" repeat_think_b300.py compute 2>&1 | tee "runs/$stage/attempts/$(hostname).log"
