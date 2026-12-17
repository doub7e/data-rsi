#!/bin/bash
# B300 job: per-turn decomposition of the trajectory-level contrast scores.  $1 run, $2 scope, $3 kind, $4 rows json
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "runs/$1/attempts"
python3 -u scripts/turn_decompose_b300.py "$1" "$2" "$3" "$4" 2>&1 | tee -a "runs/$1/attempts/decompose-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
