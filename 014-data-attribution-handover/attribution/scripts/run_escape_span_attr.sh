#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): span-level scores for the invalid-escape queries, worker $1 of $2.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/escape-span-attr/attempts
python3 -u scripts/escape_span_worker.py "$1" "$2" 2>&1 | tee -a runs/escape-span-attr/attempts/w$1-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
