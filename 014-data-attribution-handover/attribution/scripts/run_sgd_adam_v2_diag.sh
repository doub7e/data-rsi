#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): why the Adam reproduction misses the saved one-step checkpoints
# (V2 of runs/sgd-adam-step; scripts/sgd_adam_v2_diag.py).  $1 = comma-separated arms.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/sgd-adam-step/attempts
log="runs/sgd-adam-step/attempts/v2diag-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "V2DIAG arms=$1 $(date -u)" | tee -a "$log"
python3 -u scripts/sgd_adam_v2_diag.py "$1" 2>&1 | tee -a "$log"
