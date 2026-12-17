#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): one-step SGD vs one-step Adam measurements (scripts/sgd_adam_step.py).
#   $1 = comma-separated arms.  SMOKE=1 runs the code-path test (output under runs/sgd-adam-step/smoke/).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/sgd-adam-step/attempts
log="runs/sgd-adam-step/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)${SMOKE:+-smoke}.log"
echo "MEASURE arms=$1 smoke=${SMOKE:-0} $(date -u)" | tee -a "$log"
python3 -u scripts/sgd_adam_step.py measure "$1" 2>&1 | tee -a "$log"
