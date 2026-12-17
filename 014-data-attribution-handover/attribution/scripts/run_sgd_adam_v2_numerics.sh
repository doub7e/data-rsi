#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): how much of the first Adam step is fixed by kernel numerics
# (V2 of runs/sgd-adam-step; scripts/sgd_adam_v2_numerics.py): gradient under several kernel numerics.  $1 = arm.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/sgd-adam-step/attempts
log="runs/sgd-adam-step/attempts/v2num-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "V2NUM arm=$1 $(date -u)" | tee -a "$log"
python3 -u scripts/sgd_adam_v2_numerics.py "$1" 2>&1 | tee -a "$log"
