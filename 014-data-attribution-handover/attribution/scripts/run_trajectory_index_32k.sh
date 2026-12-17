#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): patch the trajectory index to the upstream 32K truncation.
# $1 = patch partition (0/1) or "rescore"
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/trajectory-index-32k/attempts
log=runs/trajectory-index-32k/attempts/$1-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
if [ "$1" = rescore ]; then
  python3 -u scripts/trajectory_index_32k.py finalize 2>&1 | tee -a "$log"
  bash scripts/run_rescore_index.sh loop-attr loop-attr-32k 32k all --relatif
else
  python3 -u scripts/trajectory_index_32k.py patch "$1" 2>&1 | tee -a "$log"
fi
