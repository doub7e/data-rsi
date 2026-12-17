#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): close-hazard query gradients (scripts/hazard_attr.py grads), then the
# same 32K-index solve as runs/loop-attr-32k (scripts/rescore_index.py loop-hazard-attr loop-hazard-attr-32k --index 32k --rows all).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/loop-hazard-attr/attempts runs/loop-hazard-attr-32k/attempts
log="runs/loop-hazard-attr/attempts/grads-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/hazard_attr.py grads 2>&1 | tee -a "$log"
log2="runs/loop-hazard-attr-32k/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/rescore_index.py loop-hazard-attr loop-hazard-attr-32k --index 32k --rows all --relatif 2>&1 | tee -a "$log2"
echo SCORED | tee -a "$log2"
