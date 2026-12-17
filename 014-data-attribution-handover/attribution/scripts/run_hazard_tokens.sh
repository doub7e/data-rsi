#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): per-token decomposition of the close-hazard LoRIF score
# (scripts/hazard_tokens.py) for the hz_top / hz_bot rows of runs/loop-hzstep/plan.json.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/hazard-tokens/attempts
log="runs/hazard-tokens/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/hazard_tokens.py 2>&1 | tee -a "$log"
