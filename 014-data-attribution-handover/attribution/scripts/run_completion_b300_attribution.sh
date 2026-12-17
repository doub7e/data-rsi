#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
stage=tbv2-completion-b300-attribution
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
python3 -u scripts/job_entry.py "$stage" completion_b300_attribution.py 2>&1 | tee -a "$log"
