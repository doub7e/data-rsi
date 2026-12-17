#!/bin/bash
# $1 = run id, $2 = h200|b300
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ "$2" == b300 ]]; then
    export PYTHONPATH="$PYTHONPATH:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow"
    py=python3
else
    py=/opt/sft/bin/python
fi
mkdir -p "runs/$1/attempts"
"$py" -u scripts/contrast_attr.py "$1" "$2" 2>&1 | tee -a "runs/$1/attempts/$2-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
