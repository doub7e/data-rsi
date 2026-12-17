#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" TBV2_AUDIT_CONFIG=configs/behavior-scale-all-draws.json HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
if [[ "$2" == b300 ]]; then
    export PYTHONPATH="$PYTHONPATH:$root/../qwen_math_fd_reliability_20261108/runtime/pyarrow"
    export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    py=python3
else
    py=/opt/sft/bin/python
fi
"$py" -u scripts/job_entry.py "$1" same_prefix_attribution.py "$1"
