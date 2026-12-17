#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TBV2_AUDIT_CONFIG=configs/async-dispatch.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
/opt/sft/bin/python -u scripts/job_entry.py async-dispatch-training-edit async_dispatch_training_gpu.py
