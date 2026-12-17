#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export TBV2_AUDIT_CONFIG="configs/$1.json"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
/opt/sft/bin/python -u scripts/job_entry.py "$1-attribution" behavior_scale_h200.py

