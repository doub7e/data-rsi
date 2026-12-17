#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" TBV2_AUDIT_CONFIG=configs/behavior-scale-all-draws.json HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
/opt/sft/bin/python -u scripts/job_entry.py same-prefix-think-newline-token-h200 same_prefix_think_newline_token.py compute
