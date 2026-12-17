#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
/opt/sft/bin/python -u scripts/job_entry.py same-prefix-think-newline-harbor same_prefix_think_newline_harbor.py compute
