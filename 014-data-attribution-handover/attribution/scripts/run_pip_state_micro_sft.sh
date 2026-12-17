#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
/opt/sft/bin/python -u scripts/job_entry.py outcome-pip-state-micro-sft pip_state_micro_sft.py compute
