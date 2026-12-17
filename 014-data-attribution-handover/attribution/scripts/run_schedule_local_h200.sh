#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
log="runs/schedule-same-prefix-action-h200/attempts/$(hostname).log"
/opt/sft/bin/python -u scripts/job_entry.py schedule-same-prefix-action-h200 schedule_local_h200.py compute 2>&1 | tee "$log"
