#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false
stage=think-repeat-common-opening-control
mkdir -p "runs/$stage/attempts"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" repeat_think_open_control.py compute 2>&1 | tee "runs/$stage/attempts/$(hostname).log"
