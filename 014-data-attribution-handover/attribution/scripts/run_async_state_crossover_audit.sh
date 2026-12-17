#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TBV2_AUDIT_CONFIG=configs/behavior-native-parser.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
stage=audit-async-state-crossover
exec > >(tee -a "runs/$stage/attempts/$(hostname).log") 2>&1
/opt/sft/bin/python -u scripts/job_entry.py "$stage" async_state_crossover_audit.py run
