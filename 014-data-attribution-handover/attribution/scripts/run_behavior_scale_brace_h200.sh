#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts"
export TBV2_AUDIT_CONFIG=configs/behavior-scale-brace.json
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
stage=behavior-scale-brace-attribution
mkdir -p "runs/$stage/attempts"
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_h200.py 2>&1 | tee -a "$log"
/opt/sft/bin/python -u scripts/job_entry.py behavior-scale-brace-retrieval behavior_scale_brace_retrieval.py 2>&1 | tee -a "$log"
