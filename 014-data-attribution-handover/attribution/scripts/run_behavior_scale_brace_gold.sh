#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
export PYTHONPATH="$root/scripts"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
stage=behavior-scale-brace-gold
log="runs/$stage/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_brace_gold.py 2>&1 | tee -a "$log"
