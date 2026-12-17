#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; cd "$root"
export PYTHONPATH="$root/scripts" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
stage=behavior-scale-norm
/opt/sft/bin/python -u scripts/job_entry.py "$stage" behavior_scale_norm.py 2>&1 | tee -a "runs/$stage/attempts/$(hostname).log"
