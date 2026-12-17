#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"; cd "$root"
export PYTHONPATH="$root/scripts" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/behavior-scale-matplotlib
stage=behavior-scale-comparison
mkdir -p "runs/$stage/attempts"
exec > >(tee -a "runs/$stage/attempts/$(hostname).log") 2>&1
/opt/sft/bin/python -u scripts/behavior_scale_cross_validation.py behavior-scale-format-attribution
/opt/sft/bin/python -u scripts/behavior_scale_figures.py
