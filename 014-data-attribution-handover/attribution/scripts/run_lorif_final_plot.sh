#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)";cd "$root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLCONFIGDIR=/tmp/lorif-final-1204
if [ "$1" = wide ]; then
 /opt/sft/bin/python -u scripts/lorif_projection_lambda_check.py lorif-projection-all-blocks
 /opt/sft/bin/python -u scripts/lorif_projection_mix_report.py
 /opt/sft/bin/python -u scripts/lorif_reasoning_figures.py lorif-projection-all-blocks
 /opt/sft/bin/python -u scripts/sft_projection_reports.py lorif-projection-all-blocks
else
 /opt/sft/bin/python -u scripts/lorif_reasoning_figures.py sft-observation-confirmation
 /opt/sft/bin/python -u scripts/sft_state_readout.py confirm
fi
