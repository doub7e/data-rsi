#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)";cd "$root"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR=/tmp/lorif-figures-1204
if [ "$1" = early ]; then
 /opt/sft/bin/python scripts/sft_opening_exact.py
 /opt/sft/bin/python scripts/lorif_projection_lambda_check.py lorif-projection-reference
 /opt/sft/bin/python scripts/lorif_reasoning_figures.py lorif-projection-reference sft-thought-supervision sft-environment-to-action
else
 /opt/sft/bin/python scripts/lorif_projection_lambda_check.py lorif-projection-all-blocks
 /opt/sft/bin/python scripts/lorif_reasoning_figures.py lorif-projection-all-blocks sft-observation-confirmation
fi
