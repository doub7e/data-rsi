#!/bin/bash
set -euo pipefail
cd /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MPLCONFIGDIR=/tmp/sft-grad-balance-plot
/opt/sft/bin/python scripts/sft_gradient_balance_report.py
/opt/sft/bin/python scripts/sft_gradient_balance_plot.py
