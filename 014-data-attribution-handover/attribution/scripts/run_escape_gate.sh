#!/bin/bash
# CPU job (data-rsi-sft image): corrected retrieval analysis (scripts/escape_analysis.py v2) on runs/escape-attr-32k scores.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
stamp=$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -c "from common import state, now; state('escape-attr-32k', 'running', 'analysis_v2', started_at=now())"
python3 -u scripts/escape_analysis.py escape-attr-32k 2>&1 | tee runs/escape-attr-32k/attempts/analysis-v2-exact-$stamp.log
python3 -u scripts/escape_analysis.py escape-attr-32k --score dot 2>&1 | tee runs/escape-attr-32k/attempts/analysis-v2-dot-$stamp.log
python3 -c "from common import state, now; state('escape-attr-32k', 'succeeded', 'analysed_v2', finished_at=now())"
