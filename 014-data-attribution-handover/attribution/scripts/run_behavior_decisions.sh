#!/bin/bash
# CPU job (data-rsi-sft image): scripts/behavior_decisions.py
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
mkdir -p runs/behavior-decisions/attempts
python3 -c "from common import state, now; state('behavior-decisions', 'running', 'mine', started_at=now())"
python3 -u scripts/behavior_decisions.py 2>&1 | tee runs/behavior-decisions/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "from common import state, now; state('behavior-decisions', 'succeeded', 'complete', finished_at=now())"
