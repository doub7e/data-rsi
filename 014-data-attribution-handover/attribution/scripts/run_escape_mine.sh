#!/bin/bash
# CPU job (data-rsi-sft image): scripts/escape_mine.py
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
mkdir -p runs/escape-mine/attempts
python3 -c "from common import state, now; state('escape-mine', 'running', 'mine', started_at=now())"
python3 -u scripts/escape_mine.py 2>&1 | tee runs/escape-mine/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "from common import state, now; state('escape-mine', 'succeeded', 'complete', finished_at=now())"
