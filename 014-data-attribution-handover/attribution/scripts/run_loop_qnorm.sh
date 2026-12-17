#!/bin/bash
# CPU job (data-rsi-sft image): query-normalised loop analyses (loop_analysis.py --qnorm unit) for every scored
# index, then runs/loop-attr-qnorm/summary.json.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
mkdir -p runs/loop-attr-qnorm/attempts
log=runs/loop-attr-qnorm/attempts/qnorm-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "from common import state, now; state('loop-attr-qnorm', 'running', 'analysis', started_at=now())"
for spec in "loop-attr-32k b300 exact" "loop-attr-32k b300 relatif" "loop-attr-reliable b300 exact" "loop-attr b300 exact" "loop-attr-h200 h200 exact"; do
  set -- $spec
  echo "== $1 $2 $3" | tee -a "$log"
  python3 -u scripts/loop_analysis.py "$1" --hw "$2" --score "$3" --qnorm unit 2>&1 | tee -a "$log"
done
python3 -u scripts/loop_qnorm_summary.py 2>&1 | tee -a "$log"
