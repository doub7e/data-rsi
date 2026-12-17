#!/bin/bash
# CPU job (data-rsi-sft image): retained-token loop labels, then loop analyses with those labels (H200 ids fixed,
# equal-prefix-weight side diagnostics, NLL-stratified AUROC), then the pre-specified gate summary.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/hf
mkdir -p runs/loop-attr-gate/attempts runs/loop-train-labels-32k
log=runs/loop-attr-gate/attempts/gate-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "from common import state, now; state('loop-attr-gate', 'running', 'labels', started_at=now())"
python3 -u scripts/loop_labels_retained.py 2>&1 | tee -a "$log"
for spec in "loop-attr-32k b300 exact unit" "loop-attr-32k b300 exact none" "loop-attr-32k b300 relatif unit" \
            "loop-attr-reliable b300 exact unit" "loop-attr b300 exact unit" "loop-attr-h200 h200 exact unit" "loop-attr-h200 h200 exact none"; do
  set -- $spec
  echo "== $1 $2 $3 qnorm=$4" | tee -a "$log"
  python3 -u scripts/loop_analysis.py "$1" --hw "$2" --score "$3" --qnorm "$4" --labels loop-train-labels-32k 2>&1 | tee -a "$log"
done
python3 -u scripts/loop_gate_summary.py 2>&1 | tee -a "$log"
