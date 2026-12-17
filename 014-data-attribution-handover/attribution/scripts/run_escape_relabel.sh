#!/bin/bash
# CPU job (data-rsi-sft image): re-run escape mining and the retained-text gold labels with the fixed scanner
# (open reasoning = no action object); v1 outputs kept in runs/{escape-mine,escape-train-labels-32k}/superseded-v1/.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
stamp=$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -c "from common import state, now; state('escape-mine', 'running', 'rerun_v2', started_at=now())"
python3 -u scripts/escape_mine.py 2>&1 | tee runs/escape-mine/attempts/v2-$stamp.log
python3 -c "from common import state, now; state('escape-mine', 'succeeded', 'complete_v2', finished_at=now())"
python3 -c "from common import state, now; state('escape-train-labels-32k', 'running', 'rerun_v2', started_at=now())"
python3 -u scripts/escape_labels_retained.py 2>&1 | tee runs/escape-train-labels-32k/attempts/v2-$stamp.log
python3 -c "from common import state, now; state('escape-train-labels-32k', 'succeeded', 'complete_v2', finished_at=now())"
