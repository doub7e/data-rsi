#!/bin/bash
# CPU job (data-rsi-sft image): training gold labels on retained text, then the minimal-pair query pack.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
stamp=$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -c "from common import state, now; state('escape-train-labels-32k', 'running', 'label', started_at=now())"
python3 -u scripts/escape_labels_retained.py 2>&1 | tee runs/escape-train-labels-32k/attempts/$stamp.log
python3 -c "from common import state, now; state('escape-train-labels-32k', 'succeeded', 'complete', finished_at=now())"
python3 -c "from common import state, now; state('escape-attr', 'running', 'pack', started_at=now())"
python3 -u scripts/escape_pack.py 2>&1 | tee runs/escape-attr/attempts/pack-$stamp.log
python3 -c "from common import state, now; state('escape-attr', 'planned', 'pack_built_awaiting_b300', updated_at=now())"
