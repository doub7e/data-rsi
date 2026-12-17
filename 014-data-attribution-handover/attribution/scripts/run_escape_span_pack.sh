#!/bin/bash
# CPU job (data-rsi-sft image): span-level units for the invalid-escape dilution test.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
stamp=$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -c "from common import state, now; state('escape-span-attr', 'running', 'span_pack', started_at=now())"
python3 -u scripts/escape_span_pack.py 2>&1 | tee runs/escape-span-attr/attempts/pack-$stamp.log
cp runs/escape-attr/query-pack.json runs/escape-span-attr/query-pack.json
python3 -c "from common import state, now; state('escape-span-attr', 'queued', 'span_pack_built', updated_at=now())"
