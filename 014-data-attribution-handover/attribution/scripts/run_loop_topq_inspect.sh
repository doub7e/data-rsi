#!/bin/bash
# CPU job (data-rsi-sft image): scripts/loop_topq_inspect.py
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/tmp/hf LOOP_SFT_RUN=loop-sft-qnorm
mkdir -p runs/loop-topq-inspect/attempts
python3 -c "from common import state, now; state('loop-topq-inspect', 'running', 'inspect', started_at=now())"
python3 -u scripts/loop_topq_inspect.py 2>&1 | tee runs/loop-topq-inspect/attempts/$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "from common import state, now; state('loop-topq-inspect', 'succeeded', 'complete', finished_at=now())"
