#!/bin/bash
# CPU job (data-rsi-sft image): build the continued-SFT data and configs of $LOOP_SFT_RUN from its frozen plan.json,
# then check that rows shared with runs/loop-sft/data/top are rendered byte-identically.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts" OMP_NUM_THREADS=4
run="${LOOP_SFT_RUN:?}"
mkdir -p runs/$run/attempts
log=runs/$run/attempts/data-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -u scripts/loop_sft.py data 2>&1 | tee -a "$log"
python3 - "$run" << 'PY' 2>&1 | tee -a "$log"
import json, sys
run = sys.argv[1]
old = {json.loads(l)['row']: l for l in open('runs/loop-sft/data/top/train.jsonl')}
res = {}
for c in json.load(open(f'runs/{run}/plan.json'))['conditions']:
    new = {json.loads(l)['row']: l for l in open(f'runs/{run}/data/{c}/train.jsonl')}
    common = sorted(set(old) & set(new))
    res[c] = {'rows': len(new), 'shared_with_old_top': len(common), 'identical': sum(old[r] == new[r] for r in common)}
    assert res[c]['identical'] == len(common)
json.dump(res, open(f'runs/{run}/format-check.json', 'w'), indent=1)
print('FORMAT', res)
PY
