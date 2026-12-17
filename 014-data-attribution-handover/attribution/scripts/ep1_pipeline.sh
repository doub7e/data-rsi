#!/bin/bash
# Jump-host controller (polling only): RunAI CPU job lorif-c-merge-ep1-1210 (scripts/run_merge_epoch1.sh: merge check on A
# epoch 3, then merge epoch-1 adapters of A and B) -> verify -> delete job -> start scratch_eval_controller_extra.sh a-ep1 / b-ep1.
set -uo pipefail
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
SFT_IMG=registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a
J=lorif-c-merge-ep1-2-1210   # attempt 2 (attempt 1 lorif-c-merge-ep1-1210 failed: FlashAttention 2 requested on CPU)
log() { echo "$(date -u +%FT%TZ) [ep1] $*" 2>/dev/null; return 0; }
note() {  # note <arm> <status|-> <text>: attempt entry for the merge job in both epoch-1 runs
  for arm in a-ep1 b-ep1; do python3 - runs/keyturn-scratch-eval-$arm/run.json "$J" "$1" "$2" <<'PY' || log "WARN record"
import json, os, sys, datetime
p, job, status, text = sys.argv[1:5]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
d = json.load(open(p))
if status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': text})
else:
    for a in d['attempts']:
        if a.get('job') == job and a.get('status') is None:
            a.update(status=status, finished_at=now, note=text)
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
PY
  done
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
merged() { [ -f runs/keyturn-grpo-a/out/merged-epoch1/config.json ] && [ -f runs/keyturn-grpo-b/out/merged-epoch1/config.json ]; }

log "start (pid $$)"
if ! merged; then
  runai submit -p cvlab-shuli --name $J --image $SFT_IMG --gpu 0 --cpu 16 --memory 160G --backoff-limit 0 \
    --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
    --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash $croot/scripts/run_merge_epoch1.sh >/dev/null 2>&1 \
    || { log "submit $J failed"; exit 1; }
  note - "合并 epoch-1 adapter（CPU；先在 A 的 epoch 3 上与 out/merged 对比验证合并代码）"; log "submitted $J"
  miss=0
  while true; do
    s=$(jstatus $J)
    case "$s" in
      Succeeded) break;;
      Failed|Error) log "merge $J $s"; note failed "job $s；见 runs/keyturn-scratch-eval/attempts/merge-epoch1-lorif-c-merge-ep1-2-*.log"; exit 1;;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "job $J not listed"; exit 1; };;
    esac
    sleep 60
  done
  chk=$(grep -h "^CHECK" runs/keyturn-scratch-eval/attempts/merge-epoch1-lorif-c-merge-ep1-2-*.log | tail -1)
  merged && grep -q MERGE_ALL_DONE runs/keyturn-scratch-eval/attempts/merge-epoch1-lorif-c-merge-ep1-2-*.log || { log "merge outputs missing"; note failed "job 成功但缺少合并产物"; exit 1; }
  note succeeded "完成：$chk；merged-epoch1 已写出；job 已删除"; log "MERGE_DONE $chk"
  runai delete job $J -p cvlab-shuli >/dev/null 2>&1
fi
for arm in a-ep1 b-ep1; do
  nohup bash scripts/scratch_eval_controller_extra.sh $arm >> runs/keyturn-scratch-eval-$arm/controller.log 2>&1 &
  echo $! > runs/keyturn-scratch-eval-$arm/controller.pid; log "controller $arm pid $!"
done
log "EP1_PIPELINE_DONE"
