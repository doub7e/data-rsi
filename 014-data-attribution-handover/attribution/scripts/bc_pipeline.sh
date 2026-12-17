#!/bin/bash
# Jump-host controller (polling only) for keyturn-grpo-b-center:
#   training job lorif-c-bc-train-1210 (H200×1, code/run_keyturn_grpo.sh) -> verify outputs -> delete job
#   -> start scratch_eval_controller_extra2.sh bc (final model, 24 tasks × 16)
#   -> CPU job lorif-c-bc-merge-1210 (scripts/run_merge_bc_epoch1.sh) -> verify -> delete -> controller bc-ep1 (held-out).
# Restartable: a finished training (out/state.json succeeded + out/merged) is not resubmitted; a listed job is reused.
set -uo pipefail
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
SFT_IMG=registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a
T=runs/keyturn-grpo-b-center
J=lorif-c-bc-train-1210
M=lorif-c-bc-merge-1210
log() { echo "$(date -u +%FT%TZ) [bc] $*" 2>/dev/null; return 0; }
record() {  # record <run.json> <job|-> <status|-> <note>: job attempt (status - = submitted), or top-level status when job is -
  python3 - "$@" <<'PY' || log "WARN record $1 $2"
import json, os, sys, datetime
p, job, status, note = sys.argv[1:5]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
d = json.load(open(p)); d.setdefault('attempts', [])
if job == '-':
    d['status'] = status; d['summary'] = note
    if status in ('succeeded', 'failed'):
        d['finished_at'] = now
    if status == 'running':
        d.setdefault('started_at', now)
elif status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': note})
else:
    hit = [a for a in d['attempts'] if a.get('job') == job and a.get('status') in (None, 'running')]
    for a in hit:
        a.update(status=status, finished_at=now, note=note)
    if not hit:
        d['attempts'].append({'job': job, 'status': status, 'finished_at': now, 'note': note})
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
PY
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
gone() { runai delete job "$1" -p cvlab-shuli >/dev/null 2>&1; for _ in $(seq 60); do s=$(jstatus "$1"); [ -z "$s" ] || [ "$s" = Deleted ] && return 0; sleep 5; done; }
trained() {
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$T/out/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
    && [ -f $T/out/merged/config.json ] && [ -f $T/out/train-summary.json ] && [ -f $T/out/adapter-epoch1/adapter_config.json ]
}
wait_job() {  # wait_job <job> <run.json for failure record>: 0 on Succeeded
  local miss=0 seen=0 s
  while true; do
    s=$(jstatus "$1")
    case "$s" in
      Succeeded) return 0;;
      Failed|Error) log "$1 $s"; record "$2" "$1" failed "job $s"; return 1;;
      Running) [ $seen = 0 ] && { seen=1; log "$1 running"; [ "$1" = $J ] && record $T/run.json - running "训练中（H200×1）。"; };;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "job $1 not listed"; return 1; };;
    esac
    sleep 60
  done
}

log "start (pid $$)"
if ! trained; then
  s=$(jstatus $J)
  if [ -z "$s" ] || [ "$s" = Deleted ]; then
    runai submit -p cvlab-shuli --name $J --image $SFT_IMG --node-pools h200 --gpu 1 --cpu 16 --memory 128G --large-shm \
      --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
      --existing-pvc claimname=cvlab-scratch,path=/scratch \
      --command -- /bin/bash $croot/$T/code/run_keyturn_grpo.sh keyturn-grpo-b-center >/dev/null 2>&1 \
      || { log "submit $J failed"; exit 1; }
    record $T/run.json $J - "训练（H200×1，code/run_keyturn_grpo.sh keyturn-grpo-b-center；先跑 CPU 单测）"
    record $T/run.json - queued "已提交 RunAI（H200×1），等待调度。"
    log "submitted $J"
  else
    log "reusing listed job $J ($s)"
  fi
  wait_job $J $T/run.json || { record $T/run.json - failed "训练 job 失败，流程停止，待排查（见 $T/attempts/ 与 out/state.json）。"; exit 1; }
  trained || { log "job succeeded but outputs missing"; record $T/run.json $J failed "job 成功但缺少 out/merged 或 adapter-epoch1"; record $T/run.json - failed "训练产物缺失。"; exit 1; }
  m=$(python3 -c "import json;d=json.load(open('$T/out/train-summary.json'));print({k:d[k] for k in list(d)[:8]})" 2>/dev/null)
  record $T/run.json $J succeeded "训练完成：$m；job 已删除"
  gone $J
fi
record $T/run.json - succeeded "训练完成（与 B 只差优势归一化）；评测 keyturn-scratch-eval-bc / -bc-ep1 已自动启动。"
log "TRAIN_DONE"
nohup bash scripts/scratch_eval_controller_extra2.sh bc >> runs/keyturn-scratch-eval-bc/controller.log 2>&1 &
echo $! > runs/keyturn-scratch-eval-bc/controller.pid; log "controller bc pid $!"

E=runs/keyturn-scratch-eval-bc-ep1
if [ ! -f $T/out/merged-epoch1/config.json ]; then
  s=$(jstatus $M); [ -n "$s" ] && [ "$s" != Deleted ] && gone $M
  runai submit -p cvlab-shuli --name $M --image $SFT_IMG --gpu 0 --cpu 16 --memory 160G --backoff-limit 0 \
    --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
    --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash $croot/scripts/run_merge_bc_epoch1.sh >/dev/null 2>&1 \
    || { log "submit $M failed"; exit 1; }
  record $E/run.json $M - "合并 B-center epoch-1 adapter（CPU，scripts/merge_epoch_adapter.py）"; log "submitted $M"
  wait_job $M $E/run.json || exit 1
  [ -f $T/out/merged-epoch1/config.json ] && grep -q MERGE_ALL_DONE $T/attempts/merge-epoch1-$M-*.log \
    || { log "merge outputs missing"; record $E/run.json $M failed "job 成功但缺少合并产物"; exit 1; }
  record $E/run.json $M succeeded "完成：$T/out/merged-epoch1 已写出；job 已删除"; gone $M
fi
log "MERGE_DONE"
nohup bash scripts/scratch_eval_controller_extra2.sh bc-ep1 >> $E/controller.log 2>&1 &
echo $! > $E/controller.pid; log "controller bc-ep1 pid $!"
log "BC_PIPELINE_DONE"
