#!/bin/bash
# Jump-host controller (polling only) for one arm of keyturn-offline-fix:  $1 = tfix | rft | traj-ep1
#   tfix / rft: training job (H200×4, runs/<run>/code/train.sh) -> verify outputs -> delete job -> eval controller
#   traj-ep1:   CPU merge job (scripts/run_merge_traj_epoch1.sh) -> verify -> delete job -> eval controller
# Eval controller: scripts/scratch_eval_controller_extra3.sh <arm> (24 tasks × 16, pass 1 + fill 1 + verifier refills).
# Restartable: finished outputs are not rebuilt; a listed job is reused.
set -uo pipefail
arm=$1
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
SFT_IMG=registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a
case "$arm" in
  tfix) T=runs/keyturn-trajgrpo-fix; J=lorif-c-tf-train-1211; OUT=$T/out/merged;;
  rft) T=runs/keyturn-trajrft; J=lorif-c-rft-train-1211; OUT=$T/out/merged;;
  traj-ep1) T=runs/keyturn-trajgrpo; J=lorif-c-tg-merge-ep1-1211; OUT=$T/out/merged-epoch1;;
  *) echo "arm must be tfix, rft or traj-ep1"; exit 2;;
esac
E=runs/keyturn-scratch-eval-$arm
log() { echo "$(date -u +%FT%TZ) [$arm] $*" 2>/dev/null; return 0; }
record() {  # record <run.json> <job|-> <status|-> <note>
  python3 - "$@" <<'PY' || log "WARN record $1 $2"
import json, os, sys, datetime
p, job, status, note = sys.argv[1:5]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
d = json.load(open(p)); d.setdefault('attempts', [])
if job == '-':
    d['status'] = status; d['summary'] = note; d['updated_at'] = now
    if status in ('succeeded', 'failed'):
        d['finished_at'] = now
    if status in ('running', 'queued'):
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
wait_job() {  # wait_job <job> <run.json>: 0 on Succeeded
  local miss=0 seen=0 s
  while true; do
    s=$(jstatus "$1")
    case "$s" in
      Succeeded) return 0;;
      Failed|Error) log "$1 $s"; record "$2" "$1" failed "job $s"; return 1;;
      Running) [ $seen = 0 ] && { seen=1; log "$1 running"; [ "$arm" != traj-ep1 ] && record $T/run.json - running "训练中（H200×4）。"; };;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "job $1 not listed"; return 1; };;
    esac
    sleep 60
  done
}
done_outputs() {
  [ -f $OUT/config.json ] || return 1
  if [ "$arm" = traj-ep1 ]; then
    grep -q MERGE_ALL_DONE $T/attempts/merge-epoch1-$J-*.log 2>/dev/null
  else
    python3 -c "import json,sys;sys.exit(0 if json.load(open('$T/out/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
      && [ -f $T/out/train-summary.json ] && [ -f $T/out/adapter-epoch1/adapter_config.json ]
  fi
}

log "start (pid $$)"
if ! done_outputs; then
  s=$(jstatus $J)
  if [ -z "$s" ] || [ "$s" = Deleted ]; then
    if [ "$arm" = traj-ep1 ]; then
      runai submit -p cvlab-shuli --name $J --image $SFT_IMG --gpu 0 --cpu 16 --memory 160G --backoff-limit 0 \
        --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
        --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash $croot/scripts/run_merge_traj_epoch1.sh >/dev/null 2>&1 \
        || { log "submit $J failed"; exit 1; }
      record $E/run.json $J - "合并 traj epoch-1 adapter（CPU，scripts/merge_epoch_adapter.py）"
    else
      runai submit -p cvlab-shuli --name $J --image $SFT_IMG --node-pools h200 --gpu 4 --cpu 32 --memory 400G --large-shm \
        --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
        --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash $croot/$T/code/train.sh >/dev/null 2>&1 \
        || { log "submit $J failed"; exit 1; }
      record $T/run.json $J - "训练（H200×4，code/train.sh：先跑 CPU 单测）"
      record $T/run.json - queued "已提交 RunAI（H200×4），等待调度。"
    fi
    log "submitted $J"
  else
    log "reusing listed job $J ($s)"
  fi
  if [ "$arm" = traj-ep1 ]; then RJ=$E/run.json; else RJ=$T/run.json; fi
  wait_job $J $RJ || { [ "$arm" != traj-ep1 ] && record $T/run.json - failed "训练 job 失败，流程停止，待排查（见 $T/attempts/ 与 out/state.json）。"; exit 1; }
  done_outputs || { log "job succeeded but outputs missing"; record $RJ $J failed "job 成功但缺少产物 $OUT"; exit 1; }
  if [ "$arm" = traj-ep1 ]; then
    record $RJ $J succeeded "完成：$OUT 已写出；job 已删除"
  else
    m=$(python3 -c "import json;d=json.load(open('$T/out/train-summary.json'));print({k:d[k] for k in ('steps','total_tokens','train_loop_elapsed_s')})" 2>/dev/null)
    record $RJ $J succeeded "训练完成：$m；job 已删除"
    record $T/run.json - succeeded "训练完成（1 epoch）；评测 $E 已自动启动。"
  fi
  gone $J
fi
log "MODEL_READY $OUT"
nohup bash scripts/scratch_eval_controller_extra3.sh $arm >> $E/controller.log 2>&1 &
echo $! > $E/controller.pid; log "controller $arm pid $!"
log "OFFFIX_PIPELINE_DONE"
