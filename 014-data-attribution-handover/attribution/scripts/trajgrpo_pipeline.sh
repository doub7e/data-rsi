#!/bin/bash
# Jump-host controller (polling only) for the trajectory-level ("ordinary") GRPO arm:
#   1. wait until the base arm of keyturn-scratch-eval is finished (controller.log ARM_DONE, fill pass included)
#   2. RunAI 4x H200: runs/keyturn-trajgrpo/code/train.sh (data build from the final base markers, board view,
#      accum = ceil(N/11), training with A's objective, merge) -> verify state/merged -> delete the job
#   3. freeze the 4th eval arm (scripts/scratch_eval_traj.py plan) and start scripts/scratch_eval_controller_traj.sh traj
# Restartable: a finished training (out/state.json succeeded + out/merged) is not resubmitted; a listed job is reused.
set -uo pipefail
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
SFT_IMG=registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a
T=runs/keyturn-trajgrpo
E=runs/keyturn-scratch-eval-traj
J=lorif-c-tg-train-1210
log() { echo "$(date -u +%FT%TZ) [trajgrpo] $*" 2>/dev/null; return 0; }
record() {  # record <run.json> <job|-> <status> <note>: job attempt (status - = submitted), or top-level status when job is -
  python3 - "$@" <<'EOF' || log "WARN record $2 $3 not written"
import json, os, sys, datetime
p, job, status, note = sys.argv[1:5]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
d = json.load(open(p)); d.setdefault('attempts', [])
if job == '-':
    d['status'] = status; d['summary'] = note
    if status == 'running': d.setdefault('started_at', now)
    if status in ('succeeded', 'failed'): d['finished_at'] = now
elif status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': note})
else:
    hit = [a for a in d['attempts'] if a.get('job') == job and a.get('status') in (None, 'running')]
    for a in hit or [d['attempts'].append({'job': job}) or d['attempts'][-1]]:
        a.update(status=status, finished_at=now, note=note)
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
EOF
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
gone() { runai delete job "$1" -p cvlab-shuli >/dev/null 2>&1; for _ in $(seq 60); do s=$(jstatus "$1"); [ -z "$s" ] || [ "$s" = Deleted ] && return 0; sleep 5; done; }
trained() {
  python3 -c "import json,sys;sys.exit(0 if json.load(open('$T/out/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
    && [ -f $T/out/merged/config.json ] && [ -f $T/out/train-summary.json ]
}

log "start (pid $$)"
n=0
until grep -q ARM_DONE runs/keyturn-scratch-eval-base/controller.log 2>/dev/null; do
  n=$((n+1)); [ $((n % 30)) -eq 0 ] && log "waiting for base ARM_DONE"
  sleep 120
done
python3 -c "import json,sys;sys.exit(0 if json.load(open('runs/keyturn-scratch-eval-base/state.json'))['state']=='succeeded' else 1)" \
  || { log "base ARM_DONE but base state is not succeeded"; exit 1; }
log "base ARM_DONE"

if ! trained; then
  s=$(jstatus $J)
  if [ -z "$s" ] || [ "$s" = Deleted ]; then
    runai submit -p cvlab-shuli --name $J --image $SFT_IMG --node-pools h200 --gpu 4 --cpu 32 --memory 256G --large-shm \
      --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli \
      --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash $croot/$T/code/train.sh >/dev/null 2>&1 \
      || { log "submit $J failed"; exit 1; }
    record $T/run.json $J - "数据构建 + 训练 + 合并（4×H200，code/train.sh）"
    record $T/run.json - queued "已提交 RunAI（4×H200），等待调度。"
    log "submitted $J"
  else
    log "reusing listed job $J ($s)"
  fi
  miss=0; seen_running=0
  while true; do
    s=$(jstatus $J)
    case "$s" in
      Succeeded) break;;
      Failed|Error) log "train $J $s"; record $T/run.json $J failed "job $s；见 $T/attempts/ 与 out/state.json"
                    record $T/run.json - failed "训练 job 失败（$s），流程停止，待排查。"; exit 1;;
      Running) [ $seen_running = 0 ] && { seen_running=1; record $T/run.json - running "训练中（4×H200）。"; log "running"; };;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "job $J not listed"; exit 1; };;
    esac
    sleep 120
  done
  trained || { log "job Succeeded but out/state.json / merged / train-summary.json missing"; record $T/run.json - failed "job 显示成功但缺少产物，流程停止。"; exit 1; }
  m=$(python3 -c "import json;d=json.load(open('$T/out/train-summary.json'));print({k:d[k] for k in ('steps','n_trajectories','n_segments') if k in d})")
  record $T/run.json $J succeeded "完成：$m；job 已删除"
  record $T/run.json - succeeded "训练与合并完成：$m；评测见 runs/keyturn-scratch-eval-traj。"
  gone $J
fi
log "TRAIN_DONE"

[ -f $E/plan.json ] || python3 scripts/scratch_eval_traj.py plan || { log "traj plan failed"; exit 1; }
record $E/run.json - queued "训练完成，计划已冻结（复制 base 的 items 与 seed），评测控制器已启动。"
nohup bash scripts/scratch_eval_controller_traj.sh traj >> $E/controller.log 2>&1 &
echo $! > $E/controller.pid
log "eval controller pid $!"
log "PIPELINE_DONE"
