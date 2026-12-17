#!/bin/bash
# Host-side controller (jump host, control only; GPU work goes to RunAI B300):
#   wait for both 32K patch jobs -> submit the rescore job (finalize + rescore_index.py --relatif, then
#   loop_analysis.py / loop_rank_compare.py inside the job) -> board records -> board API verification.
# Safe to restart: an existing rescore job is reused, never resubmitted.  Log: runs/trajectory-index-32k/controller.log
set -uo pipefail
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
exec 9>runs/trajectory-index-32k/controller.lock
flock -n 9 || { echo "controller already running"; exit 1; }
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
PY=/home/shuli/.cache/vscode-tmp/claude-223974/s/583245433143/scratchpad/venv/bin/python
export PYTHONPATH="$root/scripts:/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
VERIFY=/home/shuli/.claude/skills/experiment-board-recording/scripts/verify_board_run.py
RESCORE=lorif-c-idx32k-rescore-1206
log() { echo "$(date -u +%FT%TZ) $*"; }
jobstate() { runai list 2>/dev/null | awk -v j="$1" '$1==j{print $2}'; }
filestate() { python3 -c "import json,sys;print(json.load(open(sys.argv[1])).get('state',''))" "$1" 2>/dev/null; }
setstate() { python3 - "$@" <<'PY'
import json, os, sys, datetime
path, st, stage, msg = sys.argv[1:5]
d = {'state': st, 'stage': stage, 'updated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'message': msg}
tmp = path + '.ctl.tmp'
json.dump(d, open(tmp, 'w'), ensure_ascii=False); os.replace(tmp, path)
PY
}
fail() { log "FAIL: $*"; setstate "runs/$1/state.json" failed "$2" "$3"; exit 1; }   # fail <run> <stage> <message>

log "controller start (pid $$)"
# 1) both patch partitions
while true; do
  done_n=0
  for p in 0 1; do
    js=$(jobstate lorif-c-idx32k-p$p-1206); fs=$(filestate runs/trajectory-index-32k/patch-$p/state.json)
    # the partition's own state is written only after its last shard; a RunAI failure after that (e.g. the
    # runner script replaced mid-run) does not invalidate the work -- finalize re-verifies every shard hash
    case "$js" in Failed|Error) [ "$fs" = succeeded ] || fail trajectory-index-32k patch_$p "RunAI job lorif-c-idx32k-p$p-1206 $js (file state: $fs)";; esac
    if [ "$fs" = succeeded ]; then done_n=$((done_n+1)); fi
  done
  [ $done_n = 2 ] && break
  sleep 300
done
log "both patch partitions succeeded"
# 2) rescore job (reuse if it already exists)
js=$(jobstate $RESCORE)
if [ -z "$js" ]; then
  setstate runs/trajectory-index-32k/state.json running rescore_submitted "$RESCORE"
  setstate runs/loop-attr-32k/state.json queued submitted "$RESCORE"
  $PY - <<'PY'
import json, os
p = 'runs/loop-attr-32k/run.json'; r = json.load(open(p)); r['status'] = 'queued'
json.dump(r, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
PY
  runai submit -p cvlab-shuli --name $RESCORE --image vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9 --node-pools b300 --gpu 1 --cpu 8 --memory 128G --large-shm --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/scripts/run_trajectory_index_32k.sh rescore 2>&1 | tail -2
  log "submitted $RESCORE"
  sleep 60
fi
while true; do
  js=$(jobstate $RESCORE)
  case "$js" in
    Succeeded|Completed) break;;
    Failed|Error) setstate runs/loop-attr-32k/state.json failed rescore "RunAI job $RESCORE $js"; fail trajectory-index-32k rescore "RunAI job $RESCORE $js";;
  esac
  sleep 120
done
[ -f runs/trajectory-index-32k/factors/manifest.json ] || fail trajectory-index-32k finalize "manifest missing after $RESCORE"
for f in scores-b300.json scores-b300.npz analysis-b300-loop.json ranking-comparison.json analysis-b300-loop-relatif.json \
         ranking-comparison-relatif.json analysis-b300-loop-relatif_theta.json ranking-comparison-relatif_theta.json; do
  [ -f "runs/loop-attr-32k/$f" ] || fail loop-attr-32k rescore "runs/loop-attr-32k/$f missing after $RESCORE"
done
log "rescore and in-job analysis succeeded; recording"
# 3) records (analysis ran inside the RunAI job)
$PY scripts/loop_attr_record.py loop-attr-32k || fail loop-attr-32k record "loop_attr_record.py failed"
$PY scripts/trajectory_index_32k_record.py || fail trajectory-index-32k record "trajectory_index_32k_record.py failed"
for r in trajectory-index-32k loop-attr-32k; do
  $PY "$VERIFY" "$root/runs/$r" --output "$root/runs/$r/board-verification.json" > "runs/$r/board-verification.log" 2>&1 \
    && log "board verification $r ok" || log "board verification $r reported problems (see runs/$r/board-verification.log)"
done
log "controller done"
