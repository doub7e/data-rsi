#!/bin/bash
# Offline-fix arms (tfix, rft, traj-ep1; all 24 tasks): copy of scratch_eval_controller_extra2.sh with MODEL_DIR from
# scratch_eval_extra3.MODEL, worker run_scratch_eval_extra3.sh and job names ending in -1211. Earlier headers:
# B-center arms (bc: final model, all 24 tasks; bc-ep1: epoch 1, held-out only): copy of scratch_eval_controller_extra.sh
# with MODEL_DIR from scratch_eval_extra2.MODEL and worker run_scratch_eval_extra2.sh. Below, the original header:
# Epoch-1 arms (a-ep1, b-ep1; held-out tasks only): copy of scratch_eval_controller_traj.sh with MODEL_DIR from
# scratch_eval_extra.MODEL and worker run_scratch_eval_extra.sh, plus the 2026-12-10 verifier-infra refill loop of
# scratch_eval_refill.sh (rounds 2..6, job names rf<k>/rfs<k>) after fill 1.
# v3 of scripts/scratch_eval_controller.sh: pass-1 job names from $2/$3 (v2); log/record write failures (transient ENOSPC
# on 2026-12-10 07:04 UTC made v2 treat a successful submit as failed and exit) no longer abort a step (v3).
# Local controller (jump host, polling only) for one arm of keyturn-scratch-eval:  $1 = arm (base | a | b)
# pass 1: CPU worker (interactive) -> B300 serve submitted only once the worker is Running -> wait -> delete both
# fill 1: archive null-reward trials (keyturn_bon_fill.py), same-seed rerun with a fresh worker + fresh serve -> delete.
# Each pass uses its own serve name, so a lingering "Deleted" entry never blocks a resubmission, and no serve waits
# for a pending worker. Every submission and outcome is appended to runs/keyturn-scratch-eval-<arm>/run.json attempts.
set -uo pipefail
arm=$1; case "$arm" in tfix|rft|traj-ep1) scope="24 tasks × 16";; *) echo "arm must be tfix, rft or traj-ep1"; exit 2;; esac
wk1=${2:-run}; sv1=${3:-serve}   # v2: job-name suffixes for pass 1 (resume after the 2026-12-10 ENOSPC stop uses run2 / serve3)
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
VLLM=vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9
WORKER=$(python3 -c "import json;print(json.load(open('configs/audit-eval.json'))['worker_image'])")
R=keyturn-scratch-eval-$arm
D=runs/$R
mdir=$(python3 -c "import sys; sys.path.insert(0, 'scripts'); import scratch_eval_extra3 as x; print(x.MODEL['$arm'])")
[ -f $mdir/config.json ] || { echo "no merged model $mdir"; exit 1; }
model_env=(--environment MODEL_DIR=$mdir)
log() { echo "$(date -u +%FT%TZ) [$arm] $*" 2>/dev/null; return 0; }   # v3: a failed log write never aborts a step
record() { _record "$@" || echo "$(date -u +%FT%TZ) [$arm] WARN record $1 $2 not written" 2>/dev/null; return 0; }   # v3
_record() {  # record <job> <status|-> <note>
  python3 - "$D/run.json" "$1" "$2" "$3" <<'EOF'
import json, os, sys, datetime
p, job, status, note = sys.argv[1:5]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
d = json.load(open(p)); d.setdefault('attempts', [])
hit = [a for a in d['attempts'] if a.get('job') == job and a.get('status') in (None, 'running')]
if status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': note})
elif hit:
    for a in hit:
        a.update(status=status, finished_at=now, note=note)
else:
    d['attempts'].append({'job': job, 'status': status, 'finished_at': now, 'note': note})
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
EOF
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
gone() { runai delete job "$1" -p cvlab-shuli >/dev/null 2>&1; for _ in $(seq 60); do s=$(jstatus "$1"); [ -z "$s" ] || [ "$s" = Deleted ] && return 0; sleep 5; done; }

run_pass() {  # run_pass <worker job> <serve job> <stage note>
  local wk=$1 sv=$2 note=$3 miss=0
  runai submit -p cvlab-shuli --name "$wk" --interactive --image "$WORKER" --image-pull-policy IfNotPresent --gpu 0 \
    --cpu 8 --memory 24G --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 \
    --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --environment SERVE_PREFIX=$sv- \
    --command -- /bin/bash $croot/scripts/run_scratch_eval_extra3.sh $arm >/dev/null 2>&1 \
    && record "$wk" - "$note" && log "submitted $wk" || { log "submit $wk failed"; return 1; }
  while true; do
    case "$(jstatus "$wk")" in
      Running|Succeeded) break;;
      Failed|Error) log "worker $wk failed to start"; record "$wk" failed "worker failed to start"; return 1;;
      "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "worker $wk not listed"; return 1; };;
    esac
    sleep 30
  done
  runai submit -p cvlab-shuli --name "$sv" --image $VLLM --image-pull-policy IfNotPresent --gpu 1 --cpu 8 --memory 48G \
    --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 --run-as-gid 11166 \
    --environment USER=shuli --environment LOGNAME=shuli --environment MAX_NUM_SEQS=64 "${model_env[@]}" \
    --node-pools b300 --large-shm --command -- /bin/bash $croot/scripts/serve_audit_eval.sh chatml >/dev/null 2>&1 \
    && record "$sv" - "vLLM serve $arm（chatml, MAX_NUM_SEQS=64, B300, MODEL_DIR=$mdir）" \
    && log "submitted $sv" || { log "submit $sv failed"; gone "$wk"; return 1; }
  until python3 -c "import json,sys;sys.exit(0 if json.load(open('$D/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
        && [ "$(jstatus "$wk")" != Running ]; do
    case "$(jstatus "$wk")" in Failed|Error) log "worker $wk failed"; record "$wk" failed "worker failed"; gone "$sv"; return 1;; esac
    case "$(jstatus "$sv")" in Failed|Error) log "serve $sv failed"; record "$sv" failed "serve failed"; gone "$wk"; return 1;; esac
    sleep 60
  done
  m=$(python3 -c "import json;print(json.load(open('$D/result.json'))['metrics'])")
  record "$wk" succeeded "done: $m; job deleted"; gone "$wk"
  record "$sv" succeeded "serve deleted after $note"; gone "$sv"
  log "pass done: $m"
}

[ -f $D/plan.json ] || { log "no plan"; exit 1; }
if [ ! -f $D/complete.json ]; then
  run_pass lorif-c-se-$arm-$wk1-1211 lorif-c-se-$arm-$sv1-1211 "rollouts $arm（$scope，并发 32）" || exit 1
fi
cp $D/result.json $D/result-before-fill1.json
python3 -c "import json;json.dump({'state':'planned','stage':'fill1'},open('$D/state.json','w'))"
out=$(python3 scripts/keyturn_bon_fill.py $R); log "$out"
if ! echo "$out" | grep -q "ARCHIVED 0 "; then
  run_pass lorif-c-se-$arm-fill-1211 lorif-c-se-$arm-serve2-1211 "fill 1：null 同 seed 重跑（归档于 $D/recovery/）" || exit 1
else
  python3 -c "import json;json.dump({'state':'succeeded','stage':'complete'},open('$D/state.json','w'))"
fi
log "ARM_DONE"
for k in 2 3 4 5 6; do
  out=$(python3 -c "import sys; sys.path.insert(0, 'scripts'); import scratch_eval_refill as r; r.main('$arm')"); log "refill round $k: $out"
  echo "$out" | grep -q "^ARCHIVED 0 " && { log "REFILL_DONE"; exit 0; }
  python3 -c "import json;json.dump({'state':'planned','stage':'refill$k'},open('$D/state.json','w'))"
  run_pass lorif-c-se-$arm-rf$k-1211 lorif-c-se-$arm-rfs$k-1211 "refill $k：verifier 基础设施失败同 seed 重跑（修订 2026-12-10）" || exit 1
done
log "REFILL_CAP after round 6"
