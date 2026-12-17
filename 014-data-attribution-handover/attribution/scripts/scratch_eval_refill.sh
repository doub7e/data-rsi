#!/bin/bash
# Local controller (jump host, polling only) for the 2026-12-10 protocol amendment: verifier infrastructure failures
# (VerifierTimeoutError, DownloadVerifierDirError) are rerun with the same seed until a verdict.  $1 = arm (base | a | b | traj)
# Waits for the arm's ARM_DONE (pass 1 + fill 1), then repeats: archive such null trials (scratch_eval_refill.py) -> fresh
# worker + fresh B300 serve -> wait -> delete both, until nothing is archived (at most 5 rounds, rounds 2..6).
# Job-name pattern lorif-c-se-<arm>-rf<k>-1210 / lorif-c-se-<arm>-rfs<k>-1210. Same run_pass as scratch_eval_controller_v3.sh.
set -uo pipefail
arm=$1; case "$arm" in base|a|b|traj) ;; *) echo "bad arm"; exit 2;; esac
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
VLLM=vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9
WORKER=$(python3 -c "import json;print(json.load(open('configs/audit-eval.json'))['worker_image'])")
R=keyturn-scratch-eval-$arm
D=runs/$R
case "$arm" in
  base) model_env=(); entry=run_scratch_eval.sh; mdir="";;
  traj) model_env=(--environment MODEL_DIR=runs/keyturn-trajgrpo/out/merged); entry=run_scratch_eval_traj.sh; mdir=runs/keyturn-trajgrpo/out/merged;;
  *)    model_env=(--environment MODEL_DIR=runs/keyturn-grpo-$arm/out/merged); entry=run_scratch_eval.sh; mdir=runs/keyturn-grpo-$arm/out/merged;;
esac
log() { echo "$(date -u +%FT%TZ) [$arm refill] $*" 2>/dev/null; return 0; }
record() { _record "$@" || echo "$(date -u +%FT%TZ) [$arm refill] WARN record $1 $2 not written" 2>/dev/null; return 0; }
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
    --command -- /bin/bash $croot/scripts/$entry $arm >/dev/null 2>&1 \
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
    && record "$sv" - "vLLM serve $arm（chatml, MAX_NUM_SEQS=64, B300${mdir:+, MODEL_DIR=$mdir}）" \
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

until grep -q "\[$arm\] ARM_DONE" $D/controller.log 2>/dev/null; do sleep 120; done
for k in 2 3 4 5 6; do
  out=$(python3 scripts/scratch_eval_refill.py $arm); log "round $k: $out"
  echo "$out" | grep -q "^ARCHIVED 0 " && { log "REFILL_DONE"; exit 0; }
  python3 -c "import json;json.dump({'state':'planned','stage':'refill$k'},open('$D/state.json','w'))"
  run_pass lorif-c-se-$arm-rf$k-1210 lorif-c-se-$arm-rfs$k-1210 "refill $k：verifier 基础设施失败同 seed 重跑（修订 2026-12-10，归档于 $D/recovery/）" || exit 1
done
left=$(python3 -c "
import json, glob
print([(x['id'], x.get('exception')) for x in map(lambda f: json.load(open(f)), glob.glob('$D/trials/*.json')) if x.get('reward') is None])")
log "REFILL_CAP after round 6; null trials left (not archived): $left"
