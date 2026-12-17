#!/bin/bash
# Second same-seed fill pass for keyturn-grpo-eval trials that are owed one more rerun under the pre-registered null
# rule (start timeouts never count; the first counted infrastructure null gets one same-seed rerun).
#   $1 = arm (base-train | a | b), $2... = trial ids to rerun (only these are archived; other nulls are left alone)
# Archives the named null trials (keeps them under <arm>-bon/recovery/), runs the CPU worker, submits the B300 serve
# only once the worker is Running, waits, deletes both jobs. Records every step in runs/keyturn-grpo-eval/run.json.
set -uo pipefail
arm=$1; shift
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
croot=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
VLLM=vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9
WORKER=$(python3 -c "import json;print(json.load(open('configs/audit-eval.json'))['worker_image'])")
tag=${arm/base-train/bt}
SV=lorif-c-ge-$tag-serve2-1209; WK=lorif-c-ge-$tag-fill2-1209
model_env=(); [ "$arm" != base-train ] && model_env=(--environment MODEL_DIR=runs/keyturn-grpo-$arm/out/merged)
E=runs/keyturn-grpo-eval
log() { echo "$(date -u +%FT%TZ) [$arm fill2] $*"; }
record() {  # record <job> <status|-> <note>
  python3 - "$1" "$2" "$3" <<'EOF'
import json, os, sys, datetime
job, status, note = sys.argv[1:4]
now = datetime.datetime.now(datetime.timezone.utc).isoformat()
p = 'runs/keyturn-grpo-eval/run.json'; d = json.load(open(p))
hit = [a for a in d['attempts'] if a.get('job') == job and a.get('status') in (None, 'running')]
if status == '-':
    d['attempts'].append({'job': job, 'submitted_at': now, 'stage': note})
else:
    if hit:
        for a in hit:
            a.update(status=status, finished_at=now, note=note)
    else:
        d['attempts'].append({'job': job, 'status': status, 'finished_at': now, 'note': note})
json.dump(d, open(p + '.tmp', 'w'), ensure_ascii=False, indent=1); os.replace(p + '.tmp', p)
EOF
}
jstatus() { runai list 2>/dev/null | awk -v j="$1" '$1==j {print $2}'; }
gone() { runai delete job "$1" -p cvlab-shuli >/dev/null 2>&1; for _ in $(seq 60); do s=$(jstatus "$1"); [ -z "$s" ] || [ "$s" = Deleted ] && return 0; sleep 5; done; }

[ $# -ge 1 ] || { log "no trial ids"; exit 1; }
cp $E/$arm-bon/result.json $E/$arm-bon/result-before-fill2.json
python3 - "$E/$arm-bon" "$@" <<'EOF'
import sys, time
sys.path.insert(0, 'scripts')
from pathlib import Path
from common import get, now, put
dest, ids = Path(sys.argv[1]), sys.argv[2:]
for i in ids:
    marker = dest / 'trials' / f'{i}.json'
    r = get(marker)
    assert r.get('reward') is None, f'{i} has a reward; not rerunning'
    tag = f"{i}-{time.time_ns()}"
    rec = dest / 'recovery'
    if (dest / 'jobs' / i).exists():
        (dest / 'jobs' / i).rename(rec / tag)
    marker.rename(rec / f'{tag}.marker.json')
    put(rec / f'{tag}.json', {'at': now(), 'reason': f"fill 2: reward null (exception {r.get('exception')}); first counted "
                              'infrastructure null after start timeouts, owed one same-seed rerun',
                              'policy': 'same-seed rerun once; a repeat null of the same kind counts as 0'})
put(dest / 'state.json', {'state': 'planned', 'stage': 'fill2', 'updated_at': now()})
print('ARCHIVED', len(ids), ids)
EOF
[ $? -eq 0 ] || { log "archive failed"; exit 1; }

runai submit -p cvlab-shuli --name "$WK" --interactive --image "$WORKER" --image-pull-policy IfNotPresent --gpu 0 \
  --cpu 8 --memory 24G --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 \
  --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --environment SERVE_PREFIX=$SV- \
  --command -- /bin/bash $croot/scripts/run_keyturn_bon_worker.sh keyturn-grpo-eval/$arm-bon run >/dev/null 2>&1 \
  && record "$WK" - "fill 2：$* 同 seed 再重跑一次（仅这些 trial）" && log "submitted $WK" || { log "submit $WK failed"; exit 1; }
miss=0
while true; do
  case "$(jstatus "$WK")" in
    Running|Succeeded) break;;
    Failed|Error) log "worker failed to start"; record "$WK" failed "worker failed to start"; exit 1;;
    "") miss=$((miss+1)); [ $miss -gt 20 ] && { log "worker not listed"; exit 1; };;
  esac
  sleep 30
done
runai submit -p cvlab-shuli --name $SV --image $VLLM --image-pull-policy IfNotPresent --gpu 1 --cpu 8 --memory 48G \
  --backoff-limit 0 --existing-pvc claimname=cvlab-scratch,path=/scratch --run-as-uid 223974 --run-as-gid 11166 \
  --environment USER=shuli --environment LOGNAME=shuli --environment MAX_NUM_SEQS=64 "${model_env[@]}" \
  --node-pools b300 --large-shm --command -- /bin/bash $croot/scripts/serve_audit_eval.sh chatml >/dev/null 2>&1 \
  && record $SV - "vLLM serve $arm fill 2（B300${model_env:+, MODEL_DIR=runs/keyturn-grpo-$arm/out/merged}）" && log "submitted $SV"
until python3 -c "import json,sys;sys.exit(0 if json.load(open('$E/$arm-bon/state.json'))['state']=='succeeded' else 1)" 2>/dev/null \
      && [ "$(jstatus "$WK")" != Running ]; do
  case "$(jstatus "$WK")" in Failed|Error) log "worker failed"; record "$WK" failed "worker failed"; gone $SV; exit 1;; esac
  case "$(jstatus $SV)" in Failed|Error) log "serve failed"; record $SV failed "serve failed"; gone "$WK"; exit 1;; esac
  sleep 60
done
m=$(python3 -c "import json;print(json.load(open('$E/$arm-bon/result.json'))['metrics'])")
record "$WK" succeeded "done: $m; job deleted"; gone "$WK"
record $SV succeeded "serve 删除（$arm fill 2 完成）"; gone $SV
log "FILL2_DONE $m"
