#!/bin/bash
# Host-side controller for causal test 2 (jump host, control only; GPU/CPU work goes to RunAI):
#   submit 5 continued-SFT jobs (H200 x2) -> per condition, once its checkpoint exists, submit its eval job
#   (H200 x1, in-pod vLLM, identical contexts/seeds) -> all evals complete -> CPU scoring job -> board records
#   -> board API verification.  Safe to restart: existing jobs are reused, never resubmitted.
#   Log: runs/loop-sft-qnorm/controller.log
set -uo pipefail
root=/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
exec 9>runs/loop-sft-qnorm/controller.lock
flock -n 9 || { echo "controller already running"; exit 1; }
export KUBECONFIG=/mnt/cvlab/scratch/cvlab/home/shuli/.codex/secrets/native-runai-kubeconfig.json
PY=/home/shuli/.cache/vscode-tmp/claude-223974/s/583245433143/scratchpad/venv/bin/python
export PYTHONPATH="$root/scripts:/mnt/cvlab/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
VERIFY=/home/shuli/.claude/skills/experiment-board-recording/scripts/verify_board_run.py
SFT_IMG=registry.rcp.epfl.ch/shuli/data-rsi-sft@sha256:d15905bbc491f0f5a7c65e36524b2b83e345e7b7031153824e64667804081d1a
VLLM_IMG=vllm/vllm-openai@sha256:6ee133356d49ed24cee03dd0cda3d3980279a11c107ce3e752c89e76540f41c9
CONDS="top top_s2 ctrl_a ctrl_a_s2 ctrl_b"
SCORE=lorif-c-sftq-score-1206
log() { echo "$(date -u +%FT%TZ) $*"; }
jobstate() { runai list 2>/dev/null | awk -v j="$1" '$1==j{print $2}'; }
setstate() { $PY -c "from common import state; import sys; state(sys.argv[1], sys.argv[2], sys.argv[3], message=sys.argv[4])" "$@"; }
fail() { log "FAIL: $*"; setstate "$1" failed "$2" "$3"; exit 1; }   # fail <run> <stage> <message>
sftjob() { echo "lorif-c-sftq-${1//_/}-1206"; }
evaljob() { echo "lorif-c-sftqeval-${1//_/}-1206"; }
ckpt_ok() { [ -f "runs/loop-sft-qnorm/ckpt/$1/model.safetensors.index.json" ] && [ -f "runs/loop-sft-qnorm/train-$1.json" ]; }
eval_ok() { $PY - "$1" <<'PY'
import json, sys
from pathlib import Path
d = Path('runs/loop-sft-qnorm-eval') / sys.argv[1]
total = sum(x['n'] for x in json.load(open(d / 'resample-plan.json'))['contexts'])
n = len(list((d / 'samples').glob('*/s*.json')))
p = json.load(open(d / 'progress.json')) if (d / 'progress.json').exists() else {}
sys.exit(0 if n == total and p.get('done') == total and p.get('failures', 1) == 0 else 1)
PY
}

log "controller start (pid $$)"
# 1) SFT jobs
for c in $CONDS; do
  j=$(sftjob $c)
  if ckpt_ok $c; then log "$c checkpoint already complete"; continue; fi
  [ -n "$(jobstate $j)" ] && { log "$j exists ($(jobstate $j))"; continue; }
  runai submit -p cvlab-shuli --name $j --image $SFT_IMG --node-pools h200 --gpu 2 --cpu 16 --memory 256G --large-shm --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --environment LOOP_SFT_RUN=loop-sft-qnorm --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/scripts/run_loop_sft.sh $c > /dev/null 2>&1 \
    && log "submitted $j" || fail loop-sft-qnorm submit "runai submit $j failed"
done
setstate loop-sft-qnorm running training "5 SFT jobs submitted"
# 2) per-condition eval as soon as its checkpoint exists
while true; do
  pending=0
  for c in $CONDS; do
    e=$(evaljob $c)
    if eval_ok $c; then continue; fi
    pending=$((pending+1))
    es=$(jobstate $e)
    case "$es" in
      Failed|Error) fail loop-sft-qnorm-eval eval_$c "RunAI job $e $es";;
      Succeeded|Completed) eval_ok $c || fail loop-sft-qnorm-eval eval_$c "$e $es but samples incomplete";;
      "")
        if ckpt_ok $c; then
          runai submit -p cvlab-shuli --name $e --image $VLLM_IMG --node-pools h200 --gpu 1 --cpu 8 --memory 96G --large-shm --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --environment MAX_NUM_SEQS=128 --environment RESAMPLE_CONCURRENCY=128 --environment MODEL_DIR=runs/loop-sft-qnorm/ckpt/$c --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/scripts/run_resample_server.sh loop-sft-qnorm-eval/$c > /dev/null 2>&1 \
            && log "submitted $e" || fail loop-sft-qnorm-eval submit "runai submit $e failed"
          setstate loop-sft-qnorm-eval running eval "eval jobs running"
        else
          ss=$(jobstate $(sftjob $c))
          case "$ss" in
            Failed|Error) fail loop-sft-qnorm train_$c "RunAI job $(sftjob $c) $ss";;
            Succeeded|Completed) fail loop-sft-qnorm train_$c "$(sftjob $c) $ss but checkpoint/train json missing";;
          esac
        fi;;
    esac
  done
  [ $pending = 0 ] && break
  sleep 120
done
log "all 5 evals complete"
# 3) training record (all checkpoints exist)
$PY scripts/loop_sft_qnorm_record.py train > runs/loop-sft-qnorm/record.log 2>&1 || fail loop-sft-qnorm record "loop_sft_qnorm_record.py train failed"
# 4) scoring job
if [ -z "$(jobstate $SCORE)" ]; then
  runai submit -p cvlab-shuli --name $SCORE --image $SFT_IMG --gpu 0 --cpu 4 --memory 32G --backoff-limit 0 --run-as-uid 223974 --run-as-gid 11166 --environment USER=shuli --environment LOGNAME=shuli --existing-pvc claimname=cvlab-scratch,path=/scratch --command -- /bin/bash /scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/scripts/run_loop_sft_qnorm_eval.sh > /dev/null 2>&1 \
    && log "submitted $SCORE" || fail loop-sft-qnorm-eval submit "runai submit $SCORE failed"
  sleep 60
fi
while true; do
  s=$(jobstate $SCORE)
  case "$s" in Succeeded|Completed) break;; Failed|Error) fail loop-sft-qnorm-eval score "RunAI job $SCORE $s";; esac
  sleep 60
done
[ -f runs/loop-sft-qnorm-eval/result.json ] || fail loop-sft-qnorm-eval score "result.json missing"
$PY scripts/loop_sft_qnorm_record.py eval > runs/loop-sft-qnorm-eval/record.log 2>&1 || fail loop-sft-qnorm-eval record "loop_sft_qnorm_record.py eval failed"
for r in loop-sft-qnorm loop-sft-qnorm-eval; do
  $PY "$VERIFY" "$root/runs/$r" --output "$root/runs/$r/board-verification.json" > "runs/$r/board-verification.log" 2>&1 \
    && log "board verification $r ok" || log "board verification $r reported problems (see runs/$r/board-verification.log)"
done
for c in $CONDS; do runai delete job $(sftjob $c) > /dev/null 2>&1; runai delete job $(evaljob $c) > /dev/null 2>&1; done
runai delete job $SCORE > /dev/null 2>&1
log "controller done"
