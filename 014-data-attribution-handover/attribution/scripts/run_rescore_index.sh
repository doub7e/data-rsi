#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): score same-prefix query gradients against a trajectory index, then
# run the retrieval analysis and the comparison with runs/loop-attr inside the job (the jump host only does control).
# run_rescore_index.sh <query-run> <dest-run> <base|32k> <all|reliable> [--reference RUN] [--relatif]
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "runs/$2/attempts"
log="runs/$2/attempts/score-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log"
echo "ARGS query=$1 dest=$2 index=$3 rows=$4 extra=${*:5}" | tee -a "$log"
python3 -u scripts/rescore_index.py "$1" "$2" --index "$3" --rows "$4" "${@:5}" 2>&1 | tee -a "$log"
scores=(exact)
for x in "${@:5}"; do if [ "$x" = --relatif ]; then scores+=(relatif relatif_theta); fi; done
for s in "${scores[@]}"; do
  python3 -u scripts/loop_analysis.py "$2" --score "$s" 2>&1 | tee -a "$log"
  python3 -u scripts/loop_rank_compare.py "$2" --score "$s" 2>&1 | tee -a "$log"
done
python3 -c "import sys; from common import state, now; state(sys.argv[1], 'running', 'analysed_in_job', analysed_at=now())" "$2"
echo "ANALYSED ${scores[*]}" | tee -a "$log"
