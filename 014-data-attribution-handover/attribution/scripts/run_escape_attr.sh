#!/bin/bash
# B300 job (vllm image, profile trajectory-b300): invalid-escape minimal-pair query gradients (runs/escape-attr),
# rescore on the 32K-patched trajectory index (runs/escape-attr-32k), then the pre-specified retrieval analysis.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PYTHONPATH="$root/assets/lorif/src:$root/scripts:/scratch/cvlab/home/shuli/data-rsi/qwen_math_fd_reliability_20261108/runtime/pyarrow"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=3
export TBV2_AUDIT_CONFIG=configs/tbv2-completion-audit.json PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/escape-attr/attempts runs/escape-attr-32k/attempts
stamp=$(hostname)-$(date -u +%Y%m%dT%H%M%SZ)
python3 -c "from common import state, now; state('escape-attr', 'running', 'b300_gradients', started_at=now())"
python3 -u scripts/contrast_attr.py escape-attr b300 2>&1 | tee -a runs/escape-attr/attempts/b300-$stamp.log
python3 -c "from common import state, now; state('escape-attr-32k', 'running', 'rescore_32k', started_at=now())"
python3 -u scripts/rescore_index.py escape-attr escape-attr-32k --index 32k --rows all 2>&1 | tee -a runs/escape-attr-32k/attempts/score-$stamp.log
python3 -u scripts/escape_analysis.py escape-attr-32k 2>&1 | tee -a runs/escape-attr-32k/attempts/score-$stamp.log
python3 -u scripts/escape_analysis.py escape-attr-32k --score dot 2>&1 | tee -a runs/escape-attr-32k/attempts/score-dot-$stamp.log || true
python3 -c "from common import state, now; state('escape-attr-32k', 'succeeded', 'analysed_in_job', finished_at=now())"
echo DONE
