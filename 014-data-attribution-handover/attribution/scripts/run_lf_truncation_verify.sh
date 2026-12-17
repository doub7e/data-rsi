#!/bin/bash
# CPU job (data-rsi-sft image, mlfoundations/llama-factory@d20b866): check the 32K truncation plan against the
# real SupervisedDatasetProcessor with template qwen3.
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HOME=/tmp/hf
mkdir -p runs/trajectory-index-32k/attempts
log=runs/trajectory-index-32k/attempts/verify-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "import llamafactory, sys; print('llamafactory', llamafactory.__file__, sys.version)" | tee "$log"
python3 -u scripts/lf_truncation_plan.py verify 2>&1 | tee -a "$log"
