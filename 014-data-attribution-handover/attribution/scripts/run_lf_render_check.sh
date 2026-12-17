#!/bin/bash
# CPU job (data-rsi-sft image): LLaMA-Factory's own qwen3_nothink tokenization of the 9 one-step arms vs the simulated
# sequences of scripts/sgd_adam_step.py (scripts/lf_render_check.py).
set -euo pipefail
root=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit
cd "$root"
export PATH=/opt/sft/bin:$PATH PYTHONPATH="$root/scripts"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 HF_HOME=/tmp/hf
mkdir -p runs/sgd-adam-step/attempts
log=runs/sgd-adam-step/attempts/lf-render-$(hostname)-$(date -u +%Y%m%dT%H%M%SZ).log
python3 -c "import llamafactory, sys; print('llamafactory', llamafactory.__file__, llamafactory.__version__, sys.version)" | tee "$log"
python3 -u scripts/lf_render_check.py 2>&1 | tee -a "$log"
