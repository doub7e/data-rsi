#!/bin/bash
# CPU job (vllm image): copy vLLM's rotary-embedding sources and the plugin loader into runs/rope-precision/vllm-src for reading.
set -euo pipefail
dest=/scratch/cvlab/home/shuli/data-rsi/012-lorif-agent-audit/runs/rope-precision/vllm-src
mkdir -p "$dest"
V=$(python3 -c "import vllm, os; print(os.path.dirname(vllm.__file__))" 2>/dev/null)
python3 -c "import vllm; print('VLLM', vllm.__version__)" 2>/dev/null | tee "$dest/version.txt"
python3 -c "import torch, transformers; print('TORCH', torch.__version__, 'TRANSFORMERS', transformers.__version__)" | tee -a "$dest/version.txt"
cp -r "$V/model_executor/layers/rotary_embedding" "$dest/" 2>/dev/null || cp "$V/model_executor/layers/rotary_embedding.py" "$dest/"
cp "$V/plugins/__init__.py" "$dest/plugins__init__.py"
cp "$V/model_executor/models/qwen3.py" "$dest/"
grep -rn "load_general_plugins" "$V" --include=*.py | head -30 > "$dest/load_general_plugins_callers.txt"
grep -rn "inv_freq\|cos_sin_cache" "$V/model_executor/layers/rotary_embedding"* | head -60 > "$dest/grep_inv_freq.txt" || true
ls -la "$dest"
