"""Loop hazard of the released model with RoPE frequencies in bf16 vs fp32 (runs/rope-precision; B300, vLLM image).

    rope_precision_readout.py   -> runs/rope-precision/readout.json, readout.npz

Why: the LLaMA-Factory one-step runs trained with the rotary inv_freq buffer in bf16: the DeepSpeed bf16 engine calls
module.bfloat16(), which casts buffers (deepspeed 0.17.6 DeepSpeedEngine._configure_distributed_model).  Only with
bf16 inv_freq does LLaMA-Factory's stack reproduce those runs (runs/sgd-adam-step/v2-diag/lfstack/ctrl_a-lf_ropebf16.json:
loss 0.40664 vs logged 0.4066, ||g|| 0.16409 vs 0.16412, 98.1% of the saved step's changed weights), and the loss is
0.1% lower than with fp32 inv_freq on all 9 arms.  If the released model was itself trained this way, inference (vLLM,
transformers: fp32 frequencies) runs it with rotary phases that drift from its training ones by ~position x 2^-9 x freq,
large at the 10^4-token positions where the runaway thinking happens.
Readout (scripts/sgd_adam_step.readout, the H4 of runs/sgd-adam-step): the 504 base held-out samples of
runs/loop-sft-eval/base, 21 contexts, prompt KV cached; once with the checkpoint's fp32 inv_freq, once with inv_freq
rounded to bf16 (the cos/sin tables still computed in fp32 from it, exactly as transformers does after the cast).
  H4   mean_ctx mean_sample logsumexp of log p('</think>') at '.'-preceded positions <= min(close, 4099); higher = less
       looping hazard
  M    mean |delta log p| of the sampled tokens vs fp32 RoPE
per context also the prompt length (the absolute positions the completion sits at).
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sgd_adam_step as S  # noqa: E402
from attribution_compat import require_cuda_profile  # noqa: E402
from common import now, put, run_path  # noqa: E402


def set_rope(model, dtype, ref):
    rot = model.model.rotary_emb
    for attr in ['inv_freq', 'original_inv_freq']:
        if isinstance(getattr(rot, attr, None), torch.Tensor):
            setattr(rot, attr, ref.to(dtype).float() if dtype == torch.bfloat16 else ref.clone())
    return float((rot.inv_freq - ref).abs().max())


def main():
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path('rope-precision')
    dest.mkdir(parents=True, exist_ok=True)
    model, path = S.load_model()
    ref = model.model.rotary_emb.inv_freq.detach().clone()
    assert ref.dtype == torch.float32, ref.dtype
    by = S.heldout()
    rec = {'host': os.uname().nodename, 'gpu': identity['gpu_name'], 'torch': torch.__version__, 'model': str(path),
           'inv_freq': {'n': ref.numel(), 'dtype_checkpoint': str(ref.dtype)},
           'prompt_len': {c: len(ss[0]['prompt']) for c, ss in by.items()},
           'samples': {c: len(ss) for c, ss in by.items()}}
    t0 = time.time()
    rec['inv_freq']['max_abs_err_fp32'] = set_rope(model, torch.float32, ref)
    R0, tok0 = S.readout(model, by)
    rec['fp32'] = {'H4': R0['H4'], 'H4_ctx': R0['H4_ctx'], 'seconds': round(time.time() - t0)}
    print('FP32', rec['fp32']['H4'], flush=True)
    t0 = time.time()
    rec['inv_freq']['max_abs_err_bf16'] = set_rope(model, torch.bfloat16, ref)
    R1, _ = S.readout(model, by, tok0)
    rec['bf16'] = {'H4': R1['H4'], 'H4_ctx': R1['H4_ctx'], 'M': R1['M'], 'seconds': round(time.time() - t0)}
    rec['dH4_bf16_minus_fp32'] = R1['H4'] - R0['H4']
    rec['dH4_ctx'] = {c: R1['H4_ctx'][c] - R0['H4_ctx'][c] for c in R0['H4_ctx']}
    print('BF16', rec['bf16']['H4'], 'dH4', rec['dH4_bf16_minus_fp32'], 'M', R1['M'], flush=True)
    ids = sorted(R0['lse'])
    np.savez(dest / 'readout.npz', ids=np.array(ids), lse_fp32=np.array([R0['lse'][k] for k in ids]),
             lse_bf16=np.array([R1['lse'][k] for k in ids]),
             M_bf16=np.array([R1['M_samples'].get(k, np.nan) for k in ids]))
    rec['at'] = now()
    put(dest / 'readout.json', rec)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
