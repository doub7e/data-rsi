"""lf_stack_grad.py with one more variant: RoPE frequencies in bf16, as a DeepSpeed bf16 engine leaves them (H200, SFT image).

    lf_stack_grad_rope.py <arm>[,<arm>...]   -> runs/sgd-adam-step/v2-diag/lfstack/<arm>-lf_ropebf16.json (+ .npy)

Why: LLaMA-Factory's own model stack on one GPU without DeepSpeed (variants lf, lf_collate) reproduces the loss and
gradient of scripts/sgd_adam_step.py, not the real one-step runs: those log a token-mean loss ~0.0005 (0.12%) lower on
all 9 arms, a different grad_norm on some (ctrl_a 0.164 vs 0.137) and a first Adam step whose changed weights match ours
on only ~73%.  Candidate: with bf16 enabled the DeepSpeed engine casts the module to bf16 (module.bfloat16()), which
also casts buffers, among them the rotary embedding's inv_freq; the cos/sin tables are then computed from bf16-rounded
frequencies (phase error ~ position x 2^-9 x freq, large at 32K).  This job prints the DeepSpeed source that would do
the cast and runs variant lf_ropebf16 = lf with every inv_freq buffer cast to bf16 (values used in fp32 as before).
Prediction if the cause: loss ~0.0005 lower, grad_norm close to the logged one, predicted Adam step vs saved close to
the seed-replicate level (top vs top_s2: 98% equal on the union of changed weights).
"""
import inspect
import re
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lf_stack_grad as L  # noqa: E402

_load = L.load


def load(variant, cfg):
    if variant != 'lf_ropebf16':
        return _load(variant, cfg)
    m = _load('lf', cfg)
    done = []
    for name, mod in m.named_modules():
        for attr in ['inv_freq', 'original_inv_freq']:
            t = getattr(mod, attr, None)
            if isinstance(t, torch.Tensor) and t.is_floating_point():
                setattr(mod, attr, t.to(torch.bfloat16))
                done.append((name, attr, str(t.dtype), str(getattr(mod, attr).dtype),
                             float((getattr(mod, attr).float() - t.float()).abs().max())))
    print('ROPE_BF16', done, flush=True)
    assert done, 'no inv_freq buffer found'
    return m


def show_deepspeed():
    import deepspeed
    from deepspeed.runtime.engine import DeepSpeedEngine
    src = inspect.getsource(DeepSpeedEngine._configure_distributed_model)
    lines = src.splitlines()
    keep = sorted({j for i, ln in enumerate(lines) if re.search(r'bfloat16\(\)|half\(\)|\.to\(|dtype', ln)
                   for j in range(max(0, i - 4), min(len(lines), i + 3))})
    print('DS_CONFIGURE_DISTRIBUTED_MODEL', deepspeed.__version__, flush=True)
    for j in keep:
        print(f'{j:4d} {lines[j]}')


if __name__ == '__main__':
    show_deepspeed()
    L.load = load
    L.main(sys.argv[1].split(','), ['lf_ropebf16'])
