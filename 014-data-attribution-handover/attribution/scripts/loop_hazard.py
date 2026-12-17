"""Per-position reasoning-close log-probs of fixed samples under many checkpoints (runs/loop-hazard).

    loop_hazard.py <set> <worker> <n_workers>     (B300, vLLM image)  -> runs/loop-hazard/models/<name>.npz

Why: runs/loop-logprob calibration (11 checkpoints with known held-out loop rates) showed that the attribution target
Q_qnorm (token-mean log p of loop vs act continuations) does not move with loop rate (Spearman -0.54); only the
'</think>' metrics followed the two largest behaviour changes (top_short, ctrl_a seed 43 vs 42), and their plain mean
of log p over all '.' positions is dominated by positions where closing is impossible.  The loop label is ~ 'did not
close the reasoning within the token cap', i.e. an integrated close hazard.  This scorer stores the per-position values
so the hazard metrics of scripts/loop_hazard_analysis.py can be computed.
Sets (scripts/loop_logprob.py::model_sets): calib = base + runs/loop-sft x5 + runs/loop-sft-qnorm x5 (base_rep dropped:
the replay was bit-identical), onestep = runs/loop-onestep x6.
Sequences (scripts/loop_logprob.py::sequences): the 219 labelled query samples of runs/loop-attr-32k (query prefixes)
and the 504 base held-out samples of runs/loop-sft-eval/base.  Both start with the template's empty think block
(completion index 0..3), so the reasoning body starts at index 4.
Per sample: close = first '</think>' at completion index >= 5, else the last index; for t = 5 .. close the model's
log p('</think>' | completion[:t]) (bf16 forward, sdpa flash, fp32 log_softmax) and dot[t] = completion[t-1] == '.'.
Stored flat: e (float32), dot (bool), with per-sample offsets; plus close index and closed flag.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402
from loop_logprob import CHUNK, DOT, ENDTHINK, model_sets, sequences  # noqa: E402

RUN = 'loop-hazard'


def close_index(comp):
    return next((t for t in range(5, len(comp)) if comp[t] == ENDTHINK), len(comp) - 1)


def score_one(model, torch, prompt, comp):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    close = close_index(comp)
    P = len(prompt)
    ids = torch.tensor(prompt + comp[:close], device='cuda')[None]
    out = []
    with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        for c0 in range(5, close + 1, CHUNK):        # target positions t in [c0, c1)
            c1 = min(close + 1, c0 + CHUNK)
            logits = model.lm_head(hidden[P + c0 - 1:P + c1 - 1]).float()
            out.append(torch.log_softmax(logits, -1)[:, ENDTHINK].cpu())
    e = torch.cat(out).numpy().astype(np.float32)
    assert len(e) == close - 4
    dot = np.array([comp[t - 1] == DOT for t in range(5, close + 1)], bool)
    return e, dot, close, int(comp[close] == ENDTHINK)


def main(set_name, worker, n_workers):
    import torch
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {k: v for k, v in model_sets()[set_name].items() if k != 'base_rep'}
    names = [n for i, n in enumerate(models) if i % n_workers == worker]
    d = run_path(RUN) / 'models'
    d.mkdir(parents=True, exist_ok=True)
    q, h = sequences()
    seqs = [('q', s['id'], s['prompt_ids'], s['completion_ids']) for s in q] + [('h', s['id'], s['prompt'], s['completion']) for s in h]
    for name in names:
        f = d / f'{name}.npz'
        if f.exists():
            print('SKIP', name, flush=True)
            continue
        path = models[name]
        assert Path(path, 'config.json').exists(), path
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True,
                                                     attn_implementation='sdpa').cuda().eval()
        E, D, off, close, closed = [], [], [0], [], []
        for k, (_, sid, prompt, comp) in enumerate(seqs):
            e, dot, c, cl = score_one(model, torch, prompt, comp)
            E.append(e); D.append(dot); off.append(off[-1] + len(e)); close.append(c); closed.append(cl)
            if k % 100 == 0:
                print('S', name, k, round(time.time() - t0), flush=True)
        tmp = d / f'{name}.partial.npz'
        np.savez(tmp, kind=np.array([s[0] for s in seqs]), ids=np.array([s[1] for s in seqs]), offsets=np.array(off),
                 e=np.concatenate(E), dot=np.concatenate(D), close=np.array(close), closed=np.array(closed), model_path=path)
        os.replace(tmp, f)
        put(d / f'{name}.json', {'at': now(), 'model': name, 'path': path, 'seconds': round(time.time() - t0),
                                 'host': os.uname().nodename, 'gpu': torch.cuda.get_device_name()})
        print('DONE', name, round(time.time() - t0), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
