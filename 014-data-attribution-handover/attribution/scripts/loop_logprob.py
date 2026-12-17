"""Teacher-forced log-probs of fixed loop / act continuations under many checkpoints (runs/loop-logprob).

    loop_logprob.py <set> <worker> <n_workers>     (B300 or H200, vLLM image)  -> runs/loop-logprob/models/<name>.npz

Sets:
  calib    base, base_rep (base scored again: replay noise), the 5 runs/loop-sft and 5 runs/loop-sft-qnorm checkpoints
  onestep  the 6 runs/loop-onestep checkpoints;  onestep2  the 4 runs/loop-onestep2 checkpoints (added later)
Per model, one bf16 forward (sdpa, flash kernel; lm_head output in fp32, log_softmax) over each fixed sequence:
  query    the 219 loop-context samples of runs/loop-attr-32k/query-pack.json (label 1 = loop, 0 = act), scope 'full'
           (exactly the target span of the attribution query): sum and count of log p(token)
  heldout  the 504 base samples of runs/loop-sft-eval/base on the 21 held-out contexts (same prompts and token ids):
           body = completion tokens from index 4 (after the template's empty think block):
             lp_sum, lp_n        log p(token) over the body
             b_sum, b_n          log p('</think>') at every reasoning position whose previous token is '.' (id 13; the
                                 model closes its reasoning after '.' in 446/453 closed base samples); reasoning =
                                 positions 5 .. first '</think>' after index 4 (inclusive) or the end
             b4_sum, b4_n        the same restricted to the first 4,096 body tokens (equal range for loop and act)
Nothing is labelled or aggregated here; scripts/loop_logprob_analysis.py does that.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

RUN = 'loop-logprob'
ENDTHINK, DOT = 151668, 13
CHUNK = 4096


def model_sets():
    base = str(ROOT / get(run_path('assets') / 'result.json')['model_path'])
    calib = {'base': base, 'base_rep': base}
    for c in ['top', 'bottom', 'random', 'random_len', 'top_short']:
        calib[f'sft1_{c}'] = str(run_path('loop-sft') / 'ckpt' / c)
    for c in ['top', 'top_s2', 'ctrl_a', 'ctrl_a_s2', 'ctrl_b']:
        calib[f'sftq_{c}'] = str(run_path('loop-sft-qnorm') / 'ckpt' / c)
    onestep = {f'one_{c}': str(run_path('loop-onestep') / 'ckpt' / c)
               for c in ['top', 'top_s2', 'ctrl_a', 'ctrl_b', 'random', 'bottom']}
    onestep2 = {f'one_{c}': str(run_path('loop-onestep2') / 'ckpt' / c) for c in ['ctrl_c', 'ctrl_d', 'band2', 'ctrl_band2']}
    hzstep = {f'one_{c}': str(run_path('loop-hzstep') / 'ckpt' / c) for c in ['hz_top', 'hz_ctrl', 'hz_bot']}
    return {'calib': calib, 'onestep': onestep, 'onestep2': onestep2, 'hzstep': hzstep}


def sequences():
    pack = get(run_path('loop-attr-32k') / 'query-pack.json')
    q = [s for s in pack['samples'] if s['kind'] == 'loop' and s['label'] in (0, 1)]
    assert len(q) == 219
    plan = get(run_path('loop-sft-eval') / 'base' / 'resample-plan.json')
    h = []
    for ctx in plan['contexts']:
        if ctx['split'] != 'heldout':
            continue
        d = run_path('loop-sft-eval') / 'base' / 'samples' / ctx['id']
        prompt = get(d / 'prompt.json')['prompt_token_ids']
        for j in range(ctx['n']):
            r = get(d / f's{j:03d}.json')
            assert r['seed'] == ctx['seed_base'] + j
            h.append({'id': f"{ctx['id']}/s{j:03d}", 'prompt': prompt, 'completion': r['completion_token_ids']})
    assert len(h) == 504
    return q, h


def score_one(model, torch, prompt, completion, spans, want_b):
    """log p of completion tokens in spans (completion-relative [a, b)); optional '</think>' log p after '.'."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    ids = torch.tensor(prompt + completion, device='cuda')[None]
    P = len(prompt)
    end = max(b for _, b in spans)
    with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        hidden = model.model(input_ids=ids[:, :P + end], use_cache=False).last_hidden_state[0]
        lp_sum, lp_n = 0.0, 0
        endthink = torch.empty(0, device='cuda')
        for a, b in spans:
            for c0 in range(a, b, CHUNK):
                c1 = min(b, c0 + CHUNK)
                logits = model.lm_head(hidden[P + c0 - 1:P + c1 - 1]).float()
                logp = torch.log_softmax(logits, -1)
                tgt = ids[0, P + c0:P + c1]
                lp_sum += float(logp.gather(1, tgt[:, None]).sum())
                lp_n += c1 - c0
                if want_b:
                    endthink = torch.cat([endthink, logp[:, ENDTHINK]])
    out = {'lp_sum': lp_sum, 'lp_n': lp_n}
    if want_b:
        a, b = spans[0]
        assert (a, b) == (4, len(completion)) and endthink.numel() == b - a
        comp = completion
        close = next((t for t in range(5, len(comp)) if comp[t] == ENDTHINK), len(comp) - 1)
        e = endthink.cpu().numpy().astype(np.float64)  # e[t - 4] = log p('</think>' at completion position t)
        pos = [t for t in range(5, close + 1) if comp[t - 1] == DOT]
        pos4 = [t for t in pos if t < 4 + 4096]
        out.update(b_sum=float(e[[t - 4 for t in pos]].sum()) if pos else 0.0, b_n=len(pos),
                   b4_sum=float(e[[t - 4 for t in pos4]].sum()) if pos4 else 0.0, b4_n=len(pos4),
                   closed=int(close < len(comp) - 1 or comp[-1] == ENDTHINK))
    return out


def main(set_name, worker, n_workers):
    import torch
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_tf32 = False
    models = model_sets()[set_name]
    names = [n for i, n in enumerate(models) if i % n_workers == worker]
    d = run_path(RUN) / 'models'
    d.mkdir(parents=True, exist_ok=True)
    q, h = sequences()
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
        model.config.use_cache = False
        res = {'q_lp_sum': [], 'q_lp_n': []}
        for k, s in enumerate(q):
            o = score_one(model, torch, s['prompt_ids'], s['completion_ids'], [tuple(x) for x in s['scopes']['full']], False)
            res['q_lp_sum'].append(o['lp_sum'])
            res['q_lp_n'].append(o['lp_n'])
            if k % 50 == 0:
                print('Q', name, k, round(-o['lp_sum'] / o['lp_n'], 5), round(time.time() - t0), flush=True)
        for k in ['lp_sum', 'lp_n', 'b_sum', 'b_n', 'b4_sum', 'b4_n', 'closed']:
            res[f'h_{k}'] = []
        for k, s in enumerate(h):
            o = score_one(model, torch, s['prompt'], s['completion'], [(4, len(s['completion']))], True)
            for kk, v in o.items():
                res[f'h_{kk}'].append(v)
            if k % 100 == 0:
                print('H', name, k, round(time.time() - t0), flush=True)
        tmp = d / f'{name}.partial.npz'
        np.savez(tmp, q_ids=np.array([s['id'] for s in q]), h_ids=np.array([s['id'] for s in h]), model_path=path,
                 **{k: np.array(v) for k, v in res.items()})
        os.replace(tmp, f)
        put(d / f'{name}.json', {'at': now(), 'model': name, 'path': path, 'seconds': round(time.time() - t0),
                                 'host': os.uname().nodename, 'gpu': torch.cuda.get_device_name()})
        print('DONE', name, round(time.time() - t0), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
