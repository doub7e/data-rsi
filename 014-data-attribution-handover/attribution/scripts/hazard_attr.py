"""LoRIF query gradients of the reasoning-close hazard (runs/loop-hazard-attr), in the format of contrast_attr.py.

    hazard_attr.py pack       (no GPU)  -> runs/loop-hazard-attr/query-pack.json
    hazard_attr.py grads      (B300)    -> runs/loop-hazard-attr/grads-b300/<j>.safetensors + .json
    then rescore_index.py loop-hazard-attr loop-hazard-attr-32k --index 32k --rows all   (same index and solve as
    runs/loop-attr-32k)

Why: runs/loop-logprob showed that the old target (token-mean log p of loop vs act continuations) does not move with
loop rate; runs/loop-hazard calibrates the integrated close hazard instead.  Per query sample j (the 219 labelled
samples of runs/loop-attr-32k on 11 query prefixes, unchanged token ids):
    W_j = completion positions t with 5 <= t <= close_j, t < 4100 and completion[t-1] == '.'
    L_j = -log sum_{t in W_j} p_theta('</think>' | completion[:t])        (scope 'hz4')
so -L_j is the per-sample term of Hq4 in scripts/loop_hazard_analysis.py.  The pack stores W_j as unit spans
[[t, t+1], ...] so the existing loaders and checks apply; the gradient is NOT the NLL of those tokens: it is the
gradient of L_j (the target is '</think>', not the token that was written), computed here.
Sign: row score S_ji = q_j^T (G^T G + lambda I)^{-1} g_i with q_j = grad L_j, g_i = grad of row i's mean token NLL.
S_ji > 0 means upweighting row i lowers L_j, i.e. raises the close hazard (fewer loops); loop-promoting rows have the
most negative mean score.
Model, projection and index identity as contrast_attr.py (B300 profile 'trajectory-b300').
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from common import CONFIG, get, now, progress, put, run_path, sha, state

RUN = 'loop-hazard-attr'
ENDTHINK, DOT, WIN = 151668, 13, 4100


def pack():
    src = get(run_path('loop-attr-32k') / 'query-pack.json')
    out = []
    for s in src['samples']:
        if not (s['kind'] == 'loop' and s['label'] in (0, 1)):
            continue
        c = s['completion_ids']
        close = next((t for t in range(5, len(c)) if c[t] == ENDTHINK), len(c) - 1)
        W = [t for t in range(5, close + 1) if t < WIN and c[t - 1] == DOT]
        assert W, s['id']
        out.append({k: s[k] for k in ['id', 'group', 'kind', 'label', 'j', 'prompt_ids', 'completion_ids']}
                   | {'scopes': {'hz4': [[t, t + 1] for t in W]}})
    assert len(out) == 219
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    assert not (d / 'query-pack.json').exists(), 'pack is frozen'
    put(d / 'query-pack.json', {'at': now(), 'definition': __doc__, 'source': 'runs/loop-attr-32k/query-pack.json',
                                'samples': out})
    print(len(out), 'samples; positions per sample min/median/max',
          *np.percentile([len(s['scopes']['hz4']) for s in out], [0, 50, 100]))


def hazard_vector(model, collector, names, ids, P, W):
    """grad of L = -logsumexp_t log p('</think>' | prefix ending at P+t-1), t in W (completion positions)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    collector.gradients.clear()
    end = P + max(W)                    # hidden index P+t-1 <= end-1
    x = torch.tensor(ids[:end], device='cuda', dtype=torch.long)[None]
    pos = torch.tensor([P + t - 1 for t in W], device='cuda')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
        leaf = hidden[0, pos].detach().requires_grad_(True)
        lp = F.log_softmax(model.lm_head(leaf).float(), -1)[:, ENDTHINK]
        loss = -torch.logsumexp(lp, 0)
        (g,) = torch.autograd.grad(loss, leaf)
        grad = torch.zeros_like(hidden)
        grad[0, pos] = g.to(grad.dtype)
        hidden.backward(grad)
    assert len(collector.gradients) == 252
    return torch.cat([collector.gradients[k].reshape(-1) for k in names]).cpu(), float(loss)


def grads():
    from attribution_compat import require_cuda_profile
    from behavior_scale_b300 import model_collector
    from completion_b300_attribution import INDEX
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    d = run_path(RUN)
    pf = d / 'query-pack.json'
    pk, psha = get(pf), sha(pf)
    require_cuda_profile('trajectory-b300')
    manifest = get(INDEX / 'manifest.json')
    assert manifest['num_examples'] == 9437
    layers = manifest['layers']
    names = [l['name'] for l in layers]
    D = sum(l['projected_input_dim'] * l['projected_output_dim'] for l in layers)
    model, collector, identity = model_collector(manifest)
    cache = d / 'grads-b300'
    cache.mkdir(exist_ok=True)
    state(RUN, 'running', 'b300_sample_gradients')
    for j, s in enumerate(pk['samples']):
        f = cache / f'{j:04d}.safetensors'
        mark = f.with_suffix('.json')
        if f.exists() and mark.exists() and get(mark)['sample_id'] == s['id'] and get(mark)['pack_sha256'] == psha:
            continue
        W = [a for a, b in s['scopes']['hz4']]
        g, loss = hazard_vector(model, collector, names, s['prompt_ids'] + s['completion_ids'], len(s['prompt_ids']), W)
        if not torch.isfinite(g).all() or g.numel() != D:
            raise ValueError(f"bad gradient {s['id']}")
        tmp = f.with_suffix('.partial')
        save_file({'hz4': g.float().contiguous()}, str(tmp))
        os.replace(tmp, f)
        put(mark, {'sample_id': s['id'], 'pack_sha256': psha, 'nll': {'hz4': loss}, 'ntok': {'hz4': len(W)}})
        progress(RUN, j + 1, len(pk['samples']), 'b300_sample_gradients', sample=s['id'])
        print('GRAD', j + 1, s['id'], round(loss, 4), len(W), flush=True)
    put(d / 'grads-b300.json', {'at': now(), 'pack_sha256': psha, 'identity': identity, 'samples': len(pk['samples'])})
    state(RUN, 'succeeded', 'b300_gradients_done', finished_at=now())


if __name__ == '__main__':
    {'pack': pack, 'grads': grads}[sys.argv[1]]()
