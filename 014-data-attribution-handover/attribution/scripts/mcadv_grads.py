"""Per-segment LoRIF query gradients of runs/loop-mcadv (see scripts/mcadv_probe.py), in the format of rescore_index.py.

    mcadv_grads.py <shard> <n_shards> [run]   (B300, profile 'trajectory-b300') -> runs/<run>/grads-b300/<j>.safetensors + .json
                                                 for the trajectories j with j % n_shards == shard (run default loop-mcadv;
                                                 runs/loop-reinforce uses the same code for its 'pi_seg0' scopes)

For trajectory j (prompt length P, completion y) and each segment k = [a, b) of its pack scopes:
    'pi_seg<k>'  = grad of -sum_{t in [a,b)} log pi(y_t | y_<t),  pi = the sampling policy of the rollouts:
                   s = z / 0.6; K = top-20 of s, then the nucleus of softmax(s[K]) at 0.95 (token kept iff the mass of
                   strictly more probable tokens is < 0.95, as vLLM); log pi(a) = s_a - logsumexp(s[K]) with K fixed.
                   Positions whose token falls outside K under this forward pass (bf16 differences from vLLM) are left
                   out and counted ('miss').
    'nll_seg<k>' = grad of -sum_{t in [a,b)} log p(y_t | y_<t) at T = 1 (secondary variant).
Sums, not means: one segment is one macro-action.  One forward per trajectory, one backward per scope over the shared
graph (validated by behavior_scale_b300.test_shared_backwards, thresholds as behavior_scale_b300).  Sign as every query of
rescore_index.py: S > 0 means upweighting the index row lowers the scope's loss (raises the segment's log pi).
"""
import os
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from common import CONFIG, get, now, put, run_path, sha

RUN = 'loop-mcadv'
TEMP, TOP_K, TOP_P, CHUNK = 0.6, 20, 0.95, 256


def head_grad(model, hidden, x, P, a, b, kind):
    grad = torch.zeros_like(hidden)
    total, miss = 0.0, 0
    for left in range(a, b, CHUNK):
        right = min(left + CHUNK, b)
        leaf = hidden[0, P + left - 1:P + right - 1].detach().requires_grad_(True)
        z = model.lm_head(leaf).float()
        tgt = x[0, P + left:P + right]
        if kind == 'nll':
            loss = F.cross_entropy(z, tgt, reduction='sum')
        else:
            s = z / TEMP
            topv, topi = s.topk(TOP_K, -1)                        # descending
            p = torch.softmax(topv.detach(), -1)
            keep = (torch.cumsum(p, -1) - p) < TOP_P
            inK = ((topi == tgt[:, None]) & keep).any(-1)
            lse = torch.logsumexp(topv.masked_fill(~keep, float('-inf')), -1)
            lp = s.gather(-1, tgt[:, None]).squeeze(-1) - lse
            loss = -(lp[inK]).sum()
            miss += int((~inK).sum())
        (g,) = torch.autograd.grad(loss, leaf)
        grad[0, P + left - 1:P + right - 1] = g.to(grad.dtype)
        total += float(loss)
    return grad, total, miss


def main(shard, n_shards, run=RUN):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from attribution_compat import require_cuda_profile
    from behavior_scale_b300 import model_collector, test_shared_backwards
    from completion_b300_attribution import INDEX
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    d = run_path(run)
    pf = d / 'query-pack.json'
    pk, psha = get(pf), sha(pf)
    require_cuda_profile('trajectory-b300')
    manifest = get(INDEX / 'manifest.json')
    assert manifest['num_examples'] == 9437
    names = [l['name'] for l in manifest['layers']]
    D = sum(l['projected_input_dim'] * l['projected_output_dim'] for l in manifest['layers'])
    model, collector, identity = model_collector(manifest)
    s0 = pk['samples'][0]
    check = test_shared_backwards(model, collector, s0['prompt_ids'] + s0['completion_ids'])
    ok = all(v['loss_abs_error'] <= 2e-5 and v['relative_l2'] <= 1e-4 and v['max_layer_relative_l2'] <= 1e-3 for v in check)
    print('SHARED_BACKWARD_CHECK', ok, check, flush=True)
    assert ok, 'shared-graph backward does not reproduce recomputation'
    cache = d / 'grads-b300'
    cache.mkdir(exist_ok=True)
    mine = [(j, s) for j, s in enumerate(pk['samples']) if j % n_shards == shard]
    for done, (j, s) in enumerate(mine):
        f = cache / f'{j:04d}.safetensors'
        mark = f.with_suffix('.json')
        if f.exists() and mark.exists() and get(mark)['sample_id'] == s['id'] and get(mark)['pack_sha256'] == psha:
            continue
        P = len(s['prompt_ids'])
        x = torch.tensor(s['prompt_ids'] + s['completion_ids'], device='cuda', dtype=torch.long)[None]
        scopes = list(s['scopes'].items())
        vals, nll, ntok, miss = {}, {}, {}, {}
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            hidden = model.model(input_ids=x, use_cache=False).last_hidden_state
            for i, (name, spans) in enumerate(scopes):
                (a, b), = spans
                collector.gradients.clear()
                grad, loss, m = head_grad(model, hidden, x, P, a, b, name.split('_')[0])
                hidden.backward(grad, retain_graph=i + 1 < len(scopes))
                assert len(collector.gradients) == 252
                g = torch.cat([collector.gradients[k].reshape(-1) for k in names]).cpu()
                if not torch.isfinite(g).all() or g.numel() != D:
                    raise ValueError(f"bad gradient {s['id']} {name}")
                vals[name] = g.float().contiguous()
                nll[name], ntok[name], miss[name] = loss, b - a - m, m
        collector.gradients.clear()
        del hidden
        tmp = f.with_suffix('.partial')
        save_file(vals, str(tmp))
        os.replace(tmp, f)
        put(mark, {'sample_id': s['id'], 'pack_sha256': psha, 'nll': nll, 'ntok': ntok, 'miss': miss})
        print('GRAD', done + 1, len(mine), j, s['id'], len(s['completion_ids']), {k: round(v, 2) for k, v in nll.items()}, 'miss', sum(miss.values()), flush=True)
    put(d / f'grads-b300-{shard}of{n_shards}.json', {'at': now(), 'pack_sha256': psha, 'identity': identity, 'samples': [j for j, _ in mine],
                                                     'shared_backward_check': check})
    print('GRADS_DONE', shard, n_shards, flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:4])
