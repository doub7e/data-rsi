"""Why the Adam reproduction misses the saved one-step checkpoints (V2 of runs/sgd-adam-step; B300, vLLM image).

    sgd_adam_v2_diag.py <arm>[,<arm>...]   -> runs/sgd-adam-step/v2-diag/<arm>.json

Observed (scripts/sgd_adam_step.py measure): bf16(theta + A(g)) from the fp32 sum of per-row bf16 gradients matches the
saved LLaMA-Factory checkpoint on ~73% of the weights changed by either, and the saved change has the sign of -g on ~84%
of its changed weights, for every arm alike, while loss and ||g|| agree.
Hypothesis: the LLaMA-Factory step used a noisy gradient.  DeepSpeed ZeRO-3 with bf16 and no data_types.grad_accum_dtype
(configs/reproduction-zero3.json) reduces each micro-batch gradient over the 2 ranks in bf16 and accumulates the 64
micro-steps in a bf16 buffer; where the 128 per-row gradients cancel, the rounding of the partial sums decides the
sign that the first Adam step applies at full size (lr sign(g)).
Test, on every STRIDE-th element of every parameter (a uniform systematic sample):
  per-row bf16 gradients G[r] (same forward/backward as sgd_adam_step.batch_gradient; lm_head row gradient rounded once)
  g32           fp32 sum of G (what sgd_adam_step uses)
  ds(order)     DeepSpeed pipeline: red_k = bf16(G[rank0[k]] + G[rank1[k]]), buf = bf16(buf + red_k), k = 0..63
                (pre-division by the world size and the x2 token-mean scaling are exact powers of two and omitted)
                orders: the runs' own (runs/sgd-adam-step/v2-diag/lf-order.json, real accelerate sampler, seed 42/43)
                and 4 random ones; plus ds_fp32acc(own order): bf16 reduction, fp32 accumulation
  each -> predicted weights bf16(theta + A), A = -lr g/(|g|+eps) - lr wd theta (no decay on norm weights)
Compared with each other and with the saved checkpoint(s) at the sampled elements: equal on the union of changed
weights, sign agreement where both changed, saved-changed sign vs -g; stratified by the cancellation ratio
rho = |sum_r G_r| / sqrt(sum_r G_r^2).  For top the seed-43 replicate top_s2 (same rows, same file order) gives LF's own
reproducibility, also on all weights.  Norm ratio ||ds|| / ||g32|| on the sample vs the logged grad_norm / ||g||.
Prediction if the hypothesis holds: saved vs g32 ~ ds(random order) vs g32 (~73% / ~84%); the runs' own order brings
saved and ds much closer than random orders do; top vs top_s2 ~ ds(order a) vs ds(order b).
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sgd_adam_step as S  # noqa: E402
from attribution_compat import require_cuda_profile  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

STRIDE = 97
TWIN = {'top': 'top_s2'}
SEED = {'top_s2': 43}            # every other one-step run: seed 42, 2 ranks x 64 micro-steps
RHO_EDGES = [0, 0.25, 0.5, 1, 2, 4, 1e9]
BF = torch.bfloat16


def per_row_grads(model, rows, row_input, idx, names):
    inputs = [row_input(r) for r in rows]
    N = sum(b - a for _, sp in inputs for a, b in sp)
    params = dict(model.named_parameters())
    K = sum(len(idx[n]) for n in names)
    G = torch.empty(len(rows), K, dtype=BF, device='cuda')
    W = model.lm_head.weight
    model.train()
    loss_sum, t0 = 0.0, time.time()
    for k, (ids, sp) in enumerate(inputs):
        x = torch.tensor(ids, device='cuda', dtype=torch.long)[None]
        pos = torch.cat([torch.arange(a, b) for a, b in sp]).cuda()
        gW = torch.zeros(W.shape, dtype=torch.float32, device='cuda')
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            hl = h.detach().requires_grad_(True)
            gh = torch.zeros_like(hl)
            for c in range(0, len(pos), 2048):
                pp = pos[c:c + 2048]
                loss = F.cross_entropy(model.lm_head(hl[0, pp - 1]).float(), x[0, pp], reduction='sum') / N
                gw, ghl = torch.autograd.grad(loss, [W, hl])
                gW += gw.float()
                gh += ghl
                loss_sum += float(loss)
            h.backward(gh)
        off = 0
        for n in names:
            gr = gW.to(BF) if n == 'lm_head.weight' else params[n].grad
            m = len(idx[n])
            if gr is not None:
                G[k, off:off + m] = gr.reshape(-1)[idx[n]]
            else:
                G[k, off:off + m] = 0
            off += m
        for p in params.values():
            p.grad = None
        del h, hl, gh, gW
        if k % 16 == 0:
            print('GRAD', k, len(ids), round(time.time() - t0), flush=True)
    model.eval()
    return G, loss_sum, N


def ds_pipeline(G, r0, r1, acc_dtype=BF):
    buf = None
    for a, b in zip(r0, r1):
        red = (G[a].float() + G[b].float()).to(BF)
        buf = red.to(acc_dtype) if buf is None else (buf.float() + red.float()).to(acc_dtype)
    return buf.float()


def predicted(g, th, decay):
    A = -S.LR * g / (g.abs() + S.EPS) - decay * (S.LR * S.WD) * th
    return (th + A).to(BF)


def compare(x, y, base):
    cx, cy = x != base, y != base
    u, both = cx | cy, cx & cy
    sx, sy = torch.sign(x.float() - base.float()), torch.sign(y.float() - base.float())
    return {'frac_changed_x': float(cx.float().mean()), 'frac_changed_y': float(cy.float().mean()),
            'equal_on_union_of_changed': float(((x == y) & u).sum()) / max(float(u.sum()), 1),
            'sign_agree_both_changed': float(((sx == sy) & both).sum()) / max(float(both.sum()), 1)}


def sign_vs_g(saved, base, g):
    ch = saved != base
    return float((ch & (torch.sign(saved.float() - base.float()) == -torch.sign(g))).sum()) / max(float(ch.sum()), 1)


def by_rho(rho, base, pairs):
    """mismatch of update sign (x vs y) on elements changed in x, per cancellation-ratio bin"""
    out = []
    for lo, hi in zip(RHO_EDGES[:-1], RHO_EDGES[1:]):
        m = (rho >= lo) & (rho < hi)
        row = {'rho_lo': lo, 'rho_hi': hi, 'frac_of_sample': float(m.float().mean())}
        for tag, (x, y) in pairs.items():
            ch = m & (x != base)
            sx, sy = torch.sign(x.float() - base.float()), torch.sign(y.float() - base.float())
            row[tag] = {'n_changed': int(ch.sum()), 'sign_mismatch': float((ch & (sx != sy)).sum()) / max(float(ch.sum()), 1)}
        out.append(row)
    return out


def saved_sample(ckpt, names, idx):
    from safetensors import safe_open
    wm = get(Path(ckpt) / 'model.safetensors.index.json')['weight_map']
    parts = {}
    files = defaultdict(list)
    for n in names:
        files[wm[n]].append(n)
    for f, ns in files.items():
        with safe_open(str(Path(ckpt) / f), 'pt', device='cuda') as fh:
            for n in ns:
                parts[n] = fh.get_tensor(n).reshape(-1)[idx[n]].clone()
    return torch.cat([parts[n] for n in names])


def full_pair(ckpt_a, ckpt_b, base_params):
    """LF's own reproducibility on all weights: saved top vs saved top_s2"""
    from safetensors import safe_open
    wa = get(Path(ckpt_a) / 'model.safetensors.index.json')['weight_map']
    wb = get(Path(ckpt_b) / 'model.safetensors.index.json')['weight_map']
    c = defaultdict(float)
    for n, p in base_params.items():
        with safe_open(str(Path(ckpt_a) / wa[n]), 'pt', device='cuda') as fa, safe_open(str(Path(ckpt_b) / wb[n]), 'pt', device='cuda') as fb:
            a, b = fa.get_tensor(n), fb.get_tensor(n)
        base = p.detach()
        ca, cb = a != base, b != base
        u, both = ca | cb, ca & cb
        c['numel'] += base.numel()
        c['a_changed'] += float(ca.sum())
        c['b_changed'] += float(cb.sum())
        c['union'] += float(u.sum())
        c['union_equal'] += float(((a == b) & u).sum())
        c['both'] += float(both.sum())
        c['both_sign_agree'] += float(((torch.sign(a.float() - base.float()) == torch.sign(b.float() - base.float())) & both).sum())
        del a, b
    return {'frac_changed_a': c['a_changed'] / c['numel'], 'frac_changed_b': c['b_changed'] / c['numel'],
            'equal_on_union_of_changed': c['union_equal'] / c['union'], 'sign_agree_both_changed': c['both_sign_agree'] / c['both']}


def main(arms):
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(S.RUN) / 'v2-diag'
    order = get(dest / 'lf-order.json')['orders']
    model, _ = S.load_model()
    params = dict(model.named_parameters())
    names = list(params)
    idx = {n: torch.arange(0, p.numel(), STRIDE, device='cuda') for n, p in params.items()}
    base = torch.cat([params[n].detach().reshape(-1)[idx[n]] for n in names])
    th = base.float()
    decay = torch.cat([torch.full((len(idx[n]),), 0.0 if S.no_decay(n) else 1.0, device='cuda') for n in names])
    K = base.numel()
    print('SAMPLE', K, 'of', sum(p.numel() for p in params.values()), flush=True)
    row_input = S.row_loader()
    for arm in arms:
        t0 = time.time()
        # train.jsonl order = the indices the sampler draws (lf-order.json)
        rows = [json.loads(x)['row'] for x in open(run_path(S.ARMS[arm]) / 'data' / arm / 'train.jsonl')]
        assert sorted(rows) == sorted(S.arm_rows(arm)), arm
        G, loss, N = per_row_grads(model, rows, row_input, idx, names)
        lf = S.lf_record(arm)
        g32 = torch.zeros(K, device='cuda')
        sq = torch.zeros(K, device='cuda')
        for r in range(len(rows)):
            gr = G[r].float()
            g32 += gr
            sq += gr * gr
        rho = g32.abs() / sq.sqrt().clamp_min(1e-30)
        del sq, gr
        rec = {'arm': arm, 'host': os.uname().nodename, 'gpu': identity['gpu_name'], 'stride': STRIDE, 'sample_size': K,
               'loss': loss, 'target_tokens': N, 'lf': lf, 'seconds_grad': round(time.time() - t0)}
        own = order[str(SEED.get(arm, 42))]
        grads = {'g32': g32, 'ds_own': ds_pipeline(G, own['rank0'], own['rank1']),
                 'ds_fp32acc_own': ds_pipeline(G, own['rank0'], own['rank1'], torch.float32)}
        gen = torch.Generator().manual_seed(0)
        for i in range(4):
            p = torch.randperm(len(rows), generator=gen).tolist()
            grads[f'ds_rand{i}'] = ds_pipeline(G, p[0::2], p[1::2])
        if arm in TWIN:
            o2 = order[str(SEED.get(TWIN[arm], 42))]
            grads['ds_twin_order'] = ds_pipeline(G, o2['rank0'], o2['rank1'])
        n32 = float(g32.double().norm())
        rec['grad'] = {k: {'norm_ratio_vs_g32': float(v.double().norm()) / n32,
                           'cos_vs_g32': float((v.double() * g32).sum()) / (float(v.double().norm()) * n32),
                           'sign_agree_vs_g32_nonzero': float(((torch.sign(v) == torch.sign(g32)) & (g32 != 0)).sum()) / float((g32 != 0).sum())}
                       for k, v in grads.items()}
        rec['lf_grad_norm_over_full_g'] = None
        f = run_path(S.RUN) / 'arms' / f'{arm}.json'
        if f.exists():
            rec['lf_grad_norm_over_full_g'] = lf['grad_norm'] / get(f)['grad_norm']
        W = {k: predicted(v, th, decay) for k, v in grads.items()}
        W['saved'] = saved_sample(lf['ckpt'], names, idx)
        if arm in TWIN:
            W['saved_twin'] = saved_sample(str(Path(lf['ckpt']).parent / TWIN[arm]), names, idx)
        pairs = [('saved', 'g32'), ('ds_own', 'g32'), ('ds_rand0', 'g32'), ('ds_rand1', 'g32'), ('ds_fp32acc_own', 'g32'),
                 ('saved', 'ds_own'), ('saved', 'ds_fp32acc_own'), ('saved', 'ds_rand0'), ('saved', 'ds_rand1'),
                 ('saved', 'ds_rand2'), ('saved', 'ds_rand3'), ('ds_rand0', 'ds_rand1'), ('ds_rand2', 'ds_rand3'),
                 ('ds_own', 'ds_rand0')]
        if arm in TWIN:
            pairs += [('saved', 'saved_twin'), ('saved_twin', 'g32'), ('saved_twin', 'ds_twin_order'), ('saved_twin', 'ds_own'),
                      ('ds_own', 'ds_twin_order')]
        rec['pairs'] = {f'{a}|{b}': compare(W[a], W[b], base) for a, b in pairs}
        rec['saved_changed_sign_matches_minus_g'] = {k: sign_vs_g(W['saved'], base, v) for k, v in grads.items()}
        rec['by_rho'] = by_rho(rho, base, {'saved_vs_g32': (W['saved'], W['g32']), 'ds_rand0_vs_g32': (W['ds_rand0'], W['g32']),
                                           'ds_own_vs_g32': (W['ds_own'], W['g32']), 'saved_vs_ds_own': (W['saved'], W['ds_own']),
                                           'saved_vs_ds_rand0': (W['saved'], W['ds_rand0'])})
        if arm in TWIN:
            rec['full_saved_vs_twin'] = full_pair(lf['ckpt'], str(Path(lf['ckpt']).parent / TWIN[arm]), params)
        rec['seconds'] = round(time.time() - t0)
        rec['at'] = now()
        put(dest / f'{arm}.json', rec)
        print('DIAG', arm, json.dumps({'grad': rec['grad'], 'pairs': rec['pairs'],
                                       'full_saved_vs_twin': rec.get('full_saved_vs_twin')}), flush=True)
        del G, grads, W
        torch.cuda.empty_cache()
    print('JOB_DONE', arms, flush=True)


if __name__ == '__main__':
    main(sys.argv[1].split(','))
