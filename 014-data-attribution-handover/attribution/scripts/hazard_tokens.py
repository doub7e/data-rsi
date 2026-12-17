"""Per-token decomposition of the close-hazard LoRIF score of training rows (runs/hazard-tokens; B300, vLLM image).

    hazard_tokens.py   -> runs/hazard-tokens/{solve.json, calibration.json, rows/<row>.npz, check.json}

The hazard contrast is linear in the query gradients: c_i = sum_l <wbar_l, G_il>, wbar_l = (G_l^T G_l + damping_l)^{-1} qbar_l,
qbar = sum_j a_j q_j with a_j = -1/(11 |prefix(j)|) (scripts/hazard_attr_analysis.py), G_il = projected gradient of row
i's token-mean CE (stored as rank-4 factors in the 32K index), same damping rule as scripts/rescore_index.py.
The collector projects x -> x P and delta -> delta Q, so the projected gradient of any loss is P^T (dL/dW)^T Q and
<wbar_l, G_l> = <Q wbar_l^T P^T, dL/dW_l>.  Adding eps * x P wbar_l Q^T to the output of every projected linear layer
therefore changes log p(x_t) by eps * D_t + O(eps^2), and the full-projection score of row i is -(1/n_i) sum_t D_t
(n_i = its target tokens): -D_t / n_i is token t's share.  D_t = central difference over +-eps, fp32 weights, TF32 off.
Checks: (1) the solve reproduces runs/loop-hazard-attr-32k/contrast-hazard-exact.npy on all 9,437 rows;
(2) per row, the index code path (bf16 forward/backward, collector) gives s_full = sum_l <wbar_l, G_il> and, from its
seeded rank-4 factors, s_r4 (should match the stored c_i); (3) the decomposition sum vs s_full (finite differences)
and vs s_r4 / c_i (what the rank-4 storage changes).
Rows: hz_top and hz_bot of runs/loop-hzstep/plan.json, interleaved.  eps: calibrated once on the shortest row (largest tau = ||eps v|| in 1, 1/2, ... at which D(eps) and D(eps/2) agree:
row-sum within 0.2%, token r > 0.9999); the first 8 rows also store the eps/2 estimate.
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rescore_index as RI  # noqa: E402  (installs the lorif stub before the collector imports)
from attribution_compat import require_cuda_profile  # noqa: E402
from collect import Rows  # noqa: E402
from common import ROOT, get, now, progress, put, run_path, state  # noqa: E402
from lorif.factors import Factors  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402
from trajectory_b300_pilot import TrajectoryCollector, make_inputs, project  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

RUN = 'hazard-tokens'
CLOSE = 151668
EPS = [0.0]


def solve(dest):
    pack = get(run_path('loop-hazard-attr') / 'query-pack.json')
    q, meta, _ = RI.load_queries('loop-hazard-attr', dest)
    group = {s['id']: s['group'] for s in pack['samples']}
    g = defaultdict(list)
    for i, (sid, scope, _, _) in enumerate(meta):
        assert scope == 'hz4'
        g[group[sid]].append(i)
    a = torch.zeros(len(meta), dtype=torch.float64, device='cuda')
    for idx in g.values():
        a[idx] = -1.0 / len(idx) / len(g)
    qbar = a @ q
    del q
    index_dir, cfg_path = RI.INDEXES['32k']
    cfg_sha = RI.sha(cfg_path)
    manifest = get(index_dir / 'manifest.json')
    assert manifest['metadata']['index_config_sha256'] == cfg_sha and manifest['num_examples'] == RI.N
    factors = RI.load_index(index_dir, manifest, cfg_sha)
    mult = get(run_path('behavior-scale-b300') / 'curvature-summary.json')['options']['damping_multiplier']
    c = torch.zeros(RI.N, dtype=torch.float64, device='cuda')
    W, off, worst = {}, 0, 0.0
    for l in manifest['layers']:
        dim = l['projected_input_dim'] * l['projected_output_dim']
        G = factors.pop(l['name']).to(dtype=torch.float32).dense().flatten(1).double()
        gram = G.T @ G
        gram.diagonal().add_(float(torch.trace(gram)) * mult / dim)
        b = qbar[off:off + dim][:, None]
        w = torch.cholesky_solve(b, torch.linalg.cholesky(gram))
        worst = max(worst, float((gram @ w - b).norm() / b.norm()))
        c += (G @ w)[:, 0]
        W[l['name']] = w[:, 0].reshape(l['projected_input_dim'], l['projected_output_dim']).float()
        off += dim
        del G, gram
    assert off == len(qbar) and worst < 1e-7, worst
    c = c.cpu().numpy()
    ref = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    chk = {'max_abs_diff_over_max_abs': float(np.abs(c - ref).max() / np.abs(ref).max()),
           'pearson': float(np.corrcoef(c, ref)[0, 1]), 'solve_residual_max': worst, 'prefixes': len(g)}
    put(dest / 'solve.json', {'at': now(), 'check1': chk})
    print('SOLVE', chk, flush=True)
    assert chk['max_abs_diff_over_max_abs'] < 1e-3 and chk['pearson'] > 0.9999, chk
    return W, c


def logps(model, ids, spans, eps):
    EPS[0] = eps
    x = torch.tensor(ids, device='cuda', dtype=torch.long)[None]
    pos = torch.cat([torch.arange(a, b) for a, b in spans]).cuda()
    lp = torch.empty(len(pos), dtype=torch.float64, device='cuda')
    lc = torch.empty_like(lp)
    with torch.no_grad(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0]
        for k in range(0, len(pos), 2048):
            pp = pos[k:k + 2048]
            ls = torch.log_softmax(model.lm_head(h[pp - 1]).float(), -1)
            lp[k:k + 2048] = ls.gather(1, x[0, pp][:, None])[:, 0].double()
            lc[k:k + 2048] = ls[:, CLOSE].double()
        del h
    EPS[0] = 0.0
    return lp, lc, pos


def main():
    # fp32 attention needs the memory-efficient kernel, which rejects grouped-query inputs (32 query vs 8 kv heads):
    # make transformers repeat the kv heads instead of passing enable_gqa (identical maths).
    import transformers.integrations.sdpa_attention as SA
    if hasattr(SA, 'use_gqa_in_sdpa'):
        SA.use_gqa_in_sdpa = lambda *a, **k: False
    print('GQA_PATCH', hasattr(SA, 'use_gqa_in_sdpa'), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(4)
    identity = require_cuda_profile('trajectory-b300')
    dest = run_path(RUN)
    (dest / 'rows').mkdir(parents=True, exist_ok=True)
    state(RUN, 'running', 'solve', gpu=identity['gpu_name'], started_at=now())
    W, c_all = solve(dest)
    path = ROOT / get(run_path('assets') / 'result.json')['model_path']
    m16 = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True, attn_implementation='sdpa').cuda()
    m16.requires_grad_(False)
    m16.enable_input_require_grads()
    m16.config.use_cache = False
    m16.gradient_checkpointing_disable()
    m16.eval()
    col = TrajectoryCollector(m16)
    assert col.projection_hashes == get(ROOT / 'configs/trajectory-index.json')['projection_sha256_by_module']
    m32 = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True, attn_implementation='sdpa').cuda()
    m32.requires_grad_(False)
    m32.config.use_cache = False
    m32.eval()
    mods = dict(m32.named_modules())
    vnorm2 = 0.0
    for name, (p, qm) in col.projections.items():
        P, Qm, Wb = p.float(), qm.float(), W[name].cuda()
        vnorm2 += float((Wb * ((P.T @ P) @ Wb @ (Qm.T @ Qm))).sum())

        def hook(module, args, out, P=P, Wb=Wb, QT=Qm.T.contiguous()):
            if EPS[0] == 0.0:
                return None
            return out + EPS[0] * (((args[0] @ P) @ Wb) @ QT)
        mods[name].register_forward_hook(hook)
    vnorm = vnorm2 ** 0.5
    plan = get(run_path('trajectory-index-32k') / 'truncation-plan.json')
    aff = {x['row']: x for x in plan['affected']}
    rows = Rows()
    spans = defaultdict(list)
    for t in rows.turns:
        spans[t['row']].append((t['start'], t['end']))

    def row_input(r):
        ids = rows.table['ids'][r].as_py()
        if r in aff:
            a = aff[r]
            new = [t for lo, hi in a['segments'] for t in ids[lo:hi]]
            return new, [tuple(x) for x in a['spans']], [(new, [tuple(x) for x in a['spans']])]
        sp = sorted(spans[r])
        inputs = make_inputs(rows, r, sp, 40960)
        assert len(inputs) == 1 and inputs[0][0] == ids[:sp[-1][1]]
        return ids[:sp[-1][1]], [tuple(x) for x in inputs[0][1]], inputs

    hz = get(run_path('loop-hzstep') / 'plan.json')['conditions']
    order = [r for pair in zip(hz['hz_top'], hz['hz_bot']) for r in pair]
    arm = {r: 'hz_top' for r in hz['hz_top']} | {r: 'hz_bot' for r in hz['hz_bot']}
    # eps calibration on the shortest row: largest eps at which D(eps) and D(eps/2) agree
    calf = dest / 'calibration.json'
    if calf.exists():
        eps = get(calf)['eps']
    else:
        r0 = min(order, key=lambda r: len(row_input(r)[0]))
        ids, sp, _ = row_input(r0)
        trials, eps = [], None
        for tau in [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625]:
            e = tau / vnorm
            D1 = (logps(m32, ids, sp, e)[0] - logps(m32, ids, sp, -e)[0]) / (2 * e)
            D2 = (logps(m32, ids, sp, e / 2)[0] - logps(m32, ids, sp, -e / 2)[0]) / e
            s1, s2 = float(D1.sum()), float(D2.sum())
            corr = float(torch.corrcoef(torch.stack([D1, D2]))[0, 1])
            trials.append({'tau': tau, 'eps': e, 'sum_D_eps': s1, 'sum_D_half': s2, 'rel_sum_diff': abs(s1 - s2) / max(abs(s2), 1e-30),
                           'token_corr': corr, 'max_abs_logp_change': float((D1 * e).abs().max())})
            print('CAL', trials[-1], flush=True)
            if eps is None and trials[-1]['rel_sum_diff'] < 0.002 and corr > 0.9999:
                eps = e
                break
        assert eps is not None, trials
        put(calf, {'at': now(), 'row': int(r0), 'tokens': len(ids), 'v_norm': vnorm, 'eps': eps, 'trials': trials})
    state(RUN, 'running', 'rows', eps=eps)
    t0 = time.time()
    for k, r in enumerate(order):
        f = dest / 'rows' / f'{r}.npz'
        if f.exists():
            continue
        ids, sp, inputs = row_input(r)
        lpp, lcp, pos = logps(m32, ids, sp, eps)
        lpm, lcm, _ = logps(m32, ids, sp, -eps)
        D = (lpp - lpm) / (2 * eps)
        n = len(pos)
        extra = {}
        if k < 8:  # linearity on long rows: the same estimate at eps/2
            Dh = (logps(m32, ids, sp, eps / 2)[0] - logps(m32, ids, sp, -eps / 2)[0]) / eps
            extra = {'s_dec_half_eps': float(-Dh.sum() / n), 'token_corr_half_eps': float(torch.corrcoef(torch.stack([D, Dh]))[0, 1])}
        loss, count = project(m16, col, inputs)
        assert count == n
        s_full = sum(float((W[nm].cuda() * col.gradients[nm].float()).sum()) for nm in W)
        fac = col.factors(4)
        s_r4 = sum(float((W[nm].cuda() * Factors(fac[nm][0][None].float(), fac[nm][1][None].float()).dense()[0].cuda()).sum()) for nm in W)
        col.gradients.clear()
        np.savez(dest / 'rows' / f'{r}.partial.npz', pos=pos.cpu().numpy().astype(np.int32),
                 tok=np.asarray(ids, np.int32)[pos.cpu().numpy()], D=D.cpu().numpy(),
                 lp=((lpp + lpm) / 2).cpu().numpy().astype(np.float32), lclose=((lcp + lcm) / 2).cpu().numpy().astype(np.float32),
                 n=n, s_dec=float(-D.sum() / n), s_full=s_full, s_r4=s_r4, c_stored=float(c_all[r]), nll=loss, arm=arm[r], **extra)
        (dest / 'rows' / f'{r}.partial.npz').replace(f)
        print('ROW', k, r, arm[r], n, round(float(-D.sum() / n), 3), round(s_full, 3), round(s_r4, 3), round(float(c_all[r]), 3),
              round(time.time() - t0), extra, flush=True)
        progress(RUN, k + 1, len(order), 'rows')
    res = [np.load(dest / 'rows' / f'{r}.npz') for r in order]
    a = {k: np.array([float(z[k]) for z in res]) for k in ['s_dec', 's_full', 's_r4', 'c_stored']}

    def cmp(x, y):
        return {'pearson': float(np.corrcoef(a[x], a[y])[0, 1]), 'slope': float(np.polyfit(a[y], a[x], 1)[0]),
                'max_abs_diff_over_max_abs': float(np.abs(a[x] - a[y]).max() / np.abs(a[y]).max())}
    put(dest / 'check.json', {'at': now(), 'rows': len(order), 'eps': eps, 'v_norm': vnorm,
                              'dec_vs_full': cmp('s_dec', 's_full'), 'dec_vs_stored': cmp('s_dec', 'c_stored'),
                              'full_vs_stored': cmp('s_full', 'c_stored'), 'r4_vs_stored': cmp('s_r4', 'c_stored')})
    print('CHECK', get(dest / 'check.json'), flush=True)
    state(RUN, 'succeeded', 'complete', finished_at=now())


if __name__ == '__main__':
    main()
