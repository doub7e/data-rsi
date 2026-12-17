"""Feasibility of a learned critic for a general (label-only) pathwise query (criteria frozen in runs/loop-critic/run.json).

Why: label-only policy-gradient queries are variance-limited at the row level (runs/loop-mcadv-32k, runs/loop-reinforce-32k:
per-trajectory score vectors are orthogonal, E[grad log pi] = 0).  An all-action query
L_t = -sum_a pi_theta(a|s_t) stopgrad(Qhat(s_t, a)) needs action values for many candidates; a critic on the frozen model's
hidden states could supply Qhat(s, a) = Vhat(s + a) cheaply.  Before building that, test whether such a critic predicts the
turn-level outcome beyond the context's base rate.

    critic_probe.py extract  (B300)  -> runs/loop-critic/hidden.npz: for the 1,224 trajectories of runs/loop-reinforce
                                        (prompt + first <= 512 completion tokens), hidden states at completion prefix lengths
                                        t in {0, 32, 64, 128, 256, 384, 512} (t <= n; t = 0 is the last prompt token), at the
                                        final norm (what lm_head reads) and at layer 18 of 36; fp16
    critic_probe.py analyze  (CPU)   -> runs/loop-critic/result.json, result.txt

Critic: ridge regression of the residual R - V0_loo on the hidden state (standardised features, lambda chosen by inner CV
from a fixed grid), cross-fitted in 5 folds that split trajectories WITHIN each context (so the critic must explain
within-context outcome variation).  Metrics are free of the context base rate (and of the label dependence of the
leave-one-out V0): pooled within-context Pearson of the cross-fitted prediction with R (both centred per context) and the
mean per-context AUROC.  Reference: the MC value from 8 rollouts at t = 512 (runs/loop-mcadv), on the same trajectories.
Decision at t = 512 on that subset (best of the two layers): K1 critic corr >= 0.5 x MC-8 corr and >= 0.2; K2 >= 0.1;
K3 otherwise; K1/K2 also require the corr to exceed the 95th percentile of a within-context permutation null (hidden states
shuffled among the context's trajectories, 20 draws, max over the two layers).  Secondary: leave-context-out folds (generalisation to unseen prompts), the curve over t.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

RUN = 'loop-critic'
TS = [0, 32, 64, 128, 256, 384, 512]
MID = 18


def extract():
    import torch
    from transformers import AutoModelForCausalLM
    from torch.nn.attention import SDPBackend, sdpa_kernel
    d = run_path(RUN)
    pk = get(run_path('loop-reinforce') / 'query-pack.json')
    assets = get(run_path('assets') / 'result.json')
    model = AutoModelForCausalLM.from_pretrained(ROOT / assets['model_path'], dtype=torch.bfloat16, local_files_only=True,
                                                 attn_implementation='sdpa').cuda().eval()
    assert model.config.num_hidden_layers == 36
    n = len(pk['samples'])
    H = {k: np.full((n, len(TS), model.config.hidden_size), np.nan, np.float16) for k in ('final', f'layer{MID}')}
    for j, s in enumerate(pk['samples']):
        P = len(s['prompt_ids'])
        x = torch.tensor(s['prompt_ids'] + s['completion_ids'], device='cuda')[None]
        with torch.no_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            out = model.model(input_ids=x, use_cache=False, output_hidden_states=True)
        for i, t in enumerate(TS):
            if t <= len(s['completion_ids']):
                pos = P + t - 1                          # hidden state after reading y_<t (t = 0: last prompt token)
                H['final'][j, i] = out.last_hidden_state[0, pos].float().cpu().numpy()
                H[f'layer{MID}'][j, i] = out.hidden_states[MID][0, pos].float().cpu().numpy()
        if j % 100 == 0:
            print('EXTRACT', j, n, flush=True)
    np.savez(d / 'hidden.partial.npz', ids=np.array([s['id'] for s in pk['samples']]), ts=np.array(TS), **H)
    (d / 'hidden.partial.npz').rename(d / 'hidden.npz')
    print('EXTRACT_DONE', n, flush=True)


def auroc(score, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    r = np.argsort(np.argsort(score, kind='mergesort'), kind='mergesort') + 1.0
    for v in np.unique(score):                       # midranks
        m = score == v
        r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def ridge_cv(X, y, folds, grid=(1e1, 1e2, 1e3, 1e4, 1e5)):
    """Cross-fitted kernel (dual) ridge predictions on standardised features; lambda by inner 4-fold CV on each
    training part.  One Gram matrix per outer fold; inner folds and lambdas reuse its slices."""
    pred = np.full(len(y), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = (X - mu) / sd
        K = Z @ Z[tr].T                                  # rows: all, columns: training part
        Ktt, yt = K[tr], y[tr]
        inner = np.arange(tr.sum()) % 4
        best, best_err = None, np.inf
        for lam in grid:
            err = 0.0
            for g in range(4):
                a, b = inner != g, inner == g
                alpha = np.linalg.solve(Ktt[np.ix_(a, a)] + lam * np.eye(a.sum()), yt[a] - yt[a].mean())
                err += ((Ktt[np.ix_(b, a)] @ alpha + yt[a].mean() - yt[b]) ** 2).sum()
            if err < best_err:
                best, best_err = lam, err
        alpha = np.linalg.solve(Ktt + best * np.eye(len(Ktt)), yt - yt.mean())
        pred[te] = K[te] @ alpha + yt.mean()
    return pred


def analyze():
    d = run_path(RUN)
    z = np.load(d / 'hidden.npz')
    pk = get(run_path('loop-reinforce') / 'query-pack.json')
    meta = {s['id']: s for s in pk['samples']}
    ids = [str(s) for s in z['ids']]
    R = np.array([meta[i]['R'] for i in ids], float)
    V0 = np.array([meta[i]['V0_loo'] for i in ids])
    G = np.array([meta[i]['group'] for i in ids])
    rng = np.random.default_rng(20261208)
    within = np.zeros(len(ids), int)
    for g in np.unique(G):
        idx = np.where(G == g)[0]
        within[rng.permutation(idx)] = np.arange(len(idx)) % 5
    ctx_fold = {g: k % 5 for k, g in enumerate(rng.permutation(np.unique(G)))}
    across = np.array([ctx_fold[g] for g in G])

    def metrics(pred, mask):
        """Base-rate-free: pooled within-context Pearson (both centred per context) and mean per-context AUROC."""
        pc, rc, au = [], [], []
        for g in np.unique(G[mask]):
            m = mask & (G == g)
            pc.append(pred[m] - pred[m].mean())
            rc.append(R[m] - R[m].mean())
            a = auroc(pred[m], R[m])
            if not np.isnan(a):
                au.append(a)
        pc, rc = np.concatenate(pc), np.concatenate(rc)
        return {'within_corr': float(pc @ rc / np.sqrt((pc @ pc) * (rc @ rc))), 'within_ctx_auroc': float(np.mean(au)), 'n': int(mask.sum()), 'contexts_auroc': len(au)}
    vals = get(run_path('loop-mcadv') / 'values.json')['samples']
    ref_id = {f"resample/{k}": v for k, v in vals.items()}
    sel = np.array([i in ref_id and len(ref_id[i]['V']['all']) > 1 for i in ids])   # MC value at t = 512 exists
    mc = np.array([ref_id[i]['V']['all'][1] if s else np.nan for i, s in zip(ids, sel)])
    out = {'at': now(), 'definition': __doc__, 'by_layer': {}, 'reference_mc512': metrics(np.where(sel, mc, 0.0), sel)}
    i512 = TS.index(512)
    for layer in ('final', f'layer{MID}'):
        X = z[layer].astype(np.float64)
        res = {}
        for i, t in enumerate(TS):
            m = ~np.isnan(X[:, i, 0])           # trajectories shorter than t are excluded at that t
            row = {}
            for name, folds in (('within_context', within), ('leave_context_out', across)):
                p = np.full(len(ids), np.nan)
                p[m] = ridge_cv(X[m, i], (R - V0)[m], folds[m])
                row[name] = metrics(np.nan_to_num(p), m)
                if i == i512 and name == 'within_context':
                    row['on_mc_subset'] = metrics(np.nan_to_num(p), m & sel)
            res[t] = row
        out['by_layer'][layer] = res
    ref = out['reference_mc512']['within_corr']
    best_layer = max(('final', f'layer{MID}'), key=lambda l: out['by_layer'][l][512]['on_mc_subset']['within_corr'])
    best = out['by_layer'][best_layer][512]['on_mc_subset']['within_corr']
    # permutation null for the decision statistic: hidden states shuffled within context (20 draws, both layers, max taken)
    m = ~np.isnan(z['final'][:, i512, 0].astype(np.float64))
    null = []
    prng = np.random.default_rng(7)
    for _ in range(20):
        perm = np.arange(len(ids))
        for g in np.unique(G):
            idx = np.where(m & (G == g))[0]
            perm[idx] = prng.permutation(idx)
        vals_ = []
        for layer in ('final', f'layer{MID}'):
            X = z[layer][:, i512].astype(np.float64)[perm]
            p = np.full(len(ids), np.nan)
            p[m] = ridge_cv(X[m], (R - V0)[m], within[m])
            vals_.append(metrics(np.nan_to_num(p), m & sel)['within_corr'])
        null.append(max(vals_))
    p95 = float(np.quantile(null, 0.95))
    out['permutation_null'] = {'draws': null, 'p95': p95}
    out['decision'] = ('K1' if best >= 0.5 * ref and best >= 0.2 and best > p95 else 'K2' if best >= 0.1 and best > p95 else 'K3')
    out['decision_inputs'] = {'best_layer': best_layer, 'critic512_within_corr_on_mc_subset': best, 'mc8_within_corr': ref, 'null_p95': p95}
    put(d / 'result.json', out)
    lines = [f"loop-critic  {out['at']}  decision {out['decision']}  (critic t=512 [{best_layer}] within-context corr {best:.3f} vs MC-8 value {ref:.3f}, permutation null p95 {p95:.3f}, "
             f"on the same {out['reference_mc512']['n']} trajectories; MC-8 AUROC {out['reference_mc512']['within_ctx_auroc']:.3f})"]
    for layer in ('final', f'layer{MID}'):
        for t in TS:
            r = out['by_layer'][layer][t]
            lines.append(f"  {layer:<8} t={t:<4} n={r['within_context']['n']:<5} within-ctx folds: corr {r['within_context']['within_corr']:+.3f} AUROC {r['within_context']['within_ctx_auroc']:.3f}   "
                         f"leave-ctx-out: corr {r['leave_context_out']['within_corr']:+.3f} AUROC {r['leave_context_out']['within_ctx_auroc']:.3f}"
                         + (f"   [MC subset corr {r['on_mc_subset']['within_corr']:+.3f} AUROC {r['on_mc_subset']['within_ctx_auroc']:.3f}]" if 'on_mc_subset' in r else ''))
    (d / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    {'extract': extract, 'analyze': analyze}[sys.argv[1]]()
