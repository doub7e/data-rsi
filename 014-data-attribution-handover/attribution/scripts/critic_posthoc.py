"""Post-hoc correction of runs/loop-critic (NOT pre-registered; written after result.json existed).

    critic_posthoc.py  (CPU) -> runs/loop-critic/posthoc.json, posthoc.txt

Bug in the registered analysis (scripts/critic_probe.py analyze): the ridge target R - V0_loo uses a leave-one-out context
rate over ALL trajectories of the context, including the held-out fold, so held-out outcomes leak (negatively) into the
training targets; a critic that can identify the context learns an offset anti-correlated with held-out R.  Symptom: at
t = 0 (identical hidden state for every trajectory of a context) the registered metric gives corr -0.33, AUROC 0.27.
Correction: inside every (outer and inner) fold the target is R - mean of R over the context's TRAINING trajectories only.
Same features, folds, lambda grid, metrics, MC-8 reference and permutation null as the registered analysis.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from critic_probe import MID, TS, auroc  # noqa: E402


def demeaned(R, G, rows):
    y = np.empty(rows.sum())
    Rr, Gr = R[rows], G[rows]
    for g in np.unique(Gr):
        m = Gr == g
        y[m] = Rr[m] - Rr[m].mean()
    return y


def ridge_cv_fold_demeaned(X, R, G, folds, grid=(1e1, 1e2, 1e3, 1e4, 1e5)):
    pred = np.full(len(R), np.nan)
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Z = (X - mu) / sd
        K = Z @ Z[tr].T
        Ktt = K[tr]
        Rt, Gt = R[tr], G[tr]
        inner = np.arange(tr.sum()) % 4
        best, best_err = None, np.inf
        for lam in grid:
            err = 0.0
            for g in range(4):
                a, b = inner != g, inner == g
                ya = demeaned(Rt, Gt, a)
                alpha = np.linalg.solve(Ktt[np.ix_(a, a)] + lam * np.eye(a.sum()), ya - ya.mean())
                pb = Ktt[np.ix_(b, a)] @ alpha
                yb = Rt[b] - np.array([Rt[a][Gt[a] == x].mean() if (Gt[a] == x).any() else Rt[a].mean() for x in Gt[b]])
                err += ((pb - yb) ** 2).sum()
            if err < best_err:
                best, best_err = lam, err
        yt = demeaned(R, G, tr)
        alpha = np.linalg.solve(Ktt + best * np.eye(len(Ktt)), yt - yt.mean())
        pred[te] = K[te] @ alpha
    return pred


def main():
    d = run_path('loop-critic')
    z = np.load(d / 'hidden.npz')
    meta = {s['id']: s for s in get(run_path('loop-reinforce') / 'query-pack.json')['samples']}
    ids = [str(s) for s in z['ids']]
    R = np.array([meta[i]['R'] for i in ids], float)
    G = np.array([meta[i]['group'] for i in ids])
    rng = np.random.default_rng(20261208)                      # same folds as the registered analysis
    within = np.zeros(len(ids), int)
    for g in np.unique(G):
        idx = np.where(G == g)[0]
        within[rng.permutation(idx)] = np.arange(len(idx)) % 5

    def metrics(pred, mask):
        pc, rc, au = [], [], []
        for g in np.unique(G[mask]):
            m = mask & (G == g)
            pc.append(pred[m] - pred[m].mean())
            rc.append(R[m] - R[m].mean())
            a = auroc(pred[m], R[m])
            if not np.isnan(a):
                au.append(a)
        pc, rc = np.concatenate(pc), np.concatenate(rc)
        den = np.sqrt((pc @ pc) * (rc @ rc))
        return {'within_corr': float(pc @ rc / den) if den > 1e-12 else 0.0, 'within_ctx_auroc': float(np.mean(au)), 'n': int(mask.sum())}
    vals = get(run_path('loop-mcadv') / 'values.json')['samples']
    ref_id = {f"resample/{k}": v for k, v in vals.items()}
    sel = np.array([i in ref_id and len(ref_id[i]['V']['all']) > 1 for i in ids])
    mc = np.array([ref_id[i]['V']['all'][1] if s else np.nan for i, s in zip(ids, sel)])
    out = {'at': now(), 'definition': __doc__, 'post_hoc': True, 'reference_mc512': metrics(np.where(sel, mc, 0.0), sel), 'by_layer': {}}
    i512 = TS.index(512)
    for layer in ('final', f'layer{MID}'):
        res = {}
        for i, t in enumerate(TS):
            X = z[layer][:, i].astype(np.float64)
            m = ~np.isnan(X[:, 0])
            p = np.zeros(len(ids))
            p[m] = ridge_cv_fold_demeaned(X[m], R[m], G[m], within[m])
            res[t] = metrics(p, m)
            if i == i512:
                res['mc_subset_512'] = metrics(p, m & sel)
        out['by_layer'][layer] = res
    m = ~np.isnan(z['final'][:, i512, 0].astype(np.float64))
    prng = np.random.default_rng(7)
    null = []
    for _ in range(20):
        perm = np.arange(len(ids))
        for g in np.unique(G):
            idx = np.where(m & (G == g))[0]
            perm[idx] = prng.permutation(idx)
        v = []
        for layer in ('final', f'layer{MID}'):
            X = z[layer][:, i512].astype(np.float64)[perm]
            p = np.zeros(len(ids))
            p[m] = ridge_cv_fold_demeaned(X[m], R[m], G[m], within[m])
            v.append(metrics(p, m & sel)['within_corr'])
        null.append(max(v))
    out['permutation_null'] = {'draws': null, 'p95': float(np.quantile(null, 0.95))}
    put(d / 'posthoc.json', out)
    lines = [f"loop-critic post hoc (fold-internal context means)  {out['at']}  MC-8 reference on n={out['reference_mc512']['n']}: corr {out['reference_mc512']['within_corr']:.3f} AUROC {out['reference_mc512']['within_ctx_auroc']:.3f}; null p95 {out['permutation_null']['p95']:.3f}"]
    for layer in ('final', f'layer{MID}'):
        for t in TS:
            r = out['by_layer'][layer][t]
            lines.append(f"  {layer:<8} t={t:<4} n={r['n']:<5} corr {r['within_corr']:+.3f} AUROC {r['within_ctx_auroc']:.3f}")
        r = out['by_layer'][layer]['mc_subset_512']
        lines.append(f"  {layer:<8} t=512 on the MC subset: corr {r['within_corr']:+.3f} AUROC {r['within_ctx_auroc']:.3f}")
    (d / 'posthoc.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
