"""Score-function (on-policy) LoRIF query for the runaway loop (criteria frozen in runs/loop-sf-query/run.json).

    loop_sf_query.py   (CPU, light)  -> runs/loop-sf-query/{analysis.json, analysis.txt, contrast-sf-*.npy}

c_i = sum_p w_p [mean_{loop_p} n_j S_ji - mean_{act_p} n_j S_ji] / sum_p w_p  (S: runs/loop-attr-32k exact scores of
the token-mean NLL query gradients; n_j S_ji = score of the summed log p; w_p = L_p (1 - L_p) from the 48 resamples).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc, spearman, topk_overlap  # noqa: E402
from loop_analysis import evaluate, row_labels, row_nll, row_think_max  # noqa: E402

RUN = 'loop-sf-query'


def row_tokens():
    tt = np.zeros(9437)
    for f in (run_path('trajectory-index-32k') / 'factors').glob('shard-*.json'):
        for x in get(f)['records']:
            tt[x['row']] = x['target_tokens']
    assert (tt > 0).all()
    return tt


def sf_contrast(S, rows_meta, pack, scope, weights, label_of=None):
    """rows_meta: list of (sample_id, scope, ntok) aligned with S rows."""
    meta = {s['id']: s for s in pack['samples']}
    g = defaultdict(lambda: {1: [], 0: []})
    for i, (sid, sp, n) in enumerate(rows_meta):
        s = meta[sid]
        if sp != scope or s['kind'] != 'loop':
            continue
        lab = s['label'] if label_of is None else label_of[sid]
        if lab in (0, 1):
            g[s['group']][lab].append(i)
    used = {p: v for p, v in g.items() if v[0] and v[1]}
    w = np.zeros(len(rows_meta))
    tot = sum(weights[p] for p in used)
    for p, v in used.items():
        for lab, sgn in [(1, 1.0), (0, -1.0)]:
            for i in v[lab]:
                w[i] += sgn * weights[p] / tot / len(v[lab]) * rows_meta[i][2]
    return w @ S, sorted(used)


def main():
    d = run_path(RUN)
    z = np.load(run_path('loop-attr-32k') / 'scores-b300.npz')
    ids = z['index_ids']
    assert (ids == np.arange(9437)).all()
    rows_meta = [(str(a), str(b), float(n)) for a, b, n in zip(z['row_sample'], z['row_scope'], z['ntok'])]
    pack = get(run_path('loop-attr-32k') / 'query-pack.json')
    lab = get(run_path('loop-resample') / 'labels.json')['contexts']
    L = {p: c['pos'] / (c['pos'] + c['neg']) for p, c in lab.items() if c['pos'] + c['neg'] > 0}
    wp = {p: L[p] * (1 - L[p]) for p in L}
    eq = {p: 1.0 for p in L}
    labels = row_labels(9437, 'loop-train-labels-32k')
    think_max, _ = row_think_max(9437, 'loop-train-labels-32k')
    nll = row_nll()
    S = {'exact': z['exact'].astype(np.float64), 'relatif': z['exact_relatif'].astype(np.float64) if 'exact_relatif' in z.files else None}
    variants = {'sf_pq_full': ('exact', 'full', wp), 'sf_eq_full': ('exact', 'full', eq), 'sf_pq_think': ('exact', 'think', wp)}
    if S['relatif'] is not None:
        variants['sf_pq_full_relatif'] = ('relatif', 'full', wp)
    res = {'at': now(), 'definition': __doc__, 'prefix_loop_rate': L, 'prefix_weight': wp, 'variants': {}}
    C = {}
    rng = np.random.default_rng(0)
    for name, (kind, scope, w) in variants.items():
        c, used = sf_contrast(S[kind], rows_meta, pack, scope, w)
        C[name] = c
        np.save(d / f'contrast-{name}.npy', c)
        e = evaluate(c, labels, think_max, nll)
        r = {'prefixes_used': used, 'loop': e['loop'], 'think20k_auroc': e['think20k']['auroc'],
             'top20_think_max_median': float(np.median(think_max[np.argsort(-c)[:20]]))}
        if name == 'sf_pq_full':
            null = []
            samples = pack['samples']
            groups = sorted({s['group'] for s in samples if s['kind'] == 'loop'})
            for rep in range(200):
                lo = {}
                for p in groups:
                    ss = [s for s in samples if s['group'] == p and s['kind'] == 'loop' and s['label'] in (0, 1)]
                    for s, l in zip(ss, rng.permutation([s['label'] for s in ss])):
                        lo[s['id']] = int(l)
                cn, _ = sf_contrast(S[kind], rows_meta, pack, scope, w, label_of=defaultdict(lambda: -1, lo))
                null.append(auroc(cn, labels['loop']))
            null = np.array(null)
            r['shuffle_null_loop_auroc'] = {'mean': float(null.mean()), 'p95': float(np.quantile(null, .95)),
                                            'p_value': float(((null >= e['loop']['auroc']).sum() + 1) / (len(null) + 1))}
        res['variants'][name] = r
    old = np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy')
    res['vs_old_qnorm'] = {'spearman': spearman(C['sf_pq_full'], old), 'top128_overlap': topk_overlap(C['sf_pq_full'], old, 128),
                           'old_loop_auroc': auroc(old, labels['loop']), 'think_max_auroc': auroc(think_max, labels['loop'])}
    # retrospective arm test
    from loop_logprob_analysis import loop_rates
    rates = loop_rates()
    tt = row_tokens()
    arms = {}
    p1 = get(run_path('loop-sft') / 'plan.json')['conditions']
    for k in ['top', 'bottom', 'random', 'random_len']:
        arms[f'sft1_{k}'] = p1[k]
    p2 = get(run_path('loop-sft-qnorm') / 'plan.json')['conditions']
    for k in ['top', 'top_s2', 'ctrl_a', 'ctrl_a_s2', 'ctrl_b']:
        arms[f'sftq_{k}'] = p2[k]
    p3 = get(run_path('loop-onestep') / 'plan.json')['conditions']
    one = {f'one_{k}': v for k, v in p3.items()}

    def pred(c, rows):
        rows = np.asarray(rows)
        return float(len(rows) * (tt[rows] * c[rows]).sum() / tt[rows].sum())
    retro = {}
    for name, c in [('sf_pq_full', C['sf_pq_full']), ('sf_eq_full', C['sf_eq_full']), ('old_qnorm', old)]:
        P = {a: pred(c, r) for a, r in arms.items()}
        ks = list(arms)
        retro[name] = {'pred': P, 'spearman_16step': spearman(np.array([P[k] for k in ks]), np.array([rates[k] for k in ks])),
                       'pearson_16step': float(np.corrcoef([P[k] for k in ks], [rates[k] for k in ks])[0, 1])}
        Po = {a: pred(c, r) for a, r in one.items()}
        have = [k for k in one if k in rates]
        retro[name]['pred_onestep'] = Po
        if len(have) >= 4:
            retro[name]['spearman_onestep'] = spearman(np.array([Po[k] for k in have]), np.array([rates[k] for k in have]))
    res['retrospective'] = {'loop_rates': {k: rates[k] for k in list(arms) + [k for k in one if k in rates] if k in rates}, 'by_query': retro}
    res['criterion'] = {'spearman_16step': retro['sf_pq_full']['spearman_16step'],
                        'met': bool(retro['sf_pq_full']['spearman_16step'] is not None and retro['sf_pq_full']['spearman_16step'] >= 0.60)}
    res['decision'] = 'S1' if res['criterion']['met'] else 'S2'
    put(d / 'analysis.json', res)
    lines = []
    for name, r in res['variants'].items():
        e = r['loop']
        lines.append(f"{name:<20} loop AUROC {e['auroc']:.3f} len-strat {e['auroc_length_stratified']:.3f} nll-strat {e['auroc_nll_stratified']:.3f} "
                     f"P@20 {e['precision_at'][20]:.2f} P@100 {e['precision_at'][100]:.2f} think20k AUROC {r['think20k_auroc']:.3f} top20 think_max med {r['top20_think_max_median']:.0f}"
                     + (f" null p {r['shuffle_null_loop_auroc']['p_value']:.3f} (mean {r['shuffle_null_loop_auroc']['mean']:.3f})" if 'shuffle_null_loop_auroc' in r else ''))
    lines.append(f"vs old qnorm {json.dumps(res['vs_old_qnorm'])}")
    for name, r in retro.items():
        lines.append(f"RETRO {name:<11} rho16 {r['spearman_16step']:+.3f} pearson16 {r['pearson_16step']:+.3f} rho_one {r.get('spearman_onestep')}")
        lines.append('   ' + ', '.join(f"{k}:{v:+.3f}/{100 * rates[k]:.1f}" for k, v in r['pred'].items()))
    lines.append(f"DECISION {res['decision']}")
    (d / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
