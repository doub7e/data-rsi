"""Close-hazard LoRIF query: retrieval and the local arm test (criteria frozen in runs/loop-hazard-attr-32k/run.json).

    hazard_attr_analysis.py   (CPU, light)  -> runs/loop-hazard-attr-32k/{analysis.json, analysis.txt, result.json, contrast-*.npy}

c_i = -(1/11) sum_p mean_{j in p} S_ji (loop-promoting: upweighting row i lowers the close hazard on the query prefixes).
P_arm = 128 * sum_i n_i c_i / sum_i n_i over an arm's rows (n_i = trained target tokens).
Local test over the one-step arms with distinct rows: Spearman(P_arm, -dHq4) and Spearman(P_arm, held-out loop rate),
dHq4 from runs/loop-hazard/analysis.json (one_<arm> - base), loop rates from runs/loop-onestep-eval/result.json and
runs/loop-onestep2-eval/result.json when present.  Reference: the old qnorm contrast on the same arms.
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
from loop_sf_query import row_tokens  # noqa: E402

RUN = 'loop-hazard-attr-32k'


def hazard_contrast(S, samples, pack):
    meta = {s['id']: s for s in pack['samples']}
    g = defaultdict(list)
    for i, sid in enumerate(samples):
        g[meta[sid]['group']].append(i)
    w = np.zeros(len(samples))
    for p, idx in g.items():
        w[idx] = -1.0 / len(idx) / len(g)
    return w @ S, len(g)


def main():
    d = run_path(RUN)
    z = np.load(d / 'scores-b300.npz')
    assert (z['index_ids'] == np.arange(9437)).all() and set(map(str, z['row_scope'])) == {'hz4'}
    pack = get(d / 'query-pack.json')
    samples = [str(s) for s in z['row_sample']]
    labels = row_labels(9437, 'loop-train-labels-32k')
    think_max, think_tot = row_think_max(9437, 'loop-train-labels-32k')
    nll = row_nll()
    old = np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy')
    res = {'at': now(), 'definition': __doc__, 'variants': {}}
    C = {}
    for name, field in [('exact', 'exact'), ('relatif', 'exact_relatif')]:
        if field not in z.files:
            continue
        c, ng = hazard_contrast(z[field].astype(np.float64), samples, pack)
        C[name] = c
        np.save(d / f'contrast-hazard-{name}.npy', c)
        e = evaluate(c, labels, think_max, nll)
        res['variants'][name] = {'prefixes': ng, 'loop': e['loop'], 'think20k_auroc': e['think20k']['auroc'],
                                 'spearman_old_qnorm': spearman(c, old), 'top128_overlap_old_qnorm': topk_overlap(c, old, 128),
                                 'spearman_think_max': spearman(c, think_max), 'spearman_think_total': spearman(c, think_tot),
                                 'spearman_row_tokens': spearman(c, row_tokens())}
    # local arm test
    tt = row_tokens()
    arms = {}
    for k, v in get(run_path('loop-onestep') / 'plan.json')['conditions'].items():
        if k != 'top_s2':
            arms[k] = v
    f2 = run_path('loop-onestep2') / 'plan.json'
    if f2.exists():
        arms.update(get(f2)['conditions'])
    rates = {}
    for run in ['loop-onestep-eval', 'loop-onestep2-eval']:
        f = run_path(run) / 'result.json'
        if f.exists():
            for k, v in get(f)['conditions'].items():
                rates[k] = v['heldout']['loop_rate']
    hz = get(run_path('loop-hazard') / 'analysis.json')
    hv = hz['values']['Hq4']
    dH = {k: hv[f'one_{k}'] - hv['base'] for k in arms if f'one_{k}' in hv}

    def pred(c, rows):
        rows = np.asarray(rows)
        return float(len(rows) * (tt[rows] * c[rows]).sum() / tt[rows].sum())
    test = {}
    for name, c in [('hazard_exact', C['exact'])] + ([('hazard_relatif', C['relatif'])] if 'relatif' in C else []) + [('old_qnorm', old)]:
        P = {k: pred(c, v) for k, v in arms.items()}
        a1 = [k for k in arms if k in dH]
        a2 = [k for k in arms if k in rates]
        test[name] = {'pred': P,
                      'spearman_vs_minus_dHq4': spearman(np.array([P[k] for k in a1]), np.array([-dH[k] for k in a1])) if len(a1) >= 5 else None,
                      'arms_dHq4': a1,
                      'spearman_vs_loop_rate': spearman(np.array([P[k] for k in a2]), np.array([rates[k] for k in a2])) if len(a2) >= 5 else None,
                      'arms_loop_rate': a2,
                      'random_below_ctrls': bool(P['random'] < min(P['ctrl_a'], P['ctrl_b']))}
    res['local_test'] = {'loop_rate': rates, 'minus_dHq4': {k: -v for k, v in dH.items()}, 'by_query': test}
    t = test['hazard_exact']
    met = (t['spearman_vs_minus_dHq4'] is not None and t['spearman_vs_minus_dHq4'] >= 0.70 and
           t['spearman_vs_loop_rate'] is not None and t['spearman_vs_loop_rate'] >= 0.70)
    res['criterion'] = {'met': bool(met), 'n_arms_dHq4': len(t['arms_dHq4']), 'n_arms_loop_rate': len(t['arms_loop_rate'])}
    res['decision'] = 'H1' if met else 'H2'
    put(d / 'analysis.json', res)
    v = res['variants']['exact']
    put(d / 'result.json', {'at': now(), 'decision': res['decision'], 'metrics': {
        'loop_auroc': round(v['loop']['auroc'], 3), 'loop_auroc_len_strat': round(v['loop']['auroc_length_stratified'], 3),
        'spearman_old_qnorm': round(v['spearman_old_qnorm'], 3), 'spearman_think_max': round(v['spearman_think_max'], 3),
        'local_rho_dHq4': None if t['spearman_vs_minus_dHq4'] is None else round(t['spearman_vs_minus_dHq4'], 3),
        'local_rho_loop_rate': None if t['spearman_vs_loop_rate'] is None else round(t['spearman_vs_loop_rate'], 3),
        'old_qnorm_rho_loop_rate': None if test['old_qnorm']['spearman_vs_loop_rate'] is None else round(test['old_qnorm']['spearman_vs_loop_rate'], 3),
        'n_arms': len(t['arms_loop_rate'])}})
    lines = []
    for name, r in res['variants'].items():
        e = r['loop']
        lines.append(f"{name:<8} loop AUROC {e['auroc']:.3f} len-strat {e['auroc_length_stratified']:.3f} P@20 {e['precision_at'][20]:.2f} P@100 {e['precision_at'][100]:.2f} "
                     f"think20k AUROC {r['think20k_auroc']:.3f} | rho old {r['spearman_old_qnorm']:+.3f} top128 overlap {r['top128_overlap_old_qnorm']} | rho think_max {r['spearman_think_max']:+.3f} think_total {r['spearman_think_total']:+.3f} tokens {r['spearman_row_tokens']:+.3f}")
    for name, r in test.items():
        lines.append(f"LOCAL {name:<15} rho(-dHq4) {r['spearman_vs_minus_dHq4']} rho(loop) {r['spearman_vs_loop_rate']} random<ctrls {r['random_below_ctrls']}")
        lines.append('   ' + ', '.join(f"{k}:{p:+.4g}/{100 * rates.get(k, float('nan')):.1f}%/{-dH.get(k, float('nan')):+.2f}" for k, p in r['pred'].items()))
    lines.append(f"DECISION {res['decision']} {json.dumps(res['criterion'])}")
    (d / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
