"""Compare a loop-attribution ranking with the original one (runs/loop-attr, base B300 index, all 9,437 rows).

    loop_rank_compare.py <run> [--score exact|relatif|relatif_theta]
        -> runs/<run>/ranking-comparison.json (exact) or ranking-comparison-<score>.json

--score selects the new run's contrast (contrast-b300-loop[-<score>]-<scope>.npy); the base is always the original
exact score of runs/loop-attr.  For a non-exact score, its Spearman with the same run's exact contrast is added.

Both runs must have been analysed by loop_analysis.py (contrast-b300-loop-<scope>.npy aligned with the index_ids of
scores-b300.npz).  Per scope, on the rows both rankings cover:
  - Spearman and top-k overlap (top-k taken within the shared rows for both);
  - the same retrieval metrics (loop_analysis.evaluate) for both rankings on exactly the shared rows, plus the
    think-length baselines on those rows;
  - where the original top-20 went, and what the new top-20 is (length, upstream truncation, labels);
  - share of rows the upstream 32K truncation cuts ('affected') among the top-k, and Spearman with think length.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import spearman  # noqa: E402
from loop_analysis import evaluate, row_labels, row_think_max  # noqa: E402

N = 9437
BASE = 'loop-attr'


def columns(run):
    return np.load(run_path(run) / 'scores-b300.npz')['index_ids']


def ranks_desc(x):
    r = np.empty(len(x), int)
    r[np.argsort(-x, kind='stable')] = np.arange(1, len(x) + 1)
    return r


def summary(e, lab):
    return {k: {'auroc': e[k]['auroc'], 'auroc_length_stratified': e[k]['auroc_length_stratified'],
                'auroc_within_think10k': e[k]['auroc_within_think10k'], 'p_at_20': e[k]['precision_at'][20],
                'p_at_100': e[k]['precision_at'][100], 'base_rate': e[k]['base_rate'],
                'positives': int(lab[k].sum())}
            for k in ('loop', 'prose_loop', 'think20k', 'result_typeerror')}


def main(run, score='exact'):
    suffix = '' if score == 'exact' else f'-{score}'
    plan = get(run_path('trajectory-index-32k') / 'truncation-plan.json')
    aff = {x['row']: x for x in plan['affected']}
    affected = np.zeros(N, bool)
    affected[list(aff)] = True
    labels = row_labels(N)
    think_max, think_tot = row_think_max(N)
    ids_new, ids_old = columns(run), columns(BASE)
    assert (ids_old == np.arange(N)).all()
    common = np.intersect1d(ids_new, ids_old)
    pos_new = {r: i for i, r in enumerate(ids_new)}
    out = {'at': now(), 'definition': __doc__, 'run': run, 'score': score, 'base': BASE, 'rows_new': int(len(ids_new)),
           'rows_common': int(len(common)), 'scopes': {}}
    for scope in ('full', 'think'):
        cn = np.load(run_path(run) / f'contrast-b300-loop{suffix}-{scope}.npy')
        co = np.load(run_path(BASE) / f'contrast-b300-loop-{scope}.npy')
        assert len(cn) == len(ids_new) and len(co) == N
        a = cn[[pos_new[r] for r in common]]
        b = co[common]
        lab = {k: v[common] for k, v in labels.items()}
        tm, tt = think_max[common], think_tot[common]
        ra, rb = ranks_desc(a), ranks_desc(b)
        res = {'spearman_new_vs_base': spearman(a, b),
               'top_overlap': {k: int(len(set(common[ra <= k]) & set(common[rb <= k]))) for k in (20, 100, 500)},
               'new_on_common': summary(evaluate(a, lab, tm), lab), 'base_on_common': summary(evaluate(b, lab, tm), lab),
               'think_max_baseline_on_common': summary(evaluate(tm, lab, tm), lab),
               'think_total_baseline_on_common': summary(evaluate(tt, lab, tm), lab),
               'spearman_with_think_max': {'new': spearman(a, tm), 'base': spearman(b, tm)}}
        # top-k composition over each run's own rows
        rn, ro = ranks_desc(cn), ranks_desc(co)
        res['affected_share_top'] = {
            'new': {k: float(affected[ids_new[rn <= k]].mean()) for k in (20, 100, 500)},
            'base': {k: float(affected[ro <= k].mean()) for k in (20, 100, 500)},
            'all_rows_new': float(affected[ids_new].mean()), 'all_rows_base': float(affected.mean())}
        res['loop_rows_median_rank'] = {'new': float(np.median(rn[labels['loop'][ids_new]])),
                                        'base': float(np.median(ro[labels['loop']])),
                                        'new_rows': int(len(ids_new)), 'base_rows': N}
        rank_new_global = {int(r): int(rn[i]) for i, r in enumerate(ids_new)}
        res['base_top20'] = [{'row': int(r), 'base_rank': int(ro[r]), 'new_rank': rank_new_global.get(int(r)),
                              'affected': bool(affected[r]), 'loop': bool(labels['loop'][r]), 'think_max': int(think_max[r])}
                             for r in np.argsort(-co, kind='stable')[:20]]
        res['new_top20'] = []
        for i in np.argsort(-cn, kind='stable')[:20]:
            r = int(ids_new[i])
            x = aff.get(r)
            res['new_top20'].append({'row': r, 'new_rank': int(rn[i]), 'base_rank': int(ro[r]), 'score': float(cn[i]),
                                     'loop': bool(labels['loop'][r]), 'prose_loop': bool(labels['prose_loop'][r]),
                                     'typeerror': bool(labels['result_typeerror'][r]), 'think_max': int(think_max[r]),
                                     'affected': bool(affected[r]),
                                     'kept_target_share': x['kept_target_tokens'] / x['target_tokens'] if x else 1.0})
        if score != 'exact':
            res['spearman_with_same_run_exact'] = spearman(cn, np.load(run_path(run) / f'contrast-b300-loop-{scope}.npy'))
        out['scopes'][scope] = res
        n, o = res['new_on_common']['loop'], res['base_on_common']['loop']
        print(f"[{scope}] rows {len(common)} spearman {res['spearman_new_vs_base']:.3f} top20/100 overlap "
              f"{res['top_overlap'][20]}/{res['top_overlap'][100]} | loop AUROC new {n['auroc']:.3f} base {o['auroc']:.3f} "
              f"think_max {res['think_max_baseline_on_common']['loop']['auroc']:.3f} | len-strat new "
              f"{n['auroc_length_stratified']:.3f} base {o['auroc_length_stratified']:.3f} | P@20 new {n['p_at_20']:.2f} "
              f"base {o['p_at_20']:.2f} | affected in top20 new {res['affected_share_top']['new'][20]:.2f} base "
              f"{res['affected_share_top']['base'][20]:.2f} | rho(think_max) new {res['spearman_with_think_max']['new']:.3f} "
              f"base {res['spearman_with_think_max']['base']:.3f}", flush=True)
    put(run_path(run) / f'ranking-comparison{suffix}.json', out)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--score', default='exact', choices=['exact', 'relatif', 'relatif_theta'])
    a = ap.parse_args()
    main(a.run, a.score)
