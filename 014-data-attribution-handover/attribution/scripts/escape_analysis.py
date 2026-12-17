"""Retrieval test for the invalid-escape minimal-pair query (gate pre-specified in runs/escape-attr/run.json).

    escape_analysis.py <score-run> [--score exact|dot|...]
        -> runs/<score-run>/escape-analysis[-<score>].json, escape-contrasts[-<score>].npz  (no suffix for exact)

Scores: runs/<score-run>/scores-b300.npz (contrast_attr.py / rescore_index.py).  Score rows are matched to the
query-pack samples by order (pack order, scopes in pack order; asserted), because a few sample ids repeat across the
two harnesses (same trial and call names); rows are keyed by (harness, group, label, scope).
Pairs: runs/escape-attr/pairs.json.  Pair masks:
  json     the neg reply's action parses with json (42 pairs, pre-specified primary)
  harness  pinned Terminus parser on the harness-visible text rejects pos with 'Invalid \\escape' and accepts neg
           (runs/escape-attr/harness-check.json; 38 pairs, added after review, before any score was read)
Labels: runs/escape-train-labels-32k/rows.json (v2 scanner; gold = >= 1 retained invalid escape; pool = >= 1 retained
backslash opportunity); row NLL from the 32K index records.
Contrast for one scope and mask: per pair c = S[pos] - S[neg] (escape, scope site/full) or S[pos] - S[placebo]
(placebo, scope placebo_site), on the same pairs; 'unit' divides each pair's c by its L2 norm over the index ('raw'
does not); pairs averaged within trial, trials weighted equally.  Primary = escape / site / unit / json mask.
Gate (all within the pool): AUROC(gold) >= 0.70 and label-permutation p < 0.01 (10,000 permutations); precision@50
>= 5 x base rate; primary AUROC - max(placebo AUROC, 1 - placebo AUROC) >= 0.15 (direction-free placebo, tightened
after review); primary AUROC above every baseline (all backslashes, valid backslashes, retained target tokens, row NLL;
each baseline in its better direction).  Reported for both masks; the json-mask gate is the pre-specified decision.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc, spearman  # noqa: E402
from loop_analysis import row_nll, stratified_auroc  # noqa: E402


def row_index(z, pack):
    keys = []
    for s in pack['samples']:
        for scope, spans in s['scopes'].items():
            if any(b > a for a, b in spans):
                keys.append((s['id'], scope, (s['harness'], s['group'], s['label'], scope)))
    got = list(zip(map(str, z['row_sample']), map(str, z['row_scope'])))
    assert [(k[0], k[1]) for k in keys] == got, 'score rows not in pack order'
    idx = {k[2]: i for i, k in enumerate(keys)}
    assert len(idx) == len(keys)
    return idx


def contrast(S, idx, pairs, kind, scope, norm, select):
    by_trial = defaultdict(list)
    other = 'neg' if kind == 'escape' else 'placebo'
    for p in pairs:
        if not select(p):
            continue
        a = idx.get((p['harness'], p['group'], 'pos', scope))
        b = idx.get((p['harness'], p['group'], other, scope))
        if a is None or b is None:
            continue
        c = S[a] - S[b]
        if norm == 'unit':
            c = c / np.linalg.norm(c)
        by_trial[(p['harness'], p['trial'])].append(c)
    if not by_trial:
        return None, 0, 0
    return np.mean([np.mean(v, 0) for v in by_trial.values()], 0), sum(map(len, by_trial.values())), len(by_trial)


def perm_p(score, y, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n1, n0 = int(y.sum()), int((~y).sum())
    obs = (ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    null = np.empty(n)
    for i in range(n):
        null[i] = (rng.choice(ranks, n1, replace=False).sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float((1 + (null >= obs).sum()) / (n + 1))


def prec(score, y, ks=(10, 20, 50, 100)):
    o = np.argsort(-score, kind='stable')
    return {k: float(y[o[:k]].mean()) for k in ks}


def evaluate(c, lab, pool, extra):
    y = lab['gold'][pool]
    s = c[pool]
    out = {'auroc_pool': auroc(s, y), 'auroc_all': auroc(c, lab['gold']), 'precision_pool': prec(s, y),
           'base_rate_pool': float(y.mean()),
           'auroc_pool_stratified_by_backslashes': stratified_auroc(s, y, lab['backslashes'][pool]),
           'auroc_pool_stratified_by_tokens': stratified_auroc(s, y, lab['tokens'][pool]),
           'spearman_pool_n_invalid': spearman(s, lab['n_invalid'][pool]),
           'spearman_pool_n_valid': spearman(s, lab['n_valid'][pool])}
    out.update(extra)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--score', default='exact')
    a = ap.parse_args()
    z = np.load(run_path(a.run) / 'scores-b300.npz')
    S = z[a.score].astype(np.float64)
    ids = list(z['index_ids'])
    assert ids == list(range(9437))
    pack = get(run_path('escape-attr') / 'query-pack.json')
    idx = row_index(z, pack)
    pairs = get(run_path('escape-attr') / 'pairs.json')
    hc = {(x['harness'], x['group']): x['harness_pair'] for x in get(run_path('escape-attr') / 'harness-check.json')['records']}
    for p in pairs:
        p['harness_pair'] = hc[(p['harness'], p['group'])]
    rows = get(run_path('escape-train-labels-32k') / 'rows.json')
    assert [r['row'] for r in rows] == ids
    lab = {'gold': np.array([r['gold'] for r in rows]), 'n_invalid': np.array([r['n_invalid'] for r in rows], float),
           'n_valid': np.array([r['n_valid'] for r in rows], float), 'tokens': np.array([r['retained_target_tokens'] for r in rows], float)}
    lab['backslashes'] = lab['n_valid'] + lab['n_invalid']
    pool = np.array([r['pool'] for r in rows])
    nll = row_nll()
    baselines = {}
    for name, x in [('backslashes', lab['backslashes']), ('valid_backslashes', lab['n_valid']), ('retained_tokens', lab['tokens']),
                    ('row_nll', nll)]:
        v = auroc(x[pool], lab['gold'][pool])
        baselines[name] = {'auroc_pool': v, 'best_direction': max(v, 1 - v)}
    res = {'at': now(), 'definition': __doc__, 'score_run': a.run, 'score': a.score, 'pool_rows': int(pool.sum()),
           'gold_rows': int(lab['gold'].sum()), 'gold_in_pool': int(lab['gold'][pool].sum()), 'baselines': baselines,
           'labels_summary': get(run_path('escape-train-labels-32k') / 'summary.json')['at'], 'variants': {}, 'gate': {}}
    saved = {}
    masks = {'json': lambda p: p['neg_parses'], 'harness': lambda p: p['harness_pair']}
    for mname, m in masks.items():
        for kind, scope in [('escape', 'site'), ('escape', 'full'), ('placebo', 'placebo_site')]:
            for norm in ['unit', 'raw']:
                for sel_name, sel in [('all', m), ('A', lambda p, m=m: m(p) and p['split'] == 'A'),
                                      ('B', lambda p, m=m: m(p) and p['split'] == 'B')]:
                    c, npairs, ntrials = contrast(S, idx, pairs, kind, scope, norm, sel)
                    if c is None:
                        continue
                    key = f'{mname}-{kind}-{scope}-{norm}-{sel_name}'
                    saved[key] = c.astype(np.float32)
                    ev = evaluate(c, lab, pool, {'pairs': npairs, 'trials': ntrials})
                    if sel_name == 'all':
                        ev['perm_p_pool'] = perm_p(c[pool], lab['gold'][pool])
                        o = np.argsort(-c, kind='stable')
                        ev['top20'] = [{'rank': i + 1, 'row': int(r), 'gold': bool(lab['gold'][r]), 'n_invalid': int(lab['n_invalid'][r]),
                                        'n_valid': int(lab['n_valid'][r]), 'tokens': int(lab['tokens'][r])} for i, r in enumerate(o[:20])]
                        ranks = np.empty(len(c), int)
                        ranks[o] = np.arange(1, len(c) + 1)
                        g = np.where(lab['gold'])[0]
                        ev['gold_rank_median'] = float(np.median(ranks[g]))
                        ev['gold_in_top'] = {k: int((ranks[g] <= k).sum()) for k in (20, 50, 100, 500)}
                    res['variants'][key] = ev
            for norm in ['unit', 'raw']:
                for kind, scope in [('escape', 'site'), ('escape', 'full'), ('placebo', 'placebo_site')]:
                    A, B = saved.get(f'{mname}-{kind}-{scope}-{norm}-A'), saved.get(f'{mname}-{kind}-{scope}-{norm}-B')
                    if A is not None and B is not None:
                        res['variants'][f'{mname}-{kind}-{scope}-{norm}-all']['split_half_spearman'] = spearman(A, B)
        P = res['variants'][f'{mname}-escape-site-unit-all']
        Q = res['variants'][f'{mname}-placebo-placebo_site-unit-all']
        best_base = max(b['best_direction'] for b in baselines.values())
        plc = max(Q['auroc_pool'], 1 - Q['auroc_pool'])
        g = {'pairs': P['pairs'], 'trials': P['trials'], 'auroc_pool': P['auroc_pool'], 'perm_p_pool': P['perm_p_pool'],
             'precision50_pool': P['precision_pool'][50], 'base_rate_pool': P['base_rate_pool'],
             'placebo_auroc_pool': Q['auroc_pool'], 'placebo_direction_free': plc, 'best_baseline_auroc': best_base,
             'auroc_pool_stratified_by_backslashes': P['auroc_pool_stratified_by_backslashes']}
        g['checks'] = {'auroc>=0.70': P['auroc_pool'] >= 0.70, 'perm_p<0.01': P['perm_p_pool'] < 0.01,
                       'p@50>=5x_base': P['precision_pool'][50] >= 5 * P['base_rate_pool'],
                       'minus_placebo>=0.15': P['auroc_pool'] - plc >= 0.15,
                       'above_baselines': P['auroc_pool'] > best_base}
        g['passed'] = all(g['checks'].values())
        res['gate'][mname] = g
    res['gate_decision'] = {'mask': 'json (pre-specified)', 'passed': res['gate']['json']['passed']}
    sfx = '' if a.score == 'exact' else f'-{a.score}'
    put(run_path(a.run) / f'escape-analysis{sfx}.json', res)
    np.savez_compressed(run_path(a.run) / f'escape-contrasts{sfx}.npz', **saved)
    for k, v in res['variants'].items():
        print(f"{k:42s} AUROCpool {v['auroc_pool']:.3f} all {v['auroc_all']:.3f} strat(bs) {v['auroc_pool_stratified_by_backslashes']:.3f} "
              f"P@50 {v['precision_pool'][50]:.2f} rho_inv {v['spearman_pool_n_invalid']:+.3f} rho_val {v['spearman_pool_n_valid']:+.3f} "
              f"pairs {v['pairs']} trials {v['trials']}" + (f" split-rho {v['split_half_spearman']:+.3f}" if 'split_half_spearman' in v else ''))
    print('BASELINES', json.dumps(baselines))
    for m, g in res['gate'].items():
        print('GATE', m, json.dumps(g))


if __name__ == '__main__':
    main()
