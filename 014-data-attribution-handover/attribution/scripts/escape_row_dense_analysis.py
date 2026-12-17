"""Row-level retrieval with dense vs stored-rank row gradients (criterion pre-specified here, before any score is read).

    escape_row_dense_analysis.py   -> runs/escape-row-dense/{analysis.json, contrasts.npz}

Inputs: runs/escape-row-dense/rows-w*/<row>.npz (scripts/escape_row_dense.py: W @ g for g = dense, rank 4, 16, 32),
panel.json; contrast weights of scripts/escape_span_analysis.py::contrast_weights (= runs/escape-attr-32k contrasts).
Per representation and contrast variant: AUROC of gold vs non-gold panel rows, the same stratified by number of
backslashes, P@20; reference = the stored index contrast (runs/escape-attr-32k/escape-contrasts.npz) on the same rows.
Baselines on the panel: backslashes, valid backslashes, retained target tokens (better direction).
Validity check: the recomputed rank-4 scores reproduce the stored index scores of these rows: median over query rows of
the Spearman (over panel rows) >= 0.98, else the comparison is void.
Criterion (primary contrast json / escape / site / unit):
  storage   dense AUROC >= 0.70 and dense - rank-4 AUROC >= 0.10  -> rank-4 storage loses the signal
  mean      dense AUROC < 0.65                                     -> the whole-row token mean loses it (dense or not)
  otherwise intermediate (reported as such).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc, spearman  # noqa: E402
from escape_span_analysis import contrast_weights  # noqa: E402
from loop_analysis import stratified_auroc  # noqa: E402

RUN = 'escape-row-dense'
KEYS = ['json-escape-site-unit', 'json-escape-full-unit', 'json-escape-site-raw', 'harness-escape-site-unit',
        'json-placebo-placebo_site-unit', 'harness-placebo-placebo_site-unit']


def main():
    d = run_path(RUN)
    sel = get(d / 'panel.json')
    variants, _ = contrast_weights()
    got = {}
    for f in glob.glob(str(d / 'rows-w*' / '*.npz')):
        if f.endswith('.partial.npz'):
            continue
        x = np.load(f)
        got[int(Path(f).name[:4])] = x
    rows = [r for r in sel['rows'] if r in got]
    reps = [str(v) for v in got[rows[0]]['reps']]
    S = {rep: np.stack([got[r]['scores'][i] for r in rows]) for i, rep in enumerate(reps)}  # [rows, Q]
    lab = {x['row']: x for x in get(run_path('escape-train-labels-32k') / 'rows.json')}
    y = np.array([lab[r]['gold'] for r in rows])
    bs = np.array([lab[r]['n_valid'] + lab[r]['n_invalid'] for r in rows], float)
    z = np.load(run_path('escape-attr-32k') / 'scores-b300.npz')
    stored = z['exact'][:, rows].T.astype(np.float64)
    rho = [spearman(S['4'][:, q], stored[:, q]) for q in range(stored.shape[1])]
    rel = float(np.linalg.norm(S['4'] - stored) / np.linalg.norm(stored))
    ref = np.load(run_path('escape-attr-32k') / 'escape-contrasts.npz')
    res = {'at': now(), 'definition': __doc__, 'rows_scored': len(rows), 'rows_missing': len(sel['rows']) - len(rows),
           'gold': int(y.sum()), 'non_gold': int((~y).sum()),
           'rank4_reproduction': {'spearman_median': float(np.median(rho)), 'spearman_min': float(np.min(rho)), 'relative_l2': rel},
           'energy_median': {str(k): float(np.median([got[r]['energy'][i] for r in rows])) for i, k in enumerate([4, 16, 32])},
           'baselines': {}, 'variants': {}}
    res['rank4_reproduction']['valid'] = res['rank4_reproduction']['spearman_median'] >= 0.98
    for name, x in [('backslashes', bs), ('valid_backslashes', np.array([lab[r]['n_valid'] for r in rows], float)),
                    ('retained_tokens', np.array([lab[r]['retained_target_tokens'] for r in rows], float))]:
        a = auroc(x, y)
        res['baselines'][name] = {'auroc': a, 'best_direction': max(a, 1 - a)}
    saved = {}
    for k in KEYS:
        w = variants[k]
        out = {}
        cs = {rep: S[rep] @ w for rep in reps}
        cs['stored_index'] = ref[f'{k}-all'].astype(np.float64)[rows]
        for rep, c in cs.items():
            saved[f'{k}-{rep}'] = c
            o = np.argsort(-c, kind='stable')
            out[rep] = {'auroc': auroc(c, y), 'auroc_stratified_by_backslashes': stratified_auroc(c, y, bs),
                        'p_at_20': float(y[o[:20]].mean()), 'spearman_with_dense': spearman(c, cs['dense'])}
        res['variants'][k] = out
    P = res['variants']['json-escape-site-unit']
    Q = res['variants']['json-placebo-placebo_site-unit']
    dense, r4 = P['dense']['auroc'], P['4']['auroc']
    verdict = 'storage' if dense >= 0.70 and dense - r4 >= 0.10 else ('mean' if dense < 0.65 else 'intermediate')
    res['criterion'] = {'dense_auroc': dense, 'rank4_auroc': r4, 'rank16_auroc': P['16']['auroc'], 'rank32_auroc': P['32']['auroc'],
                        'stored_index_auroc_same_rows': P['stored_index']['auroc'],
                        'placebo_dense_direction_free': max(Q['dense']['auroc'], 1 - Q['dense']['auroc']),
                        'best_baseline': max(b['best_direction'] for b in res['baselines'].values()),
                        'verdict': verdict if res['rank4_reproduction']['valid'] else 'void (rank-4 replay does not reproduce the index)'}
    put(d / 'analysis.json', res)
    np.savez_compressed(d / 'contrasts.npz', rows=np.array(rows), gold=y, **saved)
    for k, out in res['variants'].items():
        print(f'{k:36s}', ' '.join(f"{rep}:{v['auroc']:.3f}/{v['auroc_stratified_by_backslashes']:.3f}/P20 {v['p_at_20']:.2f}" for rep, v in out.items()))
    print('REPRO', json.dumps(res['rank4_reproduction']), 'ENERGY', json.dumps(res['energy_median']))
    print('BASELINES', json.dumps(res['baselines']))
    print('CRITERION', json.dumps(res['criterion']))


if __name__ == '__main__':
    main()
