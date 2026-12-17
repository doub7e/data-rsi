"""Turn-level retrieval of invalid-escape turns among all training turns (criterion pre-specified here, before scores).

    escape_turn_panel_analysis.py   -> runs/escape-turn-panel/{analysis.json, values.npz}

Inputs: runs/escape-turn-panel/units-w*/<unit>.npz (scripts/escape_turn_panel.py; W @ g for g = dense, rank 4, rank 16
of the turn gradient), panel.json; contrast weights of scripts/escape_span_analysis.py::contrast_weights.
Sets: pos = the 176 turns with >= 1 invalid escape; neg = the random turns without an invalid escape (the 2 random turns
that contain one are the same turns as two pos units and are left out of neg); neg_backslash = neg turns with >= 1
valid backslash (pool-like comparison).
Per representation and contrast variant:
  auroc_vs_random        AUROC(pos vs neg)
  auroc_vs_backslash     AUROC(pos vs neg_backslash)
  recall_top1 / top5     share of pos turns scoring above the 99th / 95th percentile of neg (population-level
                         enrichment = recall / 0.01 or / 0.05), and the implied precision at that threshold in the full
                         population of 191,443 kept turns (176 pos): recall*176 / (recall*176 + q*191,267)
Baselines (label-blind turn features, better direction): number of backslashes in the turn, turn tokens, turn NLL.
Reproducibility: dense turn scores of the pos units vs the span run's 'turn' scope for the same turns
(runs/escape-span-attr/units-w*/<r....-t...>.npz), primary contrast Spearman >= 0.98 required.
Criterion (dense, primary contrast json / site / unit): AUROC vs random >= 0.80 and direction-free placebo AUROC vs
random <= 0.60 and recall at the neg 99th percentile >= 0.10 (>= 10x enrichment).  The same numbers for rank 4 and
rank 16 say whether a stored-rank turn index would keep it.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402
from contrast_analysis import auroc, spearman  # noqa: E402
from escape_span_analysis import contrast_weights  # noqa: E402

RUN = 'escape-turn-panel'
KEYS = ['json-escape-site-unit', 'json-escape-full-unit', 'json-escape-site-raw', 'harness-escape-site-unit',
        'json-placebo-placebo_site-unit', 'harness-placebo-placebo_site-unit']
N_KEPT, N_POS = 191443, 176


def main():
    d = run_path(RUN)
    pan = get(d / 'panel.json')
    psha = sha(d / 'panel.json')
    units = {u['id']: u for u in pan['units']}
    variants, _ = contrast_weights()
    got = {}
    for f in glob.glob(str(d / 'units-w*' / '*.npz')):
        if f.endswith('.partial.npz'):
            continue
        x = np.load(f)
        assert str(x['panel_sha256']) == psha
        got[Path(f).name[:-4]] = x
    reps = [str(r) for r in next(iter(got.values()))['reps']]
    pos = [u for u in got if units[u]['kind'] == 'pos']
    neg = [u for u in got if units[u]['kind'] == 'random' and units[u]['n_invalid'] == 0]
    negb = [u for u in neg if units[u]['n_valid'] > 0]
    val = {k: {rep: {u: float(got[u]['scores'][i] @ variants[k]) for u in got} for i, rep in enumerate(reps)} for k in KEYS}

    def au(k, rep, a, b):
        return auroc(np.array([val[k][rep][u] for u in a + b]), np.array([1] * len(a) + [0] * len(b), bool))

    res = {'at': now(), 'definition': __doc__, 'units_scored': len(got), 'units_missing': len(units) - len(got),
           'n': {'pos': len(pos), 'neg_random': len(neg), 'neg_random_with_backslash': len(negb)},
           'energy_median': {str(r): float(np.median([got[u]['energy'][i] for u in got])) for i, r in enumerate([4, 16])},
           'variants': {}, 'baselines': {}}
    for k in KEYS:
        out = {}
        for rep in reps:
            nv = np.array([val[k][rep][u] for u in neg])
            pv = np.array([val[k][rep][u] for u in pos])
            o = {'auroc_vs_random': au(k, rep, pos, neg), 'auroc_vs_backslash': au(k, rep, pos, negb)}
            for q, name in [(0.99, 'top1'), (0.95, 'top5')]:
                thr = float(np.quantile(nv, q))
                rec = float((pv > thr).mean())
                o[f'recall_{name}'] = rec
                o[f'enrichment_{name}'] = rec / (1 - q)
                o[f'population_precision_{name}'] = rec * N_POS / (rec * N_POS + (1 - q) * (N_KEPT - N_POS))
            out[rep] = o
        res['variants'][k] = out
    y = np.array([1] * len(pos) + [0] * len(neg), bool)
    for name, f in [('backslashes', lambda u: units[u]['n_invalid'] + units[u]['n_valid']), ('turn_tokens', lambda u: units[u]['turn_tokens']),
                    ('turn_nll', lambda u: float(got[u]['nll']))]:
        a = auroc(np.array([f(u) for u in pos + neg], float), y)
        b = auroc(np.array([f(u) for u in pos + negb], float), np.array([1] * len(pos) + [0] * len(negb), bool))
        res['baselines'][name] = {'auroc_vs_random': a, 'best_direction_vs_random': max(a, 1 - a),
                                  'auroc_vs_backslash': b, 'best_direction_vs_backslash': max(b, 1 - b)}
    # reproducibility against the span run (dense 'turn' scope, same W)
    span = {}
    for f in glob.glob(str(run_path('escape-span-attr') / 'units-w*' / '*.npz')):
        x = np.load(f)
        sc = [str(s) for s in x['scopes']]
        span[Path(f).name[:-4]] = x['scores'][sc.index('turn')]
    w = variants['json-escape-site-unit']
    a = [val['json-escape-site-unit']['dense'][u] for u in pos if u[4:] in span]
    b = [float(span[u[4:]] @ w) for u in pos if u[4:] in span]
    res['reproduction_vs_span_run'] = {'pos_turns': len(a), 'spearman': spearman(np.array(a), np.array(b)),
                                       'relative_l2': float(np.linalg.norm(np.array(a) - np.array(b)) / np.linalg.norm(b))}
    res['reproduction_vs_span_run']['valid'] = res['reproduction_vs_span_run']['spearman'] >= 0.98
    P, Q = res['variants']['json-escape-site-unit'], res['variants']['json-placebo-placebo_site-unit']
    res['criterion'] = {}
    for rep in reps:
        pl = Q[rep]['auroc_vs_random']
        c = {'auroc_vs_random': P[rep]['auroc_vs_random'], 'placebo_direction_free': max(pl, 1 - pl),
             'recall_top1': P[rep]['recall_top1'], 'enrichment_top1': P[rep]['enrichment_top1'],
             'population_precision_top1': P[rep]['population_precision_top1'], 'auroc_vs_backslash': P[rep]['auroc_vs_backslash']}
        c['passed'] = bool(res['reproduction_vs_span_run']['valid'] and c['auroc_vs_random'] >= 0.80 and c['placebo_direction_free'] <= 0.60
                           and c['recall_top1'] >= 0.10)
        res['criterion'][rep] = c
    put(d / 'analysis.json', res)
    np.savez_compressed(d / 'values.npz', ids=np.array(list(got)), **{f'{k}-{rep}': np.array([val[k][rep][u] for u in got]) for k in KEYS for rep in reps})
    for k, out in res['variants'].items():
        print(f'{k:36s}', ' | '.join(f"{rep}: auc {o['auroc_vs_random']:.3f} bs {o['auroc_vs_backslash']:.3f} rec1% {o['recall_top1']:.2f} prec1% {o['population_precision_top1']:.3f}"
                                     for rep, o in out.items()))
    print('BASELINES', json.dumps(res['baselines']))
    print('REPRO', json.dumps(res['reproduction_vs_span_run']), 'ENERGY', json.dumps(res['energy_median']))
    print('CRITERION', json.dumps(res['criterion']))


if __name__ == '__main__':
    main()
