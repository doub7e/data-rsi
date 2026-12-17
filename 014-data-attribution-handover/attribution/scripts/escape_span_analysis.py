"""Span-level dilution test for the invalid-escape query (criterion pre-specified in runs/escape-span-attr/run.json).

    escape_span_analysis.py   -> runs/escape-span-attr/{span-analysis.json, span-values.json}

Inputs: runs/escape-span-attr/units-w*/<unit>.npz (scores[scope, query row] = g_scope^T W[query row], W from the 32K
index), runs/escape-span-attr/span-pack.json, runs/escape-attr/{query-pack.json, pairs.json, harness-check.json},
runs/escape-attr-32k/scores-b300.npz.
Contrast weights are those of scripts/escape_analysis.py: per pair p, d_p = S[pos] - S[neg] (escape; scope site or
full) or S[pos] - S[placebo] (placebo; placebo_site) over the 9,437 index rows; 'unit' weight = trial weight / ||d_p||,
'raw' weight = trial weight (pairs averaged within trial, trials equal).  The same weights applied to a span's query-row
scores give its contrast value; applied to the index scores they reproduce runs/escape-attr-32k/escape-contrasts.npz
(checked).  Masks: json (neg parses, 42 pairs, primary) and harness (38 pairs).
Tests (pos = turns with >= 1 invalid escape; neg = valid-only turns, neg_gold + neg_pool):
  primary   AUROC( pos: sites_invalid  vs  neg: sites_all ), primary contrast json / site / unit
  label-blind  AUROC( pos vs neg ) on sites_all and on turn
  within pos   share of pos turns (with both kinds of site) whose sites_invalid value exceeds their sites_valid value
  placebo      the same AUROCs with the placebo contrast (direction-free: max(a, 1 - a))
  baselines    label-blind turn features: number of backslash sites, valid sites, turn tokens (better direction)
Criterion: primary AUROC >= 0.80 and direction-free placebo primary AUROC <= 0.60.
Added after review (2026-12-07, before any span score was read): the site windows are token-based, so their shape
differs by class (an invalid '\\X' often spans two tokens -> 4-token window; a valid '\\\\' is one token -> 3-token window);
window shape alone separates the classes (reported as shape baselines).  Width-matched test: units whose primary scope
is one window, AUROC within each window width, pooled by positives.  The local signal counts as present only if the
pre-specified criterion holds and the width-matched AUROC is also >= 0.80 ('passed_width_matched').  Caveat recorded
with it: the index stores rank-4 factors of the row gradient while span gradients here are dense, so a pass does not by
itself attribute the row-level failure to the token mean (see runs/escape-row-dense).
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402
from contrast_analysis import auroc  # noqa: E402

RUN = 'escape-span-attr'


def query_keys(pack):
    keys = []
    for s in pack['samples']:
        for scope, spans in s['scopes'].items():
            if any(b > a for a, b in spans):
                keys.append((s['harness'], s['group'], s['label'], scope))
    return keys


def weights(S, idx, pairs, kind, scope, norm, select):
    """Vector over query rows: contrast = w @ (query-row scores)."""
    other = 'neg' if kind == 'escape' else 'placebo'
    by_trial = defaultdict(list)
    for p in pairs:
        if not select(p):
            continue
        a, b = idx.get((p['harness'], p['group'], 'pos', scope)), idx.get((p['harness'], p['group'], other, scope))
        if a is None or b is None:
            continue
        n = np.linalg.norm(S[a] - S[b]) if norm == 'unit' else 1.0
        by_trial[(p['harness'], p['trial'])].append((a, b, 1.0 / n))
    w = np.zeros(len(S))
    for v in by_trial.values():
        for a, b, s in v:
            w[a] += s / len(v) / len(by_trial)
            w[b] -= s / len(v) / len(by_trial)
    return w


def contrast_weights():
    """{variant: weight vector over query rows}, checked to reproduce runs/escape-attr-32k/escape-contrasts.npz."""
    qpack = get(run_path('escape-attr') / 'query-pack.json')
    keys = query_keys(qpack)
    z = np.load(run_path('escape-attr-32k') / 'scores-b300.npz')
    assert [(k[0], k[1]) for k in zip(map(str, z['row_sample']), map(str, z['row_scope']))] == \
        [(s['id'], sc) for s in qpack['samples'] for sc, sp in s['scopes'].items() if any(b > a for a, b in sp)]
    S = z['exact'].astype(np.float64)
    idx = {k: i for i, k in enumerate(keys)}
    pairs = get(run_path('escape-attr') / 'pairs.json')
    hc = {(x['harness'], x['group']): x['harness_pair'] for x in get(run_path('escape-attr') / 'harness-check.json')['records']}
    for p in pairs:
        p['harness_pair'] = hc[(p['harness'], p['group'])]
    masks = {'json': lambda p: p['neg_parses'], 'harness': lambda p: p['harness_pair']}
    variants = {}
    for m, sel in masks.items():
        for kind, scope in [('escape', 'site'), ('escape', 'full'), ('placebo', 'placebo_site')]:
            for norm in ('unit', 'raw'):
                variants[f'{m}-{kind}-{scope}-{norm}'] = weights(S, idx, pairs, kind, scope, norm, sel)
    ref = np.load(run_path('escape-attr-32k') / 'escape-contrasts.npz')
    check = {k: float(np.abs(w @ S - ref[f'{k}-all']).max() / np.abs(ref[f'{k}-all']).max()) for k, w in variants.items()}
    assert max(check.values()) < 1e-6, check
    return variants, check


def main():
    d = run_path(RUN)
    variants, check = contrast_weights()
    units = {u['id']: u for u in get(d / 'span-pack.json')['units']}
    pack_sha = sha(d / 'span-pack.json')
    vals = {}
    for f in glob.glob(str(d / 'units-w*' / '*.npz')):
        if f.endswith('.partial.npz'):
            continue
        x = np.load(f)
        uid = Path(f).name[:-4]
        assert str(x['span_pack_sha256']) == pack_sha and uid in units, f
        vals[uid] = {str(sc): x['scores'][i] for i, sc in enumerate(x['scopes'])}
    missing = sorted(set(units) - set(vals))
    V = {k: {uid: {sc: float(w @ s) for sc, s in v.items()} for uid, v in vals.items()} for k, w in variants.items()}
    pos = [u for u in vals if units[u]['kind'] == 'pos']
    neg = [u for u in vals if units[u]['kind'] != 'pos']
    neg_pool = [u for u in vals if units[u]['kind'] == 'neg_pool']
    neg_gold = [u for u in vals if units[u]['kind'] == 'neg_gold']

    def au(vk, a_units, a_scope, b_units, b_scope):
        x = [V[vk][u][a_scope] for u in a_units if a_scope in V[vk][u]] + [V[vk][u][b_scope] for u in b_units]
        y = [1] * sum(a_scope in V[vk][u] for u in a_units) + [0] * len(b_units)
        return auroc(np.array(x), np.array(y, bool))

    res = {'at': now(), 'definition': __doc__, 'units_scored': len(vals), 'units_missing': len(missing),
           'n': {'pos': len(pos), 'neg_gold': len(neg_gold), 'neg_pool': len(neg_pool)},
           'reproduces_row_level_contrasts_rel_max': max(check.values()), 'tests': {}}
    for k in variants:
        t = {'primary_invalid_sites_vs_neg_sites': au(k, pos, 'sites_invalid', neg, 'sites_all'),
             'invalid_sites_vs_neg_pool_sites': au(k, pos, 'sites_invalid', neg_pool, 'sites_all'),
             'invalid_sites_vs_neg_gold_sites': au(k, pos, 'sites_invalid', neg_gold, 'sites_all'),
             'label_blind_sites_all': au(k, pos, 'sites_all', neg, 'sites_all'),
             'label_blind_turn': au(k, pos, 'turn', neg, 'turn'),
             'valid_sites_of_pos_vs_neg_sites': au(k, pos, 'sites_valid', neg, 'sites_all')}
        both = [u for u in pos if 'sites_valid' in V[k][u]]
        t['within_pos_invalid_gt_valid'] = {'n': len(both), 'share': float(np.mean([V[k][u]['sites_invalid'] > V[k][u]['sites_valid'] for u in both])) if both else None}
        t['median'] = {g: {sc: float(np.median([V[k][u][sc] for u in us if sc in V[k][u]])) for sc in ('sites_invalid', 'sites_valid', 'sites_all', 'turn')
                           if any(sc in V[k][u] for u in us)} for g, us in (('pos', pos), ('neg_gold', neg_gold), ('neg_pool', neg_pool))}
        res['tests'][k] = t
    base = {}
    for name, f in [('n_sites', lambda u: units[u]['n_invalid'] + units[u]['n_valid']), ('n_valid', lambda u: units[u]['n_valid']),
                    ('turn_tokens', lambda u: units[u]['turn_tokens'])]:
        a = auroc(np.array([f(u) for u in pos + neg], float), np.array([1] * len(pos) + [0] * len(neg), bool))
        base[name] = {'auroc': a, 'best_direction': max(a, 1 - a)}
    res['baselines_label_blind'] = base

    def prim(u):
        return 'sites_invalid' if units[u]['kind'] == 'pos' else 'sites_all'
    shp = {u: (len(units[u]['scopes'][prim(u)]), sum(b - a for a, b in units[u]['scopes'][prim(u)]),
               float(np.mean([b - a > 3 for a, b in units[u]['scopes'][prim(u)]]))) for u in pos + neg}
    yl = np.array([1] * len(pos) + [0] * len(neg), bool)
    res['baselines_window_shape'] = {}
    for name, col in [('primary_scope_windows', 0), ('primary_scope_tokens', 1), ('primary_scope_share_wider_than_3', 2)]:
        a = auroc(np.array([shp[u][col] for u in pos + neg], float), yl)
        res['baselines_window_shape'][name] = {'auroc': a, 'best_direction': max(a, 1 - a)}
    for k in variants:
        by_w = defaultdict(list)
        for u in pos + neg:
            if shp[u][0] == 1:
                by_w[shp[u][1]].append(u)
        num, den, per = 0.0, 0, {}
        for w, us in sorted(by_w.items()):
            y = np.array([units[u]['kind'] == 'pos' for u in us])
            a = auroc(np.array([V[k][u][prim(u)] for u in us]), y)
            per[str(w)] = {'auroc': a, 'pos': int(y.sum()), 'neg': int((~y).sum())}
            if a is not None:
                num += a * y.sum()
                den += int(y.sum())
        res['tests'][k]['width_matched_single_window'] = {'auroc_pooled_by_pos': num / den if den else None, 'pos_used': den, 'by_width': per}
    P = res['tests']['json-escape-site-unit']
    Q = res['tests']['json-placebo-placebo_site-unit']
    pl = max(Q['primary_invalid_sites_vs_neg_sites'], 1 - Q['primary_invalid_sites_vs_neg_sites'])
    res['criterion'] = {'primary_auroc': P['primary_invalid_sites_vs_neg_sites'], 'placebo_direction_free': pl,
                        'passed': P['primary_invalid_sites_vs_neg_sites'] >= 0.80 and pl <= 0.60,
                        'label_blind_sites_all': P['label_blind_sites_all'], 'label_blind_turn': P['label_blind_turn'],
                        'best_label_blind_baseline': max(b['best_direction'] for b in base.values()),
                        'row_level_reference_auroc': get(run_path('escape-attr-32k') / 'escape-analysis.json')['gate']['json']['auroc_pool'],
                        'width_matched_auroc': P['width_matched_single_window']['auroc_pooled_by_pos'],
                        'width_matched_pos': P['width_matched_single_window']['pos_used'],
                        'best_window_shape_baseline': max(b['best_direction'] for b in res['baselines_window_shape'].values())}
    wm = res['criterion']['width_matched_auroc']
    res['criterion']['passed_width_matched'] = bool(res['criterion']['passed'] and wm is not None and wm >= 0.80)
    put(d / 'span-analysis.json', res)
    put(d / 'span-values.json', {k: V[k] for k in ('json-escape-site-unit', 'json-placebo-placebo_site-unit')})
    for k, t in res['tests'].items():
        print(f"{k:34s} inv-vs-neg {t['primary_invalid_sites_vs_neg_sites']:.3f} (pool {t['invalid_sites_vs_neg_pool_sites']:.3f}, gold-row {t['invalid_sites_vs_neg_gold_sites']:.3f}) "
              f"blind sites {t['label_blind_sites_all']:.3f} blind turn {t['label_blind_turn']:.3f} pos-valid-vs-neg {t['valid_sites_of_pos_vs_neg_sites']} "
              f"within-pos inv>val {t['within_pos_invalid_gt_valid']}")
    print('BASELINES', json.dumps(base), 'SHAPE', json.dumps(res['baselines_window_shape']))
    for k in ('json-escape-site-unit', 'json-placebo-placebo_site-unit'):
        print('WIDTH-MATCHED', k, json.dumps(res['tests'][k]['width_matched_single_window']))
    print('CRITERION', json.dumps(res['criterion']))
    print('MISSING', len(missing))


if __name__ == '__main__':
    main()
