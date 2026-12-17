"""Retrieval analysis for the runaway-reasoning contrast (B300 trajectory index).

    loop_analysis.py <run> [--hw b300] [--kind loop] [--score exact|relatif|relatif_theta]

--score picks the score field of scores-<hw>.npz (exact, exact_relatif, exact_relatif_theta); non-default
scores write analysis-<hw>-<kind>-<score>.json and contrast-<hw>-<kind>-<score>-<scope>.npy.
--qnorm unit divides every per-sample score row by its L2 norm over the index before any contrast (null, split
halves and pos/neg-only included), so each query sample counts by direction, not by gradient size.  Outputs get a
'-qnorm' suffix.  Motivation: capped loop samples (~16k near-deterministic tokens, NLL ~0.03) have ~8x smaller
token-mean gradients than the short non-loop replies, so without it the contrast is ~ minus the non-loop mean.

Contrast c = mean_prefix [mean(pos) - mean(neg)] per scope.  Positive score: upweighting the training
trajectory is predicted to make the looping continuation more likely relative to closing and acting.
Training labels come from runs/loop-train-labels (fixed before attribution).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc, contrast, load, precision_at, side, spearman, topk_overlap  # noqa: E402

LABELS = ['loop', 'prose_loop', 'loop_strict', 'think20k', 'think10k', 'result_typeerror']


LABEL_SUFFIX = {'loop-train-labels': '', 'loop-train-labels-32k': '-lab32k'}


def row_labels(n, label_run='loop-train-labels', turn_ids=None):
    """Row labels (b300) or, with turn_ids (global assistant-turn ids of the H200 index), turn labels."""
    rows = get(run_path(label_run) / 'rows.json')
    out = {}
    for k in LABELS:
        y = np.zeros(9437, bool)
        y[rows[k]['row_ids']] = True
        out[k] = y
    if turn_ids is None:
        assert n == 9437
        return out
    # H200 turn index: column i is global assistant turn turn_ids[i] (saved index_ids; the index has gaps)
    z = np.load(run_path(label_run) / 'turns.npz')
    tm = np.asarray(turn_ids)
    assert len(tm) == n and tm.max() < len(z['row'])
    t = {}
    t['loop'] = z['loop'][tm]
    t['prose_loop'] = z['prose_loop'][tm]
    t['loop_strict'] = z['loop_strict'][tm]
    t['think20k'] = z['think_chars'][tm] >= 20000
    t['think10k'] = z['think_chars'][tm] >= 10000
    t['result_typeerror'] = out['result_typeerror'][z['row'][tm]]
    t['row_has_loop'] = out['loop'][z['row'][tm]]
    return t


def row_think_max(n, label_run='loop-train-labels', turn_ids=None):
    z = np.load(run_path(label_run) / 'turns.npz')
    if turn_ids is not None:
        tm = np.asarray(turn_ids)
        return z['think_chars'][tm].astype(float), z['think_chars'][tm].astype(float)
    m = np.zeros(n)
    np.maximum.at(m, z['row'], z['think_chars'])
    tot = np.zeros(n)
    np.add.at(tot, z['row'], z['think_chars'])
    return m, tot


def row_nll():
    """Per-row training loss on the tokens upstream training kept (32K-patched index records)."""
    nll = np.full(9437, np.nan)
    for f in (run_path('trajectory-index-32k') / 'factors').glob('shard-*.json'):
        for x in get(f)['records']:
            nll[x['row']] = x['nll']
    assert np.isfinite(nll).all()
    return nll


def nz(x):
    return float('nan') if x is None else x


def stratified_auroc(score, y, strat, bins=10):
    """AUROC of y within quantile bins of a covariate, pooled by positives (length-controlled)."""
    edges = np.quantile(strat, np.linspace(0, 1, bins + 1))
    b = np.clip(np.searchsorted(edges, strat, side='right') - 1, 0, bins - 1)
    num, den = 0.0, 0
    for k in range(bins):
        m = b == k
        a = auroc(score[m], y[m])
        if a is not None:
            num += a * y[m].sum()
            den += y[m].sum()
    return num / den if den else None


def evaluate(score, labels, think_max, nll=None):
    res = {}
    for k, y in labels.items():
        res[k] = {'auroc': auroc(score, y), 'base_rate': float(y.mean()),
                  'precision_at': precision_at(score, y, ks=(10, 20, 50, 100, 200)),
                  'auroc_length_stratified': stratified_auroc(score, y, think_max),
                  'auroc_nll_stratified': stratified_auroc(score, y, nll) if nll is not None else None,
                  'auroc_within_think10k': auroc(score[labels['think10k']], y[labels['think10k']])
                  if k not in ('think10k',) and labels['think10k'].sum() > 1 else None,
                  'median_rank_of_positives': float(np.median(np.argsort(np.argsort(-score))[y]) + 1) if y.any() else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--hw', default='b300')
    ap.add_argument('--kind', default='loop')
    ap.add_argument('--score', default='exact', choices=['exact', 'relatif', 'relatif_theta'])
    ap.add_argument('--qnorm', default='none', choices=['none', 'unit'])
    ap.add_argument('--labels', default='loop-train-labels', choices=sorted(LABEL_SUFFIX))
    a = ap.parse_args()
    dest = run_path(a.run)
    field = {'exact': 'exact', 'relatif': 'exact_relatif', 'relatif_theta': 'exact_relatif_theta'}[a.score]
    suffix = (('' if a.score == 'exact' else f'-{a.score}') + ('-qnorm' if a.qnorm == 'unit' else '')
              + LABEL_SUFFIX[a.labels])
    sc = load(a.run, a.hw, kind=field)
    if a.qnorm == 'unit':
        norms = np.linalg.norm(sc['S'], axis=1, keepdims=True)
        assert (norms > 0).all()
        sc['S'] = sc['S'] / norms
    pack = get(dest / 'query-pack.json')
    n = sc['S'].shape[1]
    if a.hw == 'b300':  # trajectory index: score columns are trajectory rows sc['ids'] (all 9,437 or a subset)
        ids = np.asarray(sc['ids'])
        assert len(ids) == n and len(set(ids.tolist())) == n and ids.max() < 9437
        labels = {k: v[ids] for k, v in row_labels(9437, a.labels).items()}
        think_max, think_tot = (x[ids] for x in row_think_max(9437, a.labels))
        nll = row_nll()[ids]
    else:  # H200 turn index: columns are global turn ids (with gaps)
        ids = np.asarray(sc['ids'])
        labels = row_labels(n, a.labels, turn_ids=ids)
        think_max, think_tot = row_think_max(n, a.labels, turn_ids=ids)
        nll = None
    kind = lambda s: s['kind'] == a.kind
    groups = sorted({s['group'] for s in pack['samples'] if s['kind'] == a.kind})
    out = {'at': now(), 'run': a.run, 'hw': a.hw, 'kind': a.kind, 'groups': groups, 'index_size': int(n),
           'columns': f'runs/{a.run}/scores-{a.hw}.npz index_ids (contrast-*.npy entries are aligned with them)',
           'labels': a.labels, 'scopes': {}}
    rng = np.random.default_rng(0)
    for scope in ['full', 'think', 'head']:
        c, used = contrast(sc, pack, scope, select=kind)
        if not used:
            continue
        r = {'used': used, 'eval': evaluate(c, labels, think_max, nll)}
        # the two sides of the contrast with its own prefix weights (contrast = pos_only - neg_only)
        pos_only = side(sc, pack, scope, 'pos', select=kind)
        neg_only = side(sc, pack, scope, 'neg', select=kind)
        assert np.allclose(pos_only - neg_only, c)
        r['side_sd'] = {'pos': float(pos_only.std()), 'neg': float(neg_only.std())}
        r['pos_only'] = evaluate(pos_only, labels, think_max, nll)
        r['neg_only'] = evaluate(-neg_only, labels, think_max, nll)
        r['corr_pos_neg_only'] = spearman(pos_only, neg_only)
        # split-half by prefix
        halves = []
        for rep in range(20):
            perm = rng.permutation(groups)
            g1 = set(perm[:len(groups) // 2])
            c1, _ = contrast(sc, pack, scope, select=lambda s: kind(s) and s['group'] in g1)
            c2, _ = contrast(sc, pack, scope, select=lambda s: kind(s) and s['group'] not in g1)
            halves.append({'spearman': spearman(c1, c2), 'top20_overlap': topk_overlap(c1, c2, 20),
                           'top100_overlap': topk_overlap(c1, c2, 100),
                           'auroc_loop_h1': auroc(c1, labels['loop']), 'auroc_loop_h2': auroc(c2, labels['loop'])})
        r['split_half'] = {k: float(np.mean([h[k] for h in halves])) for k in halves[0]}
        # label-shuffle null: permute pos/neg labels within each prefix
        null = []
        for rep in range(200):
            shuffled = [s for s in pack['samples'] if s['kind'] != a.kind]
            for g in groups:
                ss = [s for s in pack['samples'] if s['group'] == g]
                labs = rng.permutation([s['label'] for s in ss])
                shuffled.extend(dict(s, label=int(l)) for s, l in zip(ss, labs))
            cn, _ = contrast(sc, {'samples': shuffled}, scope, select=kind)
            null.append(auroc(cn, labels['loop']))
        null = np.array(null)
        r['shuffle_null_loop_auroc'] = {'mean': float(null.mean()), 'p95': float(np.quantile(null, .95)),
                                        'p_value': float(((null >= r['eval']['loop']['auroc']).sum() + 1) / (len(null) + 1))}
        r['top20'] = [{'row': int(ids[i]), 'score': float(c[i]), 'loop': bool(labels['loop'][i]),
                       'prose_loop': bool(labels['prose_loop'][i]), 'think_max': int(think_max[i])}
                      for i in np.argsort(-c)[:20]]
        r['bottom20'] = [{'row': int(ids[i]), 'score': float(c[i]), 'loop': bool(labels['loop'][i]),
                          'think_max': int(think_max[i])} for i in np.argsort(c)[:20]]
        np.save(dest / f'contrast-{a.hw}-{a.kind}{suffix}-{scope}.npy', c)
        out['scopes'][scope] = r
        e = r['eval']
        print(f"[{scope}] loop AUROC {nz(e['loop']['auroc']):.3f} (len-strat {nz(e['loop']['auroc_length_stratified']):.3f}, "
              f"within10k {nz(e['loop']['auroc_within_think10k']):.3f}) P@20 {e['loop']['precision_at'][20]:.2f} "
              f"P@100 {e['loop']['precision_at'][100]:.2f} base {e['loop']['base_rate']:.4f} | prose AUROC "
              f"{nz(e['prose_loop']['auroc']):.3f} P@20 {e['prose_loop']['precision_at'][20]:.2f} | think20k AUROC "
              f"{nz(e['think20k']['auroc']):.3f} | TypeError AUROC {nz(e['result_typeerror']['auroc']):.3f} P@20 "
              f"{e['result_typeerror']['precision_at'][20]:.2f} P@100 {e['result_typeerror']['precision_at'][100]:.2f} | split-half rho {r['split_half']['spearman']:.2f} top20 "
              f"{r['split_half']['top20_overlap']:.1f} | null p {r['shuffle_null_loop_auroc']['p_value']:.3f} | "
              f"pos-only loop AUROC {nz(r['pos_only']['loop']['auroc']):.3f}", flush=True)
    # trivial baselines
    out['baselines'] = {'think_max_chars': evaluate(think_max, labels, think_max, nll),
                        'think_total_chars': evaluate(think_tot, labels, think_max, nll)}
    if nll is not None:
        out['baselines']['row_nll'] = evaluate(nll, labels, think_max, nll)
    for b in out['baselines']:
        e = out['baselines'][b]
        print('baseline', b, 'loop AUROC', round(e['loop']['auroc'], 3), 'P@20', e['loop']['precision_at'][20],
              'TypeError AUROC', round(e['result_typeerror']['auroc'], 3), 'P@20', e['result_typeerror']['precision_at'][20])
    if a.score != 'exact':
        out['score'] = field
    if a.qnorm != 'none':
        out['qnorm'] = a.qnorm
    put(dest / f'analysis-{a.hw}-{a.kind}{suffix}.json', out)


if __name__ == '__main__':
    main()
