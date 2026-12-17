"""keyturn-d0-prompt-iter: where does direct scoring (d0, v1) fail?  Writes runs/keyturn-d0-prompt-iter/failure-analysis.json.

Per scored group (GRPO-eligible rows): within-group Pearson(p_pass, pass), AUC, score range (max - min), number of
distinct scores, mean p_pass, pass rate. Across the informative groups (Pearson defined; also those with >= 2 passes and >= 2 fails), the Pearson of these
group-level properties with the group's Pearson, and the mean group Pearson by range bucket. Optional versions
(argv) add the same per-group stats for a round's scores so the compression can be compared.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put  # noqa: E402
import keyturn_d0_iter as it  # noqa: E402

k2 = it.k2


def stats(sc, g, ys):
    el = k2.eligible(g, ys)
    js = [j for j in el if j in sc]
    xs, yv = [sc[j] for j in js], [int(el[j] == 1.0) for j in js]
    if not xs:
        return None
    return {'n': len(xs), 'pass': sum(yv), 'pass_rate': round(sum(yv) / len(yv), 3),
            'pearson': k2.pearson(xs, yv), 'auc': k2.auc(xs, yv), 'range': max(xs) - min(xs),
            'distinct': len(set(xs)), 'mean_score': round(sum(xs) / len(xs), 1),
            'pessimism': round(100 * sum(yv) / len(yv) - sum(xs) / len(xs), 1),   # pass rate (%) - mean score
            'mean_pass_minus_fail': (round(sum(x for x, y in zip(xs, yv) if y) / max(1, sum(yv))
                                           - sum(x for x, y in zip(xs, yv) if not y) / max(1, len(yv) - sum(yv)), 1))}


NORMS = {'std': lambda xs, m, sd: [(x - m) / sd if sd else 0.0 for x in xs],          # GRPO
         'center': lambda xs, m, sd: [(x - m) / 100 for x in xs],                         # no std division
         'std_floor10': lambda xs, m, sd: [(x - m) / max(sd, 10.0) for x in xs],
         'std_floor20': lambda xs, m, sd: [(x - m) / max(sd, 20.0) for x in xs]}


def alignment(per_group, rng, n=4000):
    """per_group: [(ctx, xs, ys)]. Cosine between the concatenated advantages of each normalization and the true
    centered outcome y - mean(y) (the direction an outcome-reward gradient would take if the per-row score gradients
    were orthogonal and of equal norm). Context bootstrap for each normalization minus std."""
    def cos(items, norm):
        num = na = nt = 0.0
        for _, xs, ys in items:
            m, sd = sum(xs) / len(xs), (sum((x - sum(xs) / len(xs)) ** 2 for x in xs) / len(xs)) ** .5
            a = NORMS[norm](xs, m, sd)
            my = sum(ys) / len(ys)
            t = [y - my for y in ys]
            num += sum(u * v for u, v in zip(a, t)); na += sum(u * u for u in a); nt += sum(v * v for v in t)
        return num / (na * nt) ** .5 if na and nt else 0.0
    out = {k: round(cos(per_group, k), 3) for k in NORMS}
    ctxs = sorted({c for c, _, _ in per_group})
    by = {c: [x for x in per_group if x[0] == c] for c in ctxs}
    diffs = {k: [] for k in NORMS if k != 'std'}
    for _ in range(n):
        items = [x for _ in ctxs for x in by[rng.choice(ctxs)]]
        base = cos(items, 'std')
        for k in diffs:
            diffs[k].append(cos(items, k) - base)
    for k, ds in diffs.items():
        ds.sort()
        out[f'{k}-std'] = {'mean': round(out[k] - out['std'], 3), 'ci95': [round(ds[int(.025 * n)], 3), round(ds[int(.975 * n) - 1], 3)]}
    return out


def corr(a, b):
    return round(k2.pearson(a, b), 3) if len(a) > 2 else None


def summarize(rows, ver, min_each=1):
    inf = [r[ver] for r in rows if r.get(ver) and r[ver]['pearson'] is not None
           and min(r[ver]['pass'], r[ver]['n'] - r[ver]['pass']) >= min_each]
    rs = [x['pearson'] for x in inf]
    out = {'informative_groups': len(inf), 'mean_pearson': round(sum(rs) / len(rs), 3) if rs else None,
           'corr_with_pearson': {k: corr([x[k] for x in inf], rs) for k in ('range', 'distinct', 'mean_score', 'pass_rate', 'pessimism')},
           'by_range': {}}
    for lo, hi in ((0, 20), (20, 40), (40, 101)):
        b = [x['pearson'] for x in inf if lo <= x['range'] < hi]
        out['by_range'][f'{lo}-{hi - 1 if hi == 101 else hi}'] = {
            'groups': len(b), 'mean_pearson': round(sum(b) / len(b), 3) if b else None}
    out['median_range'] = sorted(x['range'] for x in inf)[len(inf) // 2] if inf else None
    return out


def main(vers):
    split = it.get(it.D / 'split.json')
    rows, per_group = [], {}
    for g in it.d0_groups():
        ys = k2.outcomes(g)
        row = {'id': g['id'], 'ctx': g['ctx'], 'stratum': g['stratum'], 'K': g['K'],
               'part': 'dev' if g['ctx'] in split['dev'] else 'test'}
        for ver in ('v1',) + tuple(vers):
            f = it.v1_file(g) if ver == 'v1' else it.D / 'scores' / ver / f'{g["ctx"]}__{g["stratum"]}.json'
            sc = it.p_pass(f, ver)
            if sc is not None:
                row[ver] = stats(sc, g, ys)
                el = k2.eligible(g, ys)
                js = [j for j in el if j in sc]
                if js and 0 < sum(el[j] == 1.0 for j in js) < len(js):
                    per_group.setdefault(ver, []).append((g['ctx'], [sc[j] for j in js], [int(el[j] == 1.0) for j in js]))
        rows.append(row)
    res = {'at': now(), 'population': 'GRPO-eligible rows of the 49 scored d0 groups; informative = Pearson defined',
           'summary': {ver: summarize(rows, ver) for ver in ('v1',) + tuple(vers)},
           'summary_min2': {ver: summarize(rows, ver, 2) for ver in ('v1',) + tuple(vers)},
           'advantage_alignment': {ver: alignment(pg, random.Random(it.SEED)) for ver, pg in per_group.items()},
           'note_alignment': 'cosine(advantage, y - mean y) over all informative groups of a version (each version on '
                             'the groups it scored); std = GRPO normalization, center = (s - mean)/100',
           'note_min2': 'groups with at least 2 passing and 2 failing eligible rows (a single pass or fail makes the '
                        'group Pearson rest on one row)', 'groups': rows}
    put(it.D / 'failure-analysis.json', res)
    for ver, a in res['advantage_alignment'].items():
        print('alignment', ver, a)
    for key in ('summary', 'summary_min2'):
        for ver, s in res[key].items():
            print(key, ver, s)


if __name__ == '__main__':
    main(sys.argv[1:])
