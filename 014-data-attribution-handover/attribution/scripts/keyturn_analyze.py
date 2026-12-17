"""Analysis of runs/keyturn-probe (pre-specified in its run.json): rubric-label contrast queries of Claude-located key
turns, scored on the 32K trajectory index (runs/keyturn-probe-32k for pack A; runs/keyturn-extra-32k for the css pack).

    keyturn_analyze.py   (CPU, numpy) -> runs/keyturn-probe/result.json, result.txt, contrast-<ctx>-<scope>.npy

Contrast of context c, scope s: c = mean_{pass} S_j - mean_{fail} S_j over the 9,437 rows (S_j = exact LoRIF score of
sample j's gradient; S > 0: upweighting the row raises the sample's log-probability), i.e. the REINFORCE query.
Row-level split-half reliability: 50 label-stratified random halves A/B, r = Pearson(c_A, c_B) over rows, median r,
Spearman-Brown 2r/(1+r) for the full sample (also with Spearman rank correlation, the metric of the loop-line probes).
Null: labels permuted within the context (counts kept), 20 permutations, each summarised exactly like the observed
value (median over 50 splits, then Spearman-Brown).  Decision P1/P2/P3 on the primary scope pi_turn over the primary
contexts (css-retry, a second call of the css decision, is secondary and cannot trigger the decision); eligible:
min(pass, fail) >= 8.  Samples without a clean act span are left out of the act scopes only.
Exploratory: cross-context correlation, correlation with the label-free mean-score query, keyword enrichment of the
top/bottom-50 rows (runs/train-text-cache/turns.pkl), coherence of per-sample score vectors.
"""
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/keyturn-probe'
# (query pack, its 32K scores): pack A = mlflow, flood, datacenter; pack B = css, css-retry (sampled later, scored
# separately with the same index, projection and solve); a pair whose scores do not exist yet is skipped and reported.
PAIRS = [(RUN / 'query-pack.json', ROOT / 'runs/keyturn-probe-32k/scores-b300.npz'),
         (ROOT / 'runs/keyturn-probe-css/query-pack.json', ROOT / 'runs/keyturn-extra-32k/scores-b300.npz')]
# pack B is scored inside runs/keyturn-extra (hinted turns + pack B, one solve: scripts/keyturn_extra_pack.py); only the
# samples of the listed pack are used, the other rows of the score file are not looked up.
SCOPES = ['pi_turn', 'nll_turn', 'pi_act', 'nll_act']
PRIMARY = 'pi_turn'
PRIMARY_CTX = ['mlflow', 'css', 'flood', 'datacenter']
KEYWORDS = {'mlflow': r'mlflow', 'css': r'setProperty|getComputedStyle|\.style\.|stylesheet|\.css\b',
            'css-retry': r'setProperty|getComputedStyle|\.style\.|stylesheet|\.css\b',
            'flood': r'\.interpolate\(|ffill|bfill|fillna', 'datacenter': r'haversine|great.circle|geodesic'}


def get(p):
    return json.loads(Path(p).read_text())


def put(p, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=2) + '\n')


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def contrast(S, y):
    return S[y == 1].mean(0) - S[y == 0].mean(0)


def ranks(v):
    o = np.argsort(v, kind='stable')
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    return r


def sb(r):
    return 2 * r / (1 + r) if r > -1 else float('nan')


def split_half(S, y, rng, n=50):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rp, rs = [], []
    for _ in range(n):
        p, q = rng.permutation(pos), rng.permutation(neg)
        A = np.r_[p[:len(p) // 2], q[:len(q) // 2]]
        B = np.r_[p[len(p) // 2:], q[len(q) // 2:]]
        a, b = contrast(S[A], y[A]), contrast(S[B], y[B])
        rp.append(corr(a, b))
        rs.append(corr(ranks(a), ranks(b)))
    r, r2 = float(np.median(rp)), float(np.median(rs))
    return r, sb(r), r2, sb(r2)


def main():
    samples, blocks, pos, missing = [], [], {}, []
    for pf, sf in PAIRS:
        if not (pf.exists() and sf.exists()):
            missing.append(str(sf.relative_to(ROOT)))
            continue
        z = np.load(sf)
        assert (z['index_ids'] == np.arange(9437)).all()
        base = sum(len(b) for b in blocks)
        blocks.append(z['exact'].astype(np.float64))
        mine = {s['id'] for s in get(pf)['samples']}
        for i, key in enumerate(zip(z['row_sample'].astype(str), z['row_scope'].astype(str))):
            if key[0] in mine:
                assert key not in pos
                pos[key] = base + i
        samples += get(pf)['samples']
    exact = np.concatenate(blocks)
    lab = {s['id']: (s['context'], s['label']) for s in samples}
    assert len(lab) == len(samples)
    ctxs = list(dict.fromkeys(s['context'] for s in samples))
    rng = np.random.default_rng(20261208)
    res, C = {}, {}
    for c in ctxs:
        ids = [s['id'] for s in samples if s['context'] == c]
        y = np.array([lab[i][1] for i in ids])
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        res[c] = {'pass': n1, 'fail': n0, 'eligible': min(n1, n0) >= 8, 'scopes': {}}
        if min(n1, n0) < 2:
            continue
        for s in SCOPES:
            keep = [k for k, i in enumerate(ids) if (i, s) in pos]
            ys = y[keep]
            if min((ys == 1).sum(), (ys == 0).sum()) < 2:
                continue
            S = exact[[pos[(ids[k], s)] for k in keep]]
            cc = contrast(S, ys)
            C[(c, s)] = cc
            np.save(RUN / f'contrast-{c}-{s}.npy', cc.astype(np.float32))
            r, rel, r_sp, rel_sp = split_half(S, ys, rng)
            null = [split_half(S, rng.permutation(ys), rng)[1] for _ in range(20)]
            Sn = S / np.linalg.norm(S, axis=1, keepdims=True)
            G = Sn @ Sn.T
            off = G[~np.eye(len(G), dtype=bool)]
            res[c]['scopes'][s] = {'n_samples': len(keep), 'split_half_r': r, 'reliability_sb': rel,
                                   'split_half_r_spearman': r_sp, 'reliability_sb_spearman': rel_sp,
                                   'null_sb_median': float(np.median(null)), 'null_sb_max': float(np.max(null)),
                                   'corr_with_mean_score_query': corr(cc, S.mean(0)),
                                   'per_sample_score_coherence': float(off.mean()),
                                   'contrast_norm_over_mean_norm': float(np.linalg.norm(cc) / np.linalg.norm(S.mean(0)))}
    # cross-context
    cross = {}
    for i, a in enumerate(ctxs):
        for b in ctxs[i + 1:]:
            if (a, PRIMARY) in C and (b, PRIMARY) in C:
                cross[f'{a}|{b}'] = corr(C[(a, PRIMARY)], C[(b, PRIMARY)])
    # keyword enrichment (rows whose assistant turns match the task keyword)
    with open(ROOT / 'runs/train-text-cache/turns.pkl', 'rb') as fh:
        tt = pickle.load(fh)
    text = [''] * 9437
    for t in tt['turns']:
        text[t['row']] += t['text'] + '\n'
    kw = {}
    for c in ctxs:
        if (c, PRIMARY) not in C:
            continue
        hit = np.array([bool(re.search(KEYWORDS[c], x)) for x in text])
        o = np.argsort(-C[(c, PRIMARY)], kind='stable')
        kw[c] = {'keyword': KEYWORDS[c], 'base_rate': float(hit.mean()), 'top50_rate': float(hit[o[:50]].mean()),
                 'bottom50_rate': float(hit[o[-50:]].mean()), 'top128_rate': float(hit[o[:128]].mean()),
                 'bottom128_rate': float(hit[o[-128:]].mean())}
    elig = [c for c in ctxs if res[c]['eligible'] and PRIMARY in res[c]['scopes'] and c in PRIMARY_CTX]
    best = max([res[c]['scopes'][PRIMARY]['reliability_sb'] for c in elig], default=float('nan'))
    decision = 'P1' if best >= 0.5 else 'P2' if best >= 0.3 else 'P3'
    out = {'decision': decision, 'best_primary_reliability': best, 'eligible': elig, 'contexts': res,
           'score_files_missing': missing,
           'cross_context_corr_primary': cross, 'keyword_enrichment_primary': kw,
           'eligible_secondary': [c for c in ctxs if res[c]['eligible'] and c not in PRIMARY_CTX],
           'reference': 'runaway-loop line (Spearman between halves): MC advantage (runs/loop-mcadv-32k) half-sample 0.073, '
                        'full-sample SB 0.136; first-segment REINFORCE (runs/loop-reinforce-32k, 1,224 trajectories) '
                        'half-sample 0.114, full-sample SB 0.205; close-hazard query 0.96'}
    put(RUN / 'result.json', out)
    lines = [f'DECISION {decision}  (best eligible pi_turn reliability {best:.3f})'] + [f'MISSING {m}' for m in missing]
    for c in ctxs:
        r = res[c]
        lines.append(f"{c}: pass {r['pass']} fail {r['fail']} eligible {r['eligible']}")
        for s, v in r['scopes'].items():
            lines.append(f"   {s:9s} n {v['n_samples']} SB {v['reliability_sb']:.3f} (half r {v['split_half_r']:.3f}; Spearman half "
                         f"{v['split_half_r_spearman']:.3f} SB {v['reliability_sb_spearman']:.3f}; null SB median "
                         f"{v['null_sb_median']:.3f} max {v['null_sb_max']:.3f})  corr(mean-query) "
                         f"{v['corr_with_mean_score_query']:.3f}  coherence {v['per_sample_score_coherence']:.3f}")
    lines.append('cross-context corr (pi_turn): ' + ', '.join(f'{k} {v:.3f}' for k, v in cross.items()))
    for c, v in kw.items():
        lines.append(f"keyword {c} /{v['keyword']}/ base {v['base_rate']:.3f} top50 {v['top50_rate']:.3f} bottom50 {v['bottom50_rate']:.3f} "
                     f"top128 {v['top128_rate']:.3f} bottom128 {v['bottom128_rate']:.3f}")
    (RUN / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
