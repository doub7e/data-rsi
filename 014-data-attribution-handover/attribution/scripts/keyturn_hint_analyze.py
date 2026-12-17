"""Exploratory analysis of the hint-elicited key-turn queries (runs/keyturn-hint, amendment 2 of runs/keyturn-probe).

    keyturn_hint_analyze.py   (CPU, numpy) -> runs/keyturn-hint/result.json, result.txt, contrast-<ctx>-<query>-<scope>.npy

Per context and scope (all gradients under the original, hint-free prompt; scores on the 32K index):
  on   = mean(on-policy pass) - mean(on-policy fail)            (runs/keyturn-probe; only if both sides >= 2)
  H    = mean(hinted pass)    - mean(on-policy fail)
  HH   = mean(hinted pass)    - mean(hinted fail)              (hint style on both sides)
  style= mean(hinted fail)    - mean(on-policy fail)            (what the hint changes besides the decision)
Row-level split-half reliability of each (both groups halved, 50 splits, median Pearson r, Spearman-Brown; Spearman
version too); null: group labels permuted within the pooled samples (20 permutations summarised the same way).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ['pi_turn', 'nll_turn', 'pi_act', 'nll_act']


def get(p):
    return json.loads(Path(p).read_text())


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def ranks(v):
    o = np.argsort(v, kind='stable')
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    return r


def sb(r):
    return 2 * r / (1 + r) if r > -1 else float('nan')


def split_half(P, N, rng, n=50):
    rp, rs = [], []
    for _ in range(n):
        p, q = rng.permutation(len(P)), rng.permutation(len(N))
        a = P[p[:len(p) // 2]].mean(0) - N[q[:len(q) // 2]].mean(0)
        b = P[p[len(p) // 2:]].mean(0) - N[q[len(q) // 2:]].mean(0)
        rp.append(corr(a, b))
        rs.append(corr(ranks(a), ranks(b)))
    r, r2 = float(np.median(rp)), float(np.median(rs))
    return {'half_r': r, 'sb': sb(r), 'half_r_spearman': r2, 'sb_spearman': sb(r2)}


def null(P, N, rng, k=20):
    X = np.r_[P, N]
    out = []
    for _ in range(k):
        o = rng.permutation(len(X))
        out.append(split_half(X[o[:len(P)]], X[o[len(P):]], rng)['sb'])
    return {'null_sb_median': float(np.median(out)), 'null_sb_max': float(np.max(out))}


def load(run, scores_run):
    pk = get(ROOT / 'runs' / run / 'query-pack.json')
    z = np.load(ROOT / 'runs' / scores_run / 'scores-b300.npz')
    assert (z['index_ids'] == np.arange(9437)).all()
    pos = {(a, b): i for i, (a, b) in enumerate(zip(z['row_sample'].astype(str), z['row_scope'].astype(str)))}
    return pk['samples'], z['exact'].astype(np.float64), pos


def main():
    rng = np.random.default_rng(20261209)
    # on-policy turns: pack A (runs/keyturn-probe, scored in keyturn-probe-32k) and the css pack (runs/keyturn-probe-css);
    # hinted turns: runs/keyturn-hint; the latter two are scored together in runs/keyturn-extra-32k (keyturn_extra_pack.py)
    so, Eo, po = load('keyturn-probe', 'keyturn-probe-32k')
    if (ROOT / 'runs/keyturn-probe-css/query-pack.json').exists():
        sc_, Ec, pc = load('keyturn-probe-css', 'keyturn-extra-32k')
        po = {**po, **{k: v + len(Eo) for k, v in pc.items() if k[0] in {s['id'] for s in sc_}}}
        so, Eo = so + sc_, np.concatenate([Eo, Ec])
    sh, Eh, ph = load('keyturn-hint', 'keyturn-extra-32k')
    d = ROOT / 'runs/keyturn-hint'
    ctxs = list(dict.fromkeys(s['context'] for s in sh))
    res, lines = {}, []
    for c in ctxs:
        res[c] = {}
        for sc in SCOPES:
            def M(samples, E, pos, lab):
                ids = [s['id'] for s in samples if s['context'] == c and s['label'] == lab and (s['id'], sc) in pos]
                return E[[pos[(i, sc)] for i in ids]] if ids else np.zeros((0, 9437))
            on1, on0 = M(so, Eo, po, 1), M(so, Eo, po, 0)
            h1, h0 = M(sh, Eh, ph, 1), M(sh, Eh, ph, 0)
            r = {'n': {'on_pass': len(on1), 'on_fail': len(on0), 'hint_pass': len(h1), 'hint_fail': len(h0)}}
            Q = {}
            for name, (P, N) in {'on': (on1, on0), 'H': (h1, on0), 'HH': (h1, h0), 'style': (h0, on0)}.items():
                if len(P) < 2 or len(N) < 2:
                    continue
                Q[name] = P.mean(0) - N.mean(0)
                np.save(d / f'contrast-{c}-{name}-{sc}.npy', Q[name].astype(np.float32))
                r[name] = {**split_half(P, N, rng), **(null(P, N, rng) if sc == 'pi_turn' else {})}
            names = list(Q)
            r['corr'] = {f'{a}|{b}': corr(Q[a], Q[b]) for i, a in enumerate(names) for b in names[i + 1:]}
            res[c][sc] = r
            lines.append(f"{c} {sc} n {r['n']}")
            for name in names:
                v = r[name]
                lines.append(f"    {name:5s} SB {v['sb']:.3f} (half {v['half_r']:.3f}; Spearman SB {v['sb_spearman']:.3f})"
                             + (f"  null SB median {v['null_sb_median']:.3f} max {v['null_sb_max']:.3f}" if 'null_sb_median' in v else ''))
            lines.append('    corr ' + ', '.join(f'{k} {v:.3f}' for k, v in r['corr'].items()))
    (d / 'result.json').write_text(json.dumps({'contexts': res}, indent=2) + '\n')
    (d / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
