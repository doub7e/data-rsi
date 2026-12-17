"""Post-hoc diagnostics of runs/loop-reinforce-32k (NOT pre-registered; written after result.json existed).

    reinforce_posthoc.py  (CPU) -> runs/loop-reinforce-32k/posthoc.json, posthoc.txt

1. Is the row-level noise driven by a few trajectories with large score vectors?  Split-half reliability after
   per-trajectory normalisation (unit norm, within-trajectory ranks, z-scores) and the weight share of the top 1%.
2. Why is the hazard query stable?  Mean pairwise correlation of per-sample score vectors (centred over index rows),
   same prefix vs across prefixes, for the hazard query (219 samples) and for pi_seg0 (600 random trajectories).
   A score-function term grad log pi(y) has zero mean over sampled y, so policy-gradient queries are expected to be
   near-orthogonal across trajectories; a pathwise query (gradient of a smooth model-computed risk) need not be.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from mcadv_probe import midrank_spearman  # noqa: E402


def coherence(S, groups):
    X = S - S.mean(1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    C = X @ X.T
    g = np.array(groups)
    same = g[:, None] == g[None, :]
    off = ~np.eye(len(g), dtype=bool)
    return float(C[same & off].mean()), float(C[~same].mean())


def main():
    d = run_path('loop-reinforce-32k')
    z = np.load(d / 'scores-b300.npz')
    S = z['exact'].astype(np.float64)
    meta = {s['id']: s for s in get(run_path('loop-reinforce') / 'query-pack.json')['samples']}
    sids = [str(s) for s in z['row_sample']]
    A = np.array([meta[s]['A'] for s in sids])
    by = defaultdict(list)
    for i, s in enumerate(sids):
        by[meta[s]['group']].append(i)

    def probe(W, parity=None):
        parts = []
        for g, idx in sorted(by.items()):
            idx = sorted(idx, key=lambda i: sids[i])
            if parity is not None:
                idx = idx[parity::2]
            parts.append((A[idx, None] * W[idx]).mean(0))
        return np.mean(parts, 0)
    nrm = np.linalg.norm(S, axis=1)
    w = np.sort(np.abs(A) * nrm)[::-1]
    out = {'at': now(), 'definition': __doc__, 'post_hoc': True,
           'score_norm_percentiles_50_90_99_100': np.percentile(nrm, [50, 90, 99, 100]).tolist(),
           'weight_share_top1pct': float(w[:len(w) // 100].sum() / w.sum()), 'normalisation': {}}
    hz = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    for k, W in {'raw': S, 'unit_norm': S / nrm[:, None], 'rank_within_traj': np.argsort(np.argsort(S, 1), 1) / S.shape[1] - 0.5,
                 'zscore_within_traj': (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)}.items():
        r = midrank_spearman(probe(W, 0), probe(W, 1))
        out['normalisation'][k] = {'split_half': r, 'full_spearman_brown': 2 * r / (1 + r), 'rows_spearman_vs_hazard': midrank_spearman(probe(W), hz)}
    zh = np.load(run_path('loop-hazard-attr-32k') / 'scores-b300.npz')
    h_same, h_across = coherence(zh['exact'].astype(np.float64), [str(s).split('/')[0] for s in zh['row_sample']])
    idx = np.random.default_rng(0).choice(len(sids), 600, replace=False)
    p_same, p_across = coherence(S[idx], [meta[sids[i]]['group'] for i in idx])
    out['coherence'] = {'hazard_same_prefix': h_same, 'hazard_across_prefixes': h_across, 'hazard_n': int(len(zh['row_sample'])),
                        'pi_seg0_same_context': p_same, 'pi_seg0_across_contexts': p_across, 'pi_seg0_n': 600}
    put(d / 'posthoc.json', out)
    lines = [f"loop-reinforce-32k post hoc  {out['at']}",
             f"  weight share of top 1% trajectories {out['weight_share_top1pct']:.3f}; score-norm p50/p90/p99/max {np.round(out['score_norm_percentiles_50_90_99_100'], 0).tolist()}"]
    for k, v in out['normalisation'].items():
        lines.append(f"  {k:<20} split-half {v['split_half']:+.3f}  full {v['full_spearman_brown']:+.3f}  rows~hazard {v['rows_spearman_vs_hazard']:+.3f}")
    c = out['coherence']
    lines.append(f"  per-sample score correlation: hazard same prefix {c['hazard_same_prefix']:.3f} / across {c['hazard_across_prefixes']:.3f};  "
                 f"pi_seg0 same context {c['pi_seg0_same_context']:.3f} / across {c['pi_seg0_across_contexts']:.3f}")
    (d / 'posthoc.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
