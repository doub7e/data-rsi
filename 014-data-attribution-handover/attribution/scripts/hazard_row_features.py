"""Why do rows get a large close-hazard LoRIF score?  Token-level closing features of the trained targets
(runs/hazard-why; descriptive, directions written in run.json before this ran).

    hazard_row_features.py   (CPU, light)  -> runs/hazard-why/{features.npz, summary.json, summary.txt}

Trained target per row = the assistant turns of runs/prepare/rows.arrow (spans runs/prepare/turns.jsonl), cut as the
32K-patched index cut them (runs/trajectory-index-32k/truncation-plan.json: turns before the boundary turn whole, the
boundary turn's first max(0, t_upstream - 4) tokens, later turns dropped).  Reasoning = from the turn's '<think>' to
its '</think>' (or the cut).  In the data the model closes right after '.' (token 13), the form the query measures.
Per row:
  T        trained target tokens                 R   reasoning tokens
  D        '.' tokens inside reasoning            C   '</think>' right after '.'      U  turns closed otherwise / not closed
  dot_per_tok = D / T, close_per_dot = C / D, close_per_tok = C / T, think_share = R / T
First-order reading of the score (row gradient = token-mean NLL): a '.'->'</think>' target raises p('</think>' | '.')
(loop-suppressing); a '.'->text target lowers it in proportion to p('</think>') there (loop-promoting).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc, spearman  # noqa: E402

OPEN, CLOSE, DOT = 151667, 151668, 13
RUN = 'hazard-why'


def features():
    ids = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end']))
    aff = {x['row']: x['boundary'] for x in get(run_path('trajectory-index-32k') / 'truncation-plan.json')['affected']}
    n = len(ids)
    F = {k: np.zeros(n) for k in ['T', 'R', 'D', 'C', 'U', 'turns', 'opened']}
    for r in range(n):
        v = ids[r].values.to_numpy(zero_copy_only=False)
        for k, (s, e) in enumerate(spans[r]):
            if r in aff and k >= aff[r]['k']:
                if k > aff[r]['k']:
                    break
                e = s + max(0, aff[r]['t_upstream'] - 4)
            seg = v[s:e]
            if not len(seg):
                continue
            F['T'][r] += len(seg)
            F['turns'][r] += 1
            if seg[0] != OPEN:
                continue
            F['opened'][r] += 1
            w = np.where(seg == CLOSE)[0]
            end = int(w[0]) if len(w) else len(seg)
            th = seg[1:end]
            F['R'][r] += len(th)
            F['D'][r] += int((th == DOT).sum())
            if len(w) and end >= 1 and seg[end - 1] == DOT:
                F['C'][r] += 1
            else:
                F['U'][r] += 1
    return F


def main():
    d = run_path(RUN)
    d.mkdir(exist_ok=True)
    F = features()
    np.savez(d / 'features.npz', **F)
    T, D, C, R = F['T'], F['D'], F['C'], F['R']
    der = {'dot_per_tok': D / T, 'close_per_dot': C / np.maximum(D, 1), 'close_per_tok': C / T, 'think_share': R / T,
           'dots_per_close': D / np.maximum(C, 1), 'T': T, 'D': D, 'C': C, 'R': R, 'U': F['U']}
    c = np.load(run_path('loop-hazard-attr-32k') / 'contrast-hazard-exact.npy')
    old = np.load(run_path('loop-attr-32k') / 'contrast-b300-loop-qnorm-full.npy')
    o = np.argsort(-c, kind='stable')
    top, bot = o[:128], o[-128:]
    big = np.abs(c) >= np.quantile(np.abs(c), 0.9)  # rows where the sign is well determined
    out = {'at': now(), 'definition': __doc__, 'n_rows': int(len(T)), 'turns_opened_share': float(F['opened'].sum() / F['turns'].sum()),
           'closes_after_dot_share': float(C.sum() / max(C.sum() + F['U'].sum(), 1)), 'features': {}}
    for k, x in der.items():
        out['features'][k] = {
            'spearman_hazard_all': spearman(c, x), 'spearman_hazard_top_decile_abs': spearman(c[big], x[big]),
            'spearman_old_qnorm_all': spearman(old, x),
            'median_hz_top128': float(np.median(x[top])), 'median_hz_bottom128': float(np.median(x[bot])),
            'median_all': float(np.median(x)), 'auroc_top_vs_bottom': auroc(np.r_[x[top], x[bot]], np.r_[np.ones(128), np.zeros(128)])}
    put(d / 'summary.json', out)
    lines = [f"rows {out['n_rows']}  turns opening with <think> {out['turns_opened_share']:.3f}  closes right after '.' {out['closes_after_dot_share']:.3f}"]
    for k, v in out['features'].items():
        lines.append(f"{k:<14} rho(c) {v['spearman_hazard_all']:+.3f}  rho(c | top-decile |c|) {v['spearman_hazard_top_decile_abs']:+.3f}  "
                     f"rho(old) {v['spearman_old_qnorm_all']:+.3f}  median top {v['median_hz_top128']:.4g} bottom {v['median_hz_bottom128']:.4g} "
                     f"all {v['median_all']:.4g}  AUROC top>bottom {v['auroc_top_vs_bottom']:.3f}")
    (d / 'summary.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
