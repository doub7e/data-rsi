"""Where inside a training row does its close-hazard score come from?  (runs/hazard-tokens, CPU, light)

    hazard_tokens_analysis.py   -> runs/hazard-tokens/{analysis.json, analysis.txt, result.json, examples.json}

Input: runs/hazard-tokens/rows/<row>.npz (scripts/hazard_tokens.py): per target token t of the row, share_t = -D_t / n
(sum over t = the row's full-projection loop-promoting score; > 0 pushes toward loops).
Token categories (from the trained token sequence; each assistant turn starts with '<think>'):
  close_after_dot   '</think>' whose previous token is '.'          close_other   any other '</think>'
  think_after_dot   reasoning token right after '.' (the model continued instead of closing)
  think_other       other reasoning tokens                         action        tokens after '</think>' in the turn
  open              '<think>'                                       end           '<|im_end|>'
Per arm (hz_top, hz_bot): summed share per category (mean over rows), and the share of the row score each carries.
Also: share of the row score from reasoning positions where the base model's p('</think>') is high (deciles of the
mid-point log p('</think>') at reasoning tokens right after '.'), the most loop-promoting next-tokens after '.', and
the highest-share 40-token windows with decoded text (examples.json).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

RUN = 'hazard-tokens'
OPEN, CLOSE, DOT, END = 151667, 151668, 13, 151645
CATS = ['close_after_dot', 'close_other', 'think_after_dot', 'think_other', 'action', 'open', 'end']


def categorize(tok, pos, all_ids):
    """Category per target token; all_ids = the full input ids of the row (for the previous token)."""
    cat = np.empty(len(tok), dtype=object)
    in_think = False
    prev_pos = -2
    for k, (t, p) in enumerate(zip(tok, pos)):
        if p != prev_pos + 1:  # new target span = new assistant turn
            in_think = False
        prev_pos = p
        prev = all_ids[p - 1]
        if t == OPEN:
            cat[k] = 'open'
            in_think = True
        elif t == CLOSE:
            cat[k] = 'close_after_dot' if prev == DOT else 'close_other'
            in_think = False
        elif t == END:
            cat[k] = 'end'
        elif in_think:
            cat[k] = 'think_after_dot' if prev == DOT else 'think_other'
        else:
            cat[k] = 'action'
    return cat


def row_ids_fn():
    """Input ids exactly as scripts/hazard_tokens.py::row_input built them (patched rows: the kept segments)."""
    import pyarrow as pa
    table = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    aff = {x['row']: x for x in get(run_path('trajectory-index-32k') / 'truncation-plan.json')['affected']}

    def row_ids(r):
        ids = table[r].values.to_numpy(zero_copy_only=False)
        if r in aff:
            return np.concatenate([ids[lo:hi] for lo, hi in aff[r]['segments']])
        return ids
    return row_ids


def main():
    from tokenizers import Tokenizer
    row_ids = row_ids_fn()
    d = run_path(RUN)
    tok = Tokenizer.from_file(str(ROOT / get(run_path('assets') / 'result.json')['model_path'] / 'tokenizer.json'))
    files = sorted((d / 'rows').glob('[0-9]*.npz'))
    per = defaultdict(lambda: defaultdict(list))
    nexttok = {'hz_top': Counter(), 'hz_bot': Counter()}
    nextcnt = {'hz_top': Counter(), 'hz_bot': Counter()}
    dec = {'hz_top': np.zeros(10), 'hz_bot': np.zeros(10)}
    lc_all = []
    windows = []
    hi = {'hz_top': defaultdict(list), 'hz_bot': defaultdict(list)}
    checks = []
    for f in files:
        z = np.load(f)
        r, arm = int(f.stem), str(z['arm'])
        ids = row_ids(r)
        pos, t, share = z['pos'], z['tok'], -z['D'] / float(z['n'])
        cat = categorize(t, pos, ids)
        checks.append((float(z['s_dec']), float(z['s_full']), float(z['s_r4']), float(z['c_stored'])))
        for c in CATS:
            per[arm][c].append(float(share[cat == c].sum()))
        per[arm]['row_score'].append(float(share.sum()))
        per[arm]['n_tokens'].append(int(z['n']))
        m = cat == 'think_after_dot'
        for tt, s in zip(t[m], share[m]):
            nexttok[arm][int(tt)] += float(s)
            nextcnt[arm][int(tt)] += 1
        lc_all.append(z['lclose'][m])
        windows.append((r, arm, pos, share, ids))
        # positions right after '.' inside reasoning: the target either closes ('</think>') or continues
        after = (cat == 'think_after_dot') | (cat == 'close_after_dot')
        for thr in (0.03, 0.3):
            hp = after & (np.exp(z['lclose']) >= thr)
            hi[arm][f'continue_p{thr}'].append(int((hp & (cat == 'think_after_dot')).sum()))
            hi[arm][f'close_p{thr}'].append(int((hp & (cat == 'close_after_dot')).sum()))
            hi[arm][f'share_continue_p{thr}'].append(float(share[hp & (cat == 'think_after_dot')].sum()))
    edges = np.quantile(np.concatenate(lc_all), np.linspace(0, 1, 11))
    for r, arm, pos, share, ids in windows:
        z = np.load(d / 'rows' / f'{r}.npz')
        cat = categorize(z['tok'], pos, ids)
        m = cat == 'think_after_dot'
        b = np.clip(np.searchsorted(edges, z['lclose'][m], side='right') - 1, 0, 9)
        np.add.at(dec[arm], b, share[m])
    out = {'at': now(), 'definition': __doc__, 'rows': {a: len(v['row_score']) for a, v in per.items()},
           'categories': {}, 'think_after_dot_by_pclose_decile': {}, 'next_token_after_dot': {}}
    for arm, v in per.items():
        n = len(v['row_score'])
        tot = np.array(v['row_score'])
        out['categories'][arm] = {c: {'mean_share': float(np.mean(v[c])), 'fraction_of_mean_score': float(np.mean(v[c]) / tot.mean()),
                                      'rows_positive': int((np.array(v[c]) > 0).sum())} for c in CATS}
        out['categories'][arm]['row_score_mean'] = float(tot.mean())
        out['think_after_dot_by_pclose_decile'][arm] = (dec[arm] / n).tolist()
        top = sorted(nexttok[arm].items(), key=lambda x: -abs(x[1]))[:25]
        out['next_token_after_dot'][arm] = [{'token': tok.decode([k]), 'id': k, 'share_sum_per_row': s / n, 'count': nextcnt[arm][k]} for k, s in top]
    out['pclose_decile_edges_log'] = edges.tolist()
    out['high_hazard_positions'] = {a: {k: {'mean_per_row': float(np.mean(v)), 'median_per_row': float(np.median(v))} for k, v in d.items()} for a, d in hi.items()}
    ch = np.array(checks)
    out['consistency'] = {'pearson_dec_full': float(np.corrcoef(ch[:, 0], ch[:, 1])[0, 1]),
                          'pearson_dec_stored': float(np.corrcoef(ch[:, 0], ch[:, 3])[0, 1]),
                          'pearson_r4_stored': float(np.corrcoef(ch[:, 2], ch[:, 3])[0, 1]),
                          'sign_agree_dec_stored': float((np.sign(ch[:, 0]) == np.sign(ch[:, 3])).mean())}
    # examples: highest |share| 40-token windows (sum), 3 per arm-direction, from distinct rows
    ex = {'loop_promoting_in_hz_top': [], 'loop_suppressing_in_hz_bot': []}
    for key, arm, sgn in [('loop_promoting_in_hz_top', 'hz_top', 1), ('loop_suppressing_in_hz_bot', 'hz_bot', -1)]:
        cands = []
        for r, a, pos, share, ids in windows:
            if a != arm or len(share) < 40:
                continue
            cs = np.convolve(sgn * share, np.ones(40), 'valid')
            k = int(np.argmax(cs))
            cands.append((float(cs[k]), r, k, pos, share, ids))
        for s, r, k, pos, share, ids in sorted(cands, key=lambda x: -x[0])[:8]:
            p0, p1 = int(pos[k]), int(pos[k + 39]) + 1
            ex[key].append({'row': r, 'window_share': sgn * s, 'row_score': float(share.sum()),
                            'context_before': tok.decode([int(x) for x in ids[max(0, p0 - 120):p0]], skip_special_tokens=False),
                            'window': tok.decode([int(x) for x in ids[p0:p1]], skip_special_tokens=False),
                            'after': tok.decode([int(x) for x in ids[p1:p1 + 40]], skip_special_tokens=False)})
    put(d / 'examples.json', ex)
    put(d / 'analysis.json', out)
    lines = [f"rows {out['rows']}  consistency {json.dumps(out['consistency'])}"]
    for arm in ['hz_top', 'hz_bot']:
        c = out['categories'][arm]
        lines.append(f"{arm}: mean row score {c['row_score_mean']:+.2f}")
        for k in CATS:
            lines.append(f"   {k:<16} {c[k]['mean_share']:+9.3f}  ({100 * c[k]['fraction_of_mean_score']:+6.1f}% of score)  rows>0 {c[k]['rows_positive']}")
        lines.append('   think_after_dot by p(close) decile (low->high): ' + ' '.join(f'{x:+.2f}' for x in out['think_after_dot_by_pclose_decile'][arm]))
        h = out['high_hazard_positions'][arm]
        lines.append('   after-"." positions with p(close)>=0.03: continue %.1f / close %.1f per row (share from continuing %+.1f); p>=0.3: continue %.1f / close %.1f'
                     % (h['continue_p0.03']['mean_per_row'], h['close_p0.03']['mean_per_row'], h['share_continue_p0.03']['mean_per_row'],
                        h['continue_p0.3']['mean_per_row'], h['close_p0.3']['mean_per_row']))
        lines.append('   next token after "." (share/row, count): ' + ', '.join(f"{x['token']!r}:{x['share_sum_per_row']:+.2f}/{x['count']}" for x in out['next_token_after_dot'][arm][:15]))
    (d / 'analysis.txt').write_text('\n'.join(lines) + '\n')
    c = out['categories']
    put(d / 'result.json', {'at': now(), 'metrics': {
        'rows': sum(out['rows'].values()), 'pearson_dec_vs_full': round(out['consistency']['pearson_dec_full'], 4),
        'pearson_dec_vs_stored': round(out['consistency']['pearson_dec_stored'], 4),
        **{f'{a}_{k}_pct': round(100 * c[a][k]['fraction_of_mean_score'], 1) for a in c for k in ['close_after_dot', 'think_after_dot', 'think_other', 'action']}}})
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
