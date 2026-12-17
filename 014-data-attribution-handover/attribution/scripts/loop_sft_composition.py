"""What each continued-SFT condition actually trained on, and where the attribution signal sits.

    loop_sft_composition.py   -> runs/loop-sft/composition.json

Upstream ColdStart training (002 evidence/upstream-32k-base.yaml) and our continued SFT both use LLaMA-Factory
cutoff_len 32768 with mask_history false (mlfoundations/llama-factory@d20b866 supervised.py): turns are encoded
in order and every turn that starts after the 32,768-token budget is dropped (the boundary turn is partly cut).
The B300 trajectory index instead covers every target token (40,960 sliding windows, overlap 2,048).
Per condition: rows, turns, reasoning length distribution, rows longer than 32,768 tokens, share of target
tokens inside the first 32,768 tokens (approximation: token position < 32,768 in the full rendering), loop
labels; for the decomposed rows, share of the trajectory score carried by turns that start at or after 32,768.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import now, put, run_path  # noqa: E402
from loop_labels import loop_stats  # noqa: E402

CUT = 32768
EMPTY = '<think>\n\n</think>\n\n'


def main():
    t = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()
    L = np.array([len(x) for x in t['ids'].to_pylist()])
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end'], x['message_index']))
    z = np.load(run_path('loop-train-labels') / 'turns.npz')
    start = {(r, m): s for r, v in spans.items() for s, _, m in v}
    tstart = np.array([start[(int(r), int(m))] for r, m in zip(z['row'], z['mi'])])

    def kept(rows):
        tot = sum(e - s for r in rows for s, e, _ in spans[r])
        k = sum(max(0, min(e, CUT) - s) for r in rows for s, e, _ in spans[r] if s < CUT)
        return tot, k

    tot_all, kept_all = kept(range(len(L)))
    out = {'at': now(), 'definition': __doc__, 'cutoff': CUT,
           'corpus': {'rows': int(len(L)), 'rows_over_cutoff': int((L > CUT).sum()),
                      'target_tokens': int(tot_all), 'target_tokens_within_cutoff_share': kept_all / tot_all,
                      'turns_starting_after_cutoff_share': float(np.mean(tstart >= CUT))},
           'labels_after_cutoff': {k: {'n': int(z[k].sum()), 'start_after_cutoff_share': float(np.mean(tstart[z[k].astype(bool)] >= CUT))}
                                   for k in ['loop', 'prose_loop', 'loop_strict', 'rep3']},
           'conditions': {}}
    plan = json.load(open(run_path('loop-sft') / 'plan.json'))
    for c, ids in plan['conditions'].items():
        th = []
        dup_long = 0
        for line in open(run_path('loop-sft') / 'data' / c / 'train.jsonl'):
            for m in json.loads(line)['conversations']:
                if m['role'] != 'assistant':
                    continue
                body = m['content'][len(EMPTY):]
                think = body.split('</think>')[0].replace('<think>', '', 1)
                th.append(len(think))
                dup_long += len(think) > 3000 and loop_stats(think)[0] >= 0.3
        th = np.array(th)
        tot, k = kept(ids)
        sel = np.isin(z['row'], ids)
        out['conditions'][c] = {
            'rows': len(ids), 'assistant_turns': int(len(th)), 'turns_per_row': len(th) / len(ids),
            'think_chars_mean': float(th.mean()), 'think_chars_p50': float(np.median(th)),
            'think_chars_p90': float(np.quantile(th, .9)), 'think_chars_max': int(th.max()),
            'think_over_3000_share': float(np.mean(th > 3000)), 'think_over_10000_share': float(np.mean(th > 10000)),
            'think_chars_total': int(th.sum()), 'long_think_with_dup_ge_0.3': int(dup_long),
            'rows_over_cutoff_share': float(np.mean(L[ids] > CUT)), 'row_tokens_p50': float(np.median(L[ids])),
            'target_tokens': int(tot), 'target_tokens_within_cutoff_share': k / tot,
            'labelled_loop_turns': int(z['loop'][sel].sum()), 'labelled_prose_loop_turns': int(z['prose_loop'][sel].sum())}
    d = json.load(open(run_path('loop-attr') / 'turn-decompose-full-loop.json'))
    dec = {}
    for r, v in d['rows'].items():
        se = sorted(spans[int(r)])
        tot = v['reconstructed']
        beyond = sum(q['contribution'] for q in v['turns'] if se[q['k']][0] >= CUT)
        dec[r] = {'row_tokens': int(L[int(r)]), 'index_score': v['index_score'], 'reconstructed': tot,
                  'share_from_turns_after_cutoff': beyond / tot if tot else None,
                  'top3_turns_start_token': [se[q['k']][0] for q in sorted(v['turns'], key=lambda q: -q['contribution'])[:3]]}
    out['decomposed_rows'] = dec
    top_rows = [r for r in dec if dec[r]['index_score'] > 0 and r in {str(x) for x in plan['conditions']['top']}]
    out['decomposed_top_rows_median_share_after_cutoff'] = float(np.median([dec[r]['share_from_turns_after_cutoff'] for r in top_rows]))
    put(run_path('loop-sft') / 'composition.json', out)
    for c, v in out['conditions'].items():
        print(c, {k: round(x, 3) if isinstance(x, float) else x for k, x in v.items()})
    print('corpus', out['corpus'])
    print('decomposed top rows, median share after cutoff', out['decomposed_top_rows_median_share_after_cutoff'], len(top_rows))


if __name__ == '__main__':
    main()
