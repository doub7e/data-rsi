"""Training-side loop labels restricted to the text upstream training actually saw (LLaMA-Factory cutoff_len 32768).

    loop_labels_retained.py   (CPU job, needs the tokenizer) -> runs/loop-train-labels-32k/{turns.npz, rows.json, summary.json}

runs/loop-train-labels labels every published assistant turn.  For the 1,879 rows the upstream processor cuts
(runs/trajectory-index-32k/truncation-plan.json): turns after the boundary pair are dropped (no label, think 0); the
boundary turn keeps its first max(0, t_upstream - 4) target tokens of the index rendering (the 4 empty-think tokens
come first upstream), which are decoded and re-labelled with the same detector (scripts/loop_labels.py); reasoning
without a closing tag counts as reasoning.  All other turns keep their original labels.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from loop_labels import loop_stats  # noqa: E402

OUT = 'loop-train-labels-32k'
MODEL = 'assets/hub/models--open-thoughts--OpenThinkerAgent-8B-ColdStartSFTForRL/snapshots/5f497cf74a99f67265ef41a4a91698b3e505c660'
EMPTY_LEN = 4


def think_open(text):
    """Reasoning text: up to '</think>' if closed, else the whole retained text."""
    j = text.find('</think>')
    return text[:j] if j >= 0 else text


def flags(L, dup, maxrep, top_prose):
    return {'loop': (dup >= 0.3) & (L >= 3000), 'loop_strict': (dup >= 0.5) & (L >= 3000),
            'rep3': (maxrep >= 3) & (L >= 3000), 'prose_loop': (maxrep >= 8) & (L >= 7000) & top_prose}


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    z = dict(np.load(run_path('loop-train-labels') / 'turns.npz'))
    n = len(z['row'])
    plan_file = run_path('trajectory-index-32k') / 'truncation-plan.json'
    aff = {x['row']: x for x in get(plan_file)['affected']}
    spans = []
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans.append((x['row'], x['start'], x['end']))
    assert len(spans) == n and all(spans[i][0] == z['row'][i] for i in range(0, n, 997))
    ids = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    k_in_row = np.zeros(n, int)
    seen = defaultdict(int)
    for i, r in enumerate(z['row']):
        k_in_row[i] = seen[r]
        seen[r] += 1
    status = np.zeros(n, np.int8)  # 0 whole, 1 partly retained (boundary), 2 dropped
    retained = np.array([e - s for _, s, e in spans])
    L, dup, maxrep, onset, top_prose = (z['think_chars'].copy(), z['dup'].copy(), z['maxrep'].copy(),
                                        z['onset'].copy(), z['top_prose'].copy())
    for i in range(n):
        r = int(z['row'][i])
        if r not in aff:
            continue
        b = aff[r]['boundary']
        assert seen[r] == aff[r]['pairs'] and spans[i][2] - spans[i][1] >= (b['t_upstream'] - EMPTY_LEN if k_in_row[i] == b['k'] else 0)
        k = k_in_row[i]
        if k < b['k']:
            continue
        status[i] = 1 if k == b['k'] else 2
        keep = max(0, b['t_upstream'] - EMPTY_LEN) if k == b['k'] else 0
        retained[i] = keep
        L[i], dup[i], maxrep[i], onset[i], top_prose[i] = 0, 0.0, 0, -1, False
        if keep:
            _, s, e = spans[i]
            text = tok.decode(ids[r].values[s:s + keep].to_pylist())
            th = think_open(text)
            L[i] = len(th)
            if L[i] > 1000:
                a, mr, c, p = loop_stats(th)
                dup[i], maxrep[i], onset[i], top_prose[i] = a, mr, (-1 if c is None else c), p
    f = flags(L, dup, maxrep, top_prose)
    np.savez_compressed(run_path(OUT) / 'turns.npz', row=z['row'], mi=z['mi'], think_chars=L, dup=dup, maxrep=maxrep,
                        onset=onset, top_prose=top_prose, retained_tokens=retained, status=status, **f)
    old_rows = get(run_path('loop-train-labels') / 'rows.json')
    agg, n_rows = {}, len(seen)
    for name, m in list(f.items()) + [('think20k', L >= 20000), ('think10k', L >= 10000)]:
        rr = np.zeros(n_rows, bool)
        rr[z['row'][m]] = True
        agg[name] = {'turns': int(m.sum()), 'rows': int(rr.sum()), 'row_ids': np.where(rr)[0].tolist()}
    agg['result_typeerror'] = old_rows['result_typeerror']
    put(run_path(OUT) / 'rows.json', agg)
    old_turn = {k: z[k] for k in ('loop', 'prose_loop', 'loop_strict')}
    summ = {'at': now(), 'definition': __doc__, 'truncation_plan_sha256': sha(plan_file),
            'turn_status': {'whole': int((status == 0).sum()), 'boundary_partly_kept': int((status == 1).sum()),
                            'dropped': int((status == 2).sum())},
            'labels': {k: {'turns': v['turns'], 'rows': v['rows']} for k, v in agg.items() if k != 'result_typeerror'},
            'changed_vs_published_labels': {k: {'turns_lost': int((old_turn[k] & ~f[k]).sum()),
                                                'turns_gained': int((~old_turn[k] & f[k]).sum())} for k in old_turn}}
    put(run_path(OUT) / 'summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'definition'}, indent=1))


if __name__ == '__main__':
    main()
