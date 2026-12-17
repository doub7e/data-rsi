"""Training-side gold labels for invalid JSON escapes, on the supervised text upstream training actually kept.

    escape_labels_retained.py   (CPU job, needs the tokenizer) -> runs/escape-train-labels-32k/{rows.json, turns.jsonl, summary.json}

Retained text (same rule as scripts/loop_labels_retained.py): rows that the LLaMA-Factory cutoff 32768 does not cut
keep every assistant message as published; for the 1,879 cut rows (runs/trajectory-index-32k/truncation-plan.json)
turns before the boundary turn are whole, the boundary turn keeps its first max(0, t_upstream - 4) target tokens of
the index rendering (decoded from runs/prepare/rows.arrow), later turns are dropped.
Each retained target is scanned with scripts/escape_mine.py::scan (literal backslash written '\\\\' = valid
opportunity; backslash + a character outside "/bfnrtu = invalid escape).
Per row: n_invalid, n_valid, invalid_targets, gold (n_invalid > 0), pool (n_invalid + n_valid > 0),
harness_flagged (a retained target whose next user message reports 'Invalid \\escape'), retained_target_tokens.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from escape_mine import FLAG, scan  # noqa: E402
from loop_labels_retained import EMPTY_LEN, MODEL  # noqa: E402
from loop_sft import rows_table  # noqa: E402

OUT = 'escape-train-labels-32k'


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    rows = rows_table()
    plan_file = run_path('trajectory-index-32k') / 'truncation-plan.json'
    aff = {x['row']: x for x in get(plan_file)['affected']}
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end']))
    ids = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    out_rows, n_boundary, n_dropped = [], 0, 0
    d = run_path(OUT)
    d.mkdir(exist_ok=True)
    with open(d / 'turns.jsonl', 'w') as tf:
        for r, row in enumerate(rows):
            conv = row['conversations']
            asst = [j for j, m in enumerate(conv) if m['role'] == 'assistant']
            assert len(asst) == len(spans[r]), r
            a = aff.get(r)
            rec = {'row': r, 'n_invalid': 0, 'n_valid': 0, 'invalid_targets': [], 'harness_flagged': False,
                   'retained_target_tokens': 0, 'cut': a is not None}
            for k, j in enumerate(asst):
                s, e = spans[r][k]
                if a is not None and k >= a['boundary']['k']:
                    if k > a['boundary']['k']:
                        n_dropped += 1
                        continue
                    keep = max(0, a['boundary']['t_upstream'] - EMPTY_LEN)
                    text = tok.decode(ids[r].values[s:s + keep].to_pylist()) if keep else ''
                    rec['retained_target_tokens'] += keep
                    n_boundary += 1
                    whole = False
                else:
                    text = conv[j]['content']
                    rec['retained_target_tokens'] += e - s
                    whole = True
                v, inv, ch = scan(text)
                rec['n_valid'] += v
                rec['n_invalid'] += inv
                nxt = conv[j + 1]['content'] if j + 1 < len(conv) and conv[j + 1]['role'] == 'user' else ''
                hf = whole and FLAG in nxt
                rec['harness_flagged'] |= hf
                if inv:
                    rec['invalid_targets'].append(k)
                if v or inv or hf:
                    tf.write(json.dumps({'row': r, 'turn': k, 'opp_valid': v, 'opp_invalid': inv,
                                         'invalid_chars': dict(ch), 'harness_invalid': hf, 'whole': whole}) + '\n')
            rec['gold'] = rec['n_invalid'] > 0
            rec['pool'] = rec['n_invalid'] + rec['n_valid'] > 0
            out_rows.append(rec)
    put(d / 'rows.json', out_rows)
    g = [x for x in out_rows if x['gold']]
    summ = {'at': now(), 'definition': __doc__, 'rows': len(out_rows), 'gold_rows': len(g),
            'pool_rows': sum(x['pool'] for x in out_rows), 'harness_flagged_rows': sum(x['harness_flagged'] for x in out_rows),
            'gold_and_flagged': sum(x['gold'] and x['harness_flagged'] for x in out_rows),
            'flagged_not_gold': sum(x['harness_flagged'] and not x['gold'] for x in out_rows),
            'invalid_escapes': sum(x['n_invalid'] for x in out_rows), 'valid_opportunities': sum(x['n_valid'] for x in out_rows),
            'gold_rows_cut_by_32k': sum(x['cut'] for x in g), 'boundary_turns': n_boundary, 'dropped_turns': n_dropped,
            'gold_invalid_per_row': {'median': float(np.median([x['n_invalid'] for x in g])) if g else 0.0,
                                     'max': max((x['n_invalid'] for x in g), default=0)},
            'truncation_plan_sha256': sha(plan_file)}
    put(d / 'summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k != 'definition'}, indent=1))


if __name__ == '__main__':
    main()
