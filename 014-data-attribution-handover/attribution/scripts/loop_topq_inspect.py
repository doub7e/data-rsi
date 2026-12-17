"""What distinguishes the qnorm top-128 rows from their reasoning-matched controls (runs/loop-sft-qnorm/plan.json)?

    loop_topq_inspect.py   (CPU job; tokenizer for boundary turns) -> runs/loop-topq-inspect/{summary.json, examples.json}

Text = the reasoning upstream training kept: whole turns as published; the boundary turn of a truncated row decoded
from its first max(0, t_upstream - 4) target tokens (same rule as scripts/loop_labels_retained.py); later turns
dropped.  Per row, over turns with >= 1000 reasoning chars:
  shingle_rep_max / _mean  share of word 8-gram positions whose 8-gram already occurred earlier in the same reasoning
                           (catches near-verbatim repetition that the sentence detector splits differently)
  norm_dup_max             sentence duplicate share after lower-casing and removing digits and punctuation
  exact_dup_max, maxrep    the training-label detector (scripts/loop_labels.py)
  summary_opener_rate      share of sentences opening with a first-person progress phrase ("I see", "I'm tracking",
                           "I notice", "The key insight", ...), the form of the repeated sentences in looping rows
  longest_at_last_turn     the longest reasoning is in the last retained turn
Comparison: top vs ctrl_a + ctrl_b (AUROC with midranks, top = positive), and per group medians.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402
from contrast_analysis import auroc  # noqa: E402
from loop_labels import loop_stats  # noqa: E402
from loop_labels_retained import EMPTY_LEN, MODEL, think_open  # noqa: E402
from loop_sft import rows_table  # noqa: E402

OUT = 'loop-topq-inspect'
SPLIT = re.compile(r'(?<=[.!?])\s+|\n+')
OPENER = re.compile(r"^(I see|I'm (tracking|examining|noticing|seeing|investigating|looking|analyzing|focusing)|I notice|"
                    r"I've (noticed|found|identified)|The key (insight|issue|problem)|I realize|I'm now)", re.I)


def shingle_rep(words, n=8):
    seen, rep = set(), 0
    for i in range(len(words) - n + 1):
        g = tuple(words[i:i + n])
        rep += g in seen
        seen.add(g)
    return rep / max(len(words) - n + 1, 1)


def top_shingle(words, n=8):
    c = collections.Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    g, k = c.most_common(1)[0] if c else ((), 0)
    return ' '.join(g), k


def norm_dup(sents):
    norm = [re.sub(r'[\d\W_]+', ' ', s.lower()).strip() for s in sents]
    seen, d = set(), 0
    for s in norm:
        d += s in seen
        seen.add(s)
    return d / max(len(norm), 1)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    plan = get(run_path('loop-sft-qnorm') / 'plan.json')
    groups = {g: plan['conditions'][g] for g in ('top', 'ctrl_a', 'ctrl_b')}
    want = sorted({r for v in groups.values() for r in v})
    rows = rows_table()
    aff = {x['row']: x for x in get(run_path('trajectory-index-32k') / 'truncation-plan.json')['affected']}
    spans = collections.defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end']))
    ids = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    feats, examples = {}, {}
    for r in want:
        asst = [m['content'] for m in rows[r]['conversations'] if m['role'] == 'assistant']
        assert len(asst) == len(spans[r])
        thinks = []
        for k, text in enumerate(asst):
            if r in aff and k >= aff[r]['boundary']['k']:
                if k > aff[r]['boundary']['k']:
                    break
                keep = max(0, aff[r]['boundary']['t_upstream'] - EMPTY_LEN)
                s, _ = spans[r][k]
                th = think_open(tok.decode(ids[r].values[s:s + keep].to_pylist())) if keep else ''
            else:
                j = text.find('</think>')
                th = text[:j] if j >= 0 else ''
            thinks.append(th)
        L = np.array([len(t) for t in thinks])
        long_ = [i for i in range(len(thinks)) if L[i] >= 1000]
        f = {'turns': len(thinks), 'think_max': int(L.max()), 'think_total': int(L.sum()),
             'longest_at_last_turn': float(int(np.argmax(L)) == len(thinks) - 1),
             'typeerror': float(rows[r]['result'] == 'TypeError'), 'source': rows[r]['trial_name'].split('-')[0]}
        sh, nd, ed, mr, op, w = [], [], [], [], [], []
        for i in long_:
            words = thinks[i].split()
            sents = [s.strip() for s in SPLIT.split(thinks[i]) if len(s.strip()) > 30]
            sh.append(shingle_rep(words))
            w.append(len(words))
            nd.append(norm_dup(sents))
            a, m_, _, _ = loop_stats(thinks[i])
            ed.append(a)
            mr.append(m_)
            op.append(sum(bool(OPENER.match(s)) for s in sents) / max(len(sents), 1))
        f.update({'shingle_rep_max': max(sh, default=0.0), 'shingle_rep_mean': float(np.average(sh, weights=w)) if w else 0.0,
                  'norm_dup_max': max(nd, default=0.0), 'exact_dup_max': max(ed, default=0.0), 'maxrep': max(mr, default=0),
                  'summary_opener_rate': float(np.average(op, weights=w)) if w else 0.0})
        feats[r] = f
        if long_:
            i = max(long_, key=lambda i: sh[long_.index(i)])
            g, cnt = top_shingle(thinks[i].split())
            examples[r] = {'turn': i, 'think_chars': int(L[i]), 'shingle_rep': sh[long_.index(i)],
                           'top_8gram': g, 'top_8gram_count': cnt}
    num = [k for k, v in next(iter(feats.values())).items() if k != 'source']
    summ = {'at': now(), 'definition': __doc__, 'groups': {}, 'auroc_top_vs_controls': {}}
    for g, v in groups.items():
        summ['groups'][g] = {k: {'median': float(np.median([feats[r][k] for r in v])),
                                 'mean': float(np.mean([feats[r][k] for r in v]))} for k in num}
        summ['groups'][g]['source'] = dict(collections.Counter(feats[r]['source'] for r in v))
        summ['groups'][g]['rows_shingle_rep_max_ge_0.2'] = int(sum(feats[r]['shingle_rep_max'] >= 0.2 for r in v))
        summ['groups'][g]['rows_shingle_rep_max_ge_0.4'] = int(sum(feats[r]['shingle_rep_max'] >= 0.4 for r in v))
    ctrl = groups['ctrl_a'] + groups['ctrl_b']
    y = np.array([1] * len(groups['top']) + [0] * len(ctrl))
    for k in num:
        x = np.array([feats[r][k] for r in groups['top'] + ctrl], float)
        summ['auroc_top_vs_controls'][k] = auroc(x, y)
    put(run_path(OUT) / 'summary.json', summ)
    rank = {r: i + 1 for i, r in enumerate(groups['top'])}
    ex = {'top_by_rank': [{'rank': rank[r], 'row': r, **feats[r], **examples.get(r, {})} for r in groups['top'][:20]],
          'ctrl_a_pairs': [{'pair_of_rank': i + 1, 'row': r, **feats[r], **examples.get(r, {})}
                           for i, r in enumerate(groups['ctrl_a'][:20])]}
    put(run_path(OUT) / 'examples.json', ex)
    put(run_path(OUT) / 'features.json', {str(r): v for r, v in feats.items()})
    print(json.dumps({k: v for k, v in summ.items() if k != 'definition'}, indent=1))


if __name__ == '__main__':
    main()
