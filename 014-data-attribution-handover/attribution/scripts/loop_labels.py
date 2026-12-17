"""Training-side detectors for degenerate (looping) teacher reasoning in the SFT data.

Per assistant turn: think chars, sentence-duplicate fraction, max repeats of one sentence, loop onset.
Writes runs/loop-train-labels/{turns.npz, rows.json, summary.json}.
"""
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import put, run_path  # noqa: E402
from train_text import load  # noqa: E402

SPLIT = re.compile(r'(?<=[.!?])\s+|\n+')


def think_part(x):
    j = x.find('</think>')
    return x[:j] if j >= 0 else ''


def prose(s):
    """Natural-language sentence (not a code line): starts with a capital letter, >=6 words, few code symbols."""
    words = s.split()
    sym = sum(ch in '()[]{}=:;,_<>#*/\\|' for ch in s) / max(len(s), 1)
    return bool(s) and s[0].isupper() and len(words) >= 6 and sym < 0.05 and not s.startswith(('def ', 'class '))


def loop_stats(th):
    sents = [s.strip() for s in SPLIT.split(th) if len(s.strip()) > 30]
    c = collections.Counter(sents)
    dup = sum(v - 1 for v in c.values() if v > 1) / max(len(sents), 1)
    maxrep = max(c.values()) if c else 0
    top = c.most_common(1)[0][0] if c else ''
    onset = None
    seen = set()
    for s in sents:
        if s in seen:
            first = th.find(s)
            onset = th.find(s, first + 1)
            break
        seen.add(s)
    return dup, maxrep, onset, prose(top)


def main():
    d = load()
    T = d['turns']
    rows = np.array([t['row'] for t in T])
    mi = np.array([t['mi'] for t in T])
    L = np.zeros(len(T), int)
    dup = np.zeros(len(T))
    maxrep = np.zeros(len(T), int)
    onset = np.full(len(T), -1)
    top_prose = np.zeros(len(T), bool)
    for i, t in enumerate(T):
        th = think_part(t['text'])
        L[i] = len(th)
        if L[i] > 1000:
            a, b, c, p = loop_stats(th)
            dup[i], maxrep[i], onset[i], top_prose[i] = a, b, (-1 if c is None else c), p
    loop = (dup >= 0.3) & (L >= 3000)
    loop_strict = (dup >= 0.5) & (L >= 3000)
    rep3 = (maxrep >= 3) & (L >= 3000)
    prose_loop = (maxrep >= 8) & (L >= 7000) & top_prose
    np.savez_compressed(run_path('loop-train-labels') / 'turns.npz', row=rows, mi=mi, think_chars=L, dup=dup,
                        maxrep=maxrep, onset=onset, top_prose=top_prose, prose_loop=prose_loop, loop=loop, loop_strict=loop_strict, rep3=rep3)
    n_rows = len(d['rows'])
    agg = {}
    for name, m in [('loop', loop), ('loop_strict', loop_strict), ('rep3', rep3), ('prose_loop', prose_loop), ('think20k', L >= 20000),
                    ('think10k', L >= 10000)]:
        r = np.zeros(n_rows, bool)
        r[rows[m]] = True
        agg[name] = {'turns': int(m.sum()), 'rows': int(r.sum()), 'row_ids': np.where(r)[0].tolist()}
    # longest-think share per row (teacher deliberation weight)
    put(run_path('loop-train-labels') / 'rows.json', agg)
    summ = {k: {'turns': v['turns'], 'rows': v['rows'], 'row_rate': round(v['rows'] / n_rows, 5)} for k, v in agg.items()}
    summ['n_turns'] = len(T)
    summ['n_rows'] = n_rows
    summ['definition'] = {'dup': 'fraction of >30-char sentences/lines in the <think> text that repeat an earlier one',
                          'loop': 'dup>=0.3 and think>=3000 chars', 'loop_strict': 'dup>=0.5 and think>=3000',
                          'rep3': 'some sentence appears >=3 times and think>=3000',
                          'prose_loop': 'most repeated sentence is natural language, repeated >=8 times, think>=7000 chars',
                          'primary': 'loop (fixed before any attribution result); prose_loop secondary'}
    put(run_path('loop-train-labels') / 'summary.json', summ)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
