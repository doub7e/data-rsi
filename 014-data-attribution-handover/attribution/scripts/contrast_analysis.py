"""Host-side analysis of per-sample LoRIF scores produced by contrast_attr.py.

Contrast for one scope:  c = mean_g [ mean_{pos in g} s - mean_{neg in g} s ]  over prefixes g with both labels.
Positive contrast score for a training item = upweighting it is predicted to make the target (pos)
behaviour more likely relative to the alternative (neg) at those prefixes.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, run_path  # noqa: E402


def load(run, hw, kind='exact'):
    d = np.load(run_path(run) / f'scores-{hw}.npz')
    return {'S': d[kind].astype(np.float64), 'sample': list(d['row_sample']), 'scope': list(d['row_scope']),
            'ids': d['index_ids'], 'nll': d['nll'], 'ntok': d['ntok']}


def contrast(sc, pack, scope, select=None, pos_label=1, neg_label=0):
    """Weights over score rows for one scope; select(sample)->bool restricts samples (e.g. split halves)."""
    meta = {s['id']: s for s in pack['samples']}
    rows = [i for i, (sid, sp) in enumerate(zip(sc['sample'], sc['scope'])) if sp == scope
            and (select is None or select(meta[sid]))]
    groups = defaultdict(lambda: {'pos': [], 'neg': []})
    for i in rows:
        s = meta[sc['sample'][i]]
        if s['label'] == pos_label:
            groups[s['group']]['pos'].append(i)
        elif s['label'] == neg_label:
            groups[s['group']]['neg'].append(i)
    used = {g: v for g, v in groups.items() if v['pos'] and v['neg']}
    w = np.zeros(len(sc['sample']))
    for g, v in used.items():
        w[v['pos']] += 1 / len(v['pos']) / len(used)
        w[v['neg']] -= 1 / len(v['neg']) / len(used)
    return w @ sc['S'], {g: (len(v['pos']), len(v['neg'])) for g, v in used.items()}


def side(sc, pack, scope, which, select=None, pos_label=1, neg_label=0):
    """One side of contrast() with its exact prefix weights: contrast = side('pos') - side('neg')."""
    meta = {s['id']: s for s in pack['samples']}
    rows = [i for i, (sid, sp) in enumerate(zip(sc['sample'], sc['scope'])) if sp == scope
            and (select is None or select(meta[sid]))]
    groups = defaultdict(lambda: {'pos': [], 'neg': []})
    for i in rows:
        s = meta[sc['sample'][i]]
        if s['label'] == pos_label:
            groups[s['group']]['pos'].append(i)
        elif s['label'] == neg_label:
            groups[s['group']]['neg'].append(i)
    used = {g: v for g, v in groups.items() if v['pos'] and v['neg']}
    w = np.zeros(len(sc['sample']))
    for v in used.values():
        w[v[which]] += 1 / len(v[which]) / len(used)
    return w @ sc['S']


def auroc(score, label):
    """Mann-Whitney AUROC with midranks for ties."""
    label = np.asarray(label, bool)
    score = np.asarray(score)
    if label.all() or not label.any():
        return None
    _, inv, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]
    n1 = label.sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(score) - n1)))


def spearman(a, b):
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def topk_overlap(a, b, k=20, bottom=False):
    sa = np.argsort(a if bottom else -a)[:k]
    sb = np.argsort(b if bottom else -b)[:k]
    return len(set(sa) & set(sb))


def precision_at(score, label, ks=(10, 20, 50, 100)):
    order = np.argsort(-score)
    label = np.asarray(label, bool)
    return {k: float(label[order[:k]].mean()) for k in ks}


def h200_turn_table():
    """H200 index id -> turns.jsonl record (row, message_index, ...)."""
    out = []
    with open(run_path('prepare') / 'turns.jsonl') as f:
        for i, line in enumerate(f):
            if i >= 19968:
                break
            out.append(json.loads(line))
    return out
