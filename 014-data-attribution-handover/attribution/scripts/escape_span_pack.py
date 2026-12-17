"""Span-level training units for the invalid-escape dilution test (runs/escape-span-attr).

    escape_span_pack.py   (CPU job, needs the tokenizer) -> runs/escape-span-attr/{span-pack.json, pack-summary.json}

Question: the minimal-pair query (runs/escape-attr) fails the row-level gate because a training row's index gradient
is the mean over ~11k supervised tokens, of which the invalid-escape windows are ~0.05%.  Does the same query separate
training *spans* that contain invalid escapes from spans that write backslashes correctly?
Token sequence = the index rendering of the row (runs/prepare/rows.arrow; for rows cut by the upstream 32K limit the
kept segments of runs/trajectory-index-32k/truncation-plan.json, as scripts/trajectory_index_32k.py builds them).
Turns: supervised assistant targets that training kept (whole turns, or the kept prefix of the boundary turn), in the
same coordinates.  Inside a turn the bytes of every token (byte-level BPE alphabet; added tokens as text) give the
text; the action object is found and scanned exactly as scripts/escape_mine.py::scan (no action while the reasoning
is open; from the first '{' after the last '</think>'; JSON-string state machine).  Sites: a literal backslash written
'\\\\' (valid) or a backslash followed by a character outside "/bfnrtu (invalid).  A site's window is the token(s)
holding its two characters widened by one token on each side, clipped to the turn; overlapping windows merge.
Counts must equal runs/escape-train-labels-32k/turns.jsonl for the turn, else the turn is dropped and counted.
Units (seed 0, fixed before any span score exists):
  pos       every kept turn with >= 1 invalid escape
  neg_gold  valid-only turns (>= 1 valid site, no invalid) of the gold rows, at most N_NEG_GOLD
  neg_pool  one valid-only turn from each of N_NEG_POOL non-gold pool rows
Scopes per unit (spans in row coordinates): sites_all (all site windows, label-blind), sites_invalid (pos only),
sites_valid (if any valid site), turn (the whole kept target of the turn).  ctx_end = end of the turn.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from escape_pack import ORDINARY  # noqa: E402
from loop_labels_retained import EMPTY_LEN, MODEL  # noqa: E402

OUT = 'escape-span-attr'
N_NEG_GOLD = 250
N_NEG_POOL = 750
PLAN = run_path('trajectory-index-32k') / 'truncation-plan.json'


def row_ids(ids_col, r, aff):
    ids = ids_col[r].values.to_pylist()
    a = aff.get(r)
    return ids if a is None else [t for lo, hi in a['segments'] for t in ids[lo:hi]]


def turn_spans(spans, r, aff):
    """Kept target span of every kept turn, in row-rendering coordinates (index of the turn = k)."""
    a = aff.get(r)
    if a is None:
        return list(spans[r])
    out = []
    for k, (s, e) in enumerate(spans[r][:a['boundary']['k'] + 1]):
        if k == len(a['spans']):  # boundary turn keeps 0 target tokens: the plan lists no span for it (23 rows)
            assert k == a['boundary']['k'] and a['boundary']['t_upstream'] <= EMPTY_LEN, (r, k)
            break
        ns, ne = a['spans'][k]
        if k < a['boundary']['k']:
            assert ne - ns == e - s, (r, k)
        else:
            assert ne - ns == max(0, a['boundary']['t_upstream'] - EMPTY_LEN), (r, k)
        out.append((ns, ne))
    return out


def sites(text):
    """(invalid byte offsets, valid byte offsets) as escape_mine.scan counts them."""
    j = text.rfind('</think>')
    if text.rfind('<think>') > j:
        return [], []
    b = j + len('</think>') if j >= 0 else 0
    k = text.find('{', b)
    if k < 0:
        return [], []
    bad, good, i, n, in_str = [], [], k, len(text), False
    while i < n:
        c = text[i]
        if not in_str:
            in_str = c == '"'
            i += 1
            continue
        if c == '"':
            in_str = False
            i += 1
        elif c == '\\' and i + 1 < n:
            d = text[i + 1]
            if d == '\\':
                good.append(i)
            elif d not in ORDINARY:
                bad.append(i)
            i += 2
        else:
            i += 1
    return bad, good


def windows(offsets, cum, s, e):
    """Token windows (row coordinates) for sites at byte offsets (relative to the turn); each site spans 2 bytes."""
    import bisect
    out = []
    for off in offsets:
        t0 = bisect.bisect_right(cum, off) - 1
        t1 = bisect.bisect_right(cum, off + 1) - 1
        a, b = max(0, t0 - 1), min(len(cum) - 1, t1 + 2)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[s + a, s + b] for a, b in out]


def main():
    from transformers import AutoTokenizer
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    bd = {v: k for k, v in bytes_to_unicode().items()}
    added = set(tok.get_added_vocab())
    cache = {}

    def tbytes(t):
        if t not in cache:
            s = tok.convert_ids_to_tokens(t)
            cache[t] = s.encode() if s in added else bytes(bd[c] for c in s)
        return cache[t]

    aff = {x['row']: x for x in get(PLAN)['affected']}
    spans = defaultdict(list)
    for line in open(run_path('prepare') / 'turns.jsonl'):
        x = json.loads(line)
        spans[x['row']].append((x['start'], x['end']))
    ids_col = pa.ipc.open_file(pa.memory_map(str(run_path('prepare') / 'rows.arrow'), 'r')).read_all()['ids']
    rows = get(run_path('escape-train-labels-32k') / 'rows.json')
    gold = {r['row'] for r in rows if r['gold']}
    pool = {r['row'] for r in rows if r['pool']}
    lab = [json.loads(l) for l in open(run_path('escape-train-labels-32k') / 'turns.jsonl')]
    pos = [(x['row'], x['turn']) for x in lab if x['opp_invalid'] > 0]
    vo = [(x['row'], x['turn']) for x in lab if x['opp_invalid'] == 0 and x['opp_valid'] > 0]
    rng = random.Random(0)
    neg_gold = [u for u in vo if u[0] in gold]
    rng.shuffle(neg_gold)
    neg_gold = sorted(neg_gold[:N_NEG_GOLD])
    by_row = defaultdict(list)
    for u in vo:
        if u[0] not in gold and u[0] in pool:
            by_row[u[0]].append(u)
    pool_rows = sorted(by_row)
    rng.shuffle(pool_rows)
    neg_pool = sorted(rng.choice(by_row[r]) for r in pool_rows[:N_NEG_POOL])
    want = [(u, 'pos') for u in pos] + [(u, 'neg_gold') for u in neg_gold] + [(u, 'neg_pool') for u in neg_pool]
    counts = {(x['row'], x['turn']): (x['opp_invalid'], x['opp_valid']) for x in lab}
    units, dropped, ids_cache = [], [], {}
    for (r, k), kind in sorted(want):
        if r not in ids_cache:
            ids_cache = {r: row_ids(ids_col, r, aff)}
        ids = ids_cache[r]
        ts = turn_spans(spans, r, aff)
        if k >= len(ts):
            dropped.append({'row': r, 'turn': k, 'kind': kind, 'labels': counts[(r, k)], 'here': 'turn not kept'})
            continue
        s, e = ts[k]
        tb = [tbytes(t) for t in ids[s:e]]
        cum = [0]
        for b in tb:
            cum.append(cum[-1] + len(b))
        text = b''.join(tb).decode('latin-1')
        bad, good = sites(text)
        if (len(bad), len(good)) != counts[(r, k)]:
            dropped.append({'row': r, 'turn': k, 'kind': kind, 'labels': counts[(r, k)], 'here': [len(bad), len(good)]})
            continue
        sc = {'sites_all': windows(sorted(bad + good), cum, s, e)}
        if bad:
            sc['sites_invalid'] = windows(bad, cum, s, e)
        if good:
            sc['sites_valid'] = windows(good, cum, s, e)
        sc['turn'] = [[s, e]]
        assert e <= 40960
        units.append({'id': f'r{r:04d}-t{k:03d}', 'row': r, 'turn': k, 'kind': kind, 'gold_row': r in gold,
                      'n_invalid': len(bad), 'n_valid': len(good), 'turn_tokens': e - s, 'ctx_end': e,
                      'cut_row': r in aff, 'scopes': sc,
                      'site_tokens': {kk: sum(b - a for a, b in v) for kk, v in sc.items()},
                      'invalid_context': [text[o - 30:o + 10] for o in bad[:2]]})
    d = run_path(OUT)
    d.mkdir(exist_ok=True)
    put(d / 'span-pack.json', {'at': now(), 'definition': __doc__, 'units': units, 'dropped': dropped,
                               'truncation_plan_sha256': sha(PLAN)})
    summ = {'at': now(), 'units': len(units), 'by_kind': {k: sum(u['kind'] == k for u in units) for k in ('pos', 'neg_gold', 'neg_pool')},
            'dropped': len(dropped), 'dropped_by_kind': {k: sum(x['kind'] == k for x in dropped) for k in ('pos', 'neg_gold', 'neg_pool')},
            'pos_rows': len({u['row'] for u in units if u['kind'] == 'pos'}), 'cut_rows_units': sum(u['cut_row'] for u in units),
            'max_ctx_end': max(u['ctx_end'] for u in units), 'total_ctx_tokens': sum(u['ctx_end'] for u in units),
            'median_site_tokens': {k: sorted(u['site_tokens'].get(k, 0) for u in units if k in u['site_tokens'])[
                len([u for u in units if k in u['site_tokens']]) // 2] for k in ('sites_all', 'sites_invalid', 'sites_valid', 'turn')},
            'span_pack_sha256': sha(d / 'span-pack.json')}
    put(d / 'pack-summary.json', summ)
    print(json.dumps(summ, indent=1))
    for x in dropped[:10]:
        print('DROPPED', x)


if __name__ == '__main__':
    main()
