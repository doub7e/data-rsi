"""Minimal-pair query pack for invalid JSON escapes, from the exact tokens the model generated on TB-dev.

    escape_pack.py   (CPU job, needs the tokenizer) -> runs/escape-attr/{query-pack.json, pack-summary.json, pairs.json}

Source: every model call (agent/probe-calls/call-*.json: served prompt_token_ids, generated token_ids and the bytes
of every generated token) of the 24 eval trials listed in runs/escape-mine/summary.json whose action object (text
after the last '</think>', from its first '{') contains an invalid escape by scripts/escape_mine.py's string scanner
and has a "keystrokes" or "analysis" key.  At most MAX_PER_TRIAL calls per trial, earliest first.
For each selected call three samples share the served prompt:
  pos      the generated reply, token for token
  neg      the same reply with every invalid escape '\\X' written '\\\\X' (one backslash inserted per site)
  placebo  the same reply with one letter doubled inside the "analysis" string (first word of >= 4 ASCII letters at
           least 30 characters into the value and >= 10 characters from any backslash)
Editing: each edit's token is widened by one token on each side (more while the bytes are not valid UTF-8), that window
is re-encoded with the edit, and the result spliced in; everything outside the windows keeps the generated token ids.
Checks: decode(edited ids) equals the edited text; the neg action parses with json (raw_decode from its first '{');
the pos action does not.  Pairs whose neg still fails to parse are kept with neg_parses false and left out of the
primary contrast.
Scopes (completion-token spans): full = the reply after a leading template empty-think block (4 tokens) if present;
site = the edit windows (pos: original tokens, neg: re-encoded tokens); placebo_site = the placebo window (pos and
placebo).  prompt + last span end must be <= 40,960 (one B300 window); longer calls are excluded and counted.
Split: task-level halves, A if int(sha256(task)[:8], 16) is even, else B (fixed before scoring).
"""
import glob
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
from escape_mine import ORDINARY  # noqa: E402
from loop_labels_retained import MODEL  # noqa: E402

OUT = 'escape-attr'
MAX_PER_TRIAL = 4
WINDOW = 40960
THINK, ENDTHINK, NL2 = 151667, 151668, 271
DEC = json.JSONDecoder()


def body_offset(text):
    j = text.rfind('</think>')
    b = j + len('</think>') if j >= 0 else 0
    k = text.find('{', b)
    return k


def escapes(text, start):
    """Byte offsets (latin-1 text) of invalid-escape backslashes and of all backslashes inside JSON strings."""
    bad, every = [], []
    i, n, in_str = start, len(text), False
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
            every.append(i)
            if text[i + 1] != '\\' and text[i + 1] not in ORDINARY:
                bad.append(i)
            i += 2
        else:
            i += 1
    return bad, every


def parses(text):
    k = body_offset(text)
    if k < 0:
        return False
    try:
        obj, _ = DEC.raw_decode(text[k:])
        return isinstance(obj, dict)
    except ValueError:
        return False


def placebo_offset(text, start, backslashes):
    m = re.search(r'"analysis"\s*:\s*"', text[start:])
    if not m:
        return None
    v0 = start + m.end()
    for w in re.finditer(r'(?<![A-Za-z])[A-Za-z]{4,}', text[v0 + 30:v0 + 2000]):
        p = v0 + 30 + w.start()
        if '"' in text[v0:p] .replace('\\"', ''):
            return None  # left the string value
        if all(abs(p - b) >= 10 for b in backslashes):
            return p
    return None


def edit(tok, ids, tbytes, inserts):
    """inserts: {byte_offset: bytes to insert before that offset}.  Returns new ids and site spans (old, new)."""
    cum = [0]
    for b in tbytes:
        cum.append(cum[-1] + len(b))
    def tok_at(off):
        lo, hi = 0, len(tbytes) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cum[mid] <= off:
                lo = mid
            else:
                hi = mid - 1
        return lo
    wins = []
    for off in sorted(inserts):
        t = tok_at(off)
        a, b = max(0, t - 1), min(len(ids), t + 2)
        while True:
            try:
                b''.join(tbytes[a:b]).decode('utf-8')
                break
            except UnicodeDecodeError:
                a, b = max(0, a - 1), min(len(ids), b + 1)
        if wins and a <= wins[-1][1]:
            wins[-1][1] = max(wins[-1][1], b)
        else:
            wins.append([a, b])
    new_ids, old_spans, new_spans, pos = [], [], [], 0
    for a, b in wins:
        new_ids += ids[pos:a]
        raw = bytearray()
        for off in range(cum[a], cum[b]):
            if off in inserts:
                raw += inserts[off]
            raw.append(b''.join(tbytes[a:b])[off - cum[a]])
        piece = tok.encode(bytes(raw).decode('utf-8'), add_special_tokens=False)
        new_spans.append([len(new_ids), len(new_ids) + len(piece)])
        old_spans.append([a, b])
        new_ids += piece
        pos = b
    new_ids += ids[pos:]
    return new_ids, old_spans, new_spans


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ROOT / MODEL, local_files_only=True)
    trials = get(run_path('escape-mine') / 'summary.json')['eval_trials_with_invalid']
    res = {h: {t['id']: t for t in get(run_path(f'eval-coldstart-{h}') / 'result.json')['trials']}
           for h in ('chatml', 'qwen3parser')}
    samples, pairs, skipped = [], [], {'too_long': 0, 'no_placebo': 0, 'no_bytes': 0, 'pos_parses': 0}
    for tr in trials:
        t = res[tr['harness']][tr['trial']]
        att = t['attempts'][-1]['attempt'] if t.get('attempts') else 0
        cdir = ROOT / t['trial_dir'] / 'attempts' / f'{att:03d}' / 'agent' / 'probe-calls'
        kept = 0
        for f in sorted(glob.glob(str(cdir / 'call-*.json'))):
            if kept >= MAX_PER_TRIAL:
                break
            call = json.load(open(f))
            ch = call['response']['choices'][0]
            ids = ch.get('token_ids') or []
            lp = (ch.get('logprobs') or {}).get('content') or []
            if not ids or len(lp) != len(ids):
                skipped['no_bytes'] += bool(ids)
                continue
            tbytes = [bytes(x['bytes']) for x in lp]
            text = b''.join(tbytes).decode('latin-1')
            start = body_offset(text)
            if start < 0 or not re.search(r'"(keystrokes|analysis)"', text[start:]):
                continue
            bad, every = escapes(text, start)
            if not bad:
                continue
            utf = b''.join(tbytes).decode('utf-8')
            assert utf == tok.decode(ids, skip_special_tokens=False), f
            if parses(utf):
                skipped['pos_parses'] += 1
                continue
            prompt = call['response']['prompt_token_ids']
            pl = placebo_offset(text, start, every)
            if pl is None:
                skipped['no_placebo'] += 1
                continue
            neg, s_old, s_new = edit(tok, ids, tbytes, {b: b'\\' for b in bad})
            plc, p_old, p_new = edit(tok, ids, tbytes, {pl: text[pl].encode()})
            raw = b''.join(tbytes)
            neg_text = raw.decode('latin-1')
            for b in sorted(bad, reverse=True):
                neg_text = neg_text[:b] + '\\' + neg_text[b:]
            plc_text = text[:pl] + text[pl] + text[pl:]
            assert tok.decode(neg, skip_special_tokens=False) == neg_text.encode('latin-1').decode('utf-8'), f
            assert tok.decode(plc, skip_special_tokens=False) == plc_text.encode('latin-1').decode('utf-8'), f
            b0 = 4 if ids[:4] == [THINK, NL2, ENDTHINK, NL2] else 0
            if len(prompt) + max(len(ids), len(neg), len(plc)) > WINDOW:
                skipped['too_long'] += 1
                continue
            cid = f"{tr['trial']}-{Path(f).stem}"
            task = t['task']
            split = 'A' if int(hashlib.sha256(task.encode()).hexdigest()[:8], 16) % 2 == 0 else 'B'
            neg_ok = parses(neg_text.encode('latin-1').decode('utf-8'))
            common = {'group': cid, 'trial': tr['trial'], 'harness': tr['harness'], 'task': task, 'split': split,
                      'prompt_ids': prompt}
            samples.append({**common, 'id': f'{cid}-pos', 'label': 'pos', 'completion_ids': ids,
                            'scopes': {'full': [[b0, len(ids)]], 'site': s_old, 'placebo_site': p_old}})
            samples.append({**common, 'id': f'{cid}-neg', 'label': 'neg', 'completion_ids': neg,
                            'scopes': {'full': [[b0, len(neg)]], 'site': s_new}})
            samples.append({**common, 'id': f'{cid}-placebo', 'label': 'placebo', 'completion_ids': plc,
                            'scopes': {'full': [[b0, len(plc)]], 'placebo_site': p_new}})
            pairs.append({'group': cid, 'trial': tr['trial'], 'harness': tr['harness'], 'task': task, 'split': split,
                          'call': str(Path(f).relative_to(ROOT)), 'call_sha256': sha(f), 'prompt_tokens': len(prompt),
                          'completion_tokens': len(ids), 'sites': len(bad), 'site_windows': len(s_old),
                          'site_tokens_pos': sum(b - a for a, b in s_old), 'site_tokens_neg': sum(b - a for a, b in s_new),
                          'invalid_chars': ''.join(text[b + 1] for b in bad), 'neg_parses': neg_ok,
                          'context': [text[max(start, b - 40):b + 20] for b in bad[:3]],
                          'placebo_context': text[pl - 20:pl + 20]})
            kept += 1
    d = run_path(OUT)
    d.mkdir(exist_ok=True)
    put(d / 'query-pack.json', {'samples': samples, 'definition': __doc__, 'at': now()})
    put(d / 'pairs.json', pairs)
    summ = {'at': now(), 'pairs': len(pairs), 'samples': len(samples), 'trials': len({p['trial'] + p['harness'] for p in pairs}),
            'tasks': len({p['task'] for p in pairs}), 'neg_parses': sum(p['neg_parses'] for p in pairs),
            'by_split': {s: {'pairs': sum(p['split'] == s for p in pairs), 'tasks': len({p['task'] for p in pairs if p['split'] == s}),
                             'primary_pairs': sum(p['split'] == s and p['neg_parses'] for p in pairs)} for s in 'AB'},
            'by_harness': {h: sum(p['harness'] == h for p in pairs) for h in ('chatml', 'qwen3parser')},
            'skipped': skipped, 'max_prompt_plus_completion': max(p['prompt_tokens'] + p['completion_tokens'] for p in pairs),
            'site_tokens_pos': sum(p['site_tokens_pos'] for p in pairs), 'site_tokens_neg': sum(p['site_tokens_neg'] for p in pairs),
            'query_pack_sha256': sha(d / 'query-pack.json')}
    put(d / 'pack-summary.json', summ)
    print(json.dumps(summ, indent=1))
    for p in pairs[:12]:
        print('PAIR', p['group'], p['split'], p['sites'], repr(p['invalid_chars']), p['neg_parses'], repr(p['context'][0]))


if __name__ == '__main__':
    main()
