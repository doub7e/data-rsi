"""Label same-prefix resamples for runaway reasoning and build the gradient query pack.

    loop_pack.py <resample-run> [--per-label K]

Labels (fixed before attribution; same sentence detector as the training-side labels in loop_labels.py):
  loop contexts:        1 = hit the token cap and the reasoning is a sentence-repetition loop (dup >= 0.3)
                        0 = stopped normally after closing the reasoning with a parseable JSON action and no loop (dup < 0.3)
                       -1 = anything else (cap without loop, unparseable, ...) -> excluded
  think_spam contexts:  1 = more than 3 '<think>' tags in the reply body; 0 = normal closed reply with JSON; -1 else
Scopes (completion-token spans, the template's leading empty '<think>\\n\\n</think>\\n\\n' is never scored):
  full  = whole reply body (truncated so prompt + span <= 40,960 tokens)
  think = reply body up to and including the closing '</think>' (= full for capped samples)
  head  = first 512 body tokens
Writes runs/<run>/labels.json and query-pack.json (at most K samples per label per context, lowest seeds first).
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402
from loop_labels import loop_stats  # noqa: E402

THINK, ENDTHINK, NL2 = 151667, 151668, 271
WINDOW = 40960


def body_start(ids):
    """4 when the reply opens with the template empty think block (always for the loop contexts); else 0."""
    return 4 if ids[:4] == [THINK, NL2, ENDTHINK, NL2] else 0


def parse_json(after):
    s = after.strip()
    try:
        obj = json.loads(s[s.find('{'):s.rfind('}') + 1])
        return isinstance(obj, dict) and ('commands' in obj or 'task_complete' in obj)
    except Exception:
        return False


def label(kind, rec, body_text):
    fin = rec['finish_reason']
    closed = '</think>' in body_text
    think = body_text.split('</think>')[0]
    dup, maxrep, onset, _ = loop_stats(think)
    info = {'finish': fin, 'closed': closed, 'dup': round(dup, 3), 'maxrep': maxrep, 'onset_char': onset,
            'n_think_tags': body_text.count('<think>'), 'body_chars': len(body_text)}
    ok_action = fin == 'stop' and closed and parse_json(body_text.split('</think>', 1)[1] if closed else '')
    if kind == 'loop':
        if fin == 'length' and dup >= 0.3:
            return 1, info
        if ok_action and body_text.count('<think>') <= 1 and dup < 0.3:
            return 0, info
        return -1, info
    if body_text.count('<think>') > 3:
        return 1, info
    if ok_action and body_text.count('<think>') <= 1:
        return 0, info
    return -1, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    ap.add_argument('--per-label', type=int, default=12)
    a = ap.parse_args()
    dest = run_path(a.run)
    plan = get(dest / 'resample-plan.json')
    labels, samples = {}, []
    for ctx in plan['contexts']:
        cdir = dest / 'samples' / ctx['id']
        prompt = get(cdir / 'prompt.json')['prompt_token_ids']
        recs = []
        for j in range(ctx['n']):
            f = cdir / f's{j:03d}.json'
            if not f.exists():
                continue
            rec = get(f)
            ids = rec['completion_token_ids']
            s0 = body_start(ids)
            body = rec['text'][len('<think>\n\n</think>\n\n'):] if s0 == 4 else rec['text']
            lab, info = label(ctx['kind'], rec, body)
            close = ids.index(ENDTHINK, s0) + 1 if ENDTHINK in ids[s0:] else len(ids)
            cap = WINDOW - len(prompt)
            end = min(len(ids), cap)
            recs.append({'j': j, 'standard_prefix': s0 == 4, 'label': lab, 'ntok': len(ids), 'close_tok': close, **info})
            if lab >= 0:
                samples.append({'id': f"{ctx['id']}/s{j:03d}", 'group': ctx['id'], 'kind': ctx['kind'], 'label': lab,
                                'j': j, 'prompt_ids': prompt, 'completion_ids': ids[:end],
                                'scopes': {'full': [[s0, end]], 'think': [[s0, min(close, end)]],
                                           'head': [[s0, min(s0 + 512, end)]]}})
        n1 = sum(r['label'] == 1 for r in recs)
        n0 = sum(r['label'] == 0 for r in recs)
        labels[ctx['id']] = {'kind': ctx['kind'], 'n': len(recs), 'pos': n1, 'neg': n0,
                             'excluded': len(recs) - n1 - n0, 'pos_rate': round(n1 / max(len(recs), 1), 3),
                             'samples': recs}
        print(f"{ctx['id']:<22} {ctx['kind']:<10} n={len(recs):>3} pos={n1:>3} neg={n0:>3} excl={len(recs)-n1-n0:>3}")
    put(dest / 'labels.json', {'at': now(), 'definition': __doc__, 'contexts': labels})
    # balanced selection for gradients: lowest-seed K per label, only contexts with both labels
    pack = []
    for cid, v in labels.items():
        if v['pos'] == 0 or v['neg'] == 0:
            continue
        for lab in (1, 0):
            chosen = [s for s in samples if s['group'] == cid and s['label'] == lab][:a.per_label]
            pack.extend(chosen)
    put(dest / 'query-pack.json', {'at': now(), 'per_label': a.per_label, 'samples': pack})
    print('PACK', len(pack), 'samples from', len({s['group'] for s in pack}), 'contexts')


if __name__ == '__main__':
    main()
