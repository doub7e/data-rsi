"""Invalid JSON escapes in the action object: how often per opportunity, in eval and in the SFT targets.

    escape_mine.py   (CPU job) -> runs/escape-mine/{summary.json, eval-escapes.jsonl, train-escapes.jsonl}

Scanner (per reply): nothing if the reasoning is still open (a '<think>' after the last '</think>': a reply cut inside
its reasoning has no action yet; fixed 2026-12-07 after review, v1 outputs in superseded-v1/); otherwise the text after
the last '</think>' (whole text if none), from its first '{'; a character state
machine tracks JSON string literals (an unescaped '"' toggles).  Inside a string, a backslash followed by
  '\\'                 -> a literal backslash written correctly (opp_valid)
  one of "/bfnrtu      -> an ordinary JSON escape (not counted)
  anything else        -> an invalid escape (opp_invalid; the next character is recorded)
A backslash opportunity is opp_valid + opp_invalid.  The scanner is checked against the harness itself: the next
observation (eval: episode i+1 prompt.txt; training: next user message) says 'Invalid \\escape' (harness_invalid).
A malformed string (e.g. an unescaped quote) can put the state machine out of step; agreement with the harness
measures that.
Eval: runs/eval-coldstart-{chatml,qwen3parser}, final attempt of each trial, every episode with a response.txt.
Training: every supervised assistant message of the 9,437 SFT trajectories; written to train-escapes.jsonl when it
has an opportunity or a harness flag.  after_feedback = the observation this reply answers reported an invalid
escape; a reply after feedback is a repeat (opp_invalid > 0), a fix (opp_valid > 0, no invalid) or an avoid
(no backslash opportunity).
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, now, put, run_path  # noqa: E402
from loop_sft import rows_table  # noqa: E402

OUT = 'escape-mine'
HARNESSES = ['chatml', 'qwen3parser']
FLAG = 'Invalid \\escape'
ORDINARY = set('"/bfnrtu')


def scan(text):
    j = text.rfind('</think>')
    valid, invalid, chars = 0, 0, collections.Counter()
    if text.rfind('<think>') > j:  # reasoning still open (cut by the 32K boundary or capped): no action object
        return valid, invalid, chars
    body = text[j + len('</think>'):] if j >= 0 else text
    k = body.find('{')
    if k < 0:
        return valid, invalid, chars
    s, i, n, in_str = body, k, len(body), False
    while i < n:
        c = s[i]
        if not in_str:
            in_str = c == '"'
            i += 1
            continue
        if c == '"':
            in_str = False
            i += 1
        elif c == '\\' and i + 1 < n:
            d = s[i + 1]
            if d == '\\':
                valid += 1
            elif d not in ORDINARY:
                invalid += 1
                chars[d] += 1
            i += 2
        else:
            i += 1
    return valid, invalid, chars


def kind(rec):
    if rec['opp_invalid']:
        return 'repeat'
    return 'fix' if rec['opp_valid'] else 'avoid'


def eval_records():
    out = []
    for h in HARNESSES:
        res = json.load(open(run_path(f'eval-coldstart-{h}') / 'result.json'))
        for t in res['trials']:
            att = t['attempts'][-1]['attempt'] if t.get('attempts') else 0
            d = ROOT / t['trial_dir'] / 'attempts' / f'{att:03d}' / 'agent'
            eps = sorted(int(p.rsplit('-', 1)[1]) for p in glob.glob(str(d / 'episode-*')))
            prompts = {i: (d / f'episode-{i}' / 'prompt.txt') for i in eps}
            prompts = {i: p.read_text(errors='replace') if p.exists() else None for i, p in prompts.items()}
            for i in eps:
                rp = d / f'episode-{i}' / 'response.txt'
                if not rp.exists():
                    continue
                v, inv, ch = scan(rp.read_text(errors='replace'))
                nxt = prompts.get(i + 1)
                out.append({'harness': h, 'trial': t['id'], 'task': t['task'], 'repeat': t['repeat'], 'episode': i,
                            'opp_valid': v, 'opp_invalid': inv, 'invalid_chars': dict(ch),
                            'after_feedback': bool(prompts.get(i) and FLAG in prompts[i]),
                            'harness_invalid': None if nxt is None else FLAG in nxt,
                            'reward': float(t['reward'] or 0.0), 'exception': t['exception']})
    return out


def train_records(rows):
    out, n_targets = [], 0
    for r_i, r in enumerate(rows):
        conv = r['conversations']
        k = -1
        for j, m in enumerate(conv):
            if m['role'] != 'assistant':
                continue
            k += 1
            n_targets += 1
            v, inv, ch = scan(m['content'])
            prev = conv[j - 1]['content'] if j > 0 and conv[j - 1]['role'] == 'user' else ''
            nxt = conv[j + 1]['content'] if j + 1 < len(conv) and conv[j + 1]['role'] == 'user' else None
            hf = None if nxt is None else FLAG in nxt
            if v or inv or hf or FLAG in prev:
                out.append({'row': r_i, 'turn': k, 'opp_valid': v, 'opp_invalid': inv, 'invalid_chars': dict(ch),
                            'after_feedback': FLAG in prev, 'harness_invalid': hf, 'result': r['result']})
    return out, n_targets


def agreement(recs):
    lab = [(r['opp_invalid'] > 0, r['harness_invalid']) for r in recs if r['harness_invalid'] is not None]
    c = collections.Counter(lab)
    return {'scanner_and_harness': c[(True, True)], 'scanner_only': c[(True, False)],
            'harness_only': c[(False, True)], 'harness_flags': c[(True, True)] + c[(False, True)]}


def rates(recs):
    opp = [r for r in recs if r['opp_valid'] + r['opp_invalid'] > 0]
    nv = sum(r['opp_valid'] for r in opp)
    ni = sum(r['opp_invalid'] for r in opp)
    ch = collections.Counter()
    for r in recs:
        ch.update(r['invalid_chars'])
    fb = [r for r in recs if r['after_feedback']]
    return {'replies_with_opportunity': len(opp), 'replies_with_invalid': sum(r['opp_invalid'] > 0 for r in opp),
            'reply_invalid_rate': sum(r['opp_invalid'] > 0 for r in opp) / max(len(opp), 1),
            'backslash_opportunities': nv + ni, 'invalid_escapes': ni, 'opportunity_invalid_rate': ni / max(nv + ni, 1),
            'invalid_next_char': dict(ch.most_common(15)),
            'after_feedback': dict(collections.Counter(kind(r) for r in fb)), 'agreement_with_harness': agreement(recs)}


def main():
    ev = eval_records()
    rows = rows_table()
    tr, n_targets = train_records(rows)
    d = run_path(OUT)
    d.mkdir(exist_ok=True)
    for name, recs in [('eval-escapes.jsonl', ev), ('train-escapes.jsonl', tr)]:
        with open(d / name, 'w') as f:
            for r in recs:
                f.write(json.dumps(r) + '\n')
    summ = {'at': now(), 'definition': __doc__, 'eval': {'replies': len(ev), **rates(ev)},
            'eval_by_harness': {h: rates([r for r in ev if r['harness'] == h]) for h in HARNESSES},
            'train': {'targets': n_targets, **rates(tr)}}
    # eval per trial: invalid replies, longest run of consecutive invalid replies, outcome
    per = collections.defaultdict(list)
    for r in ev:
        per[(r['harness'], r['trial'])].append(r)
    trials = []
    for (h, tid), rs in per.items():
        rs.sort(key=lambda r: r['episode'])
        run_, best = 0, 0
        for r in rs:
            run_ = run_ + 1 if r['opp_invalid'] else 0
            best = max(best, run_)
        n_inv = sum(r['opp_invalid'] > 0 for r in rs)
        if n_inv:
            trials.append({'harness': h, 'trial': tid, 'task': rs[0]['task'], 'invalid_replies': n_inv,
                           'longest_invalid_run': best, 'replies': len(rs), 'reward': rs[0]['reward'],
                           'exception': rs[0]['exception']})
    trials.sort(key=lambda x: -x['invalid_replies'])
    tasks_opp = collections.defaultdict(lambda: [0, 0])
    for r in ev:
        if r['opp_valid'] + r['opp_invalid']:
            tasks_opp[(r['harness'], r['task'])][0] += 1
            tasks_opp[(r['harness'], r['task'])][1] += r['opp_invalid'] > 0
    summ['eval_trials_with_invalid'] = trials
    summ['eval_trials_with_invalid_count'] = len(trials)
    summ['eval_trials_with_invalid_run_ge2'] = sum(t['longest_invalid_run'] >= 2 for t in trials)
    summ['eval_task_harness_with_both'] = sum(1 for a, b in tasks_opp.values() if 0 < b < a)
    gold = sorted({r['row'] for r in tr if r['harness_invalid']})
    scan_rows = sorted({r['row'] for r in tr if r['opp_invalid']})
    opp_rows = sorted({r['row'] for r in tr if r['opp_valid'] + r['opp_invalid']})
    summ['train_rows'] = {'harness_flagged_invalid_target': len(gold), 'scanner_invalid_target': len(scan_rows),
                          'with_backslash_opportunity': len(opp_rows), 'total': len(rows)}
    put(d / 'gold-rows.json', {'harness_flagged': gold, 'scanner_invalid': scan_rows, 'with_opportunity': opp_rows})
    summ['train_opp_per_target'] = {'mean_valid': float(np.mean([r['opp_valid'] for r in tr])) if tr else 0.0}
    put(d / 'summary.json', summ)
    print(json.dumps({k: v for k, v in summ.items() if k not in ('definition', 'eval_trials_with_invalid')}, indent=1))
    for t in trials[:25]:
        print('TRIAL', t)


if __name__ == '__main__':
    main()
