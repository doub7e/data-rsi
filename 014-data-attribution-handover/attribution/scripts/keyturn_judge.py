"""Agent judge (rubric v3) for the key-turn candidates of runs/keyturn-probe (runs/keyturn-judge).

    keyturn_judge.py prepare   (CPU) -> inputs/ (rubric-<ctx>.md, prefix-<ctx>.md, samples/<ctx>/s###.md), batches.json
    Claude Code subagents (Haiku) grade each batch          -> judgments/<pass>/<ctx>__s###.json
    keyturn_judge.py collect   (CPU) -> judge-labels.json (item scores, decisive labels, pre-registered BoN score)

The judge sees only the rubric (no root-cause narrative, no later turns, no reward), the prefix the policy saw at the
key turn, and the candidate.  Pass 'p1' grades all 768 candidates; pass 'p2' re-grades a seeded subset of 12 per
context in different batches, for test-retest agreement.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

RUN = 'keyturn-judge'
PROBE = 'keyturn-probe'
CONTEXTS = ['mlflow', 'flood', 'datacenter', 'css-retry']
SEED = 20261209
MAX_CHARS = 24000          # longer candidate texts keep their first 14000 and last 6000 characters
BATCH_CHARS = 160000
BATCH_MAX = 24
RETEST = 12
WEIGHTS = {('action', True): 4, ('thinking', True): 2, ('action', False): 1, ('thinking', False): 1}


def rubric(ctx):
    r = get(run_path(RUN) / 'rubrics-v3.json')
    return r['contexts'][ctx], r['generic_items']


def render_rubric(ctx):
    c, generic = rubric(ctx)
    out = [f'# Rubric: {ctx}', '', f"**Task.** {c['task']}", '', f"**Key turn.** {c['key_turn']}", '']
    if 'reference_values' in c:
        out += [f"**Reference values (computed from the prefix).** {c['reference_values']}", '']
    out += ['## Items', '']
    for it in c['items'] + generic:
        out += [f"### {it['id']} ({it['kind']}{', decisive' if it['decisive'] else ''})", '',
                f"Criterion: {it['criterion']}", '']
        if it.get('evidence'):
            out += [f"Prefix evidence: {it['evidence']}", '']
        out += [f"Not applicable (null) when: {it['na']}", '']
    return '\n'.join(out)


def clip(text, keep_head=14000, keep_tail=6000, limit=MAX_CHARS):
    if len(text) <= limit:
        return text
    cut = len(text) - keep_head - keep_tail
    return f'{text[:keep_head]}\n\n[... {cut} characters omitted from the middle ...]\n\n{text[-keep_tail:]}'


def render_prefix(ctx):
    c = next(c for c in get(run_path(PROBE) / 'resample-plan.json')['contexts'] if c['id'] == ctx)
    msgs = get(ROOT / c['origin_call'])['request']['messages']
    out = [f'# Prefix seen by the agent at the key turn: {ctx}', '',
           'Messages in order. "user" messages are the task and the harness (terminal output, warnings); '
           '"assistant" messages are the agent\'s earlier replies.', '']
    for i, m in enumerate(msgs):
        body = m['content']
        if len(body) > 30000:
            body = clip(body, 4000, 1500, 30000)
        body = '\n'.join(l.rstrip() for l in body.split('\n'))
        while '\n\n\n' in body:
            body = body.replace('\n\n\n', '\n\n')
        out += [f'## [{i}] {m["role"]}', '', '````text', body, '````', '']
    return '\n'.join(out)


def split_turn(text, finish):
    """(thinking, reply) of a chatml completion '<think>...</think>' blocks followed by the reply."""
    parts, rest = [], text
    while '<think>' in rest:
        before, _, after = rest.partition('<think>')
        if before.strip():
            parts.append(('reply', before))
        inner, closed, rest = after.partition('</think>')
        parts.append(('think', inner))
        if not closed:
            rest = ''
    thinking = '\n\n'.join(p for k, p in parts if k == 'think' and p.strip())
    reply = rest
    return thinking.strip(), reply.strip()


def render_sample(ctx, j):
    from keyturn_rubrics import PARSER
    s = get(run_path(PROBE) / 'samples' / ctx / f's{j:03d}.json')
    sid = f'{ctx}__s{j:03d}'
    thinking, reply = split_turn(s['text'], s['finish_reason'])
    ntok = len(s['completion_token_ids'])
    out = [f'# Candidate turn {sid}', '',
           f"Output length: {ntok} tokens; " + ('it was CUT OFF at the 16,384-token output limit.'
                                               if s['finish_reason'] == 'length' else 'it ended normally.'), '',
           '## Thinking', '', '````text', clip(thinking) or '(empty)', '````', '',
           '## Visible reply (after the thinking)', '', '````text', clip(reply) or '(empty)', '````', '',
           '## Commands the harness would execute', '']
    if s['finish_reason'] == 'length':
        out += ['Nothing is executed: the reply was cut off at the output limit; the harness rejects it.']
    else:
        r = PARSER.parse_response(s['text'])
        if r.error:
            out += [f'Nothing is executed: the harness could not parse the reply ({r.error[:300]}).']
        elif not r.commands:
            out += ['The command list is empty.']
        else:
            for n, c in enumerate(r.commands, 1):
                out += [f'Command {n}:', '````text', c.keystrokes, '````', '']
        if not r.error:
            out += ['', f'task_complete flag: {bool(r.is_task_complete)}']
    return sid, '\n'.join(out)


def prepare():
    d = run_path(RUN)
    rng = random.Random(SEED)
    batches = []
    for ctx in CONTEXTS:
        (d / 'inputs').mkdir(parents=True, exist_ok=True)
        (d / 'inputs' / f'rubric-{ctx}.md').write_text(render_rubric(ctx))
        (d / 'inputs' / f'prefix-{ctx}.md').write_text(render_prefix(ctx))
        n = next(c for c in get(run_path(PROBE) / 'resample-plan.json')['contexts'] if c['id'] == ctx)['n']
        sizes = {}
        for j in range(n):
            sid, text = render_sample(ctx, j)
            p = d / 'inputs' / 'samples' / ctx / f's{j:03d}.md'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            sizes[j] = len(text)
        for pass_id, js in (('p1', list(range(n))), ('p2', sorted(rng.sample(range(n), RETEST)))):
            js = js[:]
            rng.shuffle(js)
            cur, chars = [], 0
            for j in js + [None]:
                if j is None or (cur and (len(cur) >= BATCH_MAX or chars + sizes[j] > BATCH_CHARS)):
                    if cur:
                        batches.append({'id': f'{pass_id}-{ctx}-{len([b for b in batches if b["pass"] == pass_id and b["context"] == ctx]):02d}',
                                        'pass': pass_id, 'context': ctx,
                                        'samples': [{'j': x, 'md': f'runs/{RUN}/inputs/samples/{ctx}/s{x:03d}.md',
                                                     'out': f'runs/{RUN}/judgments/{pass_id}/{ctx}__s{x:03d}.json'}
                                                    for x in cur]})
                    cur, chars = [], 0
                if j is not None:
                    cur.append(j)
                    chars += sizes[j]
    put(d / 'batches.json', {'at': now(), 'seed': SEED, 'batch_chars': BATCH_CHARS, 'batch_max': BATCH_MAX,
                             'retest_per_context': RETEST, 'batches': batches})
    print('BATCHES', len(batches), {p: sum(len(b['samples']) for b in batches if b['pass'] == p) for p in ('p1', 'p2')})


def decisive(items, spec, kind):
    s = [items[i['id']]['score'] for i in spec if i['decisive'] and i['kind'] == kind]
    if not s:
        return None
    if any(x == 0 for x in s):
        return 0
    if all(x == 1 for x in s):
        return 1
    return None


def collect():
    d = run_path(RUN)
    out, problems = {}, []
    for ctx in CONTEXTS:
        c, generic = rubric(ctx)
        spec = c['items'] + generic
        ids = [i['id'] for i in spec]
        for pass_id in ('p1', 'p2'):
            for f in sorted((d / 'judgments' / pass_id).glob(f'{ctx}__s*.json')):
                j = int(f.stem.split('__s')[1])
                try:
                    g = json.loads(f.read_text())
                    items = g['items']
                    assert sorted(items) == sorted(ids), f'items {sorted(items)}'
                    for k in ids:
                        assert items[k]['score'] in (0, 1, None), f'{k} score {items[k]["score"]}'
                        assert items[k].get('confidence') in ('high', 'medium', 'low'), f'{k} confidence'
                except Exception as e:  # recorded, never silently dropped
                    problems.append({'file': str(f.relative_to(ROOT)), 'error': repr(e)[:300]})
                    continue
                score = sum(WEIGHTS[(i['kind'], i['decisive'])] * {1: 1, 0: -1, None: 0}[items[i['id']]['score']]
                            for i in spec)
                out.setdefault(pass_id, {}).setdefault(ctx, {})[j] = {
                    'items': {k: items[k]['score'] for k in ids},
                    'confidence': {k: items[k]['confidence'] for k in ids},
                    'action': decisive(items, spec, 'action'), 'thinking': decisive(items, spec, 'thinking'),
                    'bon_score': score, 'summary': g.get('summary', '')}
    counts = {p: {c: len(v) for c, v in out.get(p, {}).items()} for p in ('p1', 'p2')}
    put(d / 'judge-labels.json', {'at': now(), 'weights': {f'{k[0]}{"-decisive" if k[1] else ""}': v
                                                          for k, v in WEIGHTS.items()},
                                  'counts': counts, 'problems': problems, 'labels': out})
    print('COLLECTED', counts, 'problems', len(problems))


if __name__ == '__main__':
    {'prepare': prepare, 'collect': collect}[sys.argv[1]]()
