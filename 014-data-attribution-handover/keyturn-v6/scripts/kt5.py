"""Key-turn localization and scoring, version 5 (013): one turn per episode or an abstention; the scoring runs in a
session of its own that gets the episode and the replies and nothing from the localization. Both on GPT-6.2 Sol.

    kt5.py groups <rid>              keyturn/<rid>/groups.json: every (episode, turn, eight replies) group of which
                                     oracle-1 or oracle-2 continued replies, with the outcomes of those replies
    kt5.py localize <rid> [workers]  parameters.localize_prompt; pass 0 for every episode, pass 1 for
                                     parameters.localize_repeat; each call is a new session
    kt5.py score <rid> [workers]     parameters.score_prompt; order 0 for every group, order 1 for
                                     parameters.score_repeat; each call is a new session
    kt5.py report <rid>              runs/<rid>/analysis.json (kt5_report.py)

runs/<rid>/run.json parameters: episodes ("all" or a list of episode ids; groups are limited to these episodes),
group_ids (optional: only these groups), localize_prompt, score_prompt, model ({model, effort, context_window}),
localize_repeat (episode ids), render (optional; "cost": the localization gets keyturn.render(cost=True)), score_repeat (group ids), compare_run (optional: another kt5 run whose scores of the
same groups the report puts next to this run's, as scorer v5ref). Files: keyturn/<rid>/localize/p<pass>/<ep>.json and keyturn/<rid>/score/<gid>/o<order>.json, with the
calls (log, raw output, failed attempts, refusals) under calls/ next to them.

Reward of a reply = min(p_part, smallest p_fixed of its defects) x p_rest_reply / 10000 (the prompt states that p_part
cannot exceed the smallest p_fixed; the report counts the replies where the bound changed the number).
An episode is used for training exactly when train_rule() holds for its localization (the rule stated in the prompt).
One invocation makes one attempt per missing item; run the command again to retry the failed ones. A refusal by the
model is recorded once (calls/*.refusal.json) and that item is never sent again.
"""
import collections
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import keyturn as kt
from common import ROOT, get, now, put, run_path

SOL = {'model': 'gpt-6.2-sol', 'effort': 'high', 'context_window': 800000}
REFUSAL = ('safeguard', 'safety', 'usage polic', 'content polic', 'content_polic', 'flagged', 'refus', "can't help",
           'cannot help', "can't assist", 'cannot assist', "can't comply", 'cannot comply', 'unable to help',
           'unable to assist')
PROSE_REFUSAL = ("can't help", 'cannot help', "can't assist", 'cannot assist', "can't comply", 'cannot comply',
                 'unable to help', 'unable to assist')


def params(rid):
    return get(run_path(rid) / 'run.json')['parameters']


def eps_of(rid):
    names = params(rid)['episodes']
    eps = get(kt.KT / 'episodes.json')['episodes']
    return eps if names == 'all' else [e for e in eps if e['ep'] in set(names)]


def prompt_of(name):
    """(text, output schema path, sha256 of the text)"""
    text = (ROOT / 'prompts' / f'{name}.md').read_text()
    return text, ROOT / 'prompts' / f'{name}.schema.json', hashlib.sha256(text.encode()).hexdigest()


def progress(rid, stage, done, total):
    put(run_path(rid) / 'progress.json', {'done': done, 'total': total, 'stage': stage, 'updated_at': now()})
    put(run_path(rid) / 'state.json', {'state': 'running', 'stage': stage, 'updated_at': now()})


def codex(model, text, schema, out_json, log, cwd):
    """One `codex exec` call in a new session. Returns (parsed JSON or None, record fields, what the model and the
    client said apart from the echo of the prompt)."""
    cmd = ['codex', 'exec', '-m', model['model'], '-c', f'model_context_window={model["context_window"]}',
           '-c', f'model_reasoning_effort="{model["effort"]}"', '-c', 'approval_policy="never"',
           '-c', 'sandbox_mode="read-only"', '--disable', 'multi_agent', '--skip-git-repo-check',
           '--output-schema', str(schema), '-o', str(out_json), '-']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=cwd, timeout=3600)
        out, err, code = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as x:
        dec = lambda b: b.decode(errors='replace') if isinstance(b, bytes) else (b or '')
        out, err, code = dec(x.stdout), dec(x.stderr), 'timeout'
    Path(log).write_text(out + '\n----- stderr -----\n' + err)
    sid = re.search(r'session id: ([0-9a-f-]{36})', err + out)
    tok = re.search(r'tokens used\n([\d,]+)', err + out)
    i = err.rfind('\ncodex\n')
    said = out + '\n' + (err[i:] if i >= 0 else err.replace(text.strip(), ''))
    obj = None
    if code == 0 and Path(out_json).exists():
        try:
            obj = json.loads(Path(out_json).read_text())
        except json.JSONDecodeError:
            obj = None
    return obj, {'session_id': sid.group(1) if sid else None, 'wall_s': round(time.time() - t0), 'exit': code,
                 'tokens': int(tok.group(1).replace(',', '')) if tok else None}, said


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def attempt_call(rid, calls_dir, stem, text, name, check, base):
    """One attempt at one item. Returns the record to store, or None (failed or refused; written under calls_dir)."""
    _, schema, sha = prompt_of(name)
    model = params(rid).get('model', SOL)
    calls_dir.mkdir(parents=True, exist_ok=True)
    attempt = len(list(calls_dir.glob(f'{stem}attempt-*.log'))) + 1
    with tempfile.TemporaryDirectory(prefix='kt5-') as cwd:
        obj, meta, said = codex(model, text, schema, calls_dir / f'{stem}attempt-{attempt}.out.json',
                                calls_dir / f'{stem}attempt-{attempt}.log', cwd)
    rec = {'at': now(), **base, 'model': model, 'prompt': f'prompts/{name}.md', 'prompt_sha256': sha,
           'prompt_chars': len(text), 'attempt': attempt, **meta}
    why = check(obj)
    low = said.lower()
    # no parseable answer and refusal wording from the model or the client; or an answer whose text declines the task
    if obj is None and any(m in low for m in REFUSAL) or obj is not None and any(
            m in s.lower() for s in strings(obj) for m in PROSE_REFUSAL if len(s) < 400):
        put(calls_dir / f'{stem}attempt-{attempt}.refusal.json', {**rec, 'invalid': why, 'output': obj})
        print('REFUSAL', base, flush=True)
        return None
    if why:
        put(calls_dir / f'{stem}attempt-{attempt}.failed.json', {**rec, 'invalid': why, 'output': obj})
        print('FAIL', base, why, meta['exit'], meta['wall_s'], flush=True)
        return None
    return {**rec, 'output': obj}


def refused(calls_dir, stem):
    return bool(list(calls_dir.glob(f'{stem}attempt-*.refusal.json')))


# ---------------------------------------------------------------- localization
def loc_invalid(o, n):
    if o is None:
        return 'no output'
    k = o['key_turn']
    if k is not None and not 1 <= k <= n:
        return f'key_turn {k} outside 1..{n}'
    if (o['failure_kind'] == 'wrong_decision') != (k is not None):
        return 'key_turn must be given for wrong_decision and only for it'
    if any(not 1 <= t <= n for t in o['prefix_blockers']):
        return 'prefix blocker outside the episode'
    return None


def train_rule(o):
    """The rule stated in the prompt: a key turn, no prefix blockers, alternative and persistence at least possible,
    rest at least medium."""
    return (o['key_turn'] is not None and not o['prefix_blockers'] and o['alternative'] != 'unlikely'
            and o['persistence'] != 'unlikely' and o['rest'] != 'low')


def localize(rid, workers=8):
    P = kt.KT / rid / 'localize'
    name = params(rid)['localize_prompt']
    head = prompt_of(name)[0]
    eps = eps_of(rid)
    rep = set(params(rid).get('localize_repeat', []))
    jobs = [(e, p) for e in eps for p in (0, 1) if p == 0 or e['ep'] in rep]
    f_of = lambda e, p: P / f'p{p}' / f'{e["ep"]}.json'
    done = lambda: sum(f_of(e, p).exists() for e, p in jobs)
    todo = [(e, p) for e, p in jobs if not f_of(e, p).exists() and not refused(P / 'calls' / e['ep'], f'p{p}-')]
    print('TODO', len(todo), 'of', len(jobs), flush=True)

    def one(job):
        e, p = job
        text, n = kt.render(e, budget=True, cost=params(rid).get('render') == 'cost')
        rec = attempt_call(rid, P / 'calls' / e['ep'], f'p{p}-', head + '\n\n---\n\n' + text, name,
                           lambda o: loc_invalid(o, n), {'ep': e['ep'], 'pass': p, 'turns': n})
        if rec:
            put(f_of(e, p), rec)
            o = rec['output']
            print('DONE', e['ep'], p, 'K', o['key_turn'], o['failure_kind'], 'train', train_rule(o), o['alternative'],
                  o['persistence'], o['rest'], rec['wall_s'], flush=True)
            progress(rid, 'localize', done(), len(jobs))

    progress(rid, 'localize', done(), len(jobs))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print('LOCALIZED', done(), 'of', len(jobs))


# ---------------------------------------------------------------- groups with continued replies
def build_groups(rid):
    """Group id = <ep>-t<turn>-<resample run>. oracle-1: the first-version key turn with the replies of resample-1,
    top / bottom by the first-version scores. oracle-2: the turn keyturn-3 selected, top / bottom by the v4 scores. A
    reply continued by both runs keeps all its trials; a pair oracle-2 took over from oracle-1 is counted once."""
    eps = {e['ep'] for e in eps_of(rid)}
    sel = {e['ep']: e for e in get(kt.KT / 'keyturn-3' / 'selection.json')['episodes']}
    groups = {}

    def add(run, pr, src, sample_dir, trials_from):
        rows = kt.sample_rows(src, sample_dir)
        assert rows and not any('error' in r for r in rows), (run, pr['ep'])
        gid = f'{pr["ep"]}-t{pr["key_turn"]}-{src}'
        g = groups.setdefault(gid, {'gid': gid, 'ep': pr['ep'], 'turn': pr['key_turn'], 'samples_from': src,
                                    'sample_dir': sample_dir, 'completions_sha1': kt.completions_sha(rows),
                                    'pairs': {}, 'arms': {}})
        assert g['completions_sha1'] == kt.completions_sha(rows), gid
        g['pairs'][run] = {'top': pr['top'], 'bottom': pr['bottom'], 'reward_top': pr['reward_top'],
                           'reward_bottom': pr['reward_bottom'], 'trials_from': trials_from}
        for arm in ('top', 'bottom'):
            a = g['arms'].setdefault(str(pr[arm]), {'trials': {}})
            for r in range(4):
                f = run_path(trials_from) / 'trials' / f'{pr["ep"]}-{arm}-r{r}.json'
                if f.exists():
                    t = get(f)
                    assert t['sample'] == pr[arm], f
                    a['trials'][f'{trials_from}/{f.stem}'] = t['reward']

    for pr in get(run_path('oracle-1') / 'plan.json')['pairs']:
        if pr['ep'] in eps:
            add('oracle-1', pr, 'resample-1', pr['ep'], 'oracle-1')
    for pr in get(run_path('oracle-2') / 'plan.json')['pairs']:
        if pr['ep'] in eps:
            src = pr['samples_from']
            d = f'{pr["ep"]}-t{pr["key_turn"]}'
            add('oracle-2', pr, src, d if (run_path(src) / 'samples' / d).exists() else pr['ep'], pr['trials_from'])
            assert groups[f'{pr["ep"]}-t{pr["key_turn"]}-{src}']['completions_sha1'] == sel[pr['ep']]['completions_sha1'], pr['ep']
    for g in groups.values():
        for a in g['arms'].values():
            v = list(a['trials'].values())
            a.update(n=len(v), passes=sum(x == 1.0 for x in v), missing=sum(x is None for x in v))
    only = params(rid).get('group_ids')
    assert only is None or set(only) <= set(groups), 'unknown group id'
    out = sorted((g for g in groups.values() if only is None or g['gid'] in set(only)), key=lambda g: g['gid'])
    put(kt.KT / rid / 'groups.json', {'at': now(), 'rule': build_groups.__doc__, 'groups': out})
    print('GROUPS', len(out), 'continued replies', sum(len(g['arms']) for g in out), 'by run',
          dict(collections.Counter(r for g in out for r in g['pairs'])))


def groups_of(rid):
    return get(kt.KT / rid / 'groups.json')['groups']


# ---------------------------------------------------------------- scoring
def score_text(head, e, k, rows, order):
    """Reply order as in the earlier versions: it depends only on (episode, order)."""
    js = list(range(kt.N_SAMPLES))
    random.Random(f'013-score-{e["ep"]}-{order}').shuffle(js)
    labels = {f'R{n + 1}': j for n, j in enumerate(js)}
    turns = kt.turns_of(e)[1]
    left = kt.budget_left(turns, turns[k - 1])
    for a, b in (('{K}', k), ('{N}', kt.N_SAMPLES), ('{LEFT}', kt.MAX_STEPS - k), ('{TIME_LEFT}', left[0]),
                 ('{CTX_LEFT}', left[1])):
        head = head.replace(a, str(b))
    assert re.findall(r'\{[A-Z_]+\}', head) == ['{EPISODE}'], 'unfilled placeholder'
    text = head.replace('{EPISODE}', kt.render(e, budget=True)[0])
    return text + '\n'.join(kt.reply_md(rows[j], lab) + '\n' for lab, j in labels.items()), labels


def score_invalid(o, labels):
    if o is None:
        return 'no output'
    rs = o['replies']
    if sorted(r['id'] for r in rs) != sorted(labels):
        return 'reply ids do not match'
    nums = [o['p_rest']] + [r[f] for r in rs for f in ('p_part', 'p_rest_reply')] + [
        d['p_fixed'] for r in rs for d in r['defects']]
    return None if all(0 <= x <= 100 for x in nums) else 'a number outside 0..100'


def score(rid, workers=8):
    P = kt.KT / rid / 'score'
    name = params(rid)['score_prompt']
    head = prompt_of(name)[0]
    eps = {e['ep']: e for e in eps_of(rid)}
    rep = set(params(rid).get('score_repeat', []))
    jobs = [(g, o) for g in groups_of(rid) for o in (0, 1) if o == 0 or g['gid'] in rep]
    f_of = lambda g, o: P / g['gid'] / f'o{o}.json'
    done = lambda: sum(f_of(g, o).exists() for g, o in jobs)
    todo = [(g, o) for g, o in jobs if not f_of(g, o).exists() and not refused(P / g['gid'] / 'calls', f'o{o}-')]
    print('TODO', len(todo), 'of', len(jobs), flush=True)

    def one(job):
        g, o = job
        rows = kt.sample_rows(g['samples_from'], g['sample_dir'])
        assert kt.completions_sha(rows) == g['completions_sha1'], g['gid']
        text, labels = score_text(head, eps[g['ep']], g['turn'], rows, o)
        rec = attempt_call(rid, P / g['gid'] / 'calls', f'o{o}-', text, name, lambda x: score_invalid(x, labels),
                           {'gid': g['gid'], 'ep': g['ep'], 'turn': g['turn'], 'order': o,
                            'resample_run': g['samples_from'], 'completions_sha1': g['completions_sha1'],
                            'labels': labels})
        if rec:
            put(f_of(g, o), rec)
            print('DONE', g['gid'], o, 'p_rest', rec['output']['p_rest'], rec['wall_s'], flush=True)
            progress(rid, 'score', done(), len(jobs))

    progress(rid, 'score', done(), len(jobs))
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    print('SCORED', done(), 'of', len(jobs))


def reward_of(x):
    """reward of one reply of a scoring output"""
    return min([x['p_part']] + [d['p_fixed'] for d in x['defects']]) * x['p_rest_reply'] / 10000


def score_record(rid, g, order):
    """One scoring call of this run with its replies in sample order, or None. The call must belong to exactly
    these replies and to the prompt as it is now."""
    f = kt.KT / rid / 'score' / g['gid'] / f'o{order}.json'
    if not f.exists():
        return None
    r = get(f)
    assert r['completions_sha1'] == g['completions_sha1'], g['gid']
    assert r['prompt_sha256'] == prompt_of(params(rid)['score_prompt'])[2], f'{g["gid"]}: scored with another prompt'
    by = {r['labels'][x['id']]: x for x in r['output']['replies']}
    return {**r, 'by_sample': [by[j] for j in range(kt.N_SAMPLES)]}


def rewards_of(rid, g, order):
    r = score_record(rid, g, order)
    return [reward_of(x) for x in r['by_sample']] if r else None


if __name__ == '__main__':
    cmd, rid = sys.argv[1], sys.argv[2]
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    if cmd == 'groups':
        build_groups(rid)
    elif cmd == 'localize':
        localize(rid, w)
    elif cmd == 'score':
        score(rid, w)
    elif cmd == 'report':
        import kt5_report
        kt5_report.report(rid)
    else:
        raise SystemExit(__doc__)
