"""Key-turn pipeline on the offline failure logs (013).

    keyturn.py select <collect-run> [n]     first n failures in plan order -> keyturn/episodes.json
    keyturn.py render                       keyturn/episodes/<ep>.md (what the localizer reads)
    keyturn.py localize [workers]           GPT-6.3-Astra (codex exec, read-only, empty cwd) -> keyturn/localize/<ep>.json
    keyturn.py resample-plan <run-id>       runs/<run-id>/plan.json for resample.py (8 samples at each key turn)
    keyturn.py score <run-id> [workers]     fork of each localization session scores the 8 replies, 2 random orders
    keyturn.py rewards <run-id> [version] [scorer]  keyturn/rewards-<run-id>[-<scorer>-<version>].json: reward_j = mean over orders of p_pass/100
    keyturn.py groups <resample-run> <train-run>   runs/<train-run>/data/groups.jsonl for train_kt.py
    keyturn.py oracle-plan <resample-run> <oracle-run>   plan for oracle.py: top / bottom reply x 4 continuations

The localizer sees only the log: the system and task messages the agent saw, then every turn (reasoning, the one
command, the output shown back). Nothing from the environment or the tests.
"""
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

from common import ROOT, get, now, put, run_path

KT = ROOT / 'keyturn'
SUBMIT = 'COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'
MAX_STEPS = 64
ASTRA = {'model': 'gpt-6.3-astra', 'effort': 'high', 'context_window': 272000}
THINK_CAP, THINK_HEAD, THINK_TAIL = 4500, 2500, 1500
CMD_CAP, CMD_HEAD, CMD_TAIL = 6000, 4000, 1500
OBS_CAP, OBS_HEAD, OBS_TAIL = 6000, 3500, 2000


def clip(text, cap, head, tail):
    if len(text) <= cap:
        return text
    return f'{text[:head]}\n\n[... {len(text) - head - tail} characters omitted by the auditor ...]\n\n{text[-tail:]}'


def fence(text):
    ticks = '````'
    while ticks in text:
        ticks += '`'
    return [ticks + 'text', text, ticks]


# ---------------------------------------------------------------- selection
def select(rid, n=100):
    items = get(run_path(rid) / 'plan.json')['items']
    ex_file = run_path(rid) / 'excluded.json'
    excluded = {x['id'] for x in get(ex_file)['items']} if ex_file.exists() else set()
    rows, skipped_null, scanned = [], [], 0
    for it in items:
        marker = run_path(rid) / 'trials' / f"{it['id']}.json"
        if it['id'] in excluded:  # no reward after reruns; documented in excluded.json
            skipped_null.append(it['id'])
            continue
        if not marker.exists():
            sys.exit(f'{it["id"]} has no result yet: selection is in plan order, wait for it')
        r = get(marker)
        scanned += 1
        if r['reward'] is None:
            skipped_null.append(it['id'])
            continue
        if r['reward'] != 1.0:
            rows.append({'ep': f'ep{len(rows) + 1:03d}', 'trial': it['id'], 'task': it['task'], 'run': rid,
                         'reward': r['reward'], 'exception': r['exception'], 'attempt_dir': r['attempt_dir'],
                         'steps': r['steps'], 'seed': it['seed']})
            if len(rows) == n:
                break
    put(KT / 'episodes.json', {'at': now(), 'rule': 'first n trials in plan order with reward not null and != 1.0',
                               'source_run': rid, 'n': len(rows), 'scanned': scanned, 'no_reward': skipped_null,
                               'episodes': rows})
    print('SELECTED', len(rows), 'scanned', scanned, 'no_reward', len(skipped_null))


# ---------------------------------------------------------------- rendering
def action_of(msg):
    """(type, command) exactly as the harness reads a reply (sample_solutions._extract_tool_call): only the first
    tool call counts; it must be `bash` with JSON arguments; a command containing the submit marker ends the episode."""
    calls = msg.get('tool_calls') or []
    if not calls:
        return 'no_tool_call', None
    func = calls[0].get('function') or {}
    if func.get('name', '') != 'bash':
        return 'no_tool_call', None
    raw = func.get('arguments', '{}')
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return 'no_tool_call', None
    command = (raw.get('command', '') or '').strip()
    return ('done' if SUBMIT in command else 'command'), command


def turns_of(ep):
    agent = ROOT / ep['attempt_dir'] / 'agent'
    msgs = get(agent / 'trajectory.json')
    calls = {int(p.stem.split('-')[1]): p for p in (agent / 'calls').glob('call-*.json')}
    assert msgs[0]['role'] == 'system' and msgs[1]['role'] == 'user', ep['ep']
    out, i = [], 2
    while i < len(msgs):
        m = msgs[i]
        assert m['role'] == 'assistant', (ep['ep'], i, m['role'])
        nxt = msgs[i + 1] if i + 1 < len(msgs) else None
        k = len(out)
        rec = get(calls[k]) if k in calls else None
        finish = rec['response']['choices'][0]['finish_reason'] if rec else None
        if rec is not None:
            assert (rec['response']['choices'][0]['message']['content'] or '') == (m.get('content') or ''), (ep['ep'], k)
        out.append({'turn': k + 1, 'message_index': i, 'content': m.get('content') or '', 'command': action_of(m)[1],
                    'finish': finish, 'next': nxt, 'prompt_sha1': rec['prompt_sha1'] if rec else None,
                    'started': rec['started'] if rec else None, 'prompt_tokens': rec['prompt_tokens'] if rec else None,
                    'seconds': rec['seconds'] if rec else None,
                    'n_completion': (rec['response'].get('usage') or {}).get('completion_tokens') if rec else None})
        i += 2 if nxt is not None else 1
    return msgs, out


def end_reason(ep, turns):
    if ep['exception']:
        return f'the harness stopped it with {ep["exception"]}'
    last = turns[-1]
    if last['command'] is not None and SUBMIT in last['command']:
        return 'the agent submitted (ran the submit command) at its last turn'
    if len(turns) >= MAX_STEPS:
        return f'the {MAX_STEPS}-turn budget was used up'
    return 'the episode ended without a submit (most likely the context length was exceeded)'


AGENT_SECONDS, CONTEXT_TOKENS = 600, 65536


def budget_left(turns, t):
    """(seconds, context tokens) left before turn t's reply was requested: the agent's 600 s minus the time since its
    first request, and the 65,536-token window minus that request's prompt. None where the call was not recorded."""
    if t['started'] is None or turns[0]['started'] is None:
        return None
    return max(0, round(AGENT_SECONDS - (t['started'] - turns[0]['started']))), max(0, CONTEXT_TOKENS - t['prompt_tokens'])


def cut_note(t):
    """Where a reply was cut off, from the recorded token counts; None if it was not. The served model reports
    finish_reason length only when the cut came in the reasoning or the text; a reply cut off inside its tool call
    comes back as finish_reason tool_calls with empty arguments, and the harness then runs an empty command."""
    n = t['n_completion']
    if n is None:
        return None
    cap, full = n >= RESAMPLE['max_tokens'], t['prompt_tokens'] + n >= CONTEXT_TOKENS
    if not (cap or full or t['finish'] == 'length'):
        return None
    return (f'The reply was cut off after {n} generated tokens: '
            + (f'it reached the {RESAMPLE["max_tokens"]}-token limit of one reply.' if cap else 'the context window was full.'))


def render(ep, budget=False, cost=False):
    """budget=True adds what was left of the time and context before each turn to the turn heading (localize-v2).
    cost=True (localize-v6) also adds what the reply itself used (generated tokens, seconds of generation) and says
    for a cut-off reply after how many tokens and at which limit it stopped, also when the cut came inside the tool
    call (shown without it as an empty command with no explanation); without it a cut-off reply is described as
    before (always as cut off at the 16384-token output limit, which is wrong when the context ran out first)."""
    msgs, turns = turns_of(ep)
    out = [f'# Episode {ep["ep"]}', '',
           f'Result: the hidden tests failed (reward {ep["reward"]}). The episode has {len(turns)} turns; '
           f'{end_reason(ep, turns)}.', '',
           '## System message (shown to the agent)', ''] + fence(msgs[0]['content']) + [
           '', '## Task message (first user message)', ''] + fence(msgs[1]['content']) + ['']
    for t in turns:
        content = t['content']
        if '</think>' in content:
            think, visible = content.split('</think>', 1)
        else:
            think, visible = content, ''
        left = budget_left(turns, t) if budget else None
        used = (f' | this reply: {t["n_completion"]} tokens, generated in about {round(t["seconds"])} s'
                if cost and t['n_completion'] is not None else '')
        out += [f'## Turn {t["turn"]}' + (f' of {MAX_STEPS} | about {left[0]} s and {left[1]} context tokens left before this turn'
                                         if left else '') + used, '', '### Reasoning', '']
        out += fence(clip(think.strip(), THINK_CAP, THINK_HEAD, THINK_TAIL) or '(empty)')
        cut = cut_note(t) if cost else None
        in_call = bool(cut) and t['command'] == ''
        if '</think>' not in content:
            out += ['', '(The reasoning was not closed.)' if in_call else f'(The reasoning was not closed. {cut})' if cut
                    else '(The reasoning was not closed'
                    + (': the reply was cut off at the 16384-token output limit.)' if t['finish'] == 'length' else '.)')]
        elif cut and not in_call:
            out += ['', f'({cut})']
        if visible.strip():
            out += ['', '### Text after the reasoning', ''] + fence(clip(visible.strip(), THINK_CAP, THINK_HEAD, THINK_TAIL))
        if in_call:
            out += ['', '### Command (bash tool call)', '', f'Empty. {cut} The cut came while the reply was writing its tool '
                    'call, so the command it was writing was lost and the harness ran an empty command.']
            label = 'Output (shown to the agent before its next turn)'
        elif t['command'] is not None:
            out += ['', '### Command (bash tool call)', ''] + fence(clip(t['command'], CMD_CAP, CMD_HEAD, CMD_TAIL))
            label = 'Output (shown to the agent before its next turn)'
        else:
            out += ['', '### Command', '', 'None: the reply had no valid `bash` tool call, so nothing was executed.']
            label = 'Harness message (shown to the agent before its next turn)'
        if t['next'] is not None:
            if t is turns[-1]:
                label = ('Harness message (the episode ended after this reply)' if cost and t['command'] is None
                         else 'Output (the episode ended after this command)')
            out += ['', f'### {label}', ''] + fence(clip(t['next']['content'], OBS_CAP, OBS_HEAD, OBS_TAIL))
        else:
            out += ['', '(Nothing further: the episode ended after this reply.)']
        out.append('')
    return '\n'.join(out), len(turns)


def render_all():
    eps = get(KT / 'episodes.json')['episodes']
    stats = []
    for ep in eps:
        text, n = render(ep)
        (KT / 'episodes').mkdir(parents=True, exist_ok=True)
        (KT / 'episodes' / f'{ep["ep"]}.md').write_text(text)
        stats.append((ep['ep'], n, len(text)))
    put(KT / 'episodes-render.json', {'at': now(), 'caps': {'think': [THINK_CAP, THINK_HEAD, THINK_TAIL],
                                      'command': [CMD_CAP, CMD_HEAD, CMD_TAIL], 'output': [OBS_CAP, OBS_HEAD, OBS_TAIL]},
                                      'episodes': [{'ep': e, 'turns': n, 'chars': c} for e, n, c in stats]})
    cs = sorted(c for _, _, c in stats)
    print('RENDERED', len(stats), 'chars median', cs[len(cs) // 2], 'max', cs[-1])


# ---------------------------------------------------------------- Astra calls
def codex(args, text, schema, out_json, log, cwd):
    """One codex exec call (new session or fork); returns (parsed JSON, session id, wall seconds, exit code)."""
    base = ['-m', ASTRA['model'], '-c', f'model_context_window={ASTRA["context_window"]}',
            '-c', f'model_reasoning_effort="{ASTRA["effort"]}"', '-c', 'approval_policy="never"',
            '-c', 'sandbox_mode="read-only"', '--disable', 'multi_agent', '--skip-git-repo-check',
            '--output-schema', str(schema), '-o', str(out_json)]
    t0 = time.time()
    p = subprocess.run(['codex', 'exec', *args, *base, '-'], input=text, capture_output=True, text=True,
                       cwd=cwd, timeout=7200)
    Path(log).write_text(p.stdout + '\n----- stderr -----\n' + p.stderr)
    m = re.search(r'session id: ([0-9a-f-]{36})', p.stdout + p.stderr)
    obj = json.loads(Path(out_json).read_text()) if p.returncode == 0 and Path(out_json).exists() else None
    return obj, (m.group(1) if m else None), round(time.time() - t0), p.returncode


def localize_text(ep):
    return (ROOT / 'prompts' / 'localize-v1.md').read_text() + '\n\n---\n\n' + (KT / 'episodes' / f'{ep}.md').read_text()


def localize(workers=8, rid='localize-1'):
    eps = get(KT / 'episodes.json')['episodes']
    schema = ROOT / 'prompts' / 'localize-v1.schema.json'
    todo = [e for e in eps if not (KT / 'localize' / f'{e["ep"]}.json').exists()]
    print('TODO', len(todo), flush=True)

    def one(e):
        ep = e['ep']
        d = KT / 'localize' / 'calls' / ep
        d.mkdir(parents=True, exist_ok=True)
        attempt = len(list(d.glob('attempt-*.log'))) + 1
        with tempfile.TemporaryDirectory(prefix='kt-astra-') as cwd:
            try:
                obj, sid, wall, code = codex([], localize_text(ep), schema, d / f'attempt-{attempt}.out.json',
                                             d / f'attempt-{attempt}.log', cwd)
            except subprocess.TimeoutExpired:
                obj, sid, wall, code = None, None, 7200, 'timeout'
        rec = {'at': now(), 'ep': ep, 'model': ASTRA, 'prompt': 'prompts/localize-v1.md', 'session_id': sid,
               'wall_s': wall, 'exit': code, 'attempt': attempt}
        if obj is None:
            put(d / f'attempt-{attempt}.failed.json', rec)
            print('FAIL', ep, code, wall, flush=True)
            return
        n = next(x['turns'] for x in get(KT / 'episodes-render.json')['episodes'] if x['ep'] == ep)
        if not 1 <= obj['key_turn'] <= n:
            rec['invalid'] = f'key_turn {obj["key_turn"]} outside 1..{n}'
        put(KT / 'localize' / f'{ep}.json', {**rec, 'output': obj})
        print('DONE', ep, 'K', obj['key_turn'], obj['confidence'], 'usable', obj['usable'], wall, flush=True)
        report(len(eps))

    def report(total):
        outs = [get(f) for f in sorted((KT / 'localize').glob('ep*.json'))]
        put(run_path(rid) / 'progress.json', {'done': len(outs), 'total': total, 'stage': 'localize', 'updated_at': now()})
        return outs

    put(run_path(rid) / 'state.json', {'state': 'running', 'stage': 'localize', 'updated_at': now()})
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))
    outs = report(len(eps))
    valid = [o for o in outs if 'invalid' not in o]
    cnt = lambda key: {v: sum(1 for o in valid if o['output'][key] == v) for v in ('high', 'medium', 'low')}
    metrics = {'episodes': len(eps), 'localized': len(valid), 'invalid': len(outs) - len(valid),
               'usable': sum(1 for o in valid if o['output']['usable']),
               'confidence_high': cnt('confidence')['high'], 'confidence_medium': cnt('confidence')['medium'],
               'confidence_low': cnt('confidence')['low'],
               'median_key_turn': sorted(o['output']['key_turn'] for o in valid)[len(valid) // 2] if valid else None,
               'median_wall_s': sorted(o['wall_s'] for o in valid)[len(valid) // 2] if valid else None}
    put(run_path(rid) / 'result.json', {'metrics': metrics, 'decided_here': cnt('decided_here'),
                                        'p_success_if_fixed': {v: sum(1 for o in valid if o['output']['sufficiency']['p_success_if_fixed'] == v)
                                                               for v in ('high', 'medium', 'low')}})
    done = len(valid) == len(eps)
    put(run_path(rid) / 'state.json', {'state': 'succeeded' if done else 'failed', 'stage': 'complete' if done else 'localize',
                                       'updated_at': now()})
    print('LOCALIZE', metrics, flush=True)


# ---------------------------------------------------------------- resampling plan
N_SAMPLES = 8
RESAMPLE = {'temperature': 1.0, 'top_p': 1.0, 'max_tokens': 16384}


def localized():
    eps = get(KT / 'episodes.json')['episodes']
    out = []
    for e in eps:
        f = KT / 'localize' / f'{e["ep"]}.json'
        if f.exists() and 'invalid' not in get(f):
            out.append((e, get(f)))
    return eps, out


def resample_plan(rid):
    eps, loc = localized()
    if len(loc) != len(eps):
        sys.exit(f'{len(eps) - len(loc)} episodes without a valid localization')
    items = []
    for e, l in loc:
        k = l['output']['key_turn']
        t = turns_of(e)[1][k - 1]
        n = int(e['ep'][2:])
        items.append({'id': e['ep'], 'ep': e['ep'], 'attempt_dir': e['attempt_dir'], 'key_turn': k,
                      'message_index': t['message_index'], 'logged_prompt_sha1': t['prompt_sha1'],
                      'seeds': [7_000_000 + 100 * n + j for j in range(N_SAMPLES)]})
    put(run_path(rid) / 'plan.json', {'settings': {'served_model': 'kt-qwen35-4b', **RESAMPLE, 'concurrency': 64,
                                                   'n': N_SAMPLES}, 'items': items})
    print('PLANNED', len(items))


# ---------------------------------------------------------------- scoring (fork of the localization session)
def sample_rows(rid, ep):
    d = run_path(rid) / 'samples' / ep
    rows = [get(d / f's{j}.json') if (d / f's{j}.json').exists() else None for j in range(N_SAMPLES)]
    return rows if all(r is not None for r in rows) else None


def reply_md(row, label):
    m = row['message']
    content = m.get('content') or ''
    think, visible = content.split('</think>', 1) if '</think>' in content else (content, '')
    out = [f'## Reply {label}', '', '### Reasoning', ''] + fence(clip(think.strip(), THINK_CAP, THINK_HEAD, THINK_TAIL) or '(empty)')
    if '</think>' not in content:
        out += ['', '(The reasoning was not closed'
                + (': the reply was cut off at the 16384-token output limit.)' if row['finish_reason'] == 'length' else '.)')]
    if visible.strip():
        out += ['', '### Text after the reasoning', ''] + fence(clip(visible.strip(), THINK_CAP, THINK_HEAD, THINK_TAIL))
    kind, cmd = action_of(m)
    out += ['', '### What the harness executes', '']
    if kind == 'no_tool_call':
        out.append('Nothing: the reply has no valid `bash` tool call. The harness answers with a format error and asks '
                   'again, which uses up one of the 64 turns.')
    else:
        n_calls = len(m.get('tool_calls') or [])
        out += fence(clip(cmd, CMD_CAP, CMD_HEAD, CMD_TAIL))
        if n_calls > 1:
            out += ['', f'(The reply made {n_calls} tool calls; the harness executes only the first, shown above.)']
        if kind == 'done':
            out += ['', '(The command contains the submit marker: after it runs, the episode ends and the tests run.)']
    return '\n'.join(out)


def score_dir(rid, version='v1', scorer='astra'):
    """keyturn/score/<rid> for the original Astra v1 pass; keyturn/score-<scorer>-<version>/<rid> for later passes."""
    return KT / ('score' if (scorer, version) == ('astra', 'v1') else f'score-{scorer}-{version}') / rid


def rewards_path(rid, version='v1', scorer='astra'):
    return KT / (f'rewards-{rid}.json' if (scorer, version) == ('astra', 'v1') else f'rewards-{rid}-{scorer}-{version}.json')


def score_text(ep, k, rows, order, version='v1'):
    """Reply order depends only on (ep, order), so every scorer and prompt version sees the same orders."""
    js = list(range(N_SAMPLES))
    random.Random(f'013-score-{ep}-{order}').shuffle(js)
    labels = {f'R{n + 1}': j for n, j in enumerate(js)}
    head = (ROOT / 'prompts' / f'score-{version}.md').read_text().replace('{K}', str(k)).replace('{N}', str(N_SAMPLES))
    return head + '\n\n' + '\n\n'.join(reply_md(rows[j], lab) for lab, j in labels.items()) + '\n', labels


def completions_sha(rows):
    return hashlib.sha1(json.dumps([r['completion_token_ids'] for r in rows]).encode()).hexdigest()


def score(rid, workers=8, orders=2, board_rid=None, version='v1'):
    """board_rid: the board run for this scoring pass (state/progress/result under runs/<board_rid>/)."""
    _, loc = localized()
    schema = ROOT / 'prompts' / f'score-{version}.schema.json'
    sdir = score_dir(rid, version)
    total = len(loc) * orders
    if board_rid:
        put(run_path(board_rid) / 'state.json', {'state': 'running', 'stage': 'score', 'updated_at': now()})

    def report():
        if board_rid:
            n = len(list(sdir.glob('ep*/o*.json')))
            put(run_path(board_rid) / 'progress.json', {'done': n, 'total': total, 'stage': 'score', 'updated_at': now()})
            return n
    jobs = []
    for e, l in loc:
        rows = sample_rows(rid, e['ep'])
        if rows is None or any('error' in r for r in rows):
            print('SKIP', e['ep'], 'samples missing or failed', flush=True)
            continue
        for o in range(orders):
            if not (sdir / e['ep'] / f'o{o}.json').exists():
                jobs.append((e['ep'], l, rows, o))
    print('TODO', len(jobs), flush=True)

    def one(job):
        ep, l, rows, o = job
        d = sdir / ep / 'calls'
        d.mkdir(parents=True, exist_ok=True)
        text, labels = score_text(ep, l['output']['key_turn'], rows, o, version)
        attempt = len(list(d.glob(f'o{o}-attempt-*.log'))) + 1
        with tempfile.TemporaryDirectory(prefix='kt-astra-') as cwd:
            try:
                obj, sid, wall, code = codex(['fork', l['session_id']], text, schema, d / f'o{o}-attempt-{attempt}.out.json',
                                             d / f'o{o}-attempt-{attempt}.log', cwd)
            except subprocess.TimeoutExpired:
                obj, sid, wall, code = None, None, 7200, 'timeout'
        rec = {'at': now(), 'ep': ep, 'order': o, 'resample_run': rid, 'completions_sha1': completions_sha(rows),
               'labels': labels, 'model': ASTRA, 'prompt': f'prompts/score-{version}.md',
               'forked_from': l['session_id'], 'session_id': sid, 'wall_s': wall, 'exit': code, 'attempt': attempt}
        ids = [r['id'] for r in obj['replies']] if obj else []
        if obj is None or sorted(ids) != sorted(labels) or sorted(obj['ranking']) != sorted(labels):
            put(d / f'o{o}-attempt-{attempt}.failed.json', {**rec, 'output': obj})
            print('FAIL', ep, o, code, wall, flush=True)
            return
        put(sdir / ep / f'o{o}.json', {**rec, 'output': obj})
        print('DONE', ep, o, wall, flush=True)
        report()

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))
    if board_rid:
        n = report()
        walls = sorted(get(f)['wall_s'] for f in sdir.glob('ep*/o*.json'))
        failed = len(list(sdir.glob('ep*/calls/*.failed.json')))
        put(run_path(board_rid) / 'result.json', {'metrics': {'calls_done': n, 'calls_planned': total,
                                                              'failed_attempts': failed,
                                                              'median_wall_s': walls[len(walls) // 2] if walls else None}})
        put(run_path(board_rid) / 'state.json', {'state': 'succeeded' if n == total else 'failed',
                                                 'stage': 'complete' if n == total else 'score', 'updated_at': now()})


def rewards(rid, orders=2, version='v1', scorer='astra'):
    """reward_j = (sum over orders of integer p_pass_j) / (100 * orders); written to keyturn/rewards-<rid>.json. Each
    score file must belong to this resample run and to exactly these completions."""
    _, loc = localized()
    out, missing = [], []
    for e, l in loc:
        fs = [score_dir(rid, version, scorer) / e['ep'] / f'o{o}.json' for o in range(orders)]
        if not all(f.exists() for f in fs):
            missing.append(e['ep'])
            continue
        per = [[None] * N_SAMPLES for _ in fs]
        sha = completions_sha(sample_rows(rid, e['ep']))
        for o, f in enumerate(fs):
            r = get(f)
            assert r['resample_run'] == rid and r['completions_sha1'] == sha, (e['ep'], o)
            for x in r['output']['replies']:
                per[o][r['labels'][x['id']]] = int(x['p_pass'])
        reward = [sum(p[j] for p in per) / (100 * len(per)) for j in range(N_SAMPLES)]
        out.append({'ep': e['ep'], 'key_turn': l['output']['key_turn'], 'usable': l['output']['usable'],
                    'confidence': l['output']['confidence'], 'per_order': per, 'reward': reward})
    summary = reward_summary(out)
    put(rewards_path(rid, version, scorer), {'at': now(), 'resample_run': rid, 'scorer': scorer, 'prompt_version': version,
                                              'rule': 'mean over 2 orders of p_pass/100',
                              'missing': missing, 'summary': summary, 'episodes': out})
    print('REWARDS', len(out), 'missing', len(missing), json.dumps(summary))
    return summary


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx, sy = sum((a - mx) ** 2 for a in rx) ** 0.5, sum((b - my) ** 2 for b in ry) ** 0.5
    return sxy / (sx * sy) if sx and sy else None


def reward_summary(out):
    """Order consistency of the two scoring passes (per-episode Spearman of p_pass) and the reward spread."""
    rho = [spearman(*e['per_order']) for e in out if len(e['per_order']) == 2]
    rho_ok = sorted(r for r in rho if r is not None)
    spread = sorted(max(e['reward']) - min(e['reward']) for e in out)
    med = lambda v: v[len(v) // 2] if v else None
    return {'episodes': len(out), 'flat_groups': sum(1 for s in spread if s == 0),
            'median_reward_spread': med(spread), 'median_order_spearman': med(rho_ok),
            'mean_order_spearman': round(sum(rho_ok) / len(rho_ok), 4) if rho_ok else None,
            'order_spearman_undefined': len(rho) - len(rho_ok),
            'mean_reward': round(sum(sum(e['reward']) for e in out) / (8 * len(out)), 4) if out else None}


# ---------------------------------------------------------------- training data
def view_messages(ep, k, rows, reward):
    """Display-only copy for the board's sample viewer (train_kt.py reads only the token ids): the logged messages
    before turn K, then the 8 resampled replies with their rewards."""
    msgs, turns = turns_of(ep)
    out = [{'role': m['role'], 'content': m.get('content') or '', 'tool_calls': m.get('tool_calls') or []}
           for m in msgs[:turns[k - 1]['message_index']]]
    for j, r in enumerate(rows):
        m = r['message']
        out.append({'role': 'assistant', 'tool_calls': m.get('tool_calls') or [],
                    'content': f'[turn {k} sample {j} · reward {reward[j]:.3f} · finish {r["finish_reason"]}]\n\n'
                               + (m.get('content') or '')})
    return out


def build_groups(resample_rid, train_rid):
    """runs/<train_rid>/data/groups.jsonl from keyturn/rewards.json and the resampled replies (token ids, vLLM logprobs)."""
    rw = get(KT / f'rewards-{resample_rid}.json')
    assert rw['resample_run'] == resample_rid, rw['resample_run']
    episodes = {x['ep']: x for x in get(KT / 'episodes.json')['episodes']}
    out, skipped = [], []
    for e in rw['episodes']:
        rows = sample_rows(resample_rid, e['ep'])
        prompts = {json.dumps(r['prompt_token_ids']) for r in rows}
        if len(prompts) != 1 or not all(r['prompt_matches_log'] for r in rows):
            skipped.append({'ep': e['ep'], 'why': 'prompt ids differ between samples or from the log'})
            continue
        if any(r['n_logprobs'] != r['n_completion'] or not r['n_completion'] for r in rows):
            skipped.append({'ep': e['ep'], 'why': 'logprob count != completion token count'})
            continue
        out.append({'ep': e['ep'], 'key_turn': e['key_turn'], 'prompt_ids': rows[0]['prompt_token_ids'],
                    'samples': [{'j': j, 'completion_ids': r['completion_token_ids'], 'behavior_logprobs': r['logprobs'],
                                 'reward': e['reward'][j], 'finish_reason': r['finish_reason']}
                                for j, r in enumerate(rows)],
                    'messages': view_messages(episodes[e['ep']], e['key_turn'], rows, e['reward'])})
    d = run_path(train_rid) / 'data'
    d.mkdir(parents=True, exist_ok=True)
    (d / 'groups.jsonl').write_text(''.join(json.dumps(g) + '\n' for g in out))
    flat = sum(1 for g in out if len({s['reward'] for s in g['samples']}) == 1)
    put(d / 'groups-meta.json', {'at': now(), 'resample_run': resample_rid, 'groups': len(out), 'flat_reward_groups': flat,
                                 'skipped': skipped})
    print('GROUPS', len(out), 'flat', flat, 'skipped', len(skipped))


# ---------------------------------------------------------------- oracle: continue the top- and bottom-scored reply
AGENT_TIMEOUT, SETUP_TIMEOUT = 600, 360


def pick_top_bottom(rid, ep, reward):
    """Highest and lowest reward; ties broken by the mean rank over the scoring orders, then by sample index."""
    ranks = [0.0] * N_SAMPLES
    for o in range(2):
        r = get(KT / 'score' / rid / ep / f'o{o}.json')
        for pos, lab in enumerate(r['output']['ranking']):
            ranks[r['labels'][lab]] += pos
    js = range(N_SAMPLES)
    top = min(js, key=lambda j: (-reward[j], ranks[j], j))
    bottom = min(js, key=lambda j: (reward[j], -ranks[j], j))
    return top, bottom


def oracle_plan(resample_rid, oracle_rid, reps=4):
    rw = get(KT / f'rewards-{resample_rid}.json')
    eps = {e['ep']: e for e in get(KT / 'episodes.json')['episodes']}
    items, skipped, pairs = [], [], []
    for e in rw['episodes']:
        ep = eps[e['ep']]
        if max(e['reward']) == min(e['reward']):
            skipped.append({'ep': e['ep'], 'why': 'all 8 replies got the same reward'})
            continue
        top, bottom = pick_top_bottom(resample_rid, e['ep'], e['reward'])
        rows = sample_rows(resample_rid, e['ep'])
        msgs, turns = turns_of(ep)
        k = e['key_turn']
        t = turns[k - 1]
        timing = get(ROOT / ep['attempt_dir'] / 'agent' / 'timing.json')
        used = sum((x.get('llm_s') or 0) + (x.get('bash_s') or 0) for x in timing[:k - 1])
        bash_used = sum((x.get('bash_s') or 0) for x in timing[:k - 1])
        pairs.append({'ep': e['ep'], 'task': ep['task'], 'key_turn': k, 'top': top, 'bottom': bottom,
                      'reward_top': e['reward'][top], 'reward_bottom': e['reward'][bottom],
                      'prefix_seconds': round(used, 1)})
        n = int(e['ep'][2:])
        for arm, j in (('top', top), ('bottom', bottom)):
            spec = run_path(oracle_rid) / 'replay' / f'{e["ep"]}-{arm}.json'
            forced = {k2: v for k2, v in rows[j]['message'].items() if k2 in ('role', 'content', 'tool_calls',
                                                                                   'function_call', 'provider_specific_fields')}
            put(spec, {'ep': e['ep'], 'arm': arm, 'sample': j, 'messages': msgs[:t['message_index']], 'forced': forced})
            for r in range(reps):
                items.append({'id': f'{e["ep"]}-{arm}-r{r}', 'task': ep['task'], 'ep': e['ep'], 'arm': arm, 'sample': j,
                              'seed': 80_000_000 + n * 10_000 + (0 if arm == 'top' else 5_000) + r * 100,
                              'agent_kwargs': {'replay_path': str(spec).replace('/mnt/cvlab/scratch/', '/scratch/', 1)},
                              'agent': {'override_timeout_sec': max(60.0, AGENT_TIMEOUT - used),
                                        'override_setup_timeout_sec': SETUP_TIMEOUT + 2 * bash_used}})
    settings = {'served_model': 'kt-qwen35-4b', 'concurrency': 32,
                'note': 'continuation after the forced key-turn reply with the harness sampling (temperature 0.7, top_p '
                        '0.95); agent timeout = 600 s minus the logged prefix time (llm + bash), step budget = 64 minus '
                        'the prefix turns'}
    put(run_path(oracle_rid) / 'plan.json', {'created_at': now(), 'resample_run': resample_rid, 'reps': reps,
                                             'settings': settings, 'pairs': pairs, 'skipped': skipped, 'items': items})
    put(run_path(oracle_rid) / 'evaluation-plan.json',
        {'jobs': [{'id': i['id'], 'label': f"{i['ep']} {i['arm']} #{i['id'][-1]}", 'total_trials': 1} for i in items]})
    print('PLANNED', len(pairs), 'pairs', len(items), 'trials; skipped', len(skipped))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'select':
        select(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 100)
    elif cmd == 'render':
        render_all()
    elif cmd == 'localize':
        localize(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == 'resample-plan':
        resample_plan(sys.argv[2])
    elif cmd == 'score':
        score(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8,
              board_rid=sys.argv[4] if len(sys.argv) > 4 else None, version=sys.argv[5] if len(sys.argv) > 5 else 'v1')
    elif cmd == 'rewards':  # rewards <rid> [version] [scorer]
        rewards(sys.argv[2], version=sys.argv[3] if len(sys.argv) > 3 else 'v1',
                scorer=sys.argv[4] if len(sys.argv) > 4 else 'astra')
    elif cmd == 'groups':
        build_groups(sys.argv[2], sys.argv[3])
    elif cmd == 'oracle-plan':
        oracle_plan(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
