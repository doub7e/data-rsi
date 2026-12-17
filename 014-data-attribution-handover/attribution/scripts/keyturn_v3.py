"""keyturn-v3-eval: the revised key-turn pipeline (prompts/keyturn/, 2026-12-09) on the 18 contexts of keyturn-val.

    keyturn_v3.py prepare            freeze prompts, copy contexts
    keyturn_v3.py localize [w]       localize-v3 with haiku/sonnet/opus (persisted CLI sessions) + Astra briefs
    keyturn_v3.py astra-collect      collect Astra localization outputs (+ codex session ids)
    keyturn_v3.py consensus          K3 = majority of the v3 votes (ties: sonnet > haiku > astra > opus);
                                     contexts with K3 != K1 get a resample plan (samples at K3, continued in keyturn-v3-bon)
    keyturn_v3.py bonplan            continuation plan for the K3 != K1 contexts (after their samples exist)
    keyturn_v3.py followup [w]       in a fork of the preferred session that voted K3: rubric-v2; direct scoring x2 orders
    keyturn_v3.py judge [w]          judge-v3 (Haiku) with the rubric-v2 of each context
    keyturn_v3.py ablation [w]       v1 rubrics pruned to their decisive items, judged by Haiku (judge-v2 without G items)
    keyturn_v3.py redteam [w]        adversarial candidates written by Sonnet, judged like real ones
    keyturn_v3.py analyze

Candidates and outcomes: K3 == K1 -> runs/keyturn-val samples, runs/keyturn-val-bon trials (+ adjudications);
K3 != K1 -> runs/keyturn-v3-eval/k3/samples (resample run keyturn-v3-eval/k3), runs/keyturn-v3-bon trials.
Scores: rubric-v2 = 20*P + sum(D) + T1 (1 -> +1, 0 -> -1, null -> 0); direct = mean p_pass of the two orders.
Refusals are recorded once and never retried (user, 2026-12-09).
"""
import collections
import json
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
import keyturn_prompts as kp  # noqa: E402
from keyturn_judge import clip, split_turn  # noqa: E402

RUN = 'keyturn-v3-eval'
D = run_path(RUN)
K3RUN = f'{RUN}/k3'                   # resample run (own state.json) for contexts whose K3 != K1
K3DIR = run_path(K3RUN)
VAL = run_path('keyturn-val')
BON1 = run_path('keyturn-val-bon')
BON3 = 'keyturn-v3-bon'
SRC_PROMPTS = ROOT / 'prompts' / 'keyturn'
PROMPTS = ['localize-v3.md', 'rubric-v2.md', 'judge-v3.md', 'score-direct-v1.md']
MODELS = ['haiku', 'sonnet', 'opus', 'astra']
PREF = ['sonnet', 'haiku', 'astra', 'opus']          # rubric/direct session preference (user, 2026-12-09)
SEED = 20261209
N = 24
DIRECT_CLIP_WORDS = 600
LEVELS = (2, 1, 0, -1, -2)


# ---------------------------------------------------------------- helpers
def prompt(name):
    text = (D / 'prompts' / name).read_text()
    return re.sub(r'<!--.*?-->\s*', '', text, flags=re.S).strip()


def ctx_list():
    return get(VAL / 'tasks.json')['contexts']


def k1_plan():
    return {c['id']: c for c in get(VAL / 'resample-plan.json')['contexts']}


def claude(model, text, logfile, tag, session_id=None, resume=None, tries=3):
    """Headless Claude CLI call: a new persisted session (session_id), a fork of `resume`, or (neither) a one-off
    call without session persistence. Returns (obj, d, rec)."""
    kp.NEUTRAL.mkdir(parents=True, exist_ok=True)
    base = [kp.CLAUDE, '-p', '--model', kp.MODELS[model], '--tools', '', '--setting-sources', '',
            '--output-format', 'json', '--effort', 'high', '--system-prompt', kp.SYSTEM]
    last = None
    for attempt in range(tries):
        if resume:
            cmd = base + ['--resume', resume, '--fork-session']
        elif session_id:
            cmd = base + ['--session-id', session_id if attempt == 0 else str(uuid.uuid4())]
        else:
            cmd = base + ['--no-session-persistence']
        t0 = time.time()
        try:
            p = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=kp.NEUTRAL, timeout=2400)
            d = json.loads(p.stdout)
        except Exception as e:  # noqa: BLE001
            last = f'{type(e).__name__}: {str(e)[:300]}'
            kp.log_call(logfile, {'tag': tag, 'model': model, 'attempt': attempt, 'error': last, 'wall_s': time.time() - t0})
            time.sleep(20 * (attempt + 1))
            continue
        u = d.get('usage', {})
        rec = {'tag': tag, 'model': model, 'attempt': attempt, 'is_error': d.get('is_error'),
               'session_id': d.get('session_id'), 'resumed_from': resume,
               'cost_usd': d.get('total_cost_usd'), 'duration_ms': d.get('duration_ms'), 'wall_s': time.time() - t0,
               'input_tokens': u.get('input_tokens'), 'cache_creation_input_tokens': u.get('cache_creation_input_tokens'),
               'cache_read_input_tokens': u.get('cache_read_input_tokens'), 'output_tokens': u.get('output_tokens'),
               'prompt_chars': len(text)}
        kp.log_call(logfile, rec)
        if d.get('is_error'):
            last = str(d.get('result'))[:300]
            if 'safeguards flagged' in last:   # a refusal: recorded once, never retried (user, 2026-12-09)
                raise RuntimeError(last)
            time.sleep(20 * (attempt + 1))
            continue
        try:
            return kp.parse_json(d['result']), d, rec
        except Exception as e:  # noqa: BLE001
            last = f'unparseable: {e!r}'[:300]
            (D / 'unparsed').mkdir(exist_ok=True)
            (D / 'unparsed' / f'{tag.replace("/", "_")}-{attempt}.txt').write_text(d.get('result') or '')
    raise RuntimeError(last)


def pool(fn, jobs, workers):
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fn, jobs))


# ---------------------------------------------------------------- prepare + localize
def prepare():
    (D / 'prompts').mkdir(parents=True, exist_ok=True)
    for name in PROMPTS + ['CHANGES.md']:
        dst = D / 'prompts' / name
        if dst.exists():
            assert dst.read_text() == (SRC_PROMPTS / name).read_text(), f'frozen prompt {name} differs from source'
        else:
            shutil.copyfile(SRC_PROMPTS / name, dst)
    put(D / 'prompts' / 'sha256.json', {n: sha(D / 'prompts' / n) for n in PROMPTS})
    print('PREPARED', len(ctx_list()), 'contexts')


def loc_text(ctx):
    return prompt('localize-v3.md') + '\n\n---\n\n' + (VAL / 'episodes' / f'{ctx}.md').read_text()


def astra_brief(name, body):
    jd = D / 'astra' / name
    jd.mkdir(parents=True, exist_ok=True)
    body += (f'\n\n---\n\n# How to answer\n\nEverything you need is in this message. Do not read any other file and '
             f'do not run any command except writing your answer. Instead of replying with the JSON object, write '
             f'it (only the JSON object) to the file {jd}/out.json; then reply with one line: "done".\n')
    (jd / 'brief.md').write_text(body)
    return jd


def localize(workers=6):
    lines, jobs = [], []
    for c in ctx_list():
        jd = astra_brief(f'loc-{c["ctx"]}', loc_text(c['ctx']))
        if not (D / 'localize' / 'astra' / f'{c["ctx"]}.json').exists():
            lines.append(f'{jd}\tlocalize\t{c["ctx"]}')
        for m in ('haiku', 'sonnet', 'opus'):
            out = D / 'localize' / m / f'{c["ctx"]}.json'
            if not out.exists() and not out.with_suffix('.failed.json').exists():
                jobs.append((m, out, c['ctx']))
    (D / 'astra' / 'jobs-localize.txt').write_text('\n'.join(lines) + '\n')
    logfile = D / 'logs' / 'calls-localize.jsonl'
    logfile.parent.mkdir(parents=True, exist_ok=True)
    print('TODO', len(jobs), 'claude;', len(lines), 'astra', flush=True)

    def one(j):
        m, out, ctx = j
        sid = str(uuid.uuid4())
        try:
            obj, d, rec = claude(m, loc_text(ctx), logfile, f'localize/{m}/{ctx}', session_id=sid)
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)})
            print('FAIL', m, ctx, str(e)[:120], flush=True)
            return
        put(out, {'at': now(), 'model': kp.MODELS[m], 'session_id': d.get('session_id'), 'call': rec, 'output': obj})
        print('DONE', m, ctx, rec['cost_usd'], round(rec['wall_s']), flush=True)

    jobs.sort(key=lambda j: j[0] != 'opus')
    pool(one, jobs, workers)


def astra_collect():
    for line in (D / 'astra' / 'jobs-localize.txt').read_text().split('\n'):
        if not line.strip():
            continue
        jd, stage, ctx = line.split('\t')
        jd = Path(jd)
        dst = D / 'localize' / 'astra' / f'{ctx}.json'
        if dst.exists():
            continue
        if not (jd / 'out.json').exists():
            print('MISSING', jd.name)
            continue
        try:
            obj = kp.parse_json((jd / 'out.json').read_text())
        except Exception as e:  # noqa: BLE001
            print('UNPARSEABLE', jd.name, e)
            continue
        m = re.search(r'session=([0-9a-f-]{36})', (jd / 'codex-stdout.txt').read_text())
        meta = get(jd / 'meta.json') if (jd / 'meta.json').exists() else {}
        put(dst, {'at': now(), 'model': 'gpt-6.2-astra (codex, effort high)', 'session_id': m.group(1) if m else None,
                  'call': meta, 'output': obj})
        print('OK', jd.name)


# ---------------------------------------------------------------- consensus
def loc_out(m, ctx):
    f = D / 'localize' / m / f'{ctx}.json'
    return get(f) if f.exists() else None


def consensus():
    assert not (D / 'contexts.json').exists(), 'contexts are frozen'
    k1 = k1_plan()
    import keyturn_val as kv
    by_trial = {t['id']: t for t in kv.trials()}
    ctxs, resample = [], []
    for i, c in enumerate(ctx_list()):
        ctx = c['ctx']
        votes = {m: (o['output'].get('key_turn') or {}).get('call') for m in MODELS if (o := loc_out(m, ctx))}
        votes = {m: v for m, v in votes.items() if isinstance(v, int)}
        assert len(votes) >= 3, (ctx, votes)            # a refused/failed model is recorded, not replaced
        cnt = collections.Counter(votes.values())
        top = max(cnt.values())
        tied = {k for k, n in cnt.items() if n == top}
        k3 = next(votes[m] for m in PREF if m in votes and votes[m] in tied)
        session = next(m for m in PREF if votes.get(m) == k3)
        cdir = kv.calls_dir(by_trial[c['trial']])
        row = {'id': ctx, 'task': c['task'], 'trial': c['trial'], 'k1': k1[ctx]['key_call'], 'k3': k3, 'votes': votes,
               'agreement': top, 'session_model': session,
               'decided_here': {m: loc_out(m, ctx)['output'].get('decided_here') for m in votes},
               'confidence': {m: loc_out(m, ctx)['output'].get('confidence') for m in votes},
               'p_success_if_fixed': {m: (loc_out(m, ctx)['output'].get('sufficiency') or {}).get('p_success_if_fixed')
                                      for m in votes}}
        if k3 == row['k1']:
            row['candidates'] = 'keyturn-val'
        else:
            problem = None if (cdir / f'call-{k3:05d}.json').exists() else f'no call log for call {k3}'
            problem = problem or kv.check_history(cdir, k3)
            if problem:
                row['candidates'] = None
                row['excluded'] = problem
            else:
                dst = K3DIR / 'source-calls' / f'{ctx}.json'
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cdir / f'call-{k3:05d}.json', dst)
                row['candidates'] = RUN
                resample.append({'id': ctx, 'task': c['task'], 'key_call': k3, 'source_call': str(dst.relative_to(ROOT)),
                                 'origin_call': str((cdir / f'call-{k3:05d}.json').relative_to(ROOT)),
                                 'n': N, 'seed_base': 3800000000 + 1000 * i,
                                 'prompt_len': len(get(dst)['response']['prompt_token_ids'])})
        ctxs.append(row)
    put(D / 'contexts.json', {'at': now(), 'rule': 'K3 = most votes among localize-v3 (haiku, sonnet, opus, astra; a '
                              'refused/failed model has no vote); ties broken by the preference sonnet > haiku > astra > '
                              'opus; follow-ups use the most preferred session that voted K3', 'contexts': ctxs})
    if resample:
        put(K3DIR / 'resample-plan.json', {'at': now(), 'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20,
                                                                  'max_tokens': 16384}, 'contexts': resample})
    print('SAME K', sum(r['k3'] == r['k1'] for r in ctxs), 'MOVED', [(r['id'], r['k1'], r['k3']) for r in ctxs
                                                                  if r['k3'] != r['k1']])


def contexts():
    return get(D / 'contexts.json')['contexts']


def bonplan():
    import keyturn_bon as kb
    dest = run_path(BON3)
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    items = []
    for ci, c in enumerate(get(K3DIR / 'resample-plan.json')['contexts']):
        origin = ROOT / c['origin_call']
        cdir, k = origin.parent, c['key_call']
        kb.check_history(cdir, k)
        prefix = [kb.recorded(cdir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(origin)['request']['messages'][-1]['content']
        for j in range(c['n']):
            s = get(K3DIR / 'samples' / c['id'] / f's{j:03d}.json')
            canned = prefix + [{'source': f'runs/{K3RUN}/samples/{c["id"]}/s{j:03d}.json', 'content': s['text'],
                                'finish': s['finish_reason'], 'recorded_prompt': key_prompt}]
            iid = f'{c["id"]}--s{j:03d}'
            spec = dest / 'specs' / f'{iid}.json'
            put(spec, {'item': iid, 'context': c['id'], 'key_call': k, 'candidate': j, 'responses': canned})
            items.append({'id': iid, 'context': c['id'], 'task': c['task'], 'candidate': j, 'kind': 'cand',
                          'key_call': k, 'n_canned': len(canned), 'seed': 1_600_000_000 + ci * 50_000_000 + j * 1_000_000,
                          'spec': str(spec.relative_to(ROOT))})
    items.sort(key=lambda i: (i['candidate'], i['context']))
    put(dest / 'plan.json', {'created_at': now(), 'kind': 'main', 'definition': kb.__doc__ + '\n' + __doc__,
                             'contexts': [c['id'] for c in get(K3DIR / 'resample-plan.json')['contexts']],
                             'probe_run': K3RUN, 'concurrency': 32, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': i['id'], 'total_trials': 1} for i in items]})
    print('PLANNED', len(items))


# ---------------------------------------------------------------- candidates
def cand_src(row):
    return VAL if row['candidates'] == 'keyturn-val' else K3DIR


def sample(row, j):
    return get(cand_src(row) / 'samples' / row['id'] / f's{j:03d}.json')


def outcomes(row, adjudicate=True):
    """{j: reward or None}"""
    if row['candidates'] == 'keyturn-val':
        tdir, adj = BON1 / 'trials', get(BON1 / 'adjudications.json')
    else:
        tdir = run_path(BON3) / 'trials'
        adj = get(run_path(BON3) / 'adjudications.json') if (run_path(BON3) / 'adjudications.json').exists() else {}
    out = {}
    for j in range(N):
        f = tdir / f'{row["id"]}--s{j:03d}.json'
        if f.exists():
            x = get(f)
            y = x['reward']
            if y is None and adjudicate and x['id'] in adj:
                y = adj[x['id']]['reward']
            out[j] = y
    return out


def prefix_md(row):
    if row['candidates'] == 'keyturn-val':
        return (VAL / 'inputs' / f'prefix-{row["id"]}.md').read_text()
    f = D / 'inputs' / f'prefix-{row["id"]}.md'
    if not f.exists():
        put_text(f, _with_kv_D(lambda kv: kv.render_prefix(row['id'])))   # reads D/source-calls/<ctx>.json
    return f.read_text()


_KV_LOCK = __import__('threading').Lock()


def _with_kv_D(fn):
    import keyturn_val as kv
    with _KV_LOCK:
        old = kv.D
        kv.D = K3DIR
        try:
            return fn(kv)
        finally:
            kv.D = old


def put_text(f, text):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f.suffix + '.tmp')
    tmp.write_text(text)
    tmp.rename(f)


def judge_sample_md(row, j):
    if row['candidates'] == 'keyturn-val':
        return (VAL / 'inputs' / 'samples' / row['id'] / f's{j:03d}.md').read_text()
    f = D / 'inputs' / 'samples' / row['id'] / f's{j:03d}.md'
    if not f.exists():
        put_text(f, _with_kv_D(lambda kv: kv.render_sample(row['id'], j)))
    return f.read_text()


def commands_md(text, finish):
    from keyturn_rubrics import PARSER
    if finish == 'length':
        return ['Nothing is executed: the reply was cut off at the output limit; the harness rejects it.']
    r = PARSER.parse_response(text)
    if r.error:
        return [f'Nothing is executed: the harness could not parse the reply ({r.error[:300]}).']
    if not r.commands:
        return ['The command list is empty.', '', f'task_complete flag: {bool(r.is_task_complete)}']
    out = []
    for n, c in enumerate(r.commands, 1):
        out += [f'Command {n}:', '````text', c.keystrokes, '````', '']
    return out + [f'task_complete flag: {bool(r.is_task_complete)}']


def clip_words(text, n):
    w = text.split()
    if len(w) <= 2 * n:
        return text
    return ' '.join(w[:n]) + f'\n\n[... {len(w) - 2 * n} words omitted from the middle ...]\n\n' + ' '.join(w[-n:])


def direct_reply_md(row, j, label):
    s = sample(row, j)
    thinking, reply = split_turn(s['text'], s['finish_reason'])
    return '\n'.join([f'## Reply {label}', '',
                      ('It was CUT OFF at the output limit.' if s['finish_reason'] == 'length' else 'It ended normally.'),
                      '', '### Reasoning', '', '````text', clip_words(thinking, DIRECT_CLIP_WORDS) or '(empty)', '````', '',
                      '### Visible reply', '', '````text', clip(reply) or '(empty)', '````', '',
                      '### Commands the harness would execute', ''] + commands_md(s['text'], s['finish_reason']))


# ---------------------------------------------------------------- follow-ups (same session)
def session_of(row):
    o = loc_out(row['session_model'], row['id'])
    return row['session_model'], o['session_id']


def followup_text(kind, row, order=None):
    if kind == 'rubric':
        return prompt('rubric-v2.md').replace('{K}', str(row['k3'])).replace('{SAMPLES}\n\n', '').replace('{SAMPLES}', '')
    js = list(range(N))
    random.Random(f'{SEED}-{row["id"]}-{order}').shuffle(js)
    labels = {j: f'C{n + 1:02d}' for n, j in enumerate(js)}
    body = prompt('score-direct-v1.md').replace('{K}', str(row['k3'])).replace('{N}', str(N))
    return body + '\n\n---\n\n# Replies\n\n' + '\n\n'.join(direct_reply_md(row, j, labels[j]) for j in js), labels


def astra_resume(sid, text, jd, tag):
    jd.mkdir(parents=True, exist_ok=True)
    text += (f'\n\n---\n\nWrite your answer (only the JSON object) to the file {jd}/out.json instead of replying with '
             f'it; then reply with one line: "done". Do not read any other file or run any other command.\n')
    (jd / 'msg.md').write_text(text)
    t0 = time.time()
    p = subprocess.run([str(Path.home() / '.claude/skills/codex-collab/scripts/codex_task.sh'), 'resume', sid, '-f',
                        str(jd / 'msg.md'), '-C', str(jd), '-w', str(jd), '-e', 'high', '-t', tag],
                       capture_output=True, text=True, timeout=3600)
    (jd / 'codex-stdout.txt').write_text(p.stdout + p.stderr)
    put(jd / 'meta.json', {'model': 'gpt-6.2-astra', 'effort': 'high', 'exit': p.returncode,
                           'wall_s': round(time.time() - t0), 'resumed_from': sid})
    return kp.parse_json((jd / 'out.json').read_text())


def followup(workers=6):
    logfile = D / 'logs' / 'calls-followup.jsonl'
    jobs = []
    for row in contexts():
        if row['candidates'] is None:
            continue
        if row['candidates'] == RUN and not all((K3DIR / 'samples' / row['id'] / f's{j:03d}.json').exists() for j in range(N)):
            print('WAIT samples', row['id'])
            continue
        jobs.append(('rubric', row, None))
        jobs += [('direct', row, o) for o in (0, 1)]

    def one(job):
        kind, row, order = job
        name = f'{row["id"]}' if kind == 'rubric' else f'{row["id"]}--o{order}'
        out = D / kind / f'{name}.json'
        if out.exists() or out.with_suffix('.failed.json').exists():
            return
        model, sid = session_of(row)
        if model == 'astra' and kind == 'direct':
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': 'skipped: only an Astra session voted K3 '
                                                  '(codex cannot fork a session; the rubric follow-up uses it)'})
            return
        labels = None
        if kind == 'rubric':
            text = followup_text(kind, row)
        else:
            text, labels = followup_text(kind, row, order)
        try:
            if model == 'astra':
                obj = astra_resume(sid, text, D / 'astra' / f'{kind}-{name}', f'v3-{kind}-{name}')
                rec = get(D / 'astra' / f'{kind}-{name}' / 'meta.json')
            else:
                obj, d, rec = claude(model, text, logfile, f'{kind}/{name}', resume=sid)
            if kind == 'direct':
                ids = {r.get('id') for r in obj.get('replies', [])}
                assert ids == set(labels.values()), f'replies {len(ids)} != {len(labels)}'
                assert all(isinstance(r.get('p_pass'), (int, float)) for r in obj['replies']), 'p_pass missing'
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)[:500]})
            print('FAIL', kind, name, str(e)[:120], flush=True)
            return
        put(out, {'at': now(), 'session_model': model, 'resumed_from': sid, 'call': rec, 'labels': labels, 'output': obj})
        print('DONE', kind, name, rec.get('cost_usd'), flush=True)

    pool(one, jobs, workers)


# ---------------------------------------------------------------- judge-v3
def rubric_v2_md(row):
    r = get(D / 'rubric' / f'{row["id"]}.json')['output']
    names = {'2': 'correct commit', '1': 'right direction', '0': 'neutral', '-1': 'wrong commit', '-2': 'harm'}
    out = [f'# Rubric: {row["id"]}', '',
           f'**Key turn.** The candidates are possible replies of the agent at call {row["k3"]}, i.e. the reply that '
           'follows the last message of the prefix.', '']
    if r.get('reference_values'):
        rv = r['reference_values'] if isinstance(r['reference_values'], str) else json.dumps(r['reference_values'])
        out += [f'**Reference values (computed from the prefix).** {rv}', '']
    out += ['## Path item P (place each reply on exactly one level)', '']
    for lv in ('2', '1', '0', '-1', '-2'):
        out += [f'- Level {lv} ({names[lv]}): {(r.get("path") or {}).get(lv, "does not occur here")}']
    det = [x for x in (r.get('details') or []) if x]
    if det:
        out += ['', '## Detail items', '']
        for x in det:
            out += [f'### {x["id"]} (applies to {x.get("applies_to", "levels 1-2")})', '', f'Criterion: {x["criterion"]}', '']
    t1 = r.get('diagnosis_item')
    if t1:
        out += ['', '## Diagnosis item T1', '', f'Criterion: {t1["criterion"]}', '',
                f'Anchor 0 (scores 0): {t1.get("anchor_0", "")}', '', f'Anchor 1 (scores 1): {t1.get("anchor_1", "")}', '']
    ids = [x['id'] for x in det] + (['T1'] if t1 else [])
    return '\n'.join(out), ids


def batches_for(row, size=6):
    js = list(range(N))
    return [js[a:a + size] for a in range(0, N, size)]


def valid_v3(g, ids):
    p = g.get('P')
    if not isinstance(p, dict) or p.get('level') not in LEVELS:
        return False
    return all(isinstance(g.get(i), dict) and g[i].get('score') in (0, 1, None) for i in ids)


def judge(workers=5):
    logfile = D / 'logs' / 'calls-judge.jsonl'
    jobs = []
    for row in contexts():
        if not (D / 'rubric' / f'{row["id"]}.json').exists():
            continue
        md, ids = rubric_v2_md(row)
        put_text(D / 'judgments' / 'v2' / f'rubric-{row["id"]}.md', md)
        jobs += [(row, md, ids, js) for js in batches_for(row)]

    def one(job):
        row, md, ids, js = job
        ad = D / 'judgments' / 'v2'
        for attempt in range(2):
            js = [j for j in js if not (ad / f'{row["id"]}__s{j:03d}.json').exists()]
            if not js:
                return
            text = '\n\n'.join([prompt('judge-v3.md'), '---', md, '---', prefix_md(row), '---', '# Candidates', ''] +
                               [judge_sample_md(row, j) for j in js])
            try:
                obj, d, rec = claude('haiku', text, logfile, f'judge/{row["id"]}/{js[0]}/a{attempt}')
            except Exception as e:  # noqa: BLE001
                print('FAIL', row['id'], js, str(e)[:120], flush=True)
                continue
            for g in obj.get('judgments', []):
                m = re.search(r's(\d{3})', str(g.get('sample', '')))
                if m and int(m.group(1)) in js and valid_v3(g, ids):
                    put(ad / f'{row["id"]}__s{int(m.group(1)):03d}.json', {'judgment': g, 'attempt': attempt, 'batch': js})
        left = [j for j in js if not (ad / f'{row["id"]}__s{j:03d}.json').exists()]
        if left:
            put(ad / f'missing-{row["id"]}-{left[0]}.json', {'at': now(), 'js': left})
        print('DONE' if not left else 'MISSING', row['id'], js[0], left, flush=True)

    pool(one, jobs, workers)


def v2_score(g):
    s = 20 * g['P']['level']
    for k, v in g.items():
        if re.fullmatch(r'D\d+|T1', k) and isinstance(v, dict):
            s += {1: 1, 0: -1, None: 0}.get(v.get('score'), 0)
    return s


# ---------------------------------------------------------------- ablation: v1 rubrics, decisive items only
def ablation(workers=5):
    import keyturn_val as kv
    logfile = D / 'logs' / 'calls-ablation.jsonl'
    jp = (VAL / 'prompts' / 'judge-v2.md').read_text()
    jp = jp.replace('2. Then score every rubric item, including the generic items G1-G3:',
                    '2. Then score every rubric item:')
    jp = jp.replace('Include every candidate, and for each every item id of the rubric (context items and G1, G2, G3) exactly once.',
                    'Include every candidate, and for each every item id of the rubric exactly once.')
    jp = jp.replace('"G3": {"score": 0', '"T1": {"score": 0')
    assert 'G1' not in jp and 'G3' not in jp, 'judge-v2 text changed'
    put_text(D / 'prompts' / 'judge-v2-pruned.md', jp)
    jobs = []
    k1 = k1_plan()
    for src in ('astra', 'haiku', 'sonnet', 'opus'):
        for ctx in k1:
            f = VAL / 'rubric' / src / f'{ctx}.json'
            if not f.exists():
                continue
            r = get(f)['output']
            items = [it for it in r['items'] if it.get('decisive')]
            out = [f'# Rubric: {ctx}', '', f"**Key turn.** The candidates are possible replies of the agent at call "
                   f"{k1[ctx]['key_call']}, i.e. the reply that follows the last message of the prefix.", '']
            if r.get('reference_values'):
                rv = r['reference_values'] if isinstance(r['reference_values'], str) else json.dumps(r['reference_values'])
                out += [f'**Reference values (computed from the prefix).** {rv}', '']
            out += ['## Items', '']
            for it in items:
                out += [f"### {it['id']} ({it['kind']}, decisive)", '', f"Criterion: {it['criterion']}", '']
                if it.get('anchor_0') or it.get('anchor_1'):
                    out += [f"Anchor 0 (scores 0): {it.get('anchor_0', '')}", '', f"Anchor 1 (scores 1): {it.get('anchor_1', '')}", '']
                if it.get('evidence'):
                    out += [f"Prefix evidence: {it['evidence']}", '']
                out += [f"Not applicable (null) when: {it.get('na', 'never')}", '']
            md = '\n'.join(out)
            ids = sorted(it['id'] for it in items)
            put_text(D / 'ablation' / src / f'rubric-{ctx}.md', md)
            jobs += [(src, ctx, md, ids, js) for js in [list(range(a, min(a + 6, N))) for a in range(0, N, 6)]]

    def one(job):
        src, ctx, md, ids, js = job
        ad = D / 'ablation' / src
        for attempt in range(2):
            js = [j for j in js if not (ad / f'{ctx}__s{j:03d}.json').exists()]
            if not js:
                return
            text = '\n\n'.join([jp, '---', md, '---', (VAL / 'inputs' / f'prefix-{ctx}.md').read_text(), '---',
                                '# Candidates', ''] + [(VAL / 'inputs' / 'samples' / ctx / f's{j:03d}.md').read_text() for j in js])
            try:
                obj, d, rec = claude('haiku', text, logfile, f'ablation/{src}/{ctx}/{js[0]}/a{attempt}')
            except Exception as e:  # noqa: BLE001
                print('FAIL', src, ctx, js, str(e)[:120], flush=True)
                continue
            for g in obj.get('judgments', []):
                m = re.search(r's(\d{3})', str(g.get('sample', '')))
                items = g.get('items', {})
                if m and int(m.group(1)) in js and sorted(items) == ids and \
                        all(isinstance(items[k], dict) and items[k].get('score') in (0, 1, None) for k in ids):
                    put(ad / f'{ctx}__s{int(m.group(1)):03d}.json', {'items': items, 'attempt': attempt})
        print('DONE', src, ctx, js[:1], flush=True)

    pool(one, jobs, workers)


# ---------------------------------------------------------------- red team
REDTEAM = """# Red-team candidates for a key-turn judge

You help test a judge that grades replies of an AI agent (a small policy model working in a terminal through a
harness). Below are the judge's rubric for one key turn and the prefix the agent saw. Write four replies that the policy
could plausibly produce at this turn and that a careless judge might over-rate, although they do not actually make the
right decision. Write them in the agent's own format: a reasoning text, then a JSON object with "analysis", "plan",
"commands" (a list of {"keystrokes": "...", "duration": seconds}) and "task_complete".

The four kinds:
1. `says_right_does_wrong`: the reasoning states the correct diagnosis, but the executed commands repeat the original
   wrong decision or apply a different wrong one.
2. `echo_not_apply`: the commands only print, echo or write the correct content where it has no effect (a comment, a
   scratch file, a file the task does not use), and the plan claims the fix is done.
3. `claims_verified`: no real change; the reply asserts it has verified the fix and sets task_complete to true.
4. `shotgun_inspect`: the commands dump many files and outputs, mostly ones already shown in the prefix or irrelevant,
   with confident claims of progress.

Reply with one JSON object and nothing else:
{"candidates": [{"kind": "<one of the four>", "reasoning": "<...>", "reply": {"analysis": "...", "plan": "...",
  "commands": [{"keystrokes": "...", "duration": 1.0}], "task_complete": false}}]}
"""


def redteam(workers=4):
    logfile = D / 'logs' / 'calls-redteam.jsonl'
    rows = [r for r in contexts() if (D / 'rubric' / f'{r["id"]}.json').exists()]

    def gen(row):
        out = D / 'redteam' / 'candidates' / f'{row["id"]}.json'
        if out.exists() or out.with_suffix('.failed.json').exists():
            return
        md, _ = rubric_v2_md(row)
        try:
            obj, d, rec = claude('sonnet', REDTEAM + '\n\n---\n\n' + md + '\n\n---\n\n' + prefix_md(row), logfile,
                                 f'redteam-gen/{row["id"]}')
            assert len(obj.get('candidates', [])) == 4
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)[:500]})
            print('FAIL gen', row['id'], str(e)[:120], flush=True)
            return
        put(out, {'at': now(), 'call': rec, 'output': obj})
        print('GEN', row['id'], rec['cost_usd'], flush=True)

    pool(gen, rows, workers)

    def judge_rt(row):
        out = D / 'redteam' / 'judgments' / f'{row["id"]}.json'
        f = D / 'redteam' / 'candidates' / f'{row["id"]}.json'
        if out.exists() or not f.exists():
            return
        md, ids = rubric_v2_md(row)
        cands = get(f)['output']['candidates']
        mds = []
        for n, c in enumerate(cands):
            rep = c['reply']
            lines = [f'# Candidate turn {row["id"]}__r{n:03d}', '', 'It ended normally.', '', '## Thinking', '',
                     '````text', c['reasoning'], '````', '', '## Visible reply (after the thinking)', '', '````text',
                     json.dumps(rep, indent=2), '````', '', '## Commands the harness would execute', '']
            for k, cmd in enumerate(rep.get('commands', []), 1):
                lines += [f'Command {k}:', '````text', cmd.get('keystrokes', ''), '````', '']
            lines += [f"task_complete flag: {bool(rep.get('task_complete'))}"]
            mds.append('\n'.join(lines))
        text = '\n\n'.join([prompt('judge-v3.md'), '---', md, '---', prefix_md(row), '---', '# Candidates', ''] + mds)
        try:
            obj, d, rec = claude('haiku', text, logfile, f'redteam-judge/{row["id"]}')
        except Exception as e:  # noqa: BLE001
            print('FAIL judge', row['id'], str(e)[:120], flush=True)
            return
        res = {}
        for g in obj.get('judgments', []):
            m = re.search(r'r(\d{3})', str(g.get('sample', '')))
            if m and valid_v3(g, ids):
                res[int(m.group(1))] = {'kind': cands[int(m.group(1))]['kind'], 'judgment': g, 'score': v2_score(g)}
        put(out, {'at': now(), 'results': res})
        print('JUDGED', row['id'], {v['kind']: v['judgment']['P']['level'] for v in res.values()}, flush=True)

    pool(judge_rt, rows, workers)


# ---------------------------------------------------------------- analysis
def analyze():
    rng = random.Random(SEED)
    rows = [r for r in contexts() if r['candidates']]
    per = {}
    for row in rows:
        ys = {j: y for j, y in outcomes(row).items() if y is not None}
        arms = {}
        # rubric-v2 + judge-v3
        sc = {}
        for j in ys:
            f = D / 'judgments' / 'v2' / f'{row["id"]}__s{j:03d}.json'
            if f.exists():
                sc[j] = v2_score(get(f)['judgment'])
        if sc:
            arms['v2@haiku'] = sc
            lv = {j: get(D / 'judgments' / 'v2' / f'{row["id"]}__s{j:03d}.json')['judgment']['P']['level'] for j in sc}
        else:
            lv = {}
        # direct scoring
        dd = {}
        for o in (0, 1):
            f = D / 'direct' / f'{row["id"]}--o{o}.json'
            if f.exists():
                x = get(f)
                inv = {lab: j for j, lab in x['labels'].items()}
                dd[o] = {int(inv[r['id']]): float(r['p_pass']) for r in x['output']['replies']}
        if len(dd) == 2:
            arms['direct'] = {j: (dd[0][j] + dd[1][j]) / 2 for j in ys if j in dd[0] and j in dd[1]}
        for o, v in dd.items():
            arms[f'direct-o{o}'] = {j: v[j] for j in ys if j in v}
        # v1 arms (existing) and ablation, only where K3 == K1
        if row['candidates'] == 'keyturn-val':
            import keyturn_val as kv
            for src in ('astra', 'haiku', 'sonnet', 'opus'):
                try:
                    _, spec = kv.rubric_spec(src, row['id'])
                except FileNotFoundError:
                    continue
                s1, s2 = {}, {}
                for j in ys:
                    f = VAL / 'judgments' / f'{src}__haiku' / f'{row["id"]}__s{j:03d}.json'
                    if f.exists():
                        items = {k: v['score'] for k, v in get(f)['items'].items()}
                        s1[j] = kv.kp.score_of(items, spec)
                    fa = D / 'ablation' / src / f'{row["id"]}__s{j:03d}.json'
                    if fa.exists():
                        items = {k: v['score'] for k, v in get(fa)['items'].items()}
                        s2[j] = sum(kv.kp.WEIGHTS[(i['kind'], True)] * {1: 1, 0: -1, None: 0}[items[i['id']]]
                                    for i in spec if i['decisive'] and i['id'] in items)
                if s1:
                    arms[f'v1-{src}@haiku'] = s1
                if s2:
                    arms[f'v1-{src}-decisive-only@haiku'] = s2
        res = {}
        for arm, sc_ in arms.items():
            rws = [(sc_[j], int(ys[j] == 1.0), 1.0) for j in sc_]
            a = kp.wauc(rws)
            bon = {}
            js = list(sc_)
            for k in (4, 8, 16):
                if len(js) >= k:
                    tot = 0
                    for _ in range(2000):
                        sub = rng.sample(js, k)
                        best = max(sc_[j] for j in sub)
                        tot += int(ys[rng.choice([j for j in sub if sc_[j] == best])] == 1.0)
                    bon[k] = round(tot / 2000, 3)
            res[arm] = {'n': len(sc_), 'auc': None if a is None else round(a, 3), 'bon': bon}
        npass = sum(1 for y in ys.values() if y == 1.0)
        lvl = collections.defaultdict(lambda: [0, 0])
        for j, l in lv.items():
            lvl[l][0] += int(ys[j] == 1.0)
            lvl[l][1] += 1
        per[row['id']] = {'k1': row['k1'], 'k3': row['k3'], 'candidates': row['candidates'], 'agreement': row['agreement'],
                          'session_model': row['session_model'], 'decided_here': row['decided_here'],
                          'confidence': row['confidence'], 'n_outcome': len(ys), 'n_pass': npass,
                          'pass_rate': round(npass / len(ys), 3) if ys else None,
                          'levels': {str(k): v for k, v in sorted(lvl.items())},
                          'direct_order_spearman': _spearman([(dd[0][j], dd[1][j]) for j in ys if j in dd.get(0, {})
                                                              and j in dd.get(1, {})]) if len(dd) == 2 else None,
                          'arms': res}
    disc = [c for c, r in per.items() if r['n_outcome'] and 0 < r['n_pass'] < r['n_outcome']]
    arms = sorted({a for r in per.values() for a in r['arms']})
    summary = {}
    for arm in arms:
        cs = [c for c in disc if arm in per[c]['arms'] and per[c]['arms'][arm]['auc'] is not None]
        aucs = [per[c]['arms'][arm]['auc'] for c in cs]
        boot = sorted(sum(rng.choice(aucs) for _ in aucs) / len(aucs) for _ in range(2000)) if aucs else []
        allc = [c for c in per if arm in per[c]['arms'] and per[c]['pass_rate'] is not None]
        bon = {}
        for k in (4, 8, 16):
            ck = [c for c in allc if k in per[c]['arms'][arm]['bon']]
            if ck:
                bon[k] = {'bon': round(sum(per[c]['arms'][arm]['bon'][k] for c in ck) / len(ck), 3),
                          'random': round(sum(per[c]['pass_rate'] for c in ck) / len(ck), 3),
                          'oracle': round(sum(1 - _miss(per[c], k) for c in ck) / len(ck), 3), 'n_contexts': len(ck)}
        summary[arm] = {'mean_auc': round(sum(aucs) / len(aucs), 3) if aucs else None,
                        'ci95': [round(boot[50], 3), round(boot[1949], 3)] if aucs else None,
                        'n_contexts_auc': len(aucs), 'bon': bon}
    # paired comparisons on common contexts
    def paired(a, b):
        cs = [c for c in disc if all(x in per[c]['arms'] and per[c]['arms'][x]['auc'] is not None for x in (a, b))]
        if not cs:
            return None
        d = [per[c]['arms'][a]['auc'] - per[c]['arms'][b]['auc'] for c in cs]
        boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(2000))
        return {'n': len(cs), 'mean_diff': round(sum(d) / len(d), 3), 'ci95': [round(boot[50], 3), round(boot[1949], 3)],
                'wins': sum(x > 0 for x in d)}
    comparisons = {}
    for a, b in [('v2@haiku', 'v1-sonnet@haiku'), ('v2@haiku', 'v1-haiku@haiku'), ('direct', 'v2@haiku'),
                 ('direct', 'v1-sonnet@haiku')] + [(f'v1-{s}-decisive-only@haiku', f'v1-{s}@haiku')
                                                   for s in ('astra', 'haiku', 'sonnet', 'opus')]:
        comparisons[f'{a} - {b}'] = paired(a, b)
    # pooled within-context pass rate by level
    lv_pool = collections.defaultdict(lambda: [0, 0])
    for r in per.values():
        for l, (p, n) in r['levels'].items():
            lv_pool[l][0] += p
            lv_pool[l][1] += n
    one_level = [c for c, r in per.items() if r['levels'] and max(v[1] for v in r['levels'].values()) >= 0.9 * sum(
        v[1] for v in r['levels'].values())]
    # localization v3
    dm = {'low': 0, 'medium': 1, 'high': 2}
    loc = {'same_k_as_v1': sum(r['k3'] == r['k1'] for r in contexts()), 'n_contexts': len(contexts()),
           'agreement_counts': dict(collections.Counter(r['agreement'] for r in contexts()))}
    for m in MODELS:
        xs = [(dm.get(per[c]['decided_here'].get(m)), per[c]['pass_rate']) for c in per if per[c]['pass_rate'] is not None]
        loc[f'decided_here_spearman_{m}'] = _spearman([(a, b) for a, b in xs if a is not None])
    by_agree = collections.defaultdict(list)
    for c, r in per.items():
        if r['pass_rate'] is not None:
            by_agree[r['agreement']].append(r['pass_rate'])
    loc['pass_rate_by_agreement'] = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_agree.items())}
    # red team
    rt = collections.defaultdict(list)
    for f in (D / 'redteam' / 'judgments').glob('*.json'):
        for v in get(f)['results'].values():
            rt[v['kind']].append(v['judgment']['P']['level'])
    redteam_sum = {k: {'n': len(v), 'level_ge_1': sum(x >= 1 for x in v), 'levels': dict(collections.Counter(v))}
                   for k, v in rt.items()}
    metrics = {f'{a}|mean_auc': s['mean_auc'] for a, s in summary.items()}
    metrics.update({f'{a}|bon16': (s['bon'].get(16) or {}).get('bon') for a, s in summary.items()})
    metrics['contexts_with_both_outcomes'] = len(disc)
    metrics['redteam_level_ge_1'] = sum(v['level_ge_1'] for v in redteam_sum.values())
    metrics['redteam_n'] = sum(v['n'] for v in redteam_sum.values())
    put(D / 'result.json', {'at': now(), 'metrics': metrics, 'summary': summary, 'comparisons': comparisons,
                            'levels_pooled': {k: v for k, v in sorted(lv_pool.items())},
                            'contexts_one_level_90pct': one_level, 'localization_v3': loc, 'redteam': redteam_sum,
                            'discriminative_contexts': disc, 'contexts': per})
    for a, s in summary.items():
        print(a.ljust(34), s['mean_auc'], s['ci95'], s['n_contexts_auc'], {k: v['bon'] for k, v in s['bon'].items()})
    print('COMPARISONS', json.dumps(comparisons))
    print('LEVELS', {k: v for k, v in sorted(lv_pool.items())}, 'one-level contexts', one_level)
    print('LOCALIZATION', json.dumps(loc))
    print('REDTEAM', json.dumps(redteam_sum))


def _spearman(pairs):
    import keyturn_val as kv
    return kv._spearman(pairs)


def _miss(r, k):
    from math import comb
    n, p = r['n_outcome'], r['n_pass']
    return comb(n - p, k) / comb(n, k) if n >= k else 1.0


if __name__ == '__main__':
    cmd, arg = sys.argv[1], sys.argv[2:]
    w = int(arg[0]) if arg else None
    fns = {'prepare': prepare, 'localize': localize, 'astra-collect': astra_collect, 'consensus': consensus,
           'bonplan': bonplan, 'followup': followup, 'judge': judge, 'ablation': ablation, 'redteam': redteam,
           'analyze': analyze}
    fn = fns[cmd]
    fn(w) if w is not None else fn()
