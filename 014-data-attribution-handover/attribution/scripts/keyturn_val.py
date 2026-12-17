"""Validation set for the key-turn pipeline on 20 'sometimes solved' TB-dev tasks (runs/keyturn-val, runs/keyturn-val-bon).

No-environment pipeline under test: one failed trajectory per task -> agent localization (localize-v1, 4 models,
majority key call) -> resample the key call N times with the policy -> agent rubric (rubric-v1, 4 models) -> cheap
judge (judge-v2, Haiku).  Validation only: every candidate is continued once in the real environment
(keyturn_bon.run via keyturn_bon_worker) to get its outcome.  localize-v2 runs on the same episodes; its
p_success_if_fixed is compared with the empirical pass rate at the key turn.

    keyturn_val.py select                  contexts, rendered episodes, prompt copies
    keyturn_val.py localize [workers]      Claude CLI localize-v1/v2 (haiku/sonnet/opus); Astra briefs in astra/
    keyturn_val.py astra-collect           parse Astra outputs
    keyturn_val.py consensus               key call per context (majority of 4 models' v1), resample-plan.json
    scripts/run_resample_offline.sh keyturn-val   (GPU)  -> samples/<ctx>/s###.json
    keyturn_val.py bonplan                 runs/keyturn-val-bon/plan.json + specs (all candidates, one continuation)
    scripts/run_keyturn_bon_worker.sh keyturn-val-bon run   (CPU worker + serve job)
    keyturn_val.py rubric [workers]        rubric-v1 at the consensus key call (Claude models; Astra briefs)
    keyturn_val.py prepare-judge           rendered prefix/candidates, judge batches
    keyturn_val.py judge SRC [workers]     judge-v2 with Haiku on rubric from model SRC
    keyturn_val.py analyze
"""
import collections
import json
import random
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
import keyturn_prompts as kp  # noqa: E402
from keyturn_judge import WEIGHTS, clip, split_turn  # noqa: E402

RUN, BON = 'keyturn-val', 'keyturn-val-bon'
D = run_path(RUN)
kp.D = D                      # reuse kp.claude / parse_json / prompt() with this run's frozen prompt copies
SRC = 'eval-coldstart-chatml'
N = 24
SEED = 20261209
MAX_CALLS = 70
GT_TASKS = {'mlflow-register', 'flood-monitoring-basic', '7871a8ce-166a-4b02-9268-5ced8412',
            '35e44800-91e3-49cf-92a6-0a714bab'}
MODELS = ['haiku', 'sonnet', 'opus', 'astra']
PROMPTS = ['localize-v1.md', 'localize-v2.md', 'rubric-v1.md', 'judge-v2.md']
BON_CONCURRENCY = 32


def trials():
    return [get(f) for f in sorted((ROOT / f'runs/{SRC}/trials').glob('*.json'))]


def calls_dir(trial):
    return sorted((ROOT / trial['trial_dir']).glob('attempts/*/agent/probe-calls'))[-1]


def select():
    for p in PROMPTS:
        (D / 'prompts').mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_path('keyturn-prompts') / 'prompts' / p, D / 'prompts' / p)
    by = collections.defaultdict(list)
    for t in trials():
        by[t['task']].append(t)
    ctxs, excluded = [], []
    for task, ts in sorted(by.items()):
        npass = sum(1 for t in ts if t['reward'] == 1.0)
        if not 0 < npass < len(ts):
            continue
        if task in GT_TASKS:
            excluded.append({'task': task, 'why': 'reference context of the earlier BoN validation'})
            continue
        fails = sorted((t for t in ts if t['reward'] == 0.0), key=lambda t: t['repeat'])
        if not fails:
            excluded.append({'task': task, 'why': 'no failed trajectory with reward 0 (only verifier errors)'})
            continue
        t = fails[0]
        n = len(list(calls_dir(t).glob('call-*.json')))
        if n > MAX_CALLS:
            excluded.append({'task': task, 'why': f'failed trajectory has {n} calls > {MAX_CALLS}'})
            continue
        ctx = t['id'].split('--')[0]
        text, ncalls, chained = kp.render_episode(t)
        (D / 'episodes').mkdir(parents=True, exist_ok=True)
        (D / 'episodes' / f'{ctx}.md').write_text(text)
        ctxs.append({'ctx': ctx, 'task': task, 'trial': t['id'], 'n_calls': ncalls, 'chars': len(text),
                     'chained': chained, 'task_rewards': [x['reward'] for x in sorted(ts, key=lambda x: x['repeat'])]})
    put(D / 'tasks.json', {'at': now(), 'rule': "TB-dev tasks with 0 < full passes < 4 in the 70x4 ChatML baseline; "
                                                "the lowest-repeat trajectory with reward 0; excluded: the 4 reference "
                                                f"contexts and trajectories over {MAX_CALLS} calls",
                           'contexts': ctxs, 'excluded': excluded})
    print('CONTEXTS', len(ctxs), [(c['ctx'], c['n_calls']) for c in ctxs])
    print('EXCLUDED', excluded)


def ctx_list():
    return get(D / 'tasks.json')['contexts']


def loc_text(version, ctx):
    return kp.prompt(f'localize-{version}.md') + '\n\n---\n\n' + (D / 'episodes' / f'{ctx}.md').read_text()


def astra_brief(name, body):
    jd = D / 'astra' / name
    jd.mkdir(parents=True, exist_ok=True)
    body += (f'\n\n---\n\n# How to answer\n\nEverything you need is in this message. Do not read any other file and '
             f'do not run any command except writing your answer. Instead of replying with the JSON object, write '
             f'it (only the JSON object) to the file {jd}/out.json; then reply with one line: "done".\n')
    (jd / 'brief.md').write_text(body)
    return jd


def run_claude_jobs(jobs, workers, logname):
    """jobs: (model, out_path, text, tag)."""
    logfile = D / 'logs' / f'calls-{logname}.jsonl'
    logfile.parent.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in jobs if not j[1].exists()]
    jobs.sort(key=lambda j: j[0] != 'opus')
    print('TODO', len(jobs), flush=True)

    def one(j):
        model, out, text, tag = j
        try:
            obj, raw, rec = kp.claude(model, text, logfile, tag)
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)})
            print('FAIL', tag, e, flush=True)
            return
        put(out, {'at': now(), 'model': kp.MODELS[model], 'call': rec, 'output': obj})
        print('DONE', tag, rec['cost_usd'], round(rec['wall_s']), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


def localize(workers=8):
    lines, jobs = [], []
    for c in ctx_list():
        for v in ('v1', 'v2'):
            text = loc_text(v, c['ctx'])
            jd = astra_brief(f'loc-{v}-{c["ctx"]}', text)
            lines.append(f'{jd}\tlocalize-{v}\t{c["ctx"]}')
            for m in ('haiku', 'sonnet', 'opus'):
                jobs.append((m, D / f'localize-{v}' / m / f'{c["ctx"]}.json', text, f'localize-{v}/{m}/{c["ctx"]}'))
    (D / 'astra' / 'jobs-localize.txt').write_text('\n'.join(lines) + '\n')
    run_claude_jobs(jobs, workers, 'localize')


def astra_collect(listfile):
    for line in (D / 'astra' / listfile).read_text().split('\n'):
        if not line.strip():
            continue
        jd, stage, ctx = line.split('\t')
        jd = Path(jd)
        dst = D / stage / 'astra' / f'{ctx}.json'
        if dst.exists() or not (jd / 'out.json').exists():
            print('SKIP' if dst.exists() else 'MISSING', jd.name)
            continue
        try:
            obj = kp.parse_json((jd / 'out.json').read_text())
        except Exception as e:  # noqa: BLE001
            print('UNPARSEABLE', jd.name, e)
            continue
        meta = get(jd / 'meta.json') if (jd / 'meta.json').exists() else {}
        put(dst, {'at': now(), 'model': 'gpt-6.2-astra (codex, effort high)', 'call': meta, 'output': obj})
        print('OK', jd.name)


def key_calls(version='v1'):
    out = {}
    for c in ctx_list():
        votes = {}
        for m in MODELS:
            f = D / f'localize-{version}' / m / f'{c["ctx"]}.json'
            if f.exists():
                votes[m] = (get(f)['output'].get('key_turn') or {}).get('call')
        out[c['ctx']] = votes
    return out


def check_history(cdir, k):
    from keyturn_bon import check_history as ch
    try:
        ch(cdir, k)
        return None
    except AssertionError as e:
        return str(e)
    except FileNotFoundError as e:
        return f'missing call file: {e}'


def consensus():
    assert not (D / 'resample-plan.json').exists(), 'plan is frozen'
    votes = key_calls('v1')
    ctxs, excluded = [], []
    by_trial = {t['id']: t for t in trials()}
    for i, c in enumerate(ctx_list()):
        v = votes[c['ctx']]
        assert len(v) >= 3, (c['ctx'], v)          # a model that refused or failed is recorded, not replaced
        cnt = collections.Counter(x for x in v.values() if x is not None)
        top = max(cnt.values())
        tied = [k for k, n in cnt.items() if n == top]
        tb = v.get('opus', v.get('sonnet'))
        k = tied[0] if len(tied) == 1 else (tb if tb in tied else sorted(tied)[0])
        cdir = calls_dir(by_trial[c['trial']])
        problem = None if (cdir / f'call-{k:05d}.json').exists() else f'no call log for call {k}'
        problem = problem or check_history(cdir, k)
        if problem:
            excluded.append({'ctx': c['ctx'], 'key_call': k, 'votes': v, 'why': problem})
            continue
        dst = D / 'source-calls' / f'{c["ctx"]}.json'
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cdir / f'call-{k:05d}.json', dst)
        call = get(dst)
        ctxs.append({'id': c['ctx'], 'task': c['task'], 'trial': c['trial'], 'key_call': k, 'votes': v,
                     'agreement': top, 'source_call': str(dst.relative_to(ROOT)),
                     'origin_call': str((cdir / f'call-{k:05d}.json').relative_to(ROOT)), 'origin_sha256': sha(dst),
                     'n': N, 'seed_base': 3700000000 + 1000 * i, 'prompt_len': len(call['response']['prompt_token_ids'])})
    put(D / 'resample-plan.json', {'at': now(), 'rule': 'key call = most votes among localize-v1 of haiku, sonnet, '
                                                        'opus, astra (a refused/failed model has no vote); ties broken by opus (sonnet if opus has no vote), else the earliest call',
                                   'sampling': {'temperature': 0.6, 'top_p': 0.95, 'top_k': 20, 'max_tokens': 16384},
                                   'contexts': ctxs, 'excluded': excluded})
    print('PLANNED', [(c['id'], c['key_call'], c['agreement'], c['prompt_len']) for c in ctxs])
    print('EXCLUDED', excluded)


def bonplan():
    import keyturn_bon as kb
    dest = run_path(BON)
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    items = []
    for ci, c in enumerate(get(D / 'resample-plan.json')['contexts']):
        origin = ROOT / c['origin_call']
        cdir, k = origin.parent, c['key_call']
        kb.check_history(cdir, k)
        prefix = [kb.recorded(cdir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(origin)['request']['messages'][-1]['content']
        for j in range(c['n']):
            s = get(D / 'samples' / c['id'] / f's{j:03d}.json')
            canned = prefix + [{'source': f'runs/{RUN}/samples/{c["id"]}/s{j:03d}.json', 'content': s['text'],
                                'finish': s['finish_reason'], 'recorded_prompt': key_prompt}]
            iid = f'{c["id"]}--s{j:03d}'
            spec = dest / 'specs' / f'{iid}.json'
            put(spec, {'item': iid, 'context': c['id'], 'key_call': k, 'candidate': j, 'responses': canned})
            items.append({'id': iid, 'context': c['id'], 'task': c['task'], 'candidate': j, 'kind': 'cand',
                          'key_call': k, 'n_canned': len(canned), 'seed': 1_500_000_000 + ci * 50_000_000 + j * 1_000_000,
                          'spec': str(spec.relative_to(ROOT))})
    items.sort(key=lambda i: (i['candidate'], i['context']))
    put(dest / 'plan.json', {'created_at': now(), 'kind': 'main', 'definition': kb.__doc__ + '\n' + __doc__,
                             'contexts': [c['id'] for c in get(D / 'resample-plan.json')['contexts']],
                             'probe_run': RUN, 'concurrency': BON_CONCURRENCY, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': i['id'], 'total_trials': 1} for i in items]})
    print('PLANNED', len(items))


# ---------------------------------------------------------------- rubric + judge
def render_prefix(ctx):
    msgs = get(D / 'source-calls' / f'{ctx}.json')['request']['messages']
    out = [f'# Prefix seen by the agent at the key turn: {ctx}', '',
           'Messages in order. "user" messages are the task and the harness (terminal output, warnings); '
           '"assistant" messages are the agent\'s earlier replies.', '']
    for i, m in enumerate(msgs):
        body = m['content']
        if len(body) > 30000:
            body = clip(body, 4000, 1500, 30000)
        body = '\n'.join(line.rstrip() for line in body.split('\n'))
        while '\n\n\n' in body:
            body = body.replace('\n\n\n', '\n\n')
        out += [f'## [{i}] {m["role"]}', '', '````text', body, '````', '']
    return '\n'.join(out)


def render_sample(ctx, j):
    from keyturn_rubrics import PARSER
    s = get(D / 'samples' / ctx / f's{j:03d}.json')
    thinking, reply = split_turn(s['text'], s['finish_reason'])
    out = [f'# Candidate turn {ctx}__s{j:03d}', '',
           f"Output length: {len(s['completion_token_ids'])} tokens; " +
           ('it was CUT OFF at the output limit.' if s['finish_reason'] == 'length' else 'it ended normally.'), '',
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
    return '\n'.join(out)


def rubric(workers=8):
    lines, jobs = [], []
    for c in get(D / 'resample-plan.json')['contexts']:
        ctx, k = c['id'], c['key_call']
        (D / 'inputs').mkdir(parents=True, exist_ok=True)
        (D / 'inputs' / f'prefix-{ctx}.md').write_text(render_prefix(ctx))
        text = (kp.prompt('rubric-v1.md') + f'\n\n---\n\n# The key turn is call {k}.\n\n'
                + (D / 'episodes' / f'{ctx}.md').read_text()
                + f'\n\n---\n\n# Exact prefix the judge will see (the request of call {k}; message [0] is the task, '
                  'then alternating agent replies and terminal outputs, uncapped)\n\n'
                + (D / 'inputs' / f'prefix-{ctx}.md').read_text())
        jd = astra_brief(f'rub-{ctx}', text)
        lines.append(f'{jd}\trubric\t{ctx}')
        for m in ('haiku', 'sonnet', 'opus'):
            jobs.append((m, D / 'rubric' / m / f'{ctx}.json', text, f'rubric/{m}/{ctx}'))
    (D / 'astra' / 'jobs-rubric.txt').write_text('\n'.join(lines) + '\n')
    run_claude_jobs(jobs, workers, 'rubric')


def prepare_judge(batch_max=6, batch_chars=110000):
    rng = random.Random(SEED)
    batches = []
    for c in get(D / 'resample-plan.json')['contexts']:
        ctx = c['id']
        sizes = {}
        for j in range(c['n']):
            p = D / 'inputs' / 'samples' / ctx / f's{j:03d}.md'
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(render_sample(ctx, j))
            sizes[j] = len(p.read_text())
        js = list(range(c['n']))
        rng.shuffle(js)
        cur, chars = [], 0
        for j in js + [None]:
            if j is None or (cur and (len(cur) >= batch_max or chars + sizes[j] > batch_chars)):
                if cur:
                    batches.append({'id': f'{ctx}-{len([b for b in batches if b["context"] == ctx]):02d}',
                                    'context': ctx, 'js': cur})
                cur, chars = [], 0
            if j is not None:
                cur.append(j)
                chars += sizes[j]
    put(D / 'judge-batches.json', {'at': now(), 'seed': SEED, 'batch_max': batch_max, 'batch_chars': batch_chars,
                                   'batches': batches})
    print('BATCHES', len(batches))


def rubric_spec(src, ctx):
    k = next(c['key_call'] for c in get(D / 'resample-plan.json')['contexts'] if c['id'] == ctx)
    r = get(D / 'rubric' / src / f'{ctx}.json')['output']
    out = [f'# Rubric: {ctx}', '', f'**Key turn.** The candidates are possible replies of the agent at call {k}, '
                                   'i.e. the reply that follows the last message of the prefix.', '']
    if r.get('reference_values'):
        rv = r['reference_values'] if isinstance(r['reference_values'], str) else json.dumps(r['reference_values'])
        out += [f'**Reference values (computed from the prefix).** {rv}', '']
    out += ['## Items', '']
    for it in r['items'] + kp.GENERIC:
        out += [f"### {it['id']} ({it['kind']}{', decisive' if it.get('decisive') else ''})", '',
                f"Criterion: {it['criterion']}", '']
        if it.get('anchor_0') or it.get('anchor_1'):
            out += [f"Anchor 0 (scores 0): {it.get('anchor_0', '')}", '', f"Anchor 1 (scores 1): {it.get('anchor_1', '')}", '']
        if it.get('evidence'):
            out += [f"Prefix evidence: {it['evidence']}", '']
        out += [f"Not applicable (null) when: {it.get('na', 'never')}", '']
    spec = [{'id': it['id'], 'kind': it['kind'], 'decisive': bool(it.get('decisive'))} for it in r['items']] + kp.GENERIC
    return '\n'.join(out), spec


def judge(src, workers=5, judge_model='haiku'):
    arm = f'{src}@{judge_model}'
    ad = D / 'judgments' / arm.replace('@', '__')
    ad.mkdir(parents=True, exist_ok=True)
    logfile = D / 'logs' / f'calls-judge-{arm.replace("@", "__")}.jsonl'
    ctxs = [c['id'] for c in get(D / 'resample-plan.json')['contexts']]
    ctxs = [ctx for ctx in ctxs if (D / 'rubric' / src / f'{ctx}.json').exists()]   # refused rubrics stay missing
    print('CONTEXTS WITH RUBRIC', len(ctxs), flush=True)
    rub = {ctx: rubric_spec(src, ctx) for ctx in ctxs}
    for ctx, (md, spec) in rub.items():
        (ad / f'rubric-{ctx}.md').write_text(md)

    def one(b):
        ctx = b['context']
        md, spec = rub[ctx]
        ids = sorted(i['id'] for i in spec)
        js = [j for j in b['js'] if not (ad / f'{ctx}__s{j:03d}.json').exists()]
        for attempt in range(3):
            if not js:
                break
            text = '\n\n'.join([kp.prompt('judge-v2.md'), '---', md, '---', (D / 'inputs' / f'prefix-{ctx}.md').read_text(),
                                '---', '# Candidates', ''] +
                               [(D / 'inputs' / 'samples' / ctx / f's{j:03d}.md').read_text() for j in js])
            try:
                obj, raw, rec = kp.claude(judge_model, text, logfile, f'judge/{arm}/{b["id"]}/a{attempt}')
            except Exception as e:  # noqa: BLE001
                print('FAIL', b['id'], e, flush=True)
                continue
            for g in obj.get('judgments', []):
                m = re.search(r's(\d{3})', str(g.get('sample', '')))
                if not m or int(m.group(1)) not in js:
                    continue
                items = g.get('items', {})
                if sorted(items) == ids and all(isinstance(items[k], dict) and items[k].get('score') in (0, 1, None)
                                                for k in ids):
                    j = int(m.group(1))
                    put(ad / f'{ctx}__s{j:03d}.json', {'sample': f'{ctx}__s{j:03d}', 'items': items,
                                                       'summary': g.get('summary', ''), 'batch': b['id'],
                                                       'attempt': attempt, 'batch_size': len(js)})
            js = [j for j in js if not (ad / f'{ctx}__s{j:03d}.json').exists()]
        print(('MISSING ' + str(js)) if js else 'DONE', b['id'], flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [b for b in get(D / 'judge-batches.json')['batches'] if b['context'] in rub]))


# ---------------------------------------------------------------- analysis
def analyze(adjudicate=True):
    """adjudicate: apply runs/keyturn-val-bon/adjudications.json (agent-caused null rewards scored as failures);
    analyze noadj writes result-noadj.json with every null reward left out instead."""
    plan = get(D / 'resample-plan.json')['contexts']
    outcome = {}
    adj = get(run_path(BON) / 'adjudications.json') if (run_path(BON) / 'adjudications.json').exists() else {}
    for f in (run_path(BON) / 'trials').glob('*.json'):
        x = get(f)
        y = x['reward']
        if y is None and adjudicate and x['id'] in adj:
            y = adj[x['id']]['reward']
        outcome[(x['context'], x['candidate'])] = y
    rng = random.Random(SEED)
    per_ctx, arms = {}, sorted(p.name.replace('__', '@') for p in (D / 'judgments').glob('*__*'))
    pv2 = {}
    for m in MODELS:
        for c in plan:
            f = D / 'localize-v2' / m / f'{c["id"]}.json'
            if f.exists():
                o = get(f)['output']
                pv2.setdefault(c['id'], {})[m] = {'call': (o.get('key_turn') or {}).get('call'),
                                                  'p': (o.get('sufficiency') or {}).get('p_success_if_fixed'),
                                                  'class': (o.get('observability') or {}).get('class')}
    for c in plan:
        ctx = c['id']
        ys = {j: outcome.get((ctx, j)) for j in range(c['n'])}
        have = {j: y for j, y in ys.items() if y is not None}
        npass = sum(1 for y in have.values() if y == 1.0)
        row = {'key_call': c['key_call'], 'votes': c['votes'], 'n': c['n'], 'n_outcome': len(have), 'n_pass': npass,
               'pass_rate': round(npass / len(have), 3) if have else None, 'task_rewards_from_scratch':
               next(t['task_rewards'] for t in ctx_list() if t['ctx'] == ctx), 'localize_v2': pv2.get(ctx), 'arms': {}}
        for arm in arms:
            src = arm.split('@')[0]
            ad = D / 'judgments' / arm.replace('@', '__')
            try:
                _, spec = rubric_spec(src, ctx)
            except FileNotFoundError:
                continue
            sc = {}
            for j in have:
                f = ad / f'{ctx}__s{j:03d}.json'
                if f.exists():
                    items = {k: v['score'] for k, v in get(f)['items'].items()}
                    sc[j] = (kp.score_of(items, spec), kp.decisive_label(items, spec, 'action'))
            rows = [(sc[j][0], int(have[j] == 1.0), 1.0) for j in sc]
            a = kp.wauc(rows)
            # best-of-k by score among k random candidates (ties random), Monte Carlo
            bon = {}
            js = list(sc)
            for k in (4, 8, 16):
                if len(js) >= k:
                    tot = 0
                    for _ in range(2000):
                        sub = rng.sample(js, k)
                        best = max(sc[j][0] for j in sub)
                        tot += int(have[rng.choice([j for j in sub if sc[j][0] == best])] == 1.0)
                    bon[k] = round(tot / 2000, 3)
            act1 = [have[j] == 1.0 for j in sc if sc[j][1] == 1]
            act0 = [have[j] == 1.0 for j in sc if sc[j][1] == 0]
            row['arms'][arm] = {'n_judged': len(sc), 'auc': None if a is None else round(a, 3), 'bon': bon,
                                'pass_action1': [sum(act1), len(act1)], 'pass_action0': [sum(act0), len(act0)]}
        per_ctx[ctx] = row
    summary = {}
    disc = [c for c, r in per_ctx.items() if 0 < r['n_pass'] < r['n_outcome']]
    for arm in arms:
        aucs = {c: per_ctx[c]['arms'][arm]['auc'] for c in disc if arm in per_ctx[c]['arms']
                and per_ctx[c]['arms'][arm]['auc'] is not None}
        boot = []
        cs = list(aucs)
        for _ in range(2000):
            s = [aucs[rng.choice(cs)] for _ in cs]
            boot.append(sum(s) / len(s))
        boot.sort()
        bon = {}
        for k in (4, 8, 16):
            v = [per_ctx[c]['arms'][arm]['bon'][k] for c in per_ctx if arm in per_ctx[c]['arms']
                 and k in per_ctx[c]['arms'][arm]['bon']]
            bon[k] = round(sum(v) / len(v), 3) if v else None
        # baselines on the contexts this arm covers (arms differ: refused rubrics leave contexts out)
        cov = [c for c in per_ctx if arm in per_ctx[c]['arms'] and per_ctx[c]['pass_rate'] is not None]
        same = {}
        for k in (4, 8, 16):
            cs_k = [c for c in cov if k in per_ctx[c]['arms'][arm]['bon']]
            if cs_k:
                same[k] = {'bon': round(sum(per_ctx[c]['arms'][arm]['bon'][k] for c in cs_k) / len(cs_k), 3),
                           'random': round(sum(per_ctx[c]['pass_rate'] for c in cs_k) / len(cs_k), 3),
                           'oracle': round(sum(1 - _miss(per_ctx[c], k) for c in cs_k) / len(cs_k), 3),
                           'n_contexts': len(cs_k)}
        summary[arm] = {'mean_auc': round(sum(aucs.values()) / len(aucs), 3) if aucs else None,
                        'mean_auc_ci95': [round(boot[50], 3), round(boot[1949], 3)] if aucs else None,
                        'n_contexts_auc': len(aucs), 'mean_bon': bon, 'bon_vs_baselines_same_contexts': same}
    # all arms on the same discriminative contexts (paired)
    common = [c for c in disc if all(arm in per_ctx[c]['arms'] and per_ctx[c]['arms'][arm]['auc'] is not None
                                     for arm in arms)]
    common_auc = {}
    for arm in arms:
        if not common:
            break
        boot = []
        for _ in range(2000):
            s = [per_ctx[rng.choice(common)]['arms'][arm]['auc'] for _ in common]
            boot.append(sum(s) / len(s))
        boot.sort()
        common_auc[arm] = {'mean_auc': round(sum(per_ctx[c]['arms'][arm]['auc'] for c in common) / len(common), 3),
                           'ci95': [round(boot[50], 3), round(boot[1949], 3)]}
    rand = round(sum(r['pass_rate'] for r in per_ctx.values() if r['pass_rate'] is not None) /
                 len([r for r in per_ctx.values() if r['pass_rate'] is not None]), 3) if per_ctx else None
    oracle = {}
    for k in (4, 8, 16):
        rs = [r for r in per_ctx.values() if r['n_outcome'] >= k]
        oracle[k] = round(sum(1 - _miss(r, k) for r in rs) / len(rs), 3) if rs else None
    # localization side: does v2's p_success_if_fixed / v1 verdict / vote agreement track the empirical pass rate?
    pm = {'low': 0, 'medium': 1, 'high': 2}
    vm = {'insufficient': 0, 'likely_sufficient': 1, 'sufficient': 2}
    v1 = {}
    for m in MODELS:
        for c in plan:
            f = D / 'localize-v1' / m / f'{c["id"]}.json'
            if f.exists():
                v1.setdefault(c['id'], {})[m] = (get(f)['output'].get('sufficiency') or {}).get('verdict')
    ok = [c for c, r in per_ctx.items() if r['n_outcome'] >= 8]
    loc_eval = {'n_contexts': len(ok)}
    for m in MODELS:
        xs = [(pm.get((per_ctx[c]['localize_v2'] or {}).get(m, {}).get('p')), per_ctx[c]['pass_rate']) for c in ok]
        xs = [(a, b) for a, b in xs if a is not None]
        loc_eval[f'v2_p_success_spearman_{m}'] = _spearman(xs)
        ys = [(vm.get(v1.get(c, {}).get(m)), per_ctx[c]['pass_rate']) for c in ok]
        ys = [(a, b) for a, b in ys if a is not None]
        loc_eval[f'v1_verdict_spearman_{m}'] = _spearman(ys)
    mean_p = [(sum(pm[v['p']] for v in per_ctx[c]['localize_v2'].values() if v['p'] in pm) /
               max(1, len([v for v in per_ctx[c]['localize_v2'].values() if v['p'] in pm])), per_ctx[c]['pass_rate'])
              for c in ok if per_ctx[c]['localize_v2']]
    loc_eval['v2_p_success_spearman_mean_of_models'] = _spearman(mean_p)
    by_agree = collections.defaultdict(list)
    for c in ok:
        by_agree[next(x['agreement'] for x in plan if x['id'] == c)].append(per_ctx[c]['pass_rate'])
    loc_eval['pass_rate_by_vote_agreement'] = {k: [round(sum(v) / len(v), 3), len(v)] for k, v in sorted(by_agree.items())}
    scratch = [(sum(x for x in per_ctx[c]['task_rewards_from_scratch'] if x is not None) /
                len([x for x in per_ctx[c]['task_rewards_from_scratch'] if x is not None]), per_ctx[c]['pass_rate']) for c in ok]
    loc_eval['mean_from_scratch_success'] = round(sum(a for a, _ in scratch) / len(scratch), 3) if scratch else None
    loc_eval['mean_keyturn_resample_pass'] = round(sum(b for _, b in scratch) / len(scratch), 3) if scratch else None
    metrics = {f'{arm}|mean_auc': s['mean_auc'] for arm, s in summary.items()}
    metrics.update({f'{arm}|bon16': s['mean_bon'][16] for arm, s in summary.items()})
    metrics['random_pass_rate'] = rand
    metrics['contexts_with_both_outcomes'] = len(disc)
    put(D / ('result.json' if adjudicate else 'result-noadj.json'), {
        'at': now(), 'adjudications_applied': sorted(adj) if adjudicate else [], 'metrics': metrics, 'summary': summary,
        'common_contexts': common, 'common_context_auc': common_auc, 'localization_eval': loc_eval,
        'random_pass_rate': rand, 'oracle_bon': oracle, 'discriminative_contexts': disc, 'contexts': per_ctx})
    print('COMMON', len(common), json.dumps(common_auc))
    print('random pass rate', rand, 'oracle', oracle, 'discriminative', len(disc), '/', len(per_ctx))
    print('LOCALIZATION', json.dumps(loc_eval))
    for arm, s in summary.items():
        print(arm.ljust(16), s)
    for ctx, r in per_ctx.items():
        print(ctx.ljust(16), 'K', r['key_call'], 'pass', r['n_pass'], '/', r['n_outcome'], 'scratch', r['task_rewards_from_scratch'],
              {m: v['p'] for m, v in (r['localize_v2'] or {}).items()},
              {a: v['auc'] for a, v in r['arms'].items()})


def _spearman(pairs):
    if len(pairs) < 4:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2
            i = j + 1
        return r
    a, b = ranks([x for x, _ in pairs]), ranks([y for _, y in pairs])
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return round(num / den, 3) if den else None


def _miss(r, k):
    """P(no pass among k random candidates) for a context (hypergeometric)."""
    from math import comb
    n, p = r['n_outcome'], r['n_pass']
    return comb(n - p, k) / comb(n, k) if n >= k else 1.0


if __name__ == '__main__':
    cmd = sys.argv[1]
    arg = sys.argv[2:]
    {'select': select, 'consensus': consensus, 'bonplan': bonplan, 'prepare-judge': prepare_judge,
     'analyze': analyze, 'analyze-noadj': lambda: analyze(False)}.get(cmd, lambda: None)()
    if cmd == 'localize':
        localize(int(arg[0]) if arg else 8)
    elif cmd == 'astra-collect':
        astra_collect(arg[0])
    elif cmd == 'rubric':
        rubric(int(arg[0]) if arg else 8)
    elif cmd == 'judge':
        judge(arg[0], int(arg[1]) if len(arg) > 1 else 5)
