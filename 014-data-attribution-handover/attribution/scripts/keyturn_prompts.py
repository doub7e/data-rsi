"""Prompt control experiment: key-turn localization, rubric writing and judging (runs/keyturn-prompts).

    keyturn_prompts.py prepare                 render episodes, pick extra trajectories, write Astra briefs, judge batches
    keyturn_prompts.py gen [workers]           Claude CLI localization (haiku/sonnet/opus) + oracle-K rubrics
    keyturn_prompts.py astra-collect           parse Astra outputs (codex jobs launched separately, see astra/jobs.txt)
    keyturn_prompts.py judge ARM [workers]     judge-v2 over the 272 continued BoN candidates; ARM = <rubric>@<judge model>
    keyturn_prompts.py analyze                 localization accuracy/agreement, rubric AUC vs continuation outcomes, cost

Prompts: prompts/localize-v1.md, rubric-v1.md, judge-v2.md.  The rubric writer gets the full (capped) episode plus the
exact prefix the judge sees; the judge sees only the rendered rubric, that prefix and the candidates.
"""
import json
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402
from keyturn_judge import WEIGHTS, clip  # noqa: E402

RUN = 'keyturn-prompts'
D = run_path(RUN)
CLAUDE = '/home/shuli/.vscode-server/extensions/anthropic.claude-code-2.1.339-linux-x64/resources/native-binary/claude'
NEUTRAL = Path('/home/shuli/.cache/vscode-tmp/claude-223974/s/583245433143/scratchpad/neutral')
SYSTEM = 'You are a careful auditor of AI agent episodes. Follow the user message exactly.'
MODELS = {'haiku': 'claude-haiku-5-5', 'sonnet': 'claude-sonnet-5-5', 'opus': 'claude-opus-5-5'}
SEED = 20261209
N_EXTRA = 6
GT_REPS = 2
# reference key calls (BoN validation): acceptable calls per trajectory
GT = {'mlflow': ('mlflow', [2]), 'flood': ('flood', [3]), 'datacenter': ('datacenter', [2]), 'css': ('css-retry', [2, 3])}
ORACLE_K = {'mlflow': 2, 'flood': 3, 'datacenter': 2, 'css-retry': 3}
CONTEXTS = list(ORACLE_K)
REPLY_CAP, OBS_CAP = 8000, 6000
JUDGE_BATCH, JUDGE_CHARS = 6, 110000
GENERIC = get(run_path('keyturn-judge') / 'rubrics-v3.json')['generic_items']


def plan_contexts():
    return {c['id']: c for c in get(run_path('keyturn-probe') / 'resample-plan.json')['contexts']}


def trial_of(origin_call):
    tid = origin_call.split('/jobs/')[1].split('/')[0]
    return get(ROOT / 'runs/eval-coldstart-chatml/trials' / f'{tid}.json')


def calls_of(trial):
    """{call index: call log}, {call index: harness error} (a call without a log raised before a reply was captured)."""
    dirs = sorted((ROOT / trial['trial_dir']).glob('attempts/*/agent/probe-calls'))
    assert dirs, trial['id']
    calls = {int(f.stem.split('-')[1]): get(f) for f in sorted(dirs[-1].glob('call-*.json'))}
    errors = {}
    if (dirs[-1] / 'errors.jsonl').exists():
        for line in (dirs[-1] / 'errors.jsonl').read_text().split('\n'):
            if line.strip():
                e = json.loads(line)
                errors[e['call_index']] = e.get('exception')
    return calls, errors


def render_episode(trial):
    calls, errors = calls_of(trial)
    last = max(calls)
    msgs0 = calls[0]['request']['messages']
    out = [f"# Episode {trial['id']} (task {trial['task']})", '',
           f"Final result: reward {trial['reward']} (the task's hidden tests failed). The episode has calls 0..{last}."
           + (f" It ended with: {str(trial['exception'])[:300]}" if trial.get('exception') else ''),
           '', '## Task and harness instructions (first user message)', '', '````text', msgs0[-1]['content'], '````', '']
    chained = True
    for k in range(last + 1):
        out += [f'## Call {k}', '']
        if errors.get(k):
            out += [f'Harness error at this call: {errors[k]}.', '']
        if k not in calls:
            out += ['(No reply was produced at this call.)', '']
            chained = False
            continue
        c = calls[k]
        m = c['response']['choices'][0]['message']
        text = m['content'] or ''
        if m.get('reasoning') and '<think>' not in text:
            text = f"<think>{m['reasoning']}</think>\n{text}"
        out += [f'### Agent reply at call {k}', '', '````text', clip(text, 5000, 2500, REPLY_CAP), '````', '']
        nk = min((i for i in calls if i > k), default=None)
        if nk is not None:
            nxt = calls[nk]['request']['messages']
            chained &= len(nxt) == len(c['request']['messages']) + 2 and nxt[-2]['content'] == (m['content'] or '')
            out += [f'### Next message from the harness (shown to the agent at call {nk})', '', '````text',
                    clip(nxt[-1]['content'], 3500, 2000, OBS_CAP), '````', '']
        else:
            out += ['(No further output: the episode ended after this call.)', '']
    text = '\n'.join(out)
    while '\n\n\n\n' in text:
        text = text.replace('\n\n\n\n', '\n\n\n')
    return text, last + 1, chained


def prompt(name):
    return (D / 'prompts' / name).read_text()


def loc_input(ep):
    return prompt('localize-v1.md') + '\n\n---\n\n' + (D / 'episodes' / f'{ep}.md').read_text()


def rubric_input(ctx):
    pc = plan_contexts()[ctx]
    ep = 'css' if ctx == 'css-retry' else ctx
    k = ORACLE_K[ctx]
    return (prompt('rubric-v1.md') + f'\n\n---\n\n# The key turn is call {k}.\n\n'
            + (D / 'episodes' / f'{ep}.md').read_text()
            + f'\n\n---\n\n# Exact prefix the judge will see (the request of call {k}; message [0] is the task, then '
              'alternating agent replies and terminal outputs, uncapped)\n\n'
            + (ROOT / f'runs/keyturn-judge/inputs/prefix-{ctx}.md').read_text())


def jobs_gen():
    t = get(D / 'tasks.json')
    jobs = []
    for ep in t['episodes']:
        reps = GT_REPS if ep['gt'] else 1
        for r in range(reps):
            jobs.append(('localize', ep['name'], r))
    for ctx in CONTEXTS:
        jobs.append(('rubric', ctx, 0))
    return jobs


def out_path(stage, model, name, rep):
    return D / stage / model / (f'{name}__r{rep}.json' if stage == 'localize' else f'{name}.json')


def prepare():
    (D / 'episodes').mkdir(parents=True, exist_ok=True)
    pc = plan_contexts()
    episodes = []
    for ep, (ctx, keys) in GT.items():
        tr = trial_of(pc[ctx]['origin_call'])
        text, n, chained = render_episode(tr)
        (D / 'episodes' / f'{ep}.md').write_text(text)
        episodes.append({'name': ep, 'trial': tr['id'], 'task': tr['task'], 'gt': True, 'key_calls': keys,
                         'n_calls': n, 'chars': len(text), 'chained': chained})
    gt_tasks = {e['task'] for e in episodes}
    pool = []
    for f in sorted((ROOT / 'runs/eval-coldstart-chatml/trials').glob('*.json')):
        tr = get(f)
        if tr['reward'] != 0 or tr['task'] in gt_tasks:
            continue
        n = len(list(sorted((ROOT / tr['trial_dir']).glob('attempts/*/agent/probe-calls'))[-1].glob('call-*.json')))
        if 4 <= n <= 40:
            pool.append((tr, n))
    rng = random.Random(SEED)
    rng.shuffle(pool)
    seen = set()
    for tr, n in pool:
        if len([e for e in episodes if not e['gt']]) == N_EXTRA:
            break
        if tr['task'] in seen:
            continue
        text, n, chained = render_episode(tr)
        if len(text) > 250000:
            continue
        seen.add(tr['task'])
        name = 'x-' + tr['id']
        (D / 'episodes' / f'{name}.md').write_text(text)
        episodes.append({'name': name, 'trial': tr['id'], 'task': tr['task'], 'gt': False, 'key_calls': None,
                         'n_calls': n, 'chars': len(text), 'chained': chained})
    put(D / 'tasks.json', {'at': now(), 'seed': SEED,
                           'extra_rule': f'seeded shuffle of failed dev trials (reward 0) with 4..40 calls, excluding '
                                         f'the GT tasks, one trial per task, rendered episode <= 250000 chars; first {N_EXTRA}',
                           'caps': {'reply_chars': REPLY_CAP, 'observation_chars': OBS_CAP}, 'episodes': episodes})
    # Astra briefs: one directory per job, the job writes out.json there
    lines = []
    for stage, name, rep in jobs_gen():
        jd = D / 'astra' / (f'loc-{name}-r{rep}' if stage == 'localize' else f'rub-{name}')
        jd.mkdir(parents=True, exist_ok=True)
        body = loc_input(name) if stage == 'localize' else rubric_input(name)
        body += (f'\n\n---\n\n# How to answer\n\nEverything you need is in this message. Do not read any other file and '
                 f'do not run any command except writing your answer. Instead of replying with the JSON object, write '
                 f'it (only the JSON object) to the file {jd}/out.json; then reply with one line: "done".\n')
        (jd / 'brief.md').write_text(body)
        lines.append(f'{jd}\t{stage}\t{name}\t{rep}')
    (D / 'astra' / 'jobs.txt').write_text('\n'.join(lines) + '\n')
    # judge batches over the continued BoN candidates, same composition for every arm
    cands = {}
    for f in (ROOT / 'runs/keyturn-bon/trials').glob('*.json'):
        x = get(f)
        cands.setdefault(x['context'], set()).add(x['candidate'])
    batches = []
    for ctx in CONTEXTS:
        js = sorted(cands[ctx])
        rng.shuffle(js)
        cur, chars = [], 0
        for j in js + [None]:
            size = None if j is None else len((ROOT / f'runs/keyturn-judge/inputs/samples/{ctx}/s{j:03d}.md').read_text())
            if j is None or (cur and (len(cur) >= JUDGE_BATCH or chars + size > JUDGE_CHARS)):
                if cur:
                    batches.append({'id': f'{ctx}-{len([b for b in batches if b["context"] == ctx]):02d}', 'context': ctx, 'js': cur})
                cur, chars = [], 0
            if j is not None:
                cur.append(j)
                chars += size
    put(D / 'judge-batches.json', {'at': now(), 'seed': SEED, 'batch_max': JUDGE_BATCH, 'batch_chars': JUDGE_CHARS,
                                   'n_candidates': {c: len(v) for c, v in cands.items()}, 'batches': batches})
    print('EPISODES', [(e['name'], e['n_calls'], e['chars'], e['chained']) for e in episodes])
    print('ASTRA JOBS', len(lines), 'JUDGE BATCHES', len(batches))


_lock = threading.Lock()


def log_call(logfile, rec):
    with _lock:
        with open(logfile, 'a') as fh:
            fh.write(json.dumps(rec) + '\n')


def parse_json(text):
    t = text.strip()
    m = re.search(r'```(?:json)?\s*(\{.*\})\s*```', t, re.S)
    if m:
        t = m.group(1)
    a, b = t.find('{'), t.rfind('}')
    return json.loads(t[a:b + 1])


def claude(model, text, logfile, tag, tries=3):
    NEUTRAL.mkdir(parents=True, exist_ok=True)
    cmd = [CLAUDE, '-p', '--model', MODELS[model], '--tools', '', '--setting-sources', '', '--no-session-persistence',
           '--output-format', 'json', '--effort', 'high', '--system-prompt', SYSTEM]
    last = None
    for attempt in range(tries):
        t0 = time.time()
        try:
            p = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=NEUTRAL, timeout=2400)
            d = json.loads(p.stdout)
        except Exception as e:  # noqa: BLE001
            last = f'{type(e).__name__}: {str(e)[:300]}'
            log_call(logfile, {'tag': tag, 'model': model, 'attempt': attempt, 'error': last, 'wall_s': time.time() - t0})
            time.sleep(20 * (attempt + 1))
            continue
        u = d.get('usage', {})
        rec = {'tag': tag, 'model': model, 'attempt': attempt, 'is_error': d.get('is_error'),
               'cost_usd': d.get('total_cost_usd'), 'duration_ms': d.get('duration_ms'), 'wall_s': time.time() - t0,
               'input_tokens': u.get('input_tokens'), 'cache_creation_input_tokens': u.get('cache_creation_input_tokens'),
               'cache_read_input_tokens': u.get('cache_read_input_tokens'), 'output_tokens': u.get('output_tokens'),
               'prompt_chars': len(text)}
        log_call(logfile, rec)
        if d.get('is_error'):
            last = str(d.get('result'))[:300]
            if 'safeguards flagged' in last:   # a refusal: recorded once, never retried (user, 2026-12-09)
                raise RuntimeError(last)
            time.sleep(20 * (attempt + 1))
            continue
        try:
            return parse_json(d['result']), d, rec
        except Exception as e:  # noqa: BLE001
            last = f'unparseable: {e!r}'[:300]
            (D / 'unparsed').mkdir(exist_ok=True)
            (D / 'unparsed' / f'{tag.replace("/", "_")}-{attempt}.txt').write_text(d.get('result') or '')
    raise RuntimeError(last)


def gen(workers=8):
    logfile = D / 'logs' / 'calls-gen.jsonl'
    logfile.parent.mkdir(exist_ok=True)
    todo = [(m, *j) for j in jobs_gen() for m in MODELS]
    todo = [t for t in todo if not out_path(t[1], t[0], t[2], t[3]).exists()]
    # longest jobs first (opus, localization)
    todo.sort(key=lambda t: (t[0] != 'opus', t[1] != 'localize'))
    print('GEN TODO', len(todo), flush=True)

    def one(t):
        model, stage, name, rep = t
        text = loc_input(name) if stage == 'localize' else rubric_input(name)
        tag = f'{stage}/{model}/{name}/r{rep}'
        try:
            obj, raw, rec = claude(model, text, logfile, tag)
        except Exception as e:  # noqa: BLE001
            put(out_path(stage, model, name, rep).with_suffix('.failed.json'), {'at': now(), 'error': str(e)})
            print('FAIL', tag, e, flush=True)
            return
        put(out_path(stage, model, name, rep), {'at': now(), 'model': MODELS[model], 'call': rec, 'output': obj})
        print('DONE', tag, rec['cost_usd'], round(rec['wall_s']), flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, todo))


def astra_collect():
    for line in (D / 'astra' / 'jobs.txt').read_text().split('\n'):
        if not line.strip():
            continue
        jd, stage, name, rep = line.split('\t')
        jd = Path(jd)
        dst = out_path(stage, 'astra', name, int(rep))
        if dst.exists() or not (jd / 'out.json').exists():
            print('SKIP' if dst.exists() else 'MISSING', jd.name)
            continue
        try:
            obj = parse_json((jd / 'out.json').read_text())
        except Exception as e:  # noqa: BLE001
            print('UNPARSEABLE', jd.name, e)
            continue
        meta = get(jd / 'meta.json') if (jd / 'meta.json').exists() else {}
        put(dst, {'at': now(), 'model': 'gpt-6.2-astra (codex, effort high)', 'call': meta, 'output': obj})
        print('OK', jd.name)


# ---------------------------------------------------------------- judging
def rubric_spec(src, ctx):
    """(rendered rubric markdown, item spec incl. generic items) for a rubric source."""
    if src == 'v3':
        c = get(run_path('keyturn-judge') / 'rubrics-v3.json')['contexts'][ctx]
        return (ROOT / f'runs/keyturn-judge/inputs/rubric-{ctx}.md').read_text(), c['items'] + GENERIC
    r = get(out_path('rubric', src, ctx, 0))['output']
    items = r['items']
    out = [f'# Rubric: {ctx}', '',
           f"**Key turn.** The candidates are possible replies of the agent at call {ORACLE_K[ctx]}, i.e. the reply "
           'that follows the last message of the prefix.', '']
    if r.get('reference_values'):
        rv = r['reference_values'] if isinstance(r['reference_values'], str) else json.dumps(r['reference_values'])
        out += [f'**Reference values (computed from the prefix).** {rv}', '']
    out += ['## Items', '']
    for it in items + GENERIC:
        out += [f"### {it['id']} ({it['kind']}{', decisive' if it.get('decisive') else ''})", '',
                f"Criterion: {it['criterion']}", '']
        if it.get('anchor_0') or it.get('anchor_1'):
            out += [f"Anchor 0 (scores 0): {it.get('anchor_0', '')}", '', f"Anchor 1 (scores 1): {it.get('anchor_1', '')}", '']
        if it.get('evidence'):
            out += [f"Prefix evidence: {it['evidence']}", '']
        out += [f"Not applicable (null) when: {it.get('na', 'never')}", '']
    spec = [{'id': it['id'], 'kind': it['kind'], 'decisive': bool(it.get('decisive'))} for it in items] + GENERIC
    return '\n'.join(out), spec


def judge(arm, workers=6):
    src, jm = arm.split('@')
    ad = D / 'judgments' / arm.replace('@', '__')
    ad.mkdir(parents=True, exist_ok=True)
    logfile = D / 'logs' / f'calls-judge-{arm.replace("@", "__")}.jsonl'
    logfile.parent.mkdir(exist_ok=True)
    rub = {ctx: rubric_spec(src, ctx) for ctx in CONTEXTS}
    for ctx, (md, spec) in rub.items():
        (ad / f'rubric-{ctx}.md').write_text(md)
    batches = get(D / 'judge-batches.json')['batches']

    def one(b):
        ctx = b['context']
        md, spec = rub[ctx]
        ids = sorted(i['id'] for i in spec)
        js = [j for j in b['js'] if not (ad / f'{ctx}__s{j:03d}.json').exists()]
        for attempt in range(2):
            if not js:
                return
            text = '\n\n'.join([prompt('judge-v2.md'), '---', md, '---',
                                (ROOT / f'runs/keyturn-judge/inputs/prefix-{ctx}.md').read_text(), '---',
                                '# Candidates', ''] +
                               [(ROOT / f'runs/keyturn-judge/inputs/samples/{ctx}/s{j:03d}.md').read_text() for j in js])
            try:
                obj, raw, rec = claude(jm, text, logfile, f'judge/{arm}/{b["id"]}/a{attempt}')
            except Exception as e:  # noqa: BLE001
                print('FAIL', b['id'], e, flush=True)
                continue
            for g in obj.get('judgments', []):
                sid = str(g.get('sample', ''))
                m = re.search(r's(\d{3})', sid)
                if not m or int(m.group(1)) not in js:
                    continue
                j = int(m.group(1))
                items = g.get('items', {})
                ok = (sorted(items) == ids and all(isinstance(items[k], dict) and items[k].get('score') in (0, 1, None)
                                                   for k in ids))
                if ok:
                    put(ad / f'{ctx}__s{j:03d}.json', {'sample': f'{ctx}__s{j:03d}', 'items': items,
                                                       'summary': g.get('summary', ''), 'batch': b['id'],
                                                       'attempt': attempt, 'batch_size': len(js)})
            js = [j for j in js if not (ad / f'{ctx}__s{j:03d}.json').exists()]
        if js:
            put(ad / f'missing-{b["id"]}.json', {'at': now(), 'js': js})
            print('MISSING', b['id'], js, flush=True)
        else:
            print('DONE', b['id'], flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, batches))


# ---------------------------------------------------------------- analysis
def score_of(items, spec):
    return sum(WEIGHTS[(i['kind'], i['decisive'])] * {1: 1, 0: -1, None: 0}[items[i['id']]] for i in spec)


def decisive_label(items, spec, kind):
    s = [items[i['id']] for i in spec if i['decisive'] and i['kind'] == kind]
    if not s:
        return None
    return 0 if 0 in s else (1 if all(x == 1 for x in s) else None)


def wauc(rows):
    """rows: (score, y, w). Weighted Mann-Whitney AUC (ties 1/2)."""
    pos = [(s, w) for s, y, w in rows if y == 1]
    neg = [(s, w) for s, y, w in rows if y == 0]
    den = sum(a for _, a in pos) * sum(b for _, b in neg)
    if not den:
        return None
    return sum(a * b * ((s > t) + 0.5 * (s == t)) for s, a in pos for t, b in neg) / den


def analyze():
    sel = get(run_path('keyturn-bon') / 'selection.json')['selection']
    outcomes = {}
    for f in (ROOT / 'runs/keyturn-bon/trials').glob('*.json'):
        x = get(f)
        outcomes.setdefault((x['context'], x['candidate']), {'stratum': x['stratum'], 'r': []})['r'].append(x['reward'])
    weight = {}
    for (ctx, j), o in outcomes.items():
        s = sel[ctx]
        k = o['stratum']
        weight[(ctx, j)] = 1.0 if k == 'P' else s['sizes'][k] / len(s[k])
    # arms
    arms = {}
    old = get(run_path('keyturn-judge') / 'judge-labels.json')['labels']['p1']
    v3 = {ctx: rubric_spec('v3', ctx)[1] for ctx in CONTEXTS}
    arms['v3@haiku-judge-v1(p1)'] = {ctx: {int(j): v['items'] for j, v in old[ctx].items()} for ctx in CONTEXTS}
    specs = {'v3@haiku-judge-v1(p1)': v3}
    for ad in sorted((D / 'judgments').glob('*__*')):
        arm = ad.name.replace('__', '@')
        src = arm.split('@')[0]
        try:
            specs[arm] = {ctx: rubric_spec(src, ctx)[1] for ctx in CONTEXTS}
        except FileNotFoundError:
            continue
        arms[arm] = {}
        for f in ad.glob('*__s*.json'):
            g = get(f)
            ctx, j = f.stem.split('__s')
            arms[arm].setdefault(ctx, {})[int(j)] = {k: v['score'] for k, v in g['items'].items()}
    rng = random.Random(SEED)
    # common subset per context: candidates judged by every arm that judged any candidate of that context
    common = {}
    for ctx in CONTEXTS:
        sets = [set(lab[ctx]) for lab in arms.values() if lab.get(ctx)]
        common[ctx] = set.intersection(*sets) if sets else set()
    res = {}
    for arm, lab in arms.items():
        res[arm] = {}
        for ctx in CONTEXTS:
            spec = specs[arm][ctx]
            js = [j for (c, j) in outcomes if c == ctx]
            have = [j for j in js if j in lab.get(ctx, {})]
            rows, per = [], {}
            for j in have:
                sc = score_of(lab[ctx][j], spec)
                rs = [r for r in outcomes[(ctx, j)]['r'] if r is not None]
                per[j] = (sc, rs, weight[(ctx, j)], decisive_label(lab[ctx][j], spec, 'action'),
                          decisive_label(lab[ctx][j], spec, 'thinking'))
                rows += [(sc, int(r > 0), weight[(ctx, j)] / len(rs)) for r in rs]
            a = wauc(rows)
            # stratified bootstrap over candidates
            boots = []
            by = {}
            for j in have:
                by.setdefault(outcomes[(ctx, j)]['stratum'], []).append(j)
            for _ in range(1000):
                bs = []
                for k, lst in by.items():
                    for j in (rng.choice(lst) for _ in lst):
                        sc, rs, w, _, _ = per[j]
                        bs += [(sc, int(r > 0), w / len(rs)) for r in rs]
                v = wauc(bs)
                if v is not None:
                    boots.append(v)
            boots.sort()

            def rate(pred):
                num = sum(w * sum(r > 0 for r in rs) / len(rs) for sc, rs, w, act, th in per.values() if pred(act, th) and rs)
                den = sum(w for sc, rs, w, act, th in per.values() if pred(act, th) and rs)
                return (round(num / den, 3) if den else None, round(den, 1))

            item_dist = {}
            for it in spec:
                vals = [lab[ctx][j][it['id']] for j in have]
                item_dist[it['id']] = {'1': vals.count(1), '0': vals.count(0), 'null': vals.count(None)}
            crow = [(sc, int(r > 0), w / len(rs)) for j, (sc, rs, w, _, _) in per.items() if j in common[ctx] for r in rs]
            ca = wauc(crow)
            res[arm][ctx] = {
                'n_common': len(common[ctx] & set(have)), 'auc_common_weighted': None if ca is None else round(ca, 3),
                'n_candidates': len(have), 'n_expected': len(js), 'auc_weighted': None if a is None else round(a, 3),
                'auc_ci95': [round(boots[int(0.025 * len(boots))], 3), round(boots[int(0.975 * len(boots)) - 1], 3)] if len(boots) >= 500 else None,
                'auc_unweighted': None if a is None else round(wauc([(s, y, 1.0) for s, y, _ in rows]), 3),
                'pass_rate_action1': rate(lambda act, th: act == 1), 'pass_rate_action0': rate(lambda act, th: act == 0),
                'pass_rate_all': rate(lambda act, th: True),
                'degenerate_items': [k for k, v in item_dist.items() if len(have) and max(v.values()) >= 0.95 * len(have)],
                'item_dist': item_dist}
    # localization
    tasks = get(D / 'tasks.json')['episodes']
    loc = {}
    for f in sorted((D / 'localize').glob('*/*.json')):
        if f.name.endswith('.failed.json'):
            continue
        model = f.parent.name
        ep, rep = f.stem.split('__r')
        o = get(f)['output']
        kt = o.get('key_turn') or {}
        loc.setdefault(model, {}).setdefault(ep, []).append({
            'rep': int(rep), 'call': kt.get('call'), 'verdict': (o.get('sufficiency') or {}).get('verdict'),
            'class': (o.get('observability') or {}).get('class'), 'confidence': o.get('confidence'),
            'usable': o.get('usable_for_rubric'), 'decision': kt.get('decision', '')[:300]})
    loc_summary = {}
    for model, eps in loc.items():
        hits = [(e['name'], r['call'] in e['key_calls']) for e in tasks if e['gt'] for r in eps.get(e['name'], [])]
        loc_summary[model] = {'gt_hits': sum(h for _, h in hits), 'gt_runs': len(hits),
                              'gt_by_task': {e['name']: [r['call'] for r in eps.get(e['name'], [])] for e in tasks if e['gt']},
                              'datacenter': eps.get('datacenter'),
                              'extra_calls': {e['name']: [r['call'] for r in eps.get(e['name'], [])] for e in tasks if not e['gt']}}
    models = sorted(loc)
    agree = {}
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            pairs = [(loc[a][e['name']][0]['call'], loc[b][e['name']][0]['call']) for e in tasks
                     if e['name'] in loc[a] and e['name'] in loc[b]]
            agree[f'{a}-{b}'] = {'exact': sum(x == y for x, y in pairs), 'within1': sum(abs((x or -9) - (y or -99)) <= 1 for x, y in pairs),
                                 'n': len(pairs)}
    # cost/time
    cost = {}
    for lf in (D / 'logs').glob('*.jsonl'):
        for line in lf.read_text().split('\n'):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('error') or r.get('cost_usd') is None:
                continue
            stage = r['tag'].split('/')[0]
            key = f"{stage}/{r['model']}" if stage != 'judge' else f"judge/{r['tag'].split('/')[1]}"
            c = cost.setdefault(key, {'calls': 0, 'cost_usd': 0.0, 'wall_s': 0.0, 'input_tokens': 0, 'output_tokens': 0})
            c['calls'] += 1
            c['cost_usd'] += r['cost_usd']
            c['wall_s'] += r['wall_s']
            c['input_tokens'] += (r['input_tokens'] or 0) + (r['cache_creation_input_tokens'] or 0) + (r['cache_read_input_tokens'] or 0)
            c['output_tokens'] += r['output_tokens'] or 0
    for c in cost.values():
        c['mean_cost_usd'] = round(c['cost_usd'] / c['calls'], 4)
        c['mean_wall_s'] = round(c['wall_s'] / c['calls'], 1)
        c['cost_usd'] = round(c['cost_usd'], 3)
    metrics = {}
    for arm, v in res.items():
        for ctx, m in v.items():
            if m['auc_weighted'] is not None:
                metrics[f'{arm}|{ctx}|auc'] = m['auc_weighted']
    for model, s in loc_summary.items():
        metrics[f'localize|{model}|gt_hit_rate'] = round(s['gt_hits'] / s['gt_runs'], 3) if s['gt_runs'] else None
    put(D / 'result.json', {'at': now(), 'metrics': metrics, 'judge_arms': res, 'localization': loc_summary,
                            'localization_agreement': agree, 'localization_raw': loc, 'cost': cost})
    for arm, v in res.items():
        print(arm.ljust(34), '  '.join(f"{ctx}:{m['auc_weighted']}{m['auc_ci95']} n={m['n_candidates']}/{m['n_expected']} common={m['auc_common_weighted']}@{m['n_common']}"
                                       for ctx, m in v.items()))
    for model, s in loc_summary.items():
        print('LOC', model, s['gt_hits'], '/', s['gt_runs'], s['gt_by_task'], s['extra_calls'])
    print('AGREE', agree)
    print('COST', json.dumps(cost, indent=0))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prepare':
        prepare()
    elif cmd == 'gen':
        gen(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == 'astra-collect':
        astra_collect()
    elif cmd == 'judge':
        judge(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6)
    elif cmd == 'analyze':
        analyze()
