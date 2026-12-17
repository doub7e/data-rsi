"""keyturn-reward-2a: offline comparison of key-turn reward schemes (phase 2A, plans/keyturn-phase2.md).

    keyturn_reward2a.py prepare                 freeze prompts, write groups.json (context x stratum -> replies)
    keyturn_reward2a.py score <arm> <strata> [w] arm: d0 | full | prefix; strata comma-separated (or all)
    keyturn_reward2a.py analyze

A group = one prefix (context, key call K) x one stratum of replies sampled there, each continued once by the policy
that sampled it and graded by the original verifier:
  val       keyturn-val, 24 base replies (outcomes keyturn-val-bon)
  bt, a, b  keyturn-grpo-eval base-train / GRPO-A / GRPO-B, 16 replies on the 15 training prefixes
  ho-base, ho-a, ho-b   keyturn-grpo-eval, 24 replies on the 4 held-out prefixes (mlflow, flood, datacenter, css-retry)
Arms (Sonnet, one fixed random reply order per group, shared by all arms):
  d0      fork of a localize-v3 session that voted this K (score-direct-v1); val reuses keyturn-v3-eval o0 when the
          v3 follow-up session scored this K; no d0 on held-out prefixes (never localized with v3)
  full    fresh session, score-fresh-v1 + the complete original episode (all calls, final result)
  prefix  fresh session, score-fresh-v1 + only the messages the policy saw at call K
Only groups whose GRPO-eligible rows (not truncated, outcome not null) have both outcomes are scored; a stratum is
scored only after its outcomes are frozen (runs/keyturn-reward-2a/frozen-strata.json, written by hand once the
continuation run, its same-seed fill and any adjudication are complete). Refusals are recorded once, never retried.
full = the prefix text of the prefix arm + the original episode from call K on + the final result line, so both fresh
arms see identical history before K. GRPO strata (a, b, ho-a, ho-b) tell every arm that the replies come from an
updated policy that also continues them.
"""
import json
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path, sha  # noqa: E402
import keyturn_prompts as kp  # noqa: E402
import keyturn_v3 as v3  # noqa: E402
import keyturn_grpo_eval as ge  # noqa: E402
from keyturn_judge import clip, split_turn  # noqa: E402

RUN = 'keyturn-reward-2a'
D = run_path(RUN)
SEED = 20261209
VAL = run_path('keyturn-val')
BON1 = run_path('keyturn-val-bon')
GE = run_path('keyturn-grpo-eval')
PROMPTS = {'score-direct-v1.md': v3.D / 'prompts' / 'score-direct-v1.md',          # frozen copy used in phase 1
           'score-fresh-v1.md': ROOT / 'prompts' / 'keyturn' / 'score-fresh-v1.md'}
STRATA = ['val', 'bt', 'a', 'b', 'ho-base', 'ho-a', 'ho-b']
GE_ARM = {'bt': 'base-train', 'a': 'a', 'b': 'b', 'ho-base': 'base-heldout', 'ho-a': 'a', 'ho-b': 'b'}
HELD_EPISODE = {'mlflow': 'mlflow', 'flood': 'flood', 'datacenter': 'datacenter', 'css-retry': 'css'}
WHO = {False: ('The same policy', 'the policy'),
       True: ('An updated version of the policy (further trained from the policy that produced the material below)',
              'that updated policy')}
D0_UPDATED = [('The same policy has now produced', 'An updated version of the policy (further trained from the policy '
               'that produced this episode) has now produced'),
              ('continued by the policy until', 'continued by that updated policy until')]
MATERIAL = {
    'full': 'what the policy saw at call K (the task and calls 0..K-1 with their terminal outputs), followed by what '
            'happened from call K on in the original run: the original reply at call K, every later call with its '
            'terminal output, and the final result.',
    'prefix': 'what the policy saw at call K: the task and calls 0..K-1 with their terminal outputs. You are not shown '
              'the original call K or anything after it.'}


def prompt(name):
    return re.sub(r'<!--.*?-->\s*', '', (D / 'prompts' / name).read_text(), flags=re.S).strip()


# ---------------------------------------------------------------- groups
def prepare():
    (D / 'prompts').mkdir(parents=True, exist_ok=True)
    for name, src in PROMPTS.items():
        dst = D / 'prompts' / name
        if dst.exists():
            assert dst.read_text() == src.read_text(), f'frozen prompt {name} differs from source'
        else:
            shutil.copyfile(src, dst)
    put(D / 'prompts' / 'sha256.json', {n: sha(D / 'prompts' / n) for n in PROMPTS})
    if (D / 'groups.json').exists():
        print('groups frozen'); return
    v3ctx = {r['id']: r for r in v3.contexts()}
    groups = []
    for c in get(VAL / 'resample-plan.json')['contexts']:
        ctx, k = c['id'], c['key_call']
        groups.append({'id': f'{ctx}|val', 'ctx': ctx, 'stratum': 'val', 'K': k,
                       'replies': [f'runs/keyturn-val/samples/{ctx}/s{j:03d}.json' for j in range(c['n'])],
                       'outcomes': {'trials': 'runs/keyturn-val-bon/trials', 'adjudications': 'runs/keyturn-val-bon/adjudications.json'},
                       'prefix_md': f'runs/keyturn-val/inputs/prefix-{ctx}.md', 'episode_md': f'runs/keyturn-val/episodes/{ctx}.md',
                       'd0_session': d0_session(ctx, k), 'v3_k3': v3ctx.get(ctx, {}).get('k3')})
    for st_, arm in GE_ARM.items():
        plan = get(GE / f'{arm}-samples' / 'resample-plan.json')['contexts']
        for c in plan:
            if (c['split'] == 'heldout') != st_.startswith('ho-'):
                continue
            ctx, k = c['id'], c['key_call']
            held = c['split'] == 'heldout'
            groups.append({'id': f'{ctx}|{st_}', 'ctx': ctx, 'stratum': st_, 'K': k,
                           'replies': [f'runs/keyturn-grpo-eval/{arm}-samples/samples/{ctx}/s{j:03d}.json' for j in range(c['n'])],
                           'outcomes': {'trials': f'runs/keyturn-grpo-eval/{arm}-bon/trials',
                                        'adjudications': f'runs/keyturn-grpo-eval/{arm}-bon/adjudications.json'},
                           'prefix_md': (f'runs/keyturn-judge/inputs/prefix-{ctx}.md' if held
                                         else f'runs/keyturn-val/inputs/prefix-{ctx}.md'),
                           'episode_md': (f'runs/keyturn-prompts/episodes/{HELD_EPISODE[ctx]}.md' if held
                                          else f'runs/keyturn-val/episodes/{ctx}.md'),
                           'd0_session': None if held else d0_session(ctx, k)})
    for g in groups:
        for key in ('prefix_md', 'episode_md'):
            assert (ROOT / g[key]).exists(), (g['id'], g[key])
        n_msgs = len(re.findall(r'^## \[\d+\] ', (ROOT / g['prefix_md']).read_text(), flags=re.M))
        assert n_msgs == 2 * g['K'] + 1, (g['id'], n_msgs, g['K'])     # the prefix holds exactly calls 0..K-1
    put(D / 'groups.json', {'at': now(), 'seed': SEED, 'groups': groups})
    print('GROUPS', len(groups), {s: sum(g['stratum'] == s for g in groups) for s in STRATA})


def d0_session(ctx, k):
    """The most preferred localize-v3 session (Claude; Astra sessions cannot be forked) whose vote is k."""
    for m in v3.PREF:
        o = v3.loc_out(m, ctx)
        if m != 'astra' and o and (o['output'].get('key_turn') or {}).get('call') == k:
            return {'model': m, 'session_id': o['session_id']}
    return None


def groups():
    return get(D / 'groups.json')['groups']


def reply(path):
    return get(ROOT / path)


def n_tokens(s):
    t = s['completion_token_ids']
    return t if isinstance(t, int) else len(t)


def outcomes(g, adjudicate=True):
    """{j: 1.0 / 0.0 / None} for the replies of a group."""
    adj_f = ROOT / g['outcomes']['adjudications']
    adj = get(adj_f) if adjudicate and adj_f.exists() else {}
    out = {}
    for j in range(len(g['replies'])):
        f = ROOT / g['outcomes']['trials'] / f'{g["ctx"]}--s{j:03d}.json'
        if f.exists():
            x = get(f)
            y = x['reward']
            if y is None and x['id'] in adj:
                y = adj[x['id']]['reward']
            out[j] = y
    return out


def eligible(g, ys=None):
    ys = outcomes(g) if ys is None else ys
    return {j: ys[j] for j in ys if ys[j] is not None and reply(g['replies'][j])['finish_reason'] != 'length'}


def stratum_done(st_):
    f = D / 'frozen-strata.json'
    return st_ in (get(f)['strata'] if f.exists() else [])


def mixed(g):
    return len({int(y == 1.0) for y in eligible(g).values()}) == 2


# ---------------------------------------------------------------- rendering
def order(g):
    js = list(range(len(g['replies'])))
    key = f'{SEED}-{g["ctx"]}-0' if g['stratum'] == 'val' else f'{SEED}-{g["ctx"]}-{g["stratum"]}-0'
    random.Random(key).shuffle(js)       # val: identical to keyturn-v3-eval direct o0
    return js, {j: f'C{n + 1:02d}' for n, j in enumerate(js)}


def reply_md(s, label):
    thinking, rep = split_turn(s['text'], s['finish_reason'])
    return '\n'.join([f'## Reply {label}', '',
                      ('It was CUT OFF at the output limit.' if s['finish_reason'] == 'length' else 'It ended normally.'),
                      '', '### Reasoning', '', '````text', v3.clip_words(thinking, v3.DIRECT_CLIP_WORDS) or '(empty)', '````',
                      '', '### Visible reply', '', '````text', clip(rep) or '(empty)', '````', '',
                      '### Commands the harness would execute', ''] + v3.commands_md(s['text'], s['finish_reason']))


def replies_md(g):
    js, labels = order(g)
    return '\n\n'.join(reply_md(reply(g['replies'][j]), labels[j]) for j in js), labels


def updated(g):
    return g['stratum'] in ('a', 'b', 'ho-a', 'ho-b')


def full_material(g):
    """The prefix arm's text, then the original episode from call K on, then its final result line."""
    ep = (ROOT / g['episode_md']).read_text()
    at = ep.index(f'\n## Call {g["K"]}\n')
    result = next(line for line in ep.split('\n') if line.startswith('Final result:'))
    return ((ROOT / g['prefix_md']).read_text().rstrip() + '\n\n# What happened from call K on in the original run\n\n'
            + ep[at:].strip() + '\n\n## Final result of the original run\n\n' + result + '\n')


def text_for(arm, g):
    body, labels = replies_md(g)
    n = str(len(g['replies']))
    if arm == 'd0':
        head = prompt('score-direct-v1.md').replace('{K}', str(g['K'])).replace('{N}', n)
        if updated(g):
            for old, new in D0_UPDATED:
                assert head.count(old) == 1, old
                head = head.replace(old, new)
        return head + '\n\n---\n\n# Replies\n\n' + body, labels
    who, who_short = WHO[updated(g)]
    head = (prompt('score-fresh-v1.md').replace('{K}', str(g['K'])).replace('{N}', n)
            .replace('{MATERIAL_DESC}', MATERIAL[arm]).replace('{WHO}', who).replace('{WHO_SHORT}', who_short))
    material = full_material(g) if arm == 'full' else (ROOT / g['prefix_md']).read_text()
    return head + '\n\n---\n\n# Material\n\n' + material + '\n\n---\n\n# Replies\n\n' + body, labels


# ---------------------------------------------------------------- scoring
def claude(model, text, tag, resume=None):
    """One headless Claude CLI call (fork of `resume`, or a one-off session). A refusal raises at once."""
    kp.NEUTRAL.mkdir(parents=True, exist_ok=True)
    cmd = [kp.CLAUDE, '-p', '--model', kp.MODELS[model], '--tools', '', '--setting-sources', '', '--output-format', 'json',
           '--effort', 'high', '--system-prompt', kp.SYSTEM]
    cmd += ['--resume', resume, '--fork-session'] if resume else ['--no-session-persistence']
    last = None
    for attempt in range(3):
        t0 = time.time()
        try:
            p = subprocess.run(cmd, input=text, capture_output=True, text=True, cwd=kp.NEUTRAL, timeout=2400)
            d = json.loads(p.stdout)
        except Exception as e:  # noqa: BLE001
            last = f'{type(e).__name__}: {str(e)[:300]}'
            kp.log_call(D / 'logs' / 'calls.jsonl', {'tag': tag, 'attempt': attempt, 'error': last})
            time.sleep(20 * (attempt + 1))
            continue
        u = d.get('usage', {})
        rec = {'tag': tag, 'model': model, 'attempt': attempt, 'is_error': d.get('is_error'), 'session_id': d.get('session_id'),
               'resumed_from': resume, 'cost_usd': d.get('total_cost_usd'), 'wall_s': round(time.time() - t0, 1),
               'input_tokens': u.get('input_tokens'), 'cache_read_input_tokens': u.get('cache_read_input_tokens'),
               'cache_creation_input_tokens': u.get('cache_creation_input_tokens'), 'output_tokens': u.get('output_tokens'),
               'prompt_chars': len(text)}
        kp.log_call(D / 'logs' / 'calls.jsonl', rec)
        if d.get('is_error'):
            last = str(d.get('result'))[:300]
            if 'safeguards flagged' in last:
                raise RuntimeError('REFUSAL ' + last)
            time.sleep(20 * (attempt + 1))
            continue
        try:
            return kp.parse_json(d['result']), rec
        except Exception as e:  # noqa: BLE001
            last = f'unparseable: {e!r}'[:300]
            (D / 'unparsed').mkdir(parents=True, exist_ok=True)
            (D / 'unparsed' / f'{tag.replace("/", "_").replace("|", "_")}-{attempt}.txt').write_text(d.get('result') or '')
            # a safety-classifier stop comes back as an ordinary result (is_error False): never retry it
            low = (d.get('result') or '').lower()
            if 'safety classifier' in low or 'safeguards flagged' in low:
                raise RuntimeError('REFUSAL ' + (d.get('result') or '')[:300])
    raise RuntimeError(last)


def out_path(arm, g):
    return D / 'scores' / arm / f'{g["ctx"]}__{g["stratum"]}.json'


def check(obj, labels):
    ids = [r.get('id') for r in obj.get('replies', [])]
    assert sorted(ids) == sorted(labels.values()), f'replies {len(ids)} != {len(labels)}'
    assert all(isinstance(r.get('p_pass'), (int, float)) for r in obj['replies']), 'p_pass missing'


def reuse_v3(g, labels):
    """val stratum, d0: the phase-1 o0 call scored exactly this K, these replies and this order with the same prompt."""
    f = v3.D / 'direct' / f'{g["ctx"]}--o0.json'
    if g['stratum'] != 'val' or g.get('v3_k3') != g['K'] or not f.exists():
        return None
    x = get(f)
    if {int(j): lab for j, lab in x['labels'].items()} != labels:
        return None
    return x


def score(arm, strata, workers=6):
    assert arm in ('d0', 'full', 'prefix')
    strata = STRATA if strata == 'all' else strata.split(',')
    jobs = []
    for g in groups():
        if g['stratum'] not in strata:
            continue
        if not stratum_done(g['stratum']):
            print('WAIT stratum', g['stratum']); continue
        if not mixed(g):
            continue
        if arm == 'd0' and not g['d0_session']:
            continue
        jobs.append(g)

    def one(g):
        out = out_path(arm, g)
        if out.exists() or out.with_suffix('.failed.json').exists():
            return
        text, labels = text_for(arm, g)
        if arm == 'd0':
            x = reuse_v3(g, labels)
            if x:
                put(out, {'at': now(), 'arm': arm, 'reused_from': str((v3.D / 'direct' / f'{g["ctx"]}--o0.json').relative_to(ROOT)),
                          'session': g['d0_session'], 'labels': labels, 'output': x['output'], 'call': x.get('call')})
                print('REUSED', g['id'], flush=True); return
        try:
            if arm == 'd0':
                obj, rec = claude(g['d0_session']['model'], text, f'{arm}/{g["id"]}', resume=g['d0_session']['session_id'])
            else:
                obj, rec = claude('sonnet', text, f'{arm}/{g["id"]}')
            check(obj, labels)
        except Exception as e:  # noqa: BLE001
            put(out.with_suffix('.failed.json'), {'at': now(), 'error': str(e)[:500]})
            print('FAIL', arm, g['id'], str(e)[:120], flush=True); return
        put(out, {'at': now(), 'arm': arm, 'session': g['d0_session'] if arm == 'd0' else None, 'labels': labels,
                  'output': obj, 'call': rec})
        print('DONE', arm, g['id'], rec.get('cost_usd'), flush=True)

    print('JOBS', arm, len(jobs), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, jobs))


# ---------------------------------------------------------------- analysis
def scores_of(arm, g, kind='p_pass'):
    f = out_path(arm, g)
    if not f.exists():
        return None
    x = get(f)
    inv = {lab: int(j) for j, lab in x['labels'].items()}
    if kind == 'p_pass':
        return {inv[r['id']]: float(r['p_pass']) for r in x['output']['replies']}
    rk = x['output'].get('ranking') or []
    if sorted(rk) != sorted(inv):
        return None                                   # an incomplete ranking is reported as missing, not repaired
    return {inv[lab]: float(len(rk) - i) for i, lab in enumerate(rk)}


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** .5
    sy = sum((y - my) ** 2 for y in ys) ** .5
    if sy == 0:
        return None
    return 0.0 if sx == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def auc(xs, ys):
    pos = [x for x, y in zip(xs, ys) if y == 1]
    neg = [x for x, y in zip(xs, ys) if y == 0]
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def bon(sc, ys, k, rng, draws=4000):
    """Expected pass rate of picking the top-scored of k random replies (ties broken at random); all non-null rows."""
    js = [j for j in ys if j in sc]
    if len(js) < k:
        return None
    tot = 0
    for _ in range(draws):
        sub = rng.sample(js, k)
        top = max(sc[j] for j in sub)
        tot += ys[rng.choice([j for j in sub if sc[j] == top])] == 1.0
    return tot / draws


def r1_scores(g):
    """v1 rubric written by Sonnet, items judged by Haiku (keyturn-val); val stratum only, no API."""
    if g['stratum'] != 'val':
        return None
    import keyturn_val as kv
    try:
        _, spec = kv.rubric_spec('sonnet', g['ctx'])
    except FileNotFoundError:
        return None
    out = {}
    for j in range(len(g['replies'])):
        f = VAL / 'judgments' / 'sonnet__haiku' / f'{g["ctx"]}__s{j:03d}.json'
        if f.exists():
            out[j] = float(kp.score_of({k: v['score'] for k, v in get(f)['items'].items()}, spec))
    return out or None


def metrics_for(sc, g, ys, rng):
    """pearson, auc_eligible: GRPO-eligible rows (not truncated, outcome not null) - the primary population;
    auc_all, bon4, bon8: every row with a non-null outcome of the same (eligible-mixed) group."""
    el = eligible(g, ys)
    js = [j for j in el if j in sc]
    xs, yv = [sc[j] for j in js], [int(el[j] == 1.0) for j in js]
    nn = {j: y for j, y in ys.items() if y is not None and j in sc}
    ja = list(nn)
    return {'n': len(js), 'pass': sum(yv), 'pearson': pearson(xs, yv), 'auc_eligible': auc(xs, yv),
            'auc_all': auc([sc[j] for j in ja], [int(nn[j] == 1.0) for j in ja]),
            'bon4': bon(sc, nn, 4, rng), 'bon8': bon(sc, nn, 8, rng),
            'random_bon': sum(y == 1.0 for y in nn.values()) / len(nn) if nn else None}


def boot_mean(per_ctx, rng, n=4000):
    """per_ctx: {ctx: [values of its groups]}. Context-equal mean (a context's groups are averaged first); CI from
    resampling contexts; no CI from fewer than 2 contexts."""
    cm = {c: sum(vs) / len(vs) for c, vs in per_ctx.items() if vs}
    if not cm:
        return None
    ctxs = list(cm)
    res = {'mean': round(sum(cm.values()) / len(cm), 3), 'ci95': None, 'contexts': len(ctxs),
           'groups': sum(len(v) for v in per_ctx.values())}
    if len(ctxs) >= 2:
        bs = sorted(sum(cm[rng.choice(ctxs)] for _ in ctxs) / len(ctxs) for _ in range(n))
        res['ci95'] = [round(bs[int(.025 * n)], 3), round(bs[int(.975 * n) - 1], 3)]
    return res


METRICS = ('pearson', 'auc_eligible', 'auc_all', 'bon4', 'bon8')


def analyze():
    rng = random.Random(SEED)
    arms = {'d0': ('d0', 'p_pass'), 'd0-rank': ('d0', 'rank'), 'full': ('full', 'p_pass'), 'full-rank': ('full', 'rank'),
            'prefix': ('prefix', 'p_pass'), 'prefix-rank': ('prefix', 'rank')}
    per_group, pending = {}, sorted({g['stratum'] for g in groups() if not stratum_done(g['stratum'])})
    for g in groups():
        if not stratum_done(g['stratum']):
            continue
        ys = outcomes(g)
        if not mixed(g):
            continue
        row = {'ctx': g['ctx'], 'stratum': g['stratum'], 'd0_model': (g['d0_session'] or {}).get('model')}
        for name, (arm, kind) in arms.items():
            sc = scores_of(arm, g, kind)
            if sc is not None:
                row[name] = metrics_for(sc, g, ys, rng)
        r1 = r1_scores(g)
        if r1:
            row['r1'] = metrics_for(r1, g, ys, rng)
        sc_len = {j: float(n_tokens(reply(g['replies'][j]))) for j in range(len(g['replies']))}
        row['length'] = metrics_for(sc_len, g, ys, rng)              # diagnostic: longer = higher score
        row['failed'] = {a: get(out_path(a, g).with_suffix('.failed.json'))['error'][:200]
                         for a in ('d0', 'full', 'prefix') if out_path(a, g).with_suffix('.failed.json').exists()}
        per_group[g['id']] = row
    summary = {}
    names = list(arms) + ['r1', 'length']
    scopes = {'all': lambda r: True, **{s_: (lambda s_: lambda r: r['stratum'] == s_)(s_) for s_ in STRATA},
              'base-replies': lambda r: r['stratum'] in ('val', 'bt', 'ho-base'),
              'grpo-replies': lambda r: r['stratum'] in ('a', 'b', 'ho-a', 'ho-b')}
    for scope, keep in scopes.items():
        rows = [r for r in per_group.values() if keep(r)]
        for name in names:
            for m in METRICS:
                pc = {}
                for r in rows:
                    if name in r and r[name][m] is not None:
                        pc.setdefault(r['ctx'], []).append(r[name][m])
                b = boot_mean(pc, rng)
                if b:
                    summary[f'{scope}|{name}|{m}'] = b
        pc = {}
        for r in rows:
            pc.setdefault(r['ctx'], []).append(r['length']['random_bon'])
        b = boot_mean(pc, rng)
        if b:
            summary[f'{scope}|random|bon'] = b
    # d0 - x: "the phase-1 localization scoring pipeline (its own prompt and session) vs a fresh session"; *-sonnet
    # restricts to groups whose d0 session is Sonnet (same model as the fresh arms)
    pairs = [('full', 'prefix', None), ('d0', 'full', None), ('d0', 'prefix', None), ('d0', 'full', 'sonnet'),
             ('d0', 'prefix', 'sonnet'), ('d0', 'r1', None), ('full', 'r1', None), ('prefix', 'r1', None),
             ('d0-rank', 'd0', None), ('full-rank', 'full', None), ('prefix-rank', 'prefix', None)]
    for scope, keep in scopes.items():
        rows = [r for r in per_group.values() if keep(r)]
        for x, y, only in pairs:
            for m in ('pearson', 'auc_eligible'):
                pc = {}
                for r in rows:
                    if only and r['d0_model'] != only:
                        continue
                    if x in r and y in r and r[x][m] is not None and r[y][m] is not None:
                        pc.setdefault(r['ctx'], []).append(r[x][m] - r[y][m])
                b = boot_mean(pc, rng)
                if b:
                    d = [v for vs in pc.values() for v in vs]
                    b.update(wins=sum(v > 0 for v in d), losses=sum(v < 0 for v in d))
                    summary[f'{scope}|{x}-{y}{"-" + only if only else ""}|{m}'] = b
    calls = [json.loads(l) for l in open(D / 'logs' / 'calls.jsonl')] if (D / 'logs' / 'calls.jsonl').exists() else []
    metrics = {k.replace('|', '_'): v['mean'] for k, v in summary.items()
               if k.startswith('all|') and (k.endswith('|pearson') or k.endswith('|auc_eligible'))}
    metrics['api_cost_usd'] = round(sum(c.get('cost_usd') or 0 for c in calls), 2)
    metrics['groups_scored'] = len(per_group)
    put(D / 'result.json', {'at': now(), 'pending_strata': pending, 'weighting': 'context-equal; CI = context bootstrap',
                            'metrics': metrics, 'summary': summary, 'groups': per_group})
    print('pending strata:', pending)
    for k, v in summary.items():
        if k.startswith('all|') and (k.endswith('|pearson') or k.endswith('|auc_eligible')):
            print(k.ljust(40), v)


if __name__ == '__main__':
    cmd, arg = sys.argv[1], sys.argv[2:]
    if cmd == 'prepare':
        prepare()
    elif cmd == 'score':
        score(arg[0], arg[1], int(arg[2]) if len(arg) > 2 else 6)
    elif cmd == 'analyze':
        analyze()
