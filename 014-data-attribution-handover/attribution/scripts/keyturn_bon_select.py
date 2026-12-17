"""Stratified choice of key-turn candidates to continue in the environment, and the offline Best-of-N analysis.

Design (frozen in runs/keyturn-bon/design.json before any judge label is read):
  pool      the 192 on-policy candidates of each context (runs/keyturn-probe samples)
  stratum P candidates the judge (rubric v3, pass p1) labels decisive-action 1, or the regex rubric v2 labels 1:
            all continued, REPS_P continuations each (1 if the stratum has more than CAP_P candidates)
  stratum N the rest, split by the judge's decisive-action label (null / 0): N_PER_SUB drawn from each
            (seeded; a shortfall in one goes to the other), 1 continuation each
  p_j       per-candidate verifier pass probability: mean of its continuations if continued, else the mean of the
            continued candidates of its sub-stratum (stratified estimate)
  BoN       for scorer S and N: expected p of the candidate with the highest S among N drawn uniformly without
            replacement from the pool, ties broken uniformly at random (exact, closed form); random = mean p_j
  CI        bootstrap over continued candidates within strata (2000 draws), paired across scorers
  (a candidate whose every continuation lost its reward to infrastructure is treated as not continued)

    keyturn_bon_select.py design              -> runs/keyturn-bon/design.json
    keyturn_bon_select.py select              -> runs/keyturn-bon/selection.json, plan.json, specs/
    keyturn_bon_select.py analyze             -> runs/keyturn-bon-analysis/result.json, result.txt
"""
import json
import random
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402
from keyturn_bon import CONTEXTS, PROBE, SEED_BASE, check_history, origin, recorded  # noqa: E402

RUN = 'keyturn-bon'
JUDGE = 'keyturn-judge'
SEED = 20261210
REPS_P = 2
CAP_P = 40
N_PER_SUB = 12
NS = [1, 2, 4, 8, 16]
BOOT = 2000


def design():
    put(run_path(RUN) / 'design.json', {'at': now(), 'frozen_before': 'any keyturn-judge label is read',
                                        'definition': __doc__, 'seed': SEED, 'reps_p': REPS_P, 'cap_p': CAP_P,
                                        'n_per_sub': N_PER_SUB, 'Ns': NS, 'bootstrap': BOOT})
    print('DESIGN written')


def strata():
    regex = get(run_path(PROBE) / 'labels.json')['contexts']
    judge = get(run_path(JUDGE) / 'judge-labels.json')['labels']['p1']
    out = {}
    for ctx in CONTEXTS:
        rx = {r['j']: r['label'] for r in regex[ctx]['rows']}
        jd = {int(j): v for j, v in judge[ctx].items()}
        assert sorted(jd) == list(range(192)), f'{ctx}: judge labels missing {sorted(set(range(192)) - set(jd))}'
        P = [j for j in range(192) if jd[j]['action'] == 1 or rx[j] == 1]
        rest = [j for j in range(192) if j not in P]
        out[ctx] = {'P': P, 'Nnull': [j for j in rest if jd[j]['action'] is None],
                    'N0': [j for j in rest if jd[j]['action'] == 0], 'regex': rx, 'judge': jd}
    return out


def select():
    rng = random.Random(SEED)
    st = strata()
    sel, items = {}, []
    dest = run_path(RUN)
    for ci, ctx in enumerate(CONTEXTS):
        s = st[ctx]
        reps = REPS_P if len(s['P']) <= CAP_P else 1
        a, b = s['Nnull'][:], s['N0'][:]
        na = min(len(a), N_PER_SUB + max(0, N_PER_SUB - len(b)))
        nb = min(len(b), 2 * N_PER_SUB - na)
        drawn = {'Nnull': sorted(rng.sample(a, na)), 'N0': sorted(rng.sample(b, nb))}
        sel[ctx] = {'P': s['P'], 'reps_P': reps, **drawn,
                    'sizes': {'P': len(s['P']), 'Nnull': len(a), 'N0': len(b)}}
        calls_dir, k, c = origin(ctx)
        check_history(calls_dir, k)
        prefix = [recorded(calls_dir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(calls_dir / f'call-{k:05d}.json')['request']['messages'][-1]['content']
        task = get(run_path('eval-coldstart-chatml') / 'trials' / f"{ROOT.joinpath(c['origin_call']).parts[-6]}.json")['task'] \
            if False else None
        from keyturn_probe import TASKS
        task = next(get(run_path('eval-coldstart-chatml') / 'trials' / f"{t['trial']}.json")['task']
                    for t in TASKS if t['ctx'] == ctx)
        for stratum, js, nrep in (('P', s['P'], reps), ('Nnull', drawn['Nnull'], 1), ('N0', drawn['N0'], 1)):
            for j in js:
                smp = get(run_path(PROBE) / 'samples' / ctx / f's{j:03d}.json')
                canned = prefix + [{'source': f'runs/{PROBE}/samples/{ctx}/s{j:03d}.json', 'content': smp['text'],
                                    'finish': smp['finish_reason'], 'recorded_prompt': key_prompt}]
                spec = dest / 'specs' / f'{ctx}--s{j:03d}.json'
                put(spec, {'item': f'{ctx}--s{j:03d}', 'context': ctx, 'key_call': k, 'candidate': j,
                           'responses': canned})
                for rep in range(nrep):
                    items.append({'id': f'{ctx}--s{j:03d}--r{rep}', 'context': ctx, 'task': task, 'candidate': j,
                                  'rep': rep, 'stratum': stratum, 'kind': 'cand', 'key_call': k,
                                  'n_canned': len(canned),
                                  'seed': SEED_BASE + ci * 200_000_000 + j * 1_000_000 + rep * 100_000,
                                  'spec': str(spec.relative_to(ROOT))})
    items.sort(key=lambda i: (i['rep'], i['candidate'], CONTEXTS.index(i['context'])))
    put(dest / 'selection.json', {'at': now(), 'design': f'runs/{RUN}/design.json', 'selection': sel})
    put(dest / 'plan.json', {'created_at': now(), 'kind': 'main', 'definition': get(dest / 'design.json')['definition'],
                             'contexts': CONTEXTS, 'probe_run': PROBE, 'concurrency': 20, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': f"{i['id']} · {i['stratum']}",
                                                  'total_trials': 1} for i in items]})
    print('SELECTED', len(items), {c: v['sizes'] | {'run_P_reps': v['reps_P'], 'drawn_Nnull': len(v['Nnull']),
                                                     'drawn_N0': len(v['N0'])} for c, v in sel.items()})


def bon_expect(scores, p, N, rng=None):
    """E[p of the top-scored candidate among N drawn without replacement], ties uniform."""
    n = len(scores)
    levels = sorted(set(scores), reverse=True)
    total, above = 0.0, 0
    for L in levels:
        idx = [i for i, s in enumerate(scores) if s == L]
        m = len(idx)
        pr = (comb(n - above, N) - comb(n - above - m, N)) / comb(n, N)
        total += pr * sum(p[i] for i in idx) / m
        above += m
    return total


def auc(scores, ys):
    pos = [s for s, y in zip(scores, ys) if y == 1]
    neg = [s for s, y in zip(scores, ys) if y == 0]
    if not pos or not neg:
        return None
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def scorers(st):
    lab = lambda v: {1: 1, None: 0, 0: -1}[v]
    return {'judge_score': lambda j: st['judge'][j]['bon_score'],
            'judge_action': lambda j: lab(st['judge'][j]['action']),
            'regex_v2': lambda j: lab(st['regex'][j]),
            'random': lambda j: 0}


def pool_values(s, outcome, rng=None):
    """(candidate, p_j) for all 192 candidates of a context.  A continued candidate keeps the mean of its own
    continuations; every other member of its stratum (not drawn, or every continuation lost its reward) gets the
    mean over the stratum's continued candidates.  With rng the continued candidates are resampled with
    replacement within each stratum (stratum sizes stay fixed)."""
    pool, means = [], {}
    for k in ('P', 'Nnull', 'N0'):
        ran = [j for j in s[k] if j in outcome]
        assert ran or not s[k], f'stratum {k} has members but no continued candidate'
        if rng is not None and ran:
            ran = [rng.choice(ran) for _ in ran]
        own = [(j, sum(outcome[j]) / len(outcome[j])) for j in ran]
        means[k] = sum(m for _, m in own) / len(own) if own else None
        pool += own + [(j, means[k]) for j in s[k] if j not in outcome]
    return pool, means


def analyze():
    d = run_path(RUN)
    sel = get(d / 'selection.json')['selection']
    st = strata()
    trials = [get(f) for f in sorted((d / 'trials').glob('*.json'))]
    res, lines = {'contexts': {}}, []
    rng = random.Random(SEED + 1)
    for ctx in CONTEXTS:
        s, c = st[ctx], sel[ctx]
        outcome = {}
        for t in trials:
            if t['context'] == ctx and t.get('reward') is not None:
                outcome.setdefault(t['candidate'], []).append(int(t['reward'] == 1.0))
        missing = sum(1 for t in trials if t['context'] == ctx and t.get('reward') is None)
        assert set(outcome) <= set(c['P']) | set(c['Nnull']) | set(c['N0']), 'continued candidate outside selection'

        def curve(boot=None):
            pool, _ = pool_values(s, outcome, boot)
            assert len(pool) == 192
            pv = [m for _, m in pool]
            return {name: {N: bon_expect([f(j) for j, _ in pool], pv, N) for N in NS}
                    for name, f in scorers(s).items()}

        point = curve()
        boots = [curve(rng) for _ in range(BOOT)]

        def ci(fn):
            v = sorted(fn(b) for b in boots)
            return [round(v[int(0.025 * BOOT)], 4), round(v[int(0.975 * BOOT) - 1], 4)]

        cont = sorted(outcome)
        by_label = {}
        for name, key in (('judge_action', lambda j: s['judge'][j]['action']),
                          ('judge_thinking', lambda j: s['judge'][j]['thinking']),
                          ('regex_v2', lambda j: s['regex'][j])):
            tab = {}
            for j in cont:
                k = str(key(j))
                tab.setdefault(k, [0, 0])
                tab[k][0] += sum(outcome[j])
                tab[k][1] += len(outcome[j])
            by_label[name] = {k: {'pass': v[0], 'continuations': v[1], 'rate': round(v[0] / v[1], 4)}
                              for k, v in sorted(tab.items())}
        res['contexts'][ctx] = {
            'sizes': c['sizes'], 'continued_candidates': len(cont),
            'continuations': sum(len(v) for v in outcome.values()), 'missing_reward': missing,
            'pass_by_label': by_label,
            'strata_pass_mean': {k: (round(v, 4) if v is not None else None) for k, v in pool_values(s, outcome)[1].items()},
            'auc_judge_score_on_continuations': auc([s['judge'][j]['bon_score'] for j in cont for _ in outcome[j]],
                                                    [y for j in cont for y in outcome[j]]),
            'bon': {k: {str(N): round(v, 4) for N, v in d_.items()} for k, d_ in point.items()},
            'bon_minus_random_ci': {k: {str(N): ci(lambda b, k=k, N=N: b[k][N] - b['random'][N]) for N in NS}
                                    for k in ('judge_score', 'judge_action', 'regex_v2')},
            'judge_minus_regex_ci': {str(N): ci(lambda b, N=N: b['judge_score'][N] - b['regex_v2'][N]) for N in NS}}
        r = res['contexts'][ctx]
        lines.append(f"== {ctx}: continued {r['continued_candidates']} candidates / {r['continuations']} runs, missing reward {missing}")
        for name, tab in by_label.items():
            lines.append(f"  pass by {name}: " + ', '.join(f"{k}: {v['pass']}/{v['continuations']}" for k, v in tab.items()))
        lines.append(f"  stratum pass means {r['strata_pass_mean']}  AUC(judge score, continuations) {r['auc_judge_score_on_continuations']}")
        for name in ('random', 'regex_v2', 'judge_action', 'judge_score'):
            lines.append(f"  BoN {name:12s} " + '  '.join(f"N={N}: {point[name][N]:.3f}" for N in NS))
        lines.append('  judge_score - random 95% CI ' + '  '.join(f"N={N}: {r['bon_minus_random_ci']['judge_score'][str(N)]}" for N in NS))
    metrics = {f'{c}_{k}_N16': r['bon'][k]['16'] for c, r in res['contexts'].items()
               for k in ('random', 'regex_v2', 'judge_action', 'judge_score')}
    metrics.update({f'{c}_auc_judge': round(r['auc_judge_score_on_continuations'], 3)
                    for c, r in res['contexts'].items() if r['auc_judge_score_on_continuations'] is not None})
    put(run_path('keyturn-bon-analysis') / 'result.json', {'at': now(), 'design': f'runs/{RUN}/design.json',
                                                           'metrics': metrics, **res})
    (run_path('keyturn-bon-analysis') / 'result.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def prestart():
    """Candidates the regex rubric v2 labels 1 belong to stratum P whatever the judge says: plan their first
    continuation before the judge finishes.  select() later writes the full plan (same ids and seeds)."""
    dest = run_path(RUN)
    regex = get(run_path(PROBE) / 'labels.json')['contexts']
    from keyturn_probe import TASKS
    items = []
    for ci, ctx in enumerate(CONTEXTS):
        calls_dir, k, c = origin(ctx)
        check_history(calls_dir, k)
        prefix = [recorded(calls_dir / f'call-{i:05d}.json') for i in range(k)]
        key_prompt = get(calls_dir / f'call-{k:05d}.json')['request']['messages'][-1]['content']
        task = next(get(run_path('eval-coldstart-chatml') / 'trials' / f"{t['trial']}.json")['task']
                    for t in TASKS if t['ctx'] == ctx)
        for j in [r['j'] for r in regex[ctx]['rows'] if r['label'] == 1]:
            smp = get(run_path(PROBE) / 'samples' / ctx / f's{j:03d}.json')
            canned = prefix + [{'source': f'runs/{PROBE}/samples/{ctx}/s{j:03d}.json', 'content': smp['text'],
                                'finish': smp['finish_reason'], 'recorded_prompt': key_prompt}]
            spec = dest / 'specs' / f'{ctx}--s{j:03d}.json'
            put(spec, {'item': f'{ctx}--s{j:03d}', 'context': ctx, 'key_call': k, 'candidate': j, 'responses': canned})
            items.append({'id': f'{ctx}--s{j:03d}--r0', 'context': ctx, 'task': task, 'candidate': j, 'rep': 0,
                          'stratum': 'P', 'kind': 'cand', 'key_call': k, 'n_canned': len(canned),
                          'seed': SEED_BASE + ci * 200_000_000 + j * 1_000_000, 'spec': str(spec.relative_to(ROOT))})
    items.sort(key=lambda i: (i['candidate'], CONTEXTS.index(i['context'])))
    put(dest / 'plan.json', {'created_at': now(), 'kind': 'main-prestart', 'definition': get(dest / 'design.json')['definition'],
                             'contexts': CONTEXTS, 'probe_run': PROBE, 'concurrency': 20, 'items': items})
    put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': f"{i['id']} · P (regex)", 'total_trials': 1}
                                                 for i in items]})
    print('PRESTART', len(items))


if __name__ == '__main__':
    {'design': design, 'select': select, 'analyze': analyze, 'prestart': prestart}[sys.argv[1]]()
