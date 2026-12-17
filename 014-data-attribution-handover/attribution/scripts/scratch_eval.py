"""keyturn-scratch-eval: do the key-turn GRPO models solve the tasks better from scratch?

    scratch_eval.py plan             freeze the same plan for every arm in runs/keyturn-scratch-eval-<arm>/
    scratch_eval.py run <arm>        (RunAI CPU worker) run all trials of one arm against its own serve
    scratch_eval.py analyze          runs/keyturn-scratch-eval/result.json (and result-noadj.json)

Arms: base (released ColdStart-8B), a (runs/keyturn-grpo-a/out/merged), b (runs/keyturn-grpo-b/out/merged).
Tasks (OpenThoughts-TB-dev, native images): the 15 tasks whose key-turn contexts trained A/B ("train"), plus every other
TB-dev task with 0 < full passes < 4 in the 70x4 baseline runs/eval-coldstart-chatml ("heldout", 9 tasks). Each task
is run 16 times from call 0 with ProbeTerminus2 (configs/audit-eval.json sampling, contexts and timeouts); trial
(task, r) uses the same seed in every arm, so arms differ only by the served model.
Infrastructure failures (audit_eval.INFRA, sandbox preemption, EnvironmentStartTimeoutError) are rerun with the same seed
inside the pass (keyturn_bon_worker.infra_failure); other null rewards follow the null rule in the run.json.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, get, now, put, run_path  # noqa: E402

ARMS = ('base', 'a', 'b')
REPEATS = 16
SEED_BASE = 2026121000
CONCURRENCY = 32
BASELINE = run_path('eval-coldstart-chatml')


def rid(arm):
    return f'keyturn-scratch-eval-{arm}'


def task_lists():
    import keyturn_grpo_eval as ge
    train = sorted(c['task'] for c in ge.train_contexts())
    passes = {}
    for f in (BASELINE / 'trials').glob('*.json'):
        x = get(f)
        passes.setdefault(x['task'], []).append(x['reward'])
    assert len(passes) == 70 and all(len(v) == 4 for v in passes.values())
    mixed = sorted(t for t, v in passes.items() if 0 < sum(r == 1.0 for r in v) < 4)
    assert set(train) <= set(mixed), set(train) - set(mixed)
    held = [t for t in mixed if t not in train]
    return train, held, passes


def plan():
    train, held, passes = task_lists()
    items = []
    for k, task in enumerate(train + held):
        for r in range(1, REPEATS + 1):
            items.append({'id': f'{task[:13]}--r{r:02d}', 'task': task, 'repeat': r,
                          'split': 'train' if task in train else 'heldout',
                          'seed': SEED_BASE + (k * REPEATS + r) * 100000})
    assert len({i['id'] for i in items}) == len(items)
    tasks = [{'task': t, 'split': 'train' if t in train else 'heldout',
              'baseline_70x4': [passes[t].count(1.0), len(passes[t])]} for t in train + held]
    for arm in ARMS:
        dest = run_path(rid(arm))
        assert not (dest / 'plan.json').exists(), f'{rid(arm)}: plan is frozen'
        put(dest / 'plan.json', {'created_at': now(), 'harness': rid(arm), 'arm': arm, 'items': items, 'tasks': tasks,
                                 'repeats': REPEATS, 'concurrency': CONCURRENCY, 'definition': __doc__})
        put(dest / 'evaluation-plan.json', {'jobs': [{'id': i['id'], 'label': f"{i['task'][:13]} · r{i['repeat']}",
                                                      'total_trials': 1} for i in items]})
        put(dest / 'state.json', {'state': 'planned', 'stage': 'rollouts', 'updated_at': now()})
    print('PLANNED', len(train), 'train +', len(held), 'heldout tasks x', REPEATS, '=', len(items), 'trials per arm')


def run(arm):
    import audit_eval
    import keyturn_bon_worker
    audit_eval.infra_failure = keyturn_bon_worker.infra_failure   # run_trial looks this global up at call time
    audit_eval.CFG['concurrency'] = CONCURRENCY
    audit_eval.run(rid(arm))


def outcomes(arm, adjudicate=True):
    dest = run_path(rid(arm))
    adj = get(dest / 'adjudications.json') if adjudicate and (dest / 'adjudications.json').exists() else {}
    out = {}
    for f in (dest / 'trials').glob('*.json'):
        x = get(f)
        y = x['reward']
        if y is None and x['id'] in adj:
            y = adj[x['id']]['reward']
        out.setdefault(x['task'], {})[x['repeat']] = y
    return out


def analyze(adjudicate=True):
    rng = random.Random(20261210)
    p = get(run_path(rid('base')) / 'plan.json')
    split = {t['task']: t['split'] for t in p['tasks']}
    ys = {arm: outcomes(arm, adjudicate) for arm in ARMS if (run_path(rid(arm)) / 'trials').exists()}
    rows = {}
    for task, sp in split.items():
        r = {'split': sp}
        for arm, oc in ys.items():
            have = [y for y in oc.get(task, {}).values() if y is not None]
            r[arm] = {'n': len(have), 'pass': sum(y == 1.0 for y in have),
                      'null': sum(y is None for y in oc.get(task, {}).values()),
                      'rate': round(sum(y == 1.0 for y in have) / len(have), 4) if have else None}
        rows[task] = r
    summary = {}
    for sp in ('train', 'heldout', 'all'):
        ts = [t for t in rows if sp == 'all' or rows[t]['split'] == sp]
        for arm in ys:
            rs = [rows[t][arm] for t in ts if rows[t][arm]['rate'] is not None]
            if rs:
                summary[f'{sp}|{arm}'] = {'tasks': len(rs), 'mean_rate': round(sum(x['rate'] for x in rs) / len(rs), 4),
                                          'pooled': [sum(x['pass'] for x in rs), sum(x['n'] for x in rs)]}
        for x, y in (('a', 'base'), ('b', 'base'), ('b', 'a')):
            pair = [t for t in ts if x in ys and y in ys and rows[t][x]['rate'] is not None
                    and rows[t][y]['rate'] is not None]
            if pair:
                d = [rows[t][x]['rate'] - rows[t][y]['rate'] for t in pair]
                boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
                summary[f'{sp}|{x}-{y}'] = {'tasks': len(pair), 'mean_diff': round(sum(d) / len(d), 4),
                                            'ci95_task_bootstrap': [round(boot[100], 4), round(boot[3899], 4)],
                                            'wins': sum(v > 0 for v in d), 'losses': sum(v < 0 for v in d)}
    metrics = {k.replace('|', '_'): v.get('mean_rate', v.get('mean_diff')) for k, v in summary.items()}
    put(run_path('keyturn-scratch-eval') / ('result.json' if adjudicate else 'result-noadj.json'),
        {'at': now(), 'adjudicated': adjudicate, 'metrics': metrics, 'summary': summary, 'tasks': rows})
    for k, v in summary.items():
        print(k.ljust(22), v)


if __name__ == '__main__':
    cmd, arg = sys.argv[1], sys.argv[2:]
    if cmd == 'plan':
        plan()
    elif cmd == 'run':
        assert arg[0] in ARMS
        run(arg[0])
    elif cmd == 'analyze':
        analyze()
    elif cmd == 'analyze-noadj':
        analyze(False)
    else:
        raise SystemExit(f'unknown command {cmd}')
