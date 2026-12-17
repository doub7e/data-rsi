"""keyturn-offline-fix (2026-12-11): copy of scratch_eval_analysis_all.py with the offline-fix arms added.
tfix = keyturn-trajgrpo-fix (grpo_fix objective, 1 epoch), rft = keyturn-trajrft (SFT on passing trajectories, 1 epoch),
traj-ep1 = keyturn-trajgrpo epoch-1 adapter (original objective). All three on 24 tasks; earlier arms reused as they are.
Contrasts of the earlier analysis are kept, so its numbers can be checked against runs/keyturn-scratch-eval/result-all.json.

    scratch_eval_analysis_fix.py [out]     default runs/keyturn-offline-fix/result.json

Same statistics as scratch_eval.analyze (task-level pass rates, task-equal means, paired task bootstrap 4000 draws,
2.5/97.5 percentiles), same seed, one rng per contrast so that adding a contrast does not change the others.
Outcomes: trials/<id>.json reward (all null rewards were rerun under the 2026-12-10 amendment; a remaining null is excluded
and counted in 'null').
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

ARMS = ('base', 'a', 'b', 'traj', 'a-ep1', 'b-ep1', 'bc', 'bc-ep1', 'tfix', 'rft', 'traj-ep1')
CONTRASTS = [('a', 'base'), ('b', 'base'), ('traj', 'base'), ('a', 'traj'), ('b', 'traj'), ('b', 'a'),
             ('a-ep1', 'base'), ('b-ep1', 'base'), ('a', 'a-ep1'), ('b', 'b-ep1'),
             ('bc', 'b'), ('bc', 'base'), ('bc-ep1', 'b-ep1'), ('bc-ep1', 'base'), ('bc', 'bc-ep1'),
             # keyturn-offline-fix (pre-registered: E2 uses tfix-base and tfix-traj-ep1 on held-out tasks)
             ('tfix', 'base'), ('tfix', 'traj-ep1'), ('rft', 'base'), ('rft', 'tfix'), ('rft', 'traj-ep1'),
             ('traj-ep1', 'base'), ('traj', 'traj-ep1'), ('tfix', 'traj')]


def main(out=None):
    p = get(run_path(se.rid('base')) / 'plan.json')
    split = {t['task']: t['split'] for t in p['tasks']}
    ys = {arm: se.outcomes(arm, adjudicate=False) for arm in ARMS if (run_path(se.rid(arm)) / 'trials').exists()}
    rows = {}
    for task, sp in split.items():
        r = {'split': sp}
        for arm, oc in ys.items():
            if task not in oc:
                continue
            vals = list(oc[task].values())
            have = [y for y in vals if y is not None]
            r[arm] = {'n': len(have), 'pass': sum(y == 1.0 for y in have), 'null': len(vals) - len(have),
                      'rate': round(sum(y == 1.0 for y in have) / len(have), 4) if have else None}
        rows[task] = r
    summary = {}
    for sp in ('train', 'heldout', 'all'):
        ts = [t for t in rows if sp == 'all' or rows[t]['split'] == sp]
        for arm in ys:
            rs = [rows[t][arm] for t in ts if arm in rows[t] and rows[t][arm]['rate'] is not None]
            if rs and len(rs) == len(ts):
                summary[f'{sp}|{arm}'] = {'tasks': len(rs), 'mean_rate': round(sum(x['rate'] for x in rs) / len(rs), 4),
                                          'pooled': [sum(x['pass'] for x in rs), sum(x['n'] for x in rs)],
                                          'null': sum(x['null'] for x in rs)}
        for x, y in CONTRASTS:
            pair = [t for t in ts if x in rows[t] and y in rows[t] and rows[t][x]['rate'] is not None
                    and rows[t][y]['rate'] is not None]
            if pair and len(pair) == len(ts):
                rng = random.Random(f'20261210-{sp}-{x}-{y}')
                d = [rows[t][x]['rate'] - rows[t][y]['rate'] for t in pair]
                boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(4000))
                summary[f'{sp}|{x}-{y}'] = {'tasks': len(pair), 'mean_diff': round(sum(d) / len(d), 4),
                                            'ci95_task_bootstrap': [round(boot[100], 4), round(boot[3899], 4)],
                                            'wins': sum(v > 0 for v in d), 'losses': sum(v < 0 for v in d)}
    done = {arm: get(run_path(se.rid(arm)) / 'state.json').get('state') for arm in ys}
    complete = {}                         # a worker skips a trial that raised without writing a marker: compare id sets
    for arm in ys:
        d = run_path(se.rid(arm))
        planned = {it['id']: it['seed'] for it in get(d / 'plan.json')['items']}
        have = {f.stem: get(f) for f in (d / 'trials').glob('*.json')}
        complete[arm] = {'planned': len(planned), 'have': len(have),
                         'missing': sorted(set(planned) - set(have)), 'extra': sorted(set(have) - set(planned)),
                         'seed_mismatch': sorted(i for i, x in have.items() if i in planned and x.get('seed') != planned[i]),
                         'null': {i: x.get('exception') for i, x in sorted(have.items()) if x.get('reward') is None}}
        c = complete[arm]
        if c['missing'] or c['extra'] or c['seed_mismatch'] or c['null']:
            print('INCOMPLETE', arm, {k: v for k, v in c.items() if v and k not in ('planned', 'have')})
    metrics = {k.replace('|', '_'): v.get('mean_rate', v.get('mean_diff')) for k, v in summary.items()}
    out = Path(out) if out else run_path('keyturn-offline-fix') / 'result.json'
    put(out, {'at': now(), 'arms_state': done, 'completeness': complete, 'metrics': metrics, 'summary': summary, 'tasks': rows,
              'note': 'one rng per contrast (seed string 20261210-<split>-<x>-<y>); CIs for base/a/b contrasts can differ in '
                      'the third decimal from result.json, which used one shared rng'})
    for k, v in summary.items():
        print(k.ljust(24), v)
    print('arms state', done)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else None)
