"""Arms of keyturn-scratch-eval for keyturn-grpo-b-center (B with the advantage divided by one pooled std instead of
the per-group std).

    scratch_eval_extra2.py plan <arm>    copy the frozen base plan (bc: all 24 tasks; bc-ep1: the 9 held-out tasks only;
                                         same items and seeds as base)
    scratch_eval_extra2.py run <arm>     (RunAI CPU worker) run all trials against the serve found by $AUDIT_SERVE_POD_PREFIX
Separate file so that scripts/scratch_eval_extra.py, imported by the running epoch-1 workers, stays unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

MODEL = {'bc': 'runs/keyturn-grpo-b-center/out/merged', 'bc-ep1': 'runs/keyturn-grpo-b-center/out/merged-epoch1'}
HELDOUT_ONLY = {'bc': False, 'bc-ep1': True}


def plan(arm):
    src, dest = run_path(se.rid('base')), run_path(se.rid(arm))
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    p = get(src / 'plan.json')
    ev = get(src / 'evaluation-plan.json')
    p.update(created_at=now(), harness=se.rid(arm), arm=arm, model=MODEL[arm], copied_from=str(src / 'plan.json'))
    if HELDOUT_ONLY[arm]:
        held = {t['task'] for t in p['tasks'] if t['split'] == 'heldout'}
        p.update(items=[x for x in p['items'] if x['task'] in held], tasks=[t for t in p['tasks'] if t['task'] in held],
                 subset='heldout only')
        ids = {x['id'] for x in p['items']}
        ev['jobs'] = [j for j in ev['jobs'] if j['id'] in ids]
    n = 144 if HELDOUT_ONLY[arm] else 384
    assert len(ev['jobs']) == len(p['items']) == n, (len(ev['jobs']), len(p['items']))
    put(dest / 'plan.json', p)
    put(dest / 'evaluation-plan.json', ev)
    put(dest / 'state.json', {'state': 'planned', 'stage': 'rollouts', 'updated_at': now()})
    print('PLANNED', arm, len(p['items']), 'trials (same items and seeds as base)')


if __name__ == '__main__':
    cmd, arm = sys.argv[1], sys.argv[2]
    assert arm in MODEL
    {'plan': lambda: plan(arm), 'run': lambda: se.run(arm)}[cmd]()
