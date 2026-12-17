"""Arms of keyturn-scratch-eval for the offline-GRPO fixes (2026-12-11, analysis run keyturn-offline-fix):
    tfix      keyturn-trajgrpo-fix (trajectory GRPO, grpo_fix objective, 1 epoch)
    rft       keyturn-trajrft (SFT on the passing trajectories only, 1 epoch)
    traj-ep1  keyturn-trajgrpo epoch-1 adapter (original objective; control for the epoch count)
All three: all 24 tasks x 16, same items and seeds as base.

    scratch_eval_extra3.py plan <arm>    copy the frozen base plan
    scratch_eval_extra3.py run <arm>     (RunAI CPU worker) run all trials against the serve found by $AUDIT_SERVE_POD_PREFIX
Copy of scratch_eval_extra2.py (B-center arms), which stays unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

MODEL = {'tfix': 'runs/keyturn-trajgrpo-fix/out/merged', 'rft': 'runs/keyturn-trajrft/out/merged',
         'traj-ep1': 'runs/keyturn-trajgrpo/out/merged-epoch1'}
HELDOUT_ONLY = {'tfix': False, 'rft': False, 'traj-ep1': False}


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
