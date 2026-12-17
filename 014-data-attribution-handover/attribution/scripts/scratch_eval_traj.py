"""Fourth arm of keyturn-scratch-eval: the trajectory-level (ordinary) GRPO model runs/keyturn-trajgrpo/out/merged.

    scratch_eval_traj.py plan     copy the frozen base plan (same items, tasks and seeds) to runs/keyturn-scratch-eval-traj/
    scratch_eval_traj.py run      (RunAI CPU worker) run all trials against the serve found by $AUDIT_SERVE_POD_PREFIX
Separate file so that scripts/scratch_eval.py, imported by the running base/a/b workers, stays unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

ARM = 'traj'


def plan():
    src, dest = run_path(se.rid('base')), run_path(se.rid(ARM))
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    p = get(src / 'plan.json')
    p.update(created_at=now(), harness=se.rid(ARM), arm=ARM, copied_from=str(src / 'plan.json'))
    put(dest / 'plan.json', p)
    put(dest / 'evaluation-plan.json', get(src / 'evaluation-plan.json'))
    put(dest / 'state.json', {'state': 'planned', 'stage': 'rollouts', 'updated_at': now()})
    print('PLANNED', len(p['items']), 'trials (same items and seeds as base)')


if __name__ == '__main__':
    {'plan': plan, 'run': lambda: se.run(ARM)}[sys.argv[1]]()
