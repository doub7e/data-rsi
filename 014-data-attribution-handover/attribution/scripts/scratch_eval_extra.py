"""Extra arms of keyturn-scratch-eval: the epoch-1 checkpoints of the key-turn GRPO runs, held-out tasks only.

    scratch_eval_extra.py plan <arm>    copy the frozen base plan restricted to the 9 held-out tasks (same items and seeds)
    scratch_eval_extra.py run <arm>     (RunAI CPU worker) run all trials against the serve found by $AUDIT_SERVE_POD_PREFIX
Arms: a-ep1 (runs/keyturn-grpo-a/out/merged-epoch1, 11 of 33 steps), b-ep1 (runs/keyturn-grpo-b/out/merged-epoch1, 10 of 30).
Separate file so that scripts/scratch_eval.py, imported by the running workers, stays unchanged.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

MODEL = {'a-ep1': 'runs/keyturn-grpo-a/out/merged-epoch1', 'b-ep1': 'runs/keyturn-grpo-b/out/merged-epoch1'}


def plan(arm):
    src, dest = run_path(se.rid('base')), run_path(se.rid(arm))
    assert not (dest / 'plan.json').exists(), 'plan is frozen'
    p = get(src / 'plan.json')
    held = {t['task'] for t in p['tasks'] if t['split'] == 'heldout'}
    items = [x for x in p['items'] if x['task'] in held]
    p.update(created_at=now(), harness=se.rid(arm), arm=arm, model=MODEL[arm], copied_from=str(src / 'plan.json'),
             items=items, tasks=[t for t in p['tasks'] if t['task'] in held], subset='heldout only')
    put(dest / 'plan.json', p)
    ev = get(src / 'evaluation-plan.json')
    ids = {x['id'] for x in items}
    ev['jobs'] = [j for j in ev['jobs'] if j['id'] in ids]
    assert len(ev['jobs']) == len(items) == 144, (len(ev['jobs']), len(items))
    put(dest / 'evaluation-plan.json', ev)
    put(dest / 'state.json', {'state': 'planned', 'stage': 'rollouts', 'updated_at': now()})
    print('PLANNED', arm, len(items), 'held-out trials (same items and seeds as base)')


if __name__ == '__main__':
    cmd, arm = sys.argv[1], sys.argv[2]
    assert arm in MODEL
    {'plan': lambda: plan(arm), 'run': lambda: se.run(arm)}[cmd]()
