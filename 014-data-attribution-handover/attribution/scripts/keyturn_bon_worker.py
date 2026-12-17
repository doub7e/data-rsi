"""keyturn_bon worker that also treats sandbox-pod preemption as an infrastructure failure.

Run 2026-12-09 lost CPU sandbox pods to RunAI preemption ("was preempted by workload ...").
Harbor then failed with AddTestsDirError / RuntimeError and reward None, which
audit_eval.infra_failure did not recognise, so no same-seed rerun happened.
A preempted pod can never yield a reward (the verifier needs that pod), so the
only effect of this patch is that such trials are archived and rerun from scratch
with the same seed, like every other infrastructure interruption.

    python keyturn_bon_worker.py <run-id> run
    python keyturn_bon_worker.py <run-id> recover   # archive existing preempted markers (worker stopped)
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_eval  # noqa: E402
from common import ROOT, get, now, put, run_path  # noqa: E402

PREEMPTED = re.compile(r'pods "ota-native-[0-9a-f]+-\d+-\d+" not found'
                       r'|unable to upgrade connection: container not found'
                       r'|cannot exec into a container in a completed pod')
_base = audit_eval.infra_failure


def preempted(result):
    if result.get('reward') is not None or not result.get('trial_dir'):
        return False
    return any(PREEMPTED.search(p.read_text(errors='replace'))
               for p in (ROOT / result['trial_dir']).glob('attempts/*/trial.log'))


def infra_failure(result):
    # 2026-12-09 15:40 UTC: a sandbox that never started (EnvironmentStartTimeoutError: the CPU cluster was full; no
    # agent call was made) is an infrastructure failure too, so it is retried with the same seed in the same pass.
    return _base(result) or preempted(result) or result.get('exception') == 'EnvironmentStartTimeoutError'



def recover(rid):
    """Move markers + job trees of preempted trials to recovery/ so the next worker reruns them (same seed)."""
    dest = run_path(rid)
    moved = []
    for marker in sorted((dest / 'trials').glob('*.json')):
        r = get(marker)
        if not preempted(r):
            continue
        tag = f"{r['id']}-{__import__('time').time_ns()}"
        target = dest / 'recovery' / tag
        target.parent.mkdir(parents=True, exist_ok=True)
        jobdir = dest / 'jobs' / r['id']
        if jobdir.exists():
            jobdir.rename(target)
        marker.rename(dest / 'recovery' / f'{tag}.marker.json')
        put(dest / 'recovery' / f'{tag}.json', {
            'at': now(), 'reason': f"sandbox pod preempted (exception {r.get('exception')}, reward null)",
            'policy': 'infrastructure interruption: same seed rerun from scratch; archived attempt kept'})
        moved.append(r['id'])
    print('RECOVERED', len(moved), moved)


if __name__ == '__main__':
    rid, cmd = sys.argv[1], sys.argv[2]
    if cmd == 'recover':
        recover(rid)
    elif cmd == 'run':
        audit_eval.infra_failure = infra_failure   # run_trial looks this global up at call time
        import keyturn_bon
        keyturn_bon.run(rid)
    else:
        raise SystemExit(f'unknown command {cmd}')
