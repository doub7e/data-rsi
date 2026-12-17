"""Protocol amendment (2026-12-10, approved by the user): verifier-side infrastructure failures are not outcomes.

    scratch_eval_refill.py <arm>     archive the null trials of runs/keyturn-scratch-eval-<arm> whose exception is a
                                     verifier infrastructure error, so the next worker pass reruns them with the same seed

Same archive layout as keyturn_bon_fill.py (recovery/<id>-<ns>.marker.json, recovery/<id>-<ns>/, recovery/<id>-<ns>.json);
nothing is deleted. Null trials with any other exception are left in place (they keep the pre-registered rule).
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scratch_eval as se  # noqa: E402
from common import get, now, put, run_path  # noqa: E402

VERIFIER_INFRA = {'VerifierTimeoutError', 'DownloadVerifierDirError'}


def main(arm):
    dest = run_path(se.rid(arm))
    moved, other = [], []
    for marker in sorted((dest / 'trials').glob('*.json')):
        r = get(marker)
        if r.get('reward') is not None:
            continue
        if r.get('exception') not in VERIFIER_INFRA:
            other.append((r['id'], r.get('exception')))
            continue
        tag = f"{r['id']}-{time.time_ns()}"
        rec = dest / 'recovery'
        rec.mkdir(parents=True, exist_ok=True)
        jobdir = dest / 'jobs' / r['id']
        if jobdir.exists():
            jobdir.rename(rec / tag)
        marker.rename(rec / f'{tag}.marker.json')
        put(rec / f'{tag}.json', {'at': now(), 'reason': f"reward null (exception {r.get('exception')})",
                                  'policy': 'protocol amendment 2026-12-10: verifier infrastructure failure '
                                            '(VerifierTimeoutError, DownloadVerifierDirError) -> same-seed rerun until a verdict'})
        moved.append(r['id'])
    print('ARCHIVED', len(moved), moved, 'OTHER_NULL', other)


if __name__ == '__main__':
    assert sys.argv[1] in se.ARMS + ('traj',)
    main(sys.argv[1])
