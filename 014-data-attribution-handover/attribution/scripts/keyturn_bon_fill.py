"""Archive null-reward trials of a continuation run so the next worker pass reruns them with the same seed.

    keyturn_bon_fill.py <run>          (run = e.g. keyturn-grpo-eval/base-heldout-bon)

Moves trials/<id>.json and jobs/<id>/ to recovery/<id>-<ns>.marker.json and recovery/<id>-<ns>/, and writes
recovery/<id>-<ns>.json with the reason. Previously archived attempts are kept; nothing is deleted.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402


def main(rid):
    dest = run_path(rid)
    moved = []
    for marker in sorted((dest / 'trials').glob('*.json')):
        r = get(marker)
        if r.get('reward') is not None:
            continue
        tag = f"{r['id']}-{time.time_ns()}"
        rec = dest / 'recovery'
        rec.mkdir(parents=True, exist_ok=True)
        jobdir = dest / 'jobs' / r['id']
        if jobdir.exists():
            jobdir.rename(rec / tag)
        marker.rename(rec / f'{tag}.marker.json')
        put(rec / f'{tag}.json', {'at': now(), 'reason': f"reward null (exception {r.get('exception')})",
                                  'policy': 'same-seed rerun once; a repeat null of the same kind counts as 0 '
                                            '(pre-registered in runs/keyturn-grpo-eval/run.json)'})
        moved.append(r['id'])
    print('ARCHIVED', len(moved), moved)


if __name__ == '__main__':
    main(sys.argv[1])
