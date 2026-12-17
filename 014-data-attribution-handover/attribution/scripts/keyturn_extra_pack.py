"""One query pack for a single gradient + 32K-rescore job: the hinted key turns (runs/keyturn-hint/query-pack.json) and the
on-policy css / css-retry key turns (runs/keyturn-probe-css/query-pack.json, if written).  The 32K solve of each query row
does not depend on the other rows (the damped index Gram is the same), so scoring the two packs together gives the same
scores as scoring them apart and saves one ~50 min solve.  Sample ids stay distinct (<ctx>__h### hinted, <ctx>__s###
on-policy); each analysis takes its samples from its own pack and only looks the rows up in runs/keyturn-extra-32k.

    keyturn_extra_pack.py   (CPU) -> runs/keyturn-extra/query-pack.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path, sha  # noqa: E402

SOURCES = ['keyturn-hint', 'keyturn-probe-css']


def main():
    samples, src, left = [], {}, []
    for r in SOURCES:
        f = run_path(r) / 'query-pack.json'
        if not f.exists():
            print('MISSING', f)
            continue
        pk = get(f)
        src[r] = {'pack_sha256': sha(f), 'n': len(pk['samples'])}
        samples += pk['samples']
        left += pk.get('act_scope_left_out', [])
    ids = [s['id'] for s in samples]
    assert len(set(ids)) == len(ids)
    out = run_path('keyturn-extra')
    out.mkdir(parents=True, exist_ok=True)
    put(out / 'query-pack.json', {'at': now(), 'definition': __doc__, 'sources': src, 'act_scope_left_out': left,
                                  'samples': samples})
    print('PACK keyturn-extra', len(samples), src)


if __name__ == '__main__':
    main()
