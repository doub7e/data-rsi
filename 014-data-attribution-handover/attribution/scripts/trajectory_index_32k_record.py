"""Record the finished 32K-patched trajectory index on the board.

    trajectory_index_32k_record.py   (after trajectory_index_32k.py finalize)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import get, now, put, run_path  # noqa: E402

RUN = 'trajectory-index-32k'


def main():
    d = run_path(RUN)
    man = get(d / 'factors' / 'manifest.json')
    plan = get(d / 'truncation-plan.json')['summary']
    ver = get(d / 'truncation-verify.json')
    rep = [x for p in (0, 1) for x in get(d / f'reproduction-check-{p}.json')['rows']]
    patched = [x for s in man['shards'] for x in get(d / 'factors' / Path(s['file']).with_suffix('.json').name)['records']
               if x.get('patched')]
    assert len(patched) == plan['affected_rows'] == man['metadata']['patch']['rows']
    r = get(d / 'run.json')
    r['metrics'] = {'rows': plan['rows'], 'patched_rows': len(patched), 'kept_target_token_share': plan['kept_share'],
                    'lf_verify_rows': ver['sampled_rows'], 'lf_verify_mismatches': ver['mismatches'],
                    'reproduction_rows': len(rep), 'reproduction_min_cosine': min(x['global_cosine'] for x in rep),
                    'patched_nll_mean': sum(x['nll'] for x in patched) / len(patched),
                    'base_nll_mean_same_rows': sum(x['base_nll'] for x in patched) / len(patched),
                    'shards': len(man['shards'])}
    have = {a['path'] for a in r.get('artifacts', [])}
    for label, path in [('修补后索引 manifest', f'runs/{RUN}/factors/manifest.json'),
                        ('重新打分（runs/loop-attr-32k）', 'runs/loop-attr-32k/ranking-comparison.json')]:
        if path not in have:
            r['artifacts'].append({'label': label, 'path': path})
    r['status'] = 'succeeded'
    r['finished_at'] = now()
    put(d / 'run.json', r)
    put(d / 'state.json', {'state': 'succeeded', 'stage': 'finalized_and_rescored', 'updated_at': now(),
                           'finished_at': r['finished_at']})
    print('RECORDED', r['metrics'])


if __name__ == '__main__':
    main()
