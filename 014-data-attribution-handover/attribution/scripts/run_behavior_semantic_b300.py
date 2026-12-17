"""One allocated B300, two independent query sets and two recorded score runs."""
import subprocess
import os
import sys
from common import ROOT, finish, get, progress, run_path, state, put, now

RUN='behavior-scale-semantic-b300'
if __name__=='__main__':
    assert (run_path('behavior-scale-b300')/'complete.json').exists()
    families=('exception','verification')
    for i,f in enumerate(families):
        r=f'behavior-scale-{f}-b300'
        if '--brace-only' in sys.argv:
            assert (run_path(r)/'complete.json').exists()
            continue
        if not (run_path(r)/'complete.json').exists():
            state(RUN,'running','b300_'+f)
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts/job_entry.py'),r,
                            'behavior_scale_semantic_b300.py',f],check=True)
        result=get(run_path(r)/'result.json')
        if result['metrics']['heldout_pool']!=8461 or result['metrics']['full_trajectory_pool']!=9437:
            raise ValueError(f'Incomplete retrieval review for {f}')
        progress(RUN,i+1,3,'semantic_b300_stages',last_stage=r)
    brace='behavior-scale-brace-b300'
    dependencies=run_path('behavior-scale-brace-attribution')
    ready=(dependencies/'complete.json').is_file() and (dependencies/'query-tokens.json').is_file() and (dependencies/'scope-plan.json').is_file() and (run_path(brace)/'selection.json').is_file()
    if not ready:
        put(run_path(RUN)/'await-brace.json',{'at':now(),'completed_semantic_children':list(families)})
        state(RUN,'planned','two_semantic_children_finished_waiting_for_brace_h200')
        sys.exit(0)
    state(RUN,'running','b300_brace')
    if not (run_path(brace)/'complete.json').is_file():
        subprocess.run(['/bin/bash',str(ROOT/'scripts/run_behavior_scale_b300.sh')],
                       env={**os.environ,'BEHAVIOR_B300_RUN':brace},check=True)
    assert (run_path(brace)/'complete.json').is_file() and (run_path(brace)/'trajectory-rank-review.json').is_file()
    progress(RUN,3,3,'all_children_complete')
    finish(RUN,{'metrics':{'completed_experiments':3,'full_trajectories':9437,'heldout_trajectories':8461},
                'runs':[*[f'behavior-scale-{f}-b300' for f in families],brace]})
