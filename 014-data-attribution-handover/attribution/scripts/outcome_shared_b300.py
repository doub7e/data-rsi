"""Recompute all frozen aggregate directions on the original B300 numerical profile."""
import sys
import os
from pathlib import Path
import numpy as np
import torch
import behavior_scale_b300 as core
from common import get,put,run_path,sha,state,finish
from tbv2_attribution import score,candidate_examples

def run(prefix):
    if prefix not in ('outcome-field-selection','outcome-quote','outcome-quote-support'):raise ValueError(prefix)
    core.RUN=prefix+'-b300';core.DEST=run_path(core.RUN)
    src=run_path(prefix+'-attribution');dest=core.DEST
    assert (src/'complete.json').exists()
    groups=get(src/'scope-plan.json')['aggregates']
    names=[g['id'] for g in groups]
    put(dest/'selection.json',{'source_run':src.name,'aggregate_ids':names,
        'rule':'All frozen H200 contrasts; compute query gradients on B300 from frozen tokens only.'})
    state(core.RUN,'running','b300_query_recomputation')
    torch.set_num_threads(4);torch.manual_seed(core.CFG.get('projection_seed',42))
    torch.backends.cuda.matmul.allow_tf32=False;core.require_cuda_profile(core.PROFILE)
    rows,spec,options=core.load_selection(None)
    manifest=get(core.INDEX/'manifest.json')
    query=core.gradients(rows,spec,manifest)
    factors,ledger=core.load_factors(manifest,run=core.RUN)
    ids=list(range(manifest['num_examples']));assert len(ids)==9437
    vals,stats=score(query,factors,ids,manifest['layers'],run=core.RUN,index_unit='trajectory',curvature_options=options)
    assert all(np.isfinite(v).all() for v in vals.values())
    f=dest/'scores.partial.npz';np.savez_compressed(f,trajectory_index=ids,query_id=names,**vals);os.replace(f,dest/'scores.npz')
    put(dest/'curvature-summary.json',{'stats':stats,'options':options,'n_trajectories':len(ids)})
    primary='action__'+('natural' if prefix=='outcome-field-selection' else ('sensitivity' if prefix.endswith('support') else 'observed'))+'__mean'
    j=names.index(primary);candidate_examples({k:v[[j]] for k,v in vals.items()},ids,[{'id':primary}],ledger=ledger,dest=dest)
    finish(core.RUN,{'metrics':{'scored_trajectories':len(ids),'queries':len(rows),'directions':len(names)},'source':src.name,'raw_scores':'scores.npz','query_profile':'trajectory-b300'})
if __name__=='__main__':run(sys.argv[1])

