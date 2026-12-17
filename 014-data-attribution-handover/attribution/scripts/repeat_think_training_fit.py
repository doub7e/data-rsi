"""Replay the exact controlled later-tag inverse curvature on selected raw training turns."""
from common import get, run_path, sha, state


def fit(run, dest, source_run, raw_run, directions, selected):
    import numpy as np
    import torch
    from safetensors.torch import load_file
    from attribution_compat import require_attribution_compatibility
    import tbv2_attribution as base

    base.RUN,base.DEST=run,dest
    sh,ids=base.index_snapshot()
    assert len(ids)==19968
    profile=get(run_path('pilot')/'result.json')['projection']
    layers=profile['layers']
    plan=get(source_run/'opening-plan.json')
    assert plan['source_query_pack_sha256']==sha(raw_run/'query-pack.json')
    identity=get(raw_run/'query-runtime.json')['identity']
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    ws={k:plan['groups'][k]['terms'] for k in directions}
    needed=set().union(*(set(g) for g in ws.values()))
    dim=sum(l['projected_input_dim']*l['projected_output_dim'] for l in layers)
    q=torch.zeros((len(directions),dim),device='cuda',dtype=torch.float32)
    for row in plan['inputs']:
        if row['id'] not in needed:
            continue
        path=raw_run/'elementary'/f"{row['slot']:04d}.safetensors"
        m=get(path.with_suffix('.json'))
        assert (m['id'],m['query_pack_sha256'],m['file_sha256'])==(row['id'],plan['source_query_pack_sha256'],sha(path))
        v=load_file(str(path))['scopes'][2].cuda()
        for j,k in enumerate(directions):
            weight=ws[k].get(row['id'])
            if weight is not None:
                q[j].add_(v,alpha=weight)
    source=np.load(source_run/'scores.npz',allow_pickle=False)
    assert source['turn_index'].tolist()==ids
    positions=[ids.index(t) for t in selected]
    rows=torch.tensor(positions,device='cuda')
    expected=source['exact'][[source['group'].tolist().index(k) for k in directions],2][:,positions]
    factors=base.stage_factors(sh,layers,len(ids),profile['turns_ledger_sha256'])
    d={r['layer']:r['damping'] for r in get(run_path('behavior-native-parser-attribution')/'curvature-summary.json')['stats']}
    w,right={},{}
    actual=torch.zeros((len(directions),len(selected)),device='cuda',dtype=torch.float64)
    state(run,'running','exact_same_curvature_for_real_head')
    off=0
    for l in layers:
        k=l['name']
        a,b=l['projected_input_dim'],l['projected_output_dim']
        end=off+a*b
        f=factors.pop(k)
        g=f.to(dtype=torch.float32).dense().flatten(1).double()
        gram=g.T@ g
        gram.diagonal().add_(d[k])
        v=torch.cholesky_solve(q[:,off:end].double().T.contiguous(),torch.linalg.cholesky(gram)).T
        actual+=v@g[rows].T
        w[k]=v.float().reshape(len(directions),a,b)
        right[k]=f.right[rows].float().contiguous()
        off=end
        del f,g,gram,v
    got=actual.cpu().numpy()
    assert np.allclose(expected,got,rtol=5e-5,atol=3e-6),(expected.tolist(),got.tolist())
    return w,right,got.T.tolist()
