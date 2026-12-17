import hashlib
import numpy as np

def hash_ids(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()

def equalize(a,b,where):
    # Remove only excess tokens from the differing interval; identical left/right boundaries stay in place.
    xs=[r['ids'] if where=='thought' else r['ids'][:r['start']] for r in (a,b)]
    u,v=xs;i=0
    while i<min(len(u),len(v)) and u[i]==v[i]:i+=1
    j=0
    while j<min(len(u),len(v))-i and u[len(u)-j-1]==v[len(v)-j-1]:j+=1
    lengths=[len(x)-i-j for x in xs]
    k=min(min(lengths),256)
    if k<2:return []
    results=[]
    for r,x in zip((a,b),xs):
        if where=='thought' and i<r['start']:raise AssertionError('Rationale swap changed input history')
        front=(k+1)//2;back=k-front
        selected=list(range(i+front))+list(range(len(x)-j-back,len(x)))
        if where=='obs':selected+=list(range(len(x),len(r['ids'])))
        orig=r['start'];full=np.asarray(selected)
        ids=[r['ids'][pos] for pos in selected];a2=int((full<orig).sum())
        target_ix=full[full>=orig]-orig;labels=r['labels'][target_ix]
        out={**r,'ids':ids,'start':a2,'labels':labels,'copied':r['copied'][target_ix],'hash':hash_ids(ids)}
        if not np.array_equal(np.asarray(r['ids'][orig:])[r['labels']==4],np.asarray(ids[a2:])[labels==4]):
            raise AssertionError('Equal-length control altered command tokens')
        results.append(out)
    assert len(results[0]['ids'])==len(results[1]['ids'])
    assert (results[0]['ids'][:results[0]['start']] == results[1]['ids'][:results[1]['start']]) if where=='thought' else np.array_equal(results[0]['ids'][results[0]['start']:],results[1]['ids'][results[1]['start']:])
    for v,r in enumerate(results):
        r['key']=(*a['key'][:-1],('equal_actual_' if v==0 else 'equal_swap_')+where)
    return results

