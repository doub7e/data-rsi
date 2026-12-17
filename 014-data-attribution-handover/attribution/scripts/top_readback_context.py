"""Read stored raw ranks for the three retrieved turns across the query's existing controls."""
import ast
import struct
import zipfile
from common import get,put,progress,run_path

D=run_path('top-readback')
S=run_path('behavior-scale-all-draws-attribution')
TOP=(5776,1443,1681)

def matrix_entry(z,key):
    with z.open(key+'.npy') as f:
        prefix=f.read(8)
        size=int.from_bytes(f.read(2 if prefix[6]==1 else 4),'little')
        h=ast.literal_eval(f.read(size).decode().strip())
        assert not h['fortran_order']
        return h,f.read()

def main():
    plan=get(S/'query-plan.json')
    names=['full__hard_rejection__mean','action__hard_rejection__mean','local__hard_rejection__mean']
    names += ['full__hard_rejection__loo_'+t for t in plan['families']['hard_rejection']['tasks']]
    names += ['full__'+f+'__mean' for f in ('warning_vs_strict','python_heredoc','heredoc_vs_inline')]
    out={str(i):{} for i in TOP}
    with zipfile.ZipFile(S/'scores.npz') as z:
        h,b=matrix_entry(z,'query_id');w=4*int(h['descr'][2:]);cols=[b[j:j+w].decode('utf-32-le').rstrip('\0') for j in range(0,len(b),w)]
        h,b=matrix_entry(z,'turn_index');ids=[v[0] for v in struct.iter_unpack('<q',b)]
        for method in ['lorif','dot','double_damping']:
            h,b=matrix_entry(z,method);assert h['descr']=='<f8' and h['shape']==(len(cols),len(ids))
            for n in names:
                i=cols.index(n);v=memoryview(b)[8*i*len(ids):8*(i+1)*len(ids)].cast('d')
                for t in TOP:
                    score=v[ids.index(t)]
                    out[str(t)].setdefault(method,{})[n]={'score':score,'rank':1+sum(x>score for x in v),'ties':sum(x==score for x in v)}
    assert [out[str(t)]['lorif'][names[0]]['rank'] for t in TOP]==[1,2,3]
    put(D/'frozen-controls.json',{'training_pool':len(ids),'descending_raw_rank':out,'notes':'One original set of scores. No new selection.'})
    for t in TOP:
        v=out[str(t)]
        print(t, 'original,dot,double',[v[m][names[0]]['rank'] for m in ['lorif','dot','double_damping']])
        print('scope, task exclusions, behavior controls:',[v['lorif'][n]['rank'] for n in names],names[3:7])
    progress(D.name,1,3,'existing_score_controls_verified')

if __name__=='__main__':main()
