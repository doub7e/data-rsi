from common import ROOT,get,put,run_path
import pyarrow.parquet as pq
d=run_path('async-dispatch-failing-function'); rows=get(d/'alt-first-four.json')
pf=pq.ParquetFile(ROOT/get(run_path('assets')/'result.json')['dataset_files'][0]['path'])
out=[];offset=0
for i in range(pf.num_row_groups):
 n=pf.metadata.row_group(i).num_rows;found=[x for x in rows if offset<=x['row']<offset+n]
 if found:
  col=pf.read_row_group(i,columns=['conversations']).column(0)
  for x in found:
   c=col[x['row']-offset].as_py();j=x['j']
   out.append(dict(x,title=c[0]['content'].rsplit('Task Description:',1)[-1][:1000],target=c[j]['content'],previous=c[j-1]['content'],following=c[j+1]['content'] if j+1<len(c) else None))
 offset+=n
assert len(out)==4
put(d/'alt-prefix-source.json',sorted(out,key=lambda x:x['global_negative_rank']))
