"""Read compact context for the 16 source messages already warning-labelled before ranking."""
from collections import defaultdict
import json
import re
import pyarrow.parquet as pq
from behavior_scale_python_specificity import actions
from common import ROOT,get,put,run_path,sha

d=run_path('async-dispatch-corpus')
wanted=defaultdict(set)
for x in get(d/'warning-excerpts.json'):wanted[x['row']].add(x['j'])
offset=0
out=[]
for item in get(run_path('assets')/'result.json')['dataset_files']:
    src=ROOT/item['path'];parq=pq.ParquetFile(src)
    for group in range(parq.num_row_groups):
        count=parq.metadata.row_group(group).num_rows
        subset=sorted(r for r in wanted if offset<=r<offset+count)
        if subset:
            col=parq.read_row_group(group,columns=['conversations']).column(0)
            for r in subset:
                c=col[r-offset].as_py();title=c[0]['content'].rsplit('Task Description:',1)[-1][:1300]
                for j in sorted(wanted[r]):
                    def note(msg):
                        content=msg['content'];closing=content.find('</think>')
                        return {'analysis':content[max(0,closing-700):closing+7] if closing>=0 else content[:700],'commands':actions(msg) or []}
                    out.append({'row':r,'j':j,'task_excerpt':title,'current':note(c[j]),
                        'previous_actions':[note(c[i]) for i in range(max(1,j-6),j) if c[i]['role']=='assistant'],
                        'response_excerpt':c[j+1]['content'][-3600:],'next_action':note(c[j+2]) if j+2<len(c) else None})
        offset+=count
put(d/'source-evidence.json',out)
print(len(out))

