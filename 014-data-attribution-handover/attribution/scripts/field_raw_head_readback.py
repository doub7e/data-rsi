"""Read raw field-query head sources to audit missed semantic equivalents."""
import json,re,hashlib
from collections import defaultdict
from common import ROOT,get,put,run_path
import pyarrow.parquet as pq
from behavior_scale_python_specificity import actions
D=run_path('outcome-field-selection-retrieval')
RX=re.compile(r'(?:split|splitlines?|rpartition|partition|rsplit|rfind|rindex|group|groups|endswith|basename|suffix)\s*\(|\[\s*-\s*\d+\s*\]|(?:awk|cut|tail)\s+(?:-\S+|\x27)|\.pop\(\s*\)|\b(?:last |final |trailing )(?:word|token|field|line|column|element|component|item)',re.I)
def main():
    wanted=defaultdict(list)
    for n,p in [('outcome-field-selection-attribution','all'),('outcome-field-selection-b300','outside_h200')]:
        records=get(D/(n+'.json'))[p]['action__natural__mean']['global']['raw_top'][:12]
        for rank,x in enumerate(records,1):wanted[x['row']].append((rank,n,x))
    lookup={}
    for l in (run_path('prepare')/'turns.jsonl').open():
        t=json.loads(l)
        if t['row']>max(wanted):break
        if t['row'] in wanted:lookup[t['index']]=t['message_index']
    out=[]
    offset=0
    for s in get(run_path('assets')/'result.json')['dataset_files']:
        f=pq.ParquetFile(ROOT/s['path'])
        for g in range(f.num_row_groups):
            size=f.metadata.row_group(g).num_rows
            rows=[r for r in wanted if offset<=r<offset+size]
            if rows:
                c=f.read_row_group(g,columns=['conversations']).column(0)
                for r in rows:
                    msgs=c[r-offset].as_py()
                    title=msgs[0]['content'].rsplit('Task Description:',1)[-1].strip()[:800]
                    for rank,n,x in wanted[r]:
                        h='attribution' in n; turns=[lookup[x['id']]] if h else [j for j,m in enumerate(msgs) if m['role']=='assistant']
                        rec={'rank':rank,'id':x['id'],'row':r,'score':x['score'],'H':h,'task':title,'assistants':len(turns),'actions':[]}
                        for j in turns:
                            m=msgs[j];raw=m['content'];cmds=actions(m) or []
                            snippets=[]
                            for k,cmd in enumerate(cmds):
                                for line in cmd.splitlines():
                                    for y in RX.finditer(line):
                                        snippets.append([k,line[max(y.start()-70,0):y.end()+100]])
                                        break
                            vis=raw.rsplit('</think>',1)[-1]
                            act=None
                            for match in re.finditer(r'\{',vis):
                                try:z,_=json.JSONDecoder().raw_decode(vis[match.start():])
                                except ValueError:continue
                                if isinstance(z,dict) and isinstance(z.get('plan'),str) and isinstance(z.get('commands'),list):
                                    act=z;break
                            rec['actions'].append({'j':j,'summary':(act['plan'] if act else raw[:120])[:235],
                               'command_starts':[s.strip().splitlines()[0][:125] for s in cmds if s.strip()][:6],
                               'term_matches':snippets,'raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),
                               'raw_target':raw if h or not act else None})
                        out.append(rec)
            offset+=size
    assert len(out)==24
    put(D/'raw-heads-readback.json',sorted(out,key=lambda r:(not r['H'],r['rank'])))
if __name__=='__main__':main()

