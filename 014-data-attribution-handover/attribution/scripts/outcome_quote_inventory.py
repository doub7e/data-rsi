from pathlib import Path
import json,re
from common import ROOT,get,run_path,sha
from behavior_scale_format import load_parser
parser=load_parser()
rr=run_path('tbv2-completion-rollouts')
def scan():
  for trial in get(rr/'result.json')['trials']:
    if trial['task'] not in ('bash-log-processor-fix','jq-data-processing','log-summary'):continue
    directory=trial.get('probe_calls')
    if not directory:continue
    for f in sorted((ROOT/directory).glob('call-*.json')):
     data=get(f);m=data['response']['choices'][0]['message']
     try:act=parser.parse_response(m['content'] or '')
     except (TypeError,ValueError):continue
     if act.error:continue
     for i,item in enumerate(act.commands):
      c=item.keystrokes
      if '<<' not in c or '$' not in c:continue
      heads=[(s,j) for j,s in enumerate(c.splitlines()) if re.search(r'\b(?:cat|tee)\b.*<<',s)]
      for head,j in heads:
       mo=re.search(r"<<-?\s*(['\"]?)([A-Za-z_]\w*)\1",head)
       if mo and any(s.strip()==mo[2] for s in c.splitlines()[j+1:]):
        yield trial['task'],trial['id'],f,item.keystrokes,head,mo
if __name__=='__main__':
 from collections import Counter
 rows=list(scan());print('rows',Counter(t for t,_,_,_,_,_ in rows))
 for t,tid,f,c,head,m in rows:print(tid,f.name,repr(head[:150]),len(c),m[1],len(re.findall(r'\$\w+|\$\{|\$\(',c)))

