from common import get,put,run_path,state,progress
r='outcome-expansion-transfer'
d=run_path(r)
m=get(d/'run.json')
m['job']=dict(provider='runai',namespace='runai-cvlab-shuli',name='lorif-expansion-transfer-b300-1203')
put(d/'run.json',m)
if not (d/'progress.json').exists():
    progress(r,0,128,'queue')
    state(r,'queued','B300 queued')
