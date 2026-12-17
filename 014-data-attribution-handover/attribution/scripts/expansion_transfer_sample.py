"""Next-turn generation on B300. Do not execute any model text here."""
import concurrent.futures,hashlib,json,os,sys,time
from urllib.request import Request,urlopen
from common import ROOT,get,progress,put,run_path,state,now
D=run_path('outcome-expansion-transfer')
mode=os.environ.get('EXPANSION_EXPERIMENT_ARM','base')
RUN='outcome-expansion-transfer' if mode=='base' else 'outcome-expansion-transfer-hints'
dest=run_path(RUN)
plan=get(D/'plan.json') if mode=='base' else get(dest/'plan.json')
base='http://127.0.0.1:8000/v1';model='lorif-audit-coldstart-8b'
for _ in range(180):
 try:
  if any(x['id']==model for x in json.load(urlopen(base+'/models',timeout=3))['data']):break
 except OSError:pass
 time.sleep(5)
else:raise TimeoutError('B300 vLLM startup')
def sample(c):
 fp=dest/'outputs'/(c['id']+'.json')
 if fp.is_file():return
 b={'messages':c['messages'],'seed':c['seed'],'temperature':0.75,'max_tokens':1800,'model':model,'return_token_ids':True}
 req=Request(base+'/chat/completions',data=json.dumps(b).encode(),headers={'Content-Type':'application/json'})
 for attempt in range(3):
  try:
   with urlopen(req,timeout=240) as h:out=json.load(h)
   break
  except OSError:
   if attempt==2:raise
   time.sleep(2)
 z=out['choices'][0];put(fp,{'id':c['id'],'seed':c['seed'],'message':z['message'],'finish':z['finish_reason'],'usage':out['usage'],'prompt_ids':out.get('prompt_token_ids')})
state(RUN,'running','generating_b300_offline')
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
 fs=[ex.submit(sample,c) for c in plan['cases']]
 for i,f in enumerate(concurrent.futures.as_completed(fs),1):
  f.result();progress(RUN,i,len(fs),'sample_next_commands')
put(dest/'generation-complete.json',{'finished':now(),'cases':len(fs)})
