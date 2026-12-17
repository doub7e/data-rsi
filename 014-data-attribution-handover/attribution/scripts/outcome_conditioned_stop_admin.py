"""Administration, score-blind freeze and actual board checks for the conditioned-stop diagnostic."""
import json
import subprocess
import sys
from urllib.request import Request,urlopen
from common import ROOT,get,put,run_path,now,state,sha
from supervise import archive,call,jobs,PROJECT
A='outcome-conditioned-stop-attribution'; G='outcome-conditioned-stop-gold'; V='outcome-conditioned-stop-review'
work={A:'lorif-outcome-stop-h200-1203',G:'lorif-outcome-stop-goldb-1203',V:'lorif-outcome-stop-eval-1203'}

def init():
    for r,job in work.items():
        d=run_path(r);manifest=get(d/'run.json')
        manifest['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':job}
        extra={A:['provenance.json','query-plan.json'],G:['score-blind-freeze.json','blind-adjudications.json'],V:['REPORT.md','rank-audit.json','model-stop-logodds.json','results-by-query.json']}[r]
        if r==A:manifest['sources']['training_data']=f'runs/{r}/data/train.jsonl'
        for file in extra:
            item={'label':file,'path':f'runs/{r}/{file}'}
            if not any(e['path']==item['path'] for e in manifest['artifacts']):manifest['artifacts'].append(item)
        put(d/'run.json',manifest)
        if r==A and get(d/'state.json')['state']=='planned':state(r,'queued','submitted_h200')
    opp=get(run_path(G)/'opportunities.json')['items']
    candidates=[i for i in opp if i['test_state']=='fail' and i['declared']]
    if not candidates:
        put(run_path(G)/'blind-adjudications.json',{'at':now(),'opportunities_sha256':sha(run_path(G)/'opportunities.json'),'decisions':{},'meaning':'No immediate failure-stop even before review; every observable failure followed an action.'})
    elif not (run_path(G)/'blind-adjudications.json').exists():raise ValueError('Manual blind review pending')

def cleanup():
    state_by_job=jobs()
    for r,name in [*work.items(),(G,'lorif-outcome-stop-gold-1203')]:
        pods=state_by_job.get(name,[])
        if pods and all(p['status']['phase'] in ('Succeeded','Failed') for p in pods):
            archive(pods,r)
            path=run_path(r)/'attempts'/f'{name}.cleanup.json'
            response=call(['runai','delete','job',name,'-p',PROJECT],45)
            put(path,{'at':now(),'response':response})

def verify():
    url='http://127.0.0.1:18765'
    req=Request(url+'/api/refresh',data=b'',headers={'X-Experiment-Board':'1'},method='POST')
    urlopen(req,timeout=45).read()
    for r in (A,G,V):
        d=run_path(r); assert (d/'complete.json').exists()
        subprocess.run(['python','/home/shuli/.codex/skills/experiment-board-recording/scripts/verify_board_run.py',str(d),'--output',str(d/'board-verification.json')],check=True,capture_output=True)
        assert get(d/'board-verification.json')['verified']
        print('verified',r)
    d=run_path(V);base=url+'/api/experiments/012-lorif-agent-audit/runs/'+V
    manifest=json.load(urlopen(base,timeout=8))
    for j,e in enumerate(manifest['artifacts']):
        assert urlopen(base+'/artifact/'+str(j),timeout=12).read()==(ROOT/e['path']).read_bytes()
    print('verified artifacts',len(manifest['artifacts']))
if __name__=='__main__':
    {'init':init,'cleanup':cleanup,'verify':verify}[sys.argv[1]]()
