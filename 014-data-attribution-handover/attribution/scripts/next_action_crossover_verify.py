"""Transfer pinned task data, unchanged tests and the authored driver into the no-volume CPU pod."""
import io,json,subprocess,tarfile,time
from pathlib import Path
from common import ROOT,get,put,run_path,sha,now,progress
from supervise import ENV,NS,PROJECT,call,archive,jobs
from next_action_crossover_admin import R,D,TASKS
T=run_path('tbv2-completion-rollouts')
NAME='lorif-next-action-fixture-1204'

def kexec(pod,args,inp=None,timeout=600):
    return subprocess.run(['kubectl','-n',NS,'exec','-i',pod,'--',*args],env=ENV,input=inp,capture_output=True,timeout=timeout)

def main():
    payload={}; hashes={}
    def add(src,dest):
        assert '..' not in Path(dest).parts and not dest.startswith('/')
        if not dest.startswith('tmp/'):
            dest='tmp/next-action-check/fs/'+dest
        payload[dest]=src.read_bytes();hashes[dest]=sha(src)
    add(ROOT/'scripts/next_action_crossover_driver.py','tmp/next-action-check/driver.py')
    base=run_path('behavior-scale-verification')/'pandas-verify/rewrite_last_word';assert sha(base/'transform.py')==get(base/'provenance.json')['script_sha256']
    add(base/'transform.py','tmp/next-action-check/good_pandas.py')
    for task in TASKS[1:]:
        path=T/'tasks'/task; prov=get(T/'task-sources'/(task+'.json'))['files']
        files=['tests/test_outputs.py']+(['tests/grader.py'] if task=='iris-dataset-classification' else [])
        for f in files:assert sha(path/f)==prov[f]['source_sha256'];add(path/f,'tmp/next-action-check/'+task+'/'+f)
        root=path/'environment'
        if task=='pandas-etl':add(root/'data.csv','app/data.csv')
        elif task=='csv-json-jsonl-merger':
            for f in (root/'workspace').iterdir():add(f,'workspace/'+f.name)
        elif task=='log-summary':
            for f in (root/'logs').glob('*.log'):add(f,'app/logs/'+f.name)
        else:add(root/'data/Iris.csv','workdir/data/Iris.csv')

    original=run_path('tbv2-async-rollouts')
    wheels=original/'task/fix_async_worker_queue/tests/wheels'
    for name,h in get(original/'verifier-wheels.json')['wheel_sha256'].items():
        if name.startswith(('pytest-','iniconfig-','pluggy-','packaging-','pygments-')):
            file=wheels/name;assert sha(file)==h
            add(file,'tmp/next-action-check/wheels/'+name)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tar:
        for k,v in payload.items():
            info=tarfile.TarInfo(k);info.size=len(v);tar.addfile(info,io.BytesIO(v))
    put(D/'fixture-sources.json',hashes);deadline=time.monotonic()+600;pod=NAME+'-0-0'
    while time.monotonic()<deadline:
        q=subprocess.run(['kubectl','-n',NS,'get','pods','-l','workloadName='+NAME,'-o','json'],env=ENV,capture_output=True,timeout=15)
        if q.returncode==0:
            active=[x for x in json.loads(q.stdout)['items'] if not x['metadata'].get('deletionTimestamp') and x['status']['phase']=='Running']
            if active:pod=active[-1]['metadata']['name'];break
        time.sleep(3)
    else:raise TimeoutError('CPU sandbox')
    kexec(pod,['tar','xf','-','-C','/'],buf.getvalue()).check_returncode()
    q=kexec(pod,['/opt/sft/bin/python','/tmp/next-action-check/driver.py'])
    (D/'fixture.stderr').write_bytes(q.stderr)
    if q.returncode:raise RuntimeError(q.stderr.decode(errors='replace')[-1500:])
    results=json.loads(q.stdout.decode().strip().splitlines()[-1])
    qref=run_path('async-dispatch-mechanism')/'result.json';rr={i['repeat']:i for i in get(qref)['records']}
    sub={}
    for case in [32,33,34]:
        row=rr[case];o=row['observation'];a,b=row['route_correct'],row['awaited_enqueue']
        routes=['/status/{job_id}' if a else '/{job_id}']
        obs='Status handler route table entry: GET '+routes[0]+'\nProbe after submitting one test job, before the worker consumes any entry:\n'+json.dumps({'id_in_store':o['in_store'],'id_in_queue':o['in_queue'],'queue_size':o['size'],'runtime_warnings':o['runtime_warnings']})
        sub[f'{int(a)}{int(b)}']={'observation':obs,'score':row['reward'],'summary':str(row['verifier_summary']['passed'])+'/11 original tests','source_repeat':case}
    assert sub['11']['score']==1 and sub['01']['score']==sub['10']['score']==0
    results['fix_async_worker_queue']=sub
    put(D/'verified-states.json',{'tasks':results,'source_sha256':hashes,'queue_prior_verifier_sha256':sha(qref),'cpu_image':get(D/'attempts'/(NAME+'.json'))['command'][6],
       'method':'Archived benchmark assertions for four controlled fixtures. Only absolute path prefixes are relocated to the ephemeral root; reversing those substitutions recreates original test sources byte-for-byte. Queuing uses three of the six previously verified official cells. Wrong repair leaves that already-correct feature unchanged. No verifier output or reward is provided to the candidates.'})
    progress(R,5,5,'task_state_crossovers_verified')
    out=call(['runai','delete','job',NAME,'-p',PROJECT]);put(D/'attempts'/(NAME+'.released.json'),{'at':now(),'response':out})
    print({t:{k:v['summary'] for k,v in v.items()} for t,v in results.items()})
if __name__=='__main__':main()

