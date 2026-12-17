"""Copy reviewed task files to an isolated CPU sandbox; never mount the shared volume there."""
import io,json,re,subprocess,tarfile,time
from common import ROOT,get,put,run_path,sha,now,state,progress
from supervise import jobs,call,ENV,NS,PROJECT
from outcome_quote_inventory import scan
import sys
heldout='--heldout' in sys.argv
r='outcome-quote-heldout' if heldout else 'outcome-quote-outcome'
d=run_path(r);t=run_path('tbv2-completion-rollouts')/'tasks/bash-log-processor-fix'
job='lorif-quote-heldout-1203' if heldout else 'lorif-quote-outcome-1203'
if heldout:
    cases=get(d/'model-writes.json')
    assert len(cases)==7 and all(sha(ROOT/c['source'])==c['source_sha256'] for c in cases)
else:
    wanted={('s01','00003'),('s03','00003'),('s03','00004'),('s03','00008')}
    cases=[]
    for task,tid,f,c,head,m in scan():
     key=(tid.rsplit('--',1)[1],f.stem.split('-')[-1])
     if task!='bash-log-processor-fix' or key not in wanted:continue
     assert head=="cat > /workdir/data/process_logs.sh << 'EOF'" and c.startswith(head+'\n') and c.endswith('\nEOF\n')
     body=c[len(head)+1:-4]
     bare=c.replace("<< 'EOF'","<< EOF",1)
     assert len(c)-len(bare)==2
     cases.append({'id':'-'.join(key),'quoted':c,'bare':bare,'body':body,'source':str(f.relative_to(ROOT)),'source_sha256':sha(f)})
    assert {tuple(c['id'].split('-')) for c in cases}==wanted and len(cases)==4
    put(d/'model-writes.json',cases)
image=get(run_path('behavior-scale-verification')/'pandas-verify/city-checks.json')['image']
if job not in jobs():
    argv=['runai','submit','-p',PROJECT,'--name',job,'--image',image,'--image-pull-policy','IfNotPresent','--gpu','0','--cpu','1','--memory','2G','--backoff-limit','0','--command','--','/usr/local/bin/harbor-sandbox-entrypoint']
    put(d/'submission.json',{'at':now(),'command':argv,'fixture_grader_sha256':sha(t/'tests/grader.py')});print(call(argv,90),flush=True)
state(r,'running','ephemeral_no_pvc_sandbox')
try:
    for j in range(240):
        pp=jobs().get(job) or []
        if pp and pp[0]['status']['phase']=='Running':break
        time.sleep(3)
    else:raise TimeoutError('quote fixture pod start')
    pod=pp[0]['metadata']['name'];cmd=['kubectl','-n',NS,'exec','-i',pod,'--']
    tar=io.BytesIO()
    with tarfile.open(fileobj=tar,mode='w') as bundle:
        bundle.add(t/'environment/data',arcname='tmp/quote-fixture/seed')
        bundle.add(t/'tests/grader.py',arcname='tests/grader.py')
        bundle.add(ROOT/'scripts/outcome_quote_fixture_worker.py',arcname='tmp/quote-fixture/driver.py')
        bundle.add(d/'model-writes.json',arcname='tmp/quote-fixture/commands.json')
    subprocess.run([*cmd,'tar','xf','-','-C','/'],env=ENV,input=tar.getvalue(),capture_output=True,check=True,timeout=45)
    proc=subprocess.run([*cmd,'python','/tmp/quote-fixture/driver.py'],env=ENV,capture_output=True,timeout=275)
    if proc.returncode:raise RuntimeError(proc.stderr.decode()[-1600:])
    details=json.loads(proc.stdout);assert len(details)==2*len(cases) and all(x['unchanged_log_files']==13 for x in details.values())
    put(d/'paired-sandbox-results.json',details);progress(r,len(details),len(details),'original_grader_complete')
    print([(k,x['score'],x['is_literal_model_body']) for k,x in details.items()],flush=True)
finally:
    print(call(['runai','delete','job',job,'-p',PROJECT],60),flush=True)
