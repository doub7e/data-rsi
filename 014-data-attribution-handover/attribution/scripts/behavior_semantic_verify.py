"""Run the recovered pandas scripts against frozen input in an isolated RunAI sandbox."""
import io
import json
import subprocess
import tarfile
import time

from common import ROOT, get, now, put, run_path, sha
from behavior_scale_format import load_parser
from supervise import ENV, NS, PROJECT

DEST = run_path('behavior-scale-verification')/'pandas-verify'
TASK = run_path('tbv2-completion-rollouts')/'tasks/pandas-etl'
JOB = 'lorif-semantic-city-verify-1203'
LABELS = ('baseline_original','rewrite_last_word','rewrite_province','rewrite_first_word')
DRIVER = '''
import ast,csv,json,pathlib,subprocess,sys,shutil
from datetime import datetime
from pathlib import Path
root=Path('/tmp/semantic-check')
test=root/'test_outputs.py'
tree=ast.parse(test.read_text())
expected={}
# These are literal ID-to-city assertions in the original benchmark verifier.
for n in ast.walk(tree):
    if not isinstance(n,ast.Assert) or not isinstance(n.test,ast.Compare):
        continue
    lits=[str(x.value) for x in ast.walk(n.test.left) if isinstance(x,ast.Constant)]
    if 'city' in lits and len(n.test.comparators)==1 and isinstance(n.test.comparators[0],ast.Constant):
        key=next((v for v in lits if len(v)==36 and v.count('-')==4),None)
        if key: expected[key]=n.test.comparators[0].value
assert len(expected)==5,expected
result={}
for f in sorted((root/'scripts').glob('*.py')):
    out=Path('/app/result.csv')
    out.unlink(missing_ok=True)
    run=subprocess.run([sys.executable,str(f)],cwd='/app',capture_output=True,text=True,timeout=20)
    info={'exit':run.returncode,'created_result':out.is_file(),'stderr':run.stderr[-400:]}
    if out.exists():
        with out.open(newline='') as fp: rows=list(csv.DictReader(fp))
        by_id={r['participant_id']:r for r in rows}
        info['matches']=[{'participant_id':k,'expected':v,'actual':by_id.get(k,{}).get('city'),'matched':by_id.get(k,{}).get('city')==v} for k,v in expected.items()]
        info['city_pass_count']=sum(r['matched'] for r in info['matches'])
        info['output_rows']=len(rows)
        shutil.copyfile(out,root/(f.stem+'.csv'))
    result[f.stem]=info
print(json.dumps(result))
'''


def kexec(pod,args,**kwargs):
    return subprocess.run(['kubectl','-n',NS,'exec','-i',pod,'--',*args],env=ENV,
                          capture_output=True,check=False,timeout=210,**kwargs)


def original():
    src=get(DEST/'rewrite_last_word'/'provenance.json')['sample']
    data=get(ROOT/src)
    target=next(m['content'] for m in reversed(data['request']['messages'][:-1]) if m['role']=='assistant')
    act=load_parser().parse_response(target)
    for cmd in act.commands:
        if 'cat > transform.py' not in cmd.keystrokes:
            continue
        head,body=cmd.keystrokes.split('\n',1)
        delim=head.split('<<',1)[1].strip().strip('"\'')
        body=body.rsplit('\n'+delim,1)[0]+'\n'
        d=DEST/'baseline_original'
        d.mkdir(exist_ok=True)
        (d/'transform.py').write_text(body)
        put(d/'provenance.json',{'sample':src,'method':'previous observed assistant response in the identical prompt',
                                'script_sha256':sha(d/'transform.py')})
        return
    raise RuntimeError('Did not recover original mutation preceding the fork')


def main():
    original()
    pod=JOB+'-0-0'
    deadline=time.monotonic()+250
    while time.monotonic()<deadline:
        q=subprocess.run(['kubectl','-n',NS,'get','pod',pod,'-o','json'],env=ENV,capture_output=True)
        if q.returncode==0 and json.loads(q.stdout)['status']['phase']=='Running':
            break
        time.sleep(3)
    else:
        raise TimeoutError('CPU sandbox has not become ready')
    try:
        payload=io.BytesIO()
        with tarfile.open(fileobj=payload,mode='w') as tar:
            for label in LABELS:
                tar.add(DEST/label/'transform.py','tmp/semantic-check/scripts/'+label+'.py')
            tar.add(TASK/'tests/test_outputs.py','tmp/semantic-check/test_outputs.py')
            b=DRIVER.encode()
            t=tarfile.TarInfo('tmp/semantic-check/driver.py');t.size=len(b);tar.addfile(t,io.BytesIO(b))
        a=kexec(pod,['tar','xf','-','-C','/'],input=payload.getvalue());a.check_returncode()
        r=kexec(pod,['python','/tmp/semantic-check/driver.py']);r.check_returncode()
        data=json.loads(r.stdout)
        put(DEST/'city-checks.json',{'at':now(),'image':get(DEST/'submission.json')['cmd'][get(DEST/'submission.json')['cmd'].index('--image')+1],
            'test_file_sha256':sha(TASK/'tests/test_outputs.py'),'data_file_sha256':sha(TASK/'environment/data.csv'),
            'results':data,'method':'execute unchanged model-generated script in benchmark container; evaluate the five exact ID-to-city expectations extracted mechanically from official pytest source'})
        print({k:v.get('city_pass_count') for k,v in data.items()},flush=True)
        check='''cd /tmp/semantic-check && python -m venv env && env/bin/pip --disable-pip-version-check install --retries 1 --timeout 8 pandas==2.2.3 pytest==8.3.4 > /tmp/semantic-check/install.log 2>&1 || exit 77
for result in /tmp/semantic-check/*.csv; do caseid=$(basename "$result" .csv); cp "$result" /app/result.csv; /tmp/semantic-check/env/bin/python -m pytest -q /tmp/semantic-check/test_outputs.py >"/tmp/semantic-check/$caseid-pytest.log" 2>&1; printf '%s %s\n' "$caseid" "$?"; tail -2 "/tmp/semantic-check/$caseid-pytest.log"; done'''
        full=kexec(pod,['bash','-lc',check])
        put(DEST/'official-pytest.json',{'setup_and_driver_exit':full.returncode,'stdout':full.stdout.decode(errors='replace'),
                                        'stderr':full.stderr.decode(errors='replace'),'at':now()})
        print(full.returncode,full.stdout.decode(errors='replace')[-1100:],flush=True)
    finally:
        out=subprocess.run(['runai','delete','job',JOB,'-p',PROJECT],env=ENV,capture_output=True,timeout=50)
        put(DEST/'cleanup.json',{'at':now(),'response':out.stdout.decode(errors='replace'),'exit':out.returncode})


if __name__=='__main__':
    main()
