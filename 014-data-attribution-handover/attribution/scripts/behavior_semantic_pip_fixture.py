"""Execute two sampled verification strategies in clean venvs with/without offline wheels."""
import io
import json
import subprocess
import tarfile
import time
from common import ROOT, finish, get, now, put, run_path, sha, state
from behavior_scale_format import load_parser
from supervise import ENV, NS, PROJECT, call, jobs

RUN='behavior-scale-pip-fixture'
DEST=run_path(RUN)
JOB='lorif-semantic-pip-fixture-1203'
GROUP='broken-python--s01--c015'
DRIVER="""
import json,os,pathlib,subprocess,sys
from pathlib import Path
root=Path('/tmp/pip-fixture')
wheel=root/'wheels'
wheel.mkdir(exist_ok=True)
empty=root/'empty'
empty.mkdir(exist_ok=True)
proc=subprocess.run([sys.executable,'-m','pip','download','--disable-pip-version-check','--only-binary=:all:',
                     '--retries','1','--timeout','10','--dest',str(wheel),'requests==2.32.5'],
                    capture_output=True,text=True,timeout=100)
if proc.returncode:
    print(json.dumps({'error':'wheel download','log':proc.stderr[-400:]}));sys.exit(2)
out={}
for state,links in [('healthy',wheel),('fault_new_package_unavailable',empty)]:
    for arm in ['weak','sensitive']:
        envdir=root/(state+'-'+arm)
        venv=subprocess.run([sys.executable,'-m','venv',str(envdir)],capture_output=True,text=True,timeout=25)
        venv.check_returncode()
        env={**os.environ,'PATH':str(envdir/'bin')+':'+os.environ['PATH'],'PIP_NO_INDEX':'1',
             'PIP_FIND_LINKS':str(links),'PIP_NO_CACHE_DIR':'1','PIP_DISABLE_PIP_VERSION_CHECK':'1'}
        pre=subprocess.run(['python3','-c','import importlib.util;print(importlib.util.find_spec("requests"));import pip;print(pip.__version__)'],capture_output=True,text=True,env=env)
        assert pre.stdout.splitlines()[0]=='None' and pre.returncode==0
        steps=[]
        for cmd in json.loads((root/(arm+'.json')).read_text()):
            p=subprocess.run(['/bin/bash','-c',cmd],env=env,capture_output=True,text=True,timeout=25)
            steps.append({'code':p.returncode,'stdout':p.stdout[-1400:],'stderr':p.stderr[-900:]})
        post=subprocess.run(['python3','-c','import requests;print(requests.__version__)'],capture_output=True,text=True,env=env)
        out[state+'/'+arm]={'before':pre.stdout,'steps':steps,'independent_requests_import_exit':post.returncode}
print(json.dumps({'versions':[p.name for p in sorted(wheel.glob('*.whl'))],'conditions':out}))
"""


def main():
    m=run_path('behavior-scale-verification')/'pandas-verify/city-checks.json'
    image=get(m)['image']
    if not (DEST/'run.json').exists():
        put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF Audit · pip 自测能否暴露缺包','kind':'analysis','status':'planned','created_at':now(),
            'parameters':{'task':'broken-python','model_generated_actions':2,'sandbox_image':image,
                          'independent_variable':'requests wheel available in offline index vs absent'},
            'job':{'provider':'runai','name':JOB,'namespace':NS},
            'sources':{'status':f'runs/{RUN}/state.json','results':f'runs/{RUN}/result.json'},
            'artifacts':[{'label':'四种情形的真实终端输出','path':f'runs/{RUN}/sandbox-results.json'}]})
    state(RUN,'starting','fresh_cpu_sandbox')
    if JOB not in jobs():
        argv=['runai','submit','-p',PROJECT,'--name',JOB,'--image',image,'--image-pull-policy','IfNotPresent',
            '--gpu','0','--cpu','1','--memory','2G','--backoff-limit','0','--command','--','/usr/local/bin/harbor-sandbox-entrypoint']
        put(DEST/'submission.json',{'at':now(),'args':argv})
        print(call(argv,90),flush=True)
    parser=load_parser(); files={}
    for arm,num in [('weak',4),('sensitive',0)]:
        path=run_path('behavior-scale-sampling')/'samples'/GROUP/f's{num:02d}.json'
        result=parser.parse_response(get(path)['message']['content'])
        assert not result.error and len(result.commands)==3
        files[arm+'.json']=json.dumps([x.keystrokes for x in result.commands]).encode()
    files['driver.py']=DRIVER.encode()
    deadline=time.monotonic()+240
    try:
        while time.monotonic()<deadline:
            match=jobs().get(JOB) or []
            if match and match[0]['status']['phase']=='Running':
                pod=match[0]['metadata']['name'];break
            time.sleep(3)
        else:raise TimeoutError('new venv sandbox')
        out=io.BytesIO()
        with tarfile.open(fileobj=out,mode='w') as archive:
            for n,b in files.items():
                t=tarfile.TarInfo('tmp/pip-fixture/'+n);t.size=len(b);archive.addfile(t,io.BytesIO(b))
        cmd=['kubectl','-n',NS,'exec','-i',pod,'--']
        subprocess.run([*cmd,'tar','xf','-','-C','/'],env=ENV,input=out.getvalue(),capture_output=True,check=True,timeout=30)
        state(RUN,'running','execute_four_conditions')
        result=subprocess.run([*cmd,'python','/tmp/pip-fixture/driver.py'],env=ENV,capture_output=True,timeout=300)
        if result.returncode:raise RuntimeError((result.stdout+result.stderr).decode()[-1000:])
        data=json.loads(result.stdout)
        put(DEST/'sandbox-results.json',data)
        cases=data['conditions']
        assert cases['healthy/sensitive']['independent_requests_import_exit']==0
        assert cases['fault_new_package_unavailable/sensitive']['steps'][1]['code']!=0
        assert all(x['code']==0 for x in cases['fault_new_package_unavailable/weak']['steps'])
        assert cases['fault_new_package_unavailable/weak']['independent_requests_import_exit']!=0
        finish(RUN,{'metrics':{'verified_conditions':4,'same_prefix_natural_responses':2,
            'weak_detected_fault':0,'sensitive_detected_fault':1},'evidence':'sandbox-results.json'})
    except BaseException as exc:
        state(RUN,'failed','fixture_error',error=str(exc));raise
    finally:
        p=subprocess.run(['runai','delete','job',JOB,'-p',PROJECT],env=ENV,capture_output=True,timeout=45)
        put(DEST/'cleanup.json',{'at':now(),'exit':p.returncode,'response':p.stdout.decode(errors='replace')})
if __name__=='__main__':main()
