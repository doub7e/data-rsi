"""Capture natural grid waits and judge the original programs in an ephemeral unmounted sandbox."""
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

from common import ROOT, get, now, progress, put, run_path, sha, state
from behavior_scale_format import load_parser
from supervise import call, jobs, ENV, NS, PROJECT

RUN='behavior-grid-stalled-foreground'
D=run_path(RUN)
T=run_path('tbv2-completion-rollouts')
TASK=T/'tasks/grid-pathfinding'
JOB='lorif-grid-bounded-1203'
CUTS=[20,120]
STARTS={1:5,2:11,3:9,4:7}

def capture():
    parser=load_parser()
    arms={}
    for arm,step in STARTS.items():
        p=next((T/'jobs'/f'grid-pathfinding--s{arm:02d}').glob('*/*/000/agent/trajectory.json'))
        steps=get(p)['steps'];s=next(x for x in steps if x['step_id']==step)
        result=parser.parse_response(s['message'])
        if result.error:raise ValueError((arm,result.error))
        key=result.commands[0].keystrokes
        source=key.split('\n',1)[1].rstrip('\n').rsplit('\n',1)[0]+'\n'
        import ast
        nodes=ast.parse(source)
        imports=sorted({a.name for n in ast.walk(nodes) if isinstance(n,(ast.Import,ast.ImportFrom)) for a in n.names})
        # Limit to the reviewed four read/compute/write workdir programs. No shell from recordings is executed.
        if any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id in {'eval','exec','__import__','compile'} for x in ast.walk(nodes)):raise ValueError('unexpected code')
        polls=[]
        for st in steps:
            if st['step_id']<=step or st.get('source')!='agent':continue
            q=parser.parse_response(st['message'])
            a=[cmd for cmd in q.commands if cmd.keystrokes=='']
            if a:
                ob=' '.join(x.get('content','') for x in st.get('observation',{}).get('results',[]))
                polls.append({'step':st['step_id'],'seconds_requested':[x.duration for x in a],'parser_accepted':not q.error,'terminal_excerpt':ob.strip()[-400:]})
        arms[str(arm)]={'source':str(p.relative_to(ROOT)),'sha256':sha(p),'step':step,'code':source,'imports':imports,'polls':polls}
    put(D/'evidence.json',arms)
    return arms

def main():
    arms=capture()
    meta=get(D/'run.json')
    meta['parameters'].update({'benchmark':'grid-pathfinding','source_trials':4,'cutoffs_seconds':CUTS,'fixture':'runs/tbv2-completion-rollouts/tasks/grid-pathfinding','run_model_authored_code':'four reviewed Python programs only in fresh CPU job with no mounted project data, no arbitrary model shell commands'})
    put(D/'run.json',meta)
    image=get(run_path('behavior-scale-verification')/'pandas-verify/city-checks.json')['image']
    if JOB not in jobs():
        cmd=['runai','submit','-p',PROJECT,'--name',JOB,'--image',image,'--image-pull-policy','IfNotPresent','--gpu','0','--cpu','1','--memory','2G','--backoff-limit','0','--command','--','/usr/local/bin/harbor-sandbox-entrypoint']
        put(D/'grid-submission.json',{'at':now(),'command':cmd});print(call(cmd,90),flush=True)
    pod=None
    for _ in range(240):
        pods=jobs().get(JOB) or []
        if pods and pods[0]['status']['phase']=='Running':
            pod=pods[0]['metadata']['name'];break
        time.sleep(3)
    if not pod:raise TimeoutError('grid pod startup')
    cmd=['kubectl','-n',NS,'exec','-i',pod,'--']
    data=next(TASK.glob('**/input.txt'))
    files={'workdir/data/input.txt':data.read_bytes(),'tests/grader.py':(TASK/'tests/grader.py').read_bytes(),'tests/answers.txt':(TASK/'tests/answers.txt').read_bytes(),'tmp/grid-runner.py':(ROOT/'scripts/grid_bounded_worker.py').read_bytes()}
    files.update({f'tmp/grid-{a}.py':v['code'].encode() for a,v in arms.items()})
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as tf:
        for n,raw in files.items():
            info=tarfile.TarInfo(n);info.size=len(raw);tf.addfile(info,io.BytesIO(raw))
    try:
        subprocess.run([*cmd,'tar','xf','-','-C','/'],env=ENV,input=buf.getvalue(),capture_output=True,check=True,timeout=40)
        found={}
        for a in arms:
            proc=subprocess.run([*cmd,'python','/tmp/grid-runner.py',a],env=ENV,capture_output=True,timeout=150)
            if proc.returncode:raise ValueError(proc.stderr.decode()[-1100:])
            found[a]=json.loads(proc.stdout)
            put(D/'grid-timings.json',found);progress(RUN,len(found),4,'uniform_120_second_grid_replays')
    finally:
        print(call(['runai','delete','job',JOB,'-p',PROJECT],60),flush=True)
if __name__=='__main__':main()
