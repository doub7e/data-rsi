"""Score recovered worker files in fresh, credential-free native sandboxes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import subprocess
import tarfile
import time

from common import ROOT, finish, get, progress, put, run_path, sha, state
from supervise import ENV, NS, PROJECT

RUN = 'tbv2-async-rejudge'
DEST = run_path(RUN)
ROLL = run_path('tbv2-async-rollouts')
CFG = get(ROOT/'configs/tbv2-async-audit.json')
TASK = ROLL/'task'/CFG['task']


def cmd(args, *, data=None, timeout=30):
    return subprocess.run(args,input=data,env=ENV,capture_output=True,timeout=timeout)


def stage_payload(source):
    out = io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as tar:
        tar.add(source,'app/worker_queue.py')
        tar.add(TASK/'tests','tests',recursive=True)
    return out.getvalue()


def judge(repeat):
    target = DEST/f'r{repeat:03d}'
    target.mkdir(exist_ok=True)
    record = target/'result.json'
    if record.exists():
        return get(record)
    stem = ROLL/'held-submissions'/f'r{repeat:03d}'
    source = stem.with_suffix('.py')
    evidence = get(stem.with_suffix('.json'))
    assert sha(source)==evidence['source_sha256']
    assert sha(ROOT/evidence['trajectory'])==evidence['trajectory_sha256']
    base = f'lorif-async-rejudge-{repeat:03d}-1202'
    result = {**evidence,'job':base}
    try:
        trigger = cmd(['runai','submit','-p',PROJECT,'--name',base,'--image',CFG['native_image'],
                       '--gpu','0','--cpu','1','--memory','2G','--backoff-limit','0',
                       '--label','data-rsi-native=lorif-tbv2-async-rejudge','--command','--',
                       '/usr/local/bin/harbor-sandbox-entrypoint'],timeout=90)
        (target/'submission.log').write_bytes(trigger.stdout+trigger.stderr)
        if trigger.returncode:
            raise RuntimeError('Sandbox submission failed')
        deadline = time.monotonic()+300
        pod = None
        while time.monotonic()<deadline:
            p=cmd(['kubectl','get','pods','-n',NS,'-l',f'workloadName={base}','-o','json'])
            if p.returncode==0:
                items=json.loads(p.stdout)['items']
                if items and items[0]['status']['phase']=='Running':
                    pod=items[0]['metadata']['name']
                    break
            time.sleep(3)
        if pod is None:
            raise RuntimeError('Fresh CPU sandbox did not start')
        kubectl=['kubectl','-n',NS,'exec']
        put(target/'sandbox.json',{'pod':pod,'image':CFG['native_image'],'source_sha256':sha(source)})
        upload=cmd([*kubectl,'-i',pod,'--','tar','-xf','-','-C','/'],data=stage_payload(source),timeout=45)
        if upload.returncode:
            raise RuntimeError('Could not transfer submitted program and verifier')
        execution=cmd([*kubectl,pod,'--','bash','/tests/test.sh'],timeout=220)
        (target/'verifier.log').write_bytes(execution.stdout+execution.stderr)
        report=cmd([*kubectl,pod,'--','cat','/logs/verifier/ctrf.json'])
        verdict=cmd([*kubectl,pod,'--','cat','/logs/verifier/reward.txt'])
        summary=json.loads(report.stdout)['results']['summary'] if report.returncode==0 else {}
        reward=float(verdict.stdout) if verdict.returncode==0 else None
        confirmed=(reward in (0,1) and summary.get('tests')==CFG['expected_verifier_tests']
                   and not summary.get('errors',0)
                   and (summary.get('passed')==summary.get('tests'))==bool(reward))
        result.update(confirmed_binary=int(reward) if confirmed else None,
                      reward=reward,verifier_summary=summary,verifier_exit=execution.returncode)
        if report.returncode==0:
            (target/'ctrf.json').write_bytes(report.stdout)
    except (RuntimeError,subprocess.TimeoutExpired,ValueError) as error:
        result.update(confirmed_binary=None,error=str(error))
    finally:
        cleanup=cmd(['runai','delete','job',base,'-p',PROJECT],timeout=55)
        (target/'cleanup.log').write_bytes(cleanup.stdout+cleanup.stderr)
    put(record,result)
    return result


if __name__=='__main__':
    state(RUN,'running','official_tests_fresh_sandboxes')
    repeats=[1,2,3,4]
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in as_completed([pool.submit(judge,i) for i in repeats]):
            row=future.result()
            results.append(row)
            progress(RUN,len(results),len(repeats),'official_tests_fresh_sandboxes')
            print(row['repeat'],row['confirmed_binary'],row.get('verifier_summary'),flush=True)
    finish(RUN,{'metrics':{'checked_submissions':len(results),
        'verified_passes':sum(r['confirmed_binary']==1 for r in results),
        'verified_failures':sum(r['confirmed_binary']==0 for r in results)},
        'records':sorted(results,key=lambda r:r['repeat'])})
