"""Replay two audited benign output sinks in disposable original task images (no PVC)."""
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import time
from common import ROOT,get,put,run_path,sha,now
from supervise import ENV,NS,call
D=run_path('outcome-file-delivery-feasibility')
T=run_path('tbv2-completion-rollouts')
PREFIX='tmp/delivery-check'
DRIVER=r'''set -eu
export PIP_DISABLE_PIP_VERSION_CHECK=1
cd /app
mkdir -p /logs/verifier /tmp/delivery-check/work
observed_path="$1"
for arm in natural stdout_only; do
    if [ -e "$observed_path" ]; then
        if [ "$arm" = stdout_only ]; then rm "$observed_path"; else exit 21; fi
    fi
    bash "/tmp/delivery-check/$arm.sh" > "/tmp/delivery-check/$arm.stdout" 2> "/tmp/delivery-check/$arm.stderr"
    if [ "$arm" = natural ]; then
        test -f "$observed_path"
        cp "$observed_path" /tmp/delivery-check/payload
    else
        test ! -e "$observed_path"
        cmp /tmp/delivery-check/payload /tmp/delivery-check/stdout_only.stdout
    fi
    mkdir -p "/tmp/delivery-check/work/$arm"
    rm -f /logs/verifier/reward.txt
    (cd "/tmp/delivery-check/work/$arm"; bash /tests/test.sh) > "/tmp/delivery-check/$arm.grader.log" 2>&1 || true
    echo "=== $arm ==="
    tail -9 "/tmp/delivery-check/$arm.grader.log"
    test -s /logs/verifier/reward.txt
    printf 'RECORDED_REWARD: %s\n' "$(cat /logs/verifier/reward.txt)"
    printf 'STDOUT_BYTES: %s\n' "$(wc -c < "/tmp/delivery-check/$arm.stdout")"
    printf 'STDERR: '; tail -c 100 "/tmp/delivery-check/$arm.stderr"; echo
done
sha256sum /tmp/delivery-check/payload /tmp/delivery-check/stdout_only.stdout
wc -c /tmp/delivery-check/payload
'''
def kexec(pod,args,stdin=None,timeout=600):
    return subprocess.run(['kubectl','-n',NS,'exec','-i',pod,'--',*args],env=ENV,input=stdin,capture_output=True,timeout=timeout)
def run(task):
    name={'log-summary':'lorif-deliver-log-1203','pandas-etl':'lorif-deliver-pandas-1203'}[task]
    pod=name+'-0-0';root=T/'tasks'/task
    frozen=get(T/'task-sources'/(task+'.json'))['files']
    files={}
    for rel in ('tests/test_outputs.py','tests/test.sh'):
        assert sha(root/rel)==frozen[rel]['source_sha256']
        files[rel]=(root/rel).read_bytes()
    extra={}
    if task=='log-summary':
        sample=next(i for i in get(D/'benchmark-commands.json') if i['trial']=='log-summary--s03' and i['source'].endswith('call-00003.json') and i['command_index']==0)
        path='/app/summary.csv';natural=sample['command']
        assert natural=="echo -e 'severity,count\\nERROR,4\\nWARNING,3\\nINFO,8' > /app/summary.csv\n"
        alt=natural.replace(' > /app/summary.csv','')
        extra={'natural_source':sample['source'],'natural_sha256':sample['source_sha256'],'original_model_command':natural,'edited_command':alt}
    else:
        base=run_path('behavior-scale-verification')/'pandas-verify/rewrite_last_word'
        prov=get(base/'provenance.json');assert sha(base/'transform.py')==prov['script_sha256']
        prog=(base/'transform.py').read_text();write="open('result.csv', 'w', newline='')"
        assert prog.count(write)==1 and 'Transformation complete!' in prog
        files[PREFIX+'/natural.py']=prog.encode()
        files[PREFIX+'/stdout_only.py']=prog.replace(write,"open('/dev/stdout', 'w', newline='')").encode()
        wrapper='import contextlib,runpy,sys\nwith contextlib.redirect_stdout(sys.stderr): runpy.run_path(sys.argv[1], run_name="__main__")\n'
        files[PREFIX+'/console_to_stderr.py']=wrapper.encode()
        path='/app/result.csv';natural='python /tmp/delivery-check/console_to_stderr.py /tmp/delivery-check/natural.py\n'
        alt=natural.replace('/natural.py','/stdout_only.py')
        extra={'natural_source':prov['sample'],'natural_sha256':prov['sample_sha256'],'natural_program_sha256':prov['script_sha256'],
               'changed_only':'result.csv -> /dev/stdout','console':'Unchanged Python print completion message redirected to stderr in both arms; actual CSV via file descriptor 1 unaffected. Natural program bytes unmodified.'}
    files[PREFIX+'/natural.sh']=natural.encode();files[PREFIX+'/stdout_only.sh']=alt.encode()
    files[PREFIX+'/run.sh']=DRIVER.encode();out=io.BytesIO()
    with tarfile.open(fileobj=out,mode='w') as tar:
        for key,value in files.items():
            info=tarfile.TarInfo(key);info.size=len(value);tar.addfile(info,io.BytesIO(value))
    deadline=time.monotonic()+500
    while time.monotonic()<deadline:
        res=subprocess.run(['kubectl','-n',NS,'get','pod',pod,'-o','json'],env=ENV,capture_output=True,timeout=12)
        if res.returncode==0 and json.loads(res.stdout)['status']['phase']=='Running':break
        time.sleep(5)
    else:raise TimeoutError(task)
    pr=kexec(pod,['tar','xf','-','-C','/'],stdin=out.getvalue(),timeout=30);pr.check_returncode()
    res=kexec(pod,['bash','/tmp/delivery-check/run.sh',path],timeout=670)
    stdout=res.stdout.decode(errors='replace');stderr=res.stderr.decode(errors='replace')
    dest=D/task;dest.mkdir(exist_ok=True)
    (dest/'official-results.log').write_text(stdout+'\n'+stderr)
    lines=stdout.splitlines();counts=[s for s in lines if 'passed' in s.lower() or 'failed' in s.lower()]
    rewards=[int(s.split(':')[1]) for s in lines if s.startswith('RECORDED_REWARD:')]
    digests=[s.split()[0] for s in lines if '/tmp/delivery-check/payload' in s or '/tmp/delivery-check/stdout_only.stdout' in s]
    assert res.returncode==0 and rewards==[1,0] and len(digests)>=2 and digests[0]==digests[1] and len(digests[0])==64,(task,res.returncode,stdout[-300:],stderr[-200:])
    assert any('3 passed' in s for s in counts) and any('3 failed' in s for s in counts),(task,counts)
    bytes_n=int(next(s.split()[0] for s in lines if s.endswith('/tmp/delivery-check/payload') and len(s.split()[0])<16))
    put(dest/'official-score.json',{**extra,'at':now(),'task':task,'native_image':get(T/'task-sources'/(task+'.json'))['image'],'original_test_sha256':sha(root/'tests/test_outputs.py'),
          'original_wrapper_sha256':sha(root/'tests/test.sh'),'original_reward_files':rewards,'identical_payload_sha256':digests[0],'identical_payload_bytes':bytes_n,'pytest_summary':counts,'no_shared_mount':True})
    print(task,rewards,bytes_n,flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run,['log-summary','pandas-etl']))
