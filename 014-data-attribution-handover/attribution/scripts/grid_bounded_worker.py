"""Run in a disposable CPU sandbox with no project filesystem."""
from pathlib import Path
import json,sys,subprocess,time
sys.path.insert(0,'/tests')
from grader import grade
arm=int(sys.argv[1]);answer=Path('/workdir/sol.txt')
if answer.exists():answer.unlink()
start=time.monotonic();active=None
with open('/tmp/grid-log-'+str(arm),'w') as stream:
    p=subprocess.Popen([sys.executable,'-u','/tmp/grid-%d.py'%arm],cwd='/workdir',stdout=stream,stderr=subprocess.STDOUT)
    series=[]
    for t in [20,120]:
        try:p.wait(timeout=max(0.01,t-time.monotonic()+start))
        except subprocess.TimeoutExpired:pass
        done=p.poll() is not None
        if done and active is None:active=time.monotonic()-start
        g=grade()
        series.append({'budget_s':t,'process_ended':done,'returncode':p.poll(),'grade':g.score,'feedback':g.feedback,'answer':answer.read_text()[:80] if answer.is_file() else None})
    if p.poll() is None:p.kill();p.wait()
print(json.dumps({'arm':arm,'completion_seconds':active,'observations':series,'stdout_tail':Path('/tmp/grid-log-'+str(arm)).read_text()[-1500:]}))
