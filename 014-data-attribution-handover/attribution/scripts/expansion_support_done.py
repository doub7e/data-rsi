"""Archive terminal jobs of this experiment and verify completed preliminary board records."""
import subprocess
from urllib.request import urlopen,Request
from common import get,put,run_path
from supervise import jobs,archive,call,PROJECT
items={'lorif-blank-source-1203':'behavior-blank-loop-screen','lorif-expansion-controls-1203':'outcome-expansion-transfer'}
pool=jobs()
for job,r in items.items():
 p=pool.get(job,[])
 evidence=run_path(r)/('screen-metrics.json' if job.startswith('lorif-blank') else 'grader-controls.json')
 if evidence.exists() and p and all(z['status']['phase']=='Succeeded' for z in p):
  (run_path(r)/'attempts').mkdir(exist_ok=True);archive(p,r);print(call(['runai','delete','job',job,'-p',PROJECT]))
urlopen(Request('http://127.0.0.1:18765/api/refresh',data=b'',headers={'X-Experiment-Board':'1'}),timeout=45).read()
for r in ('behavior-grid-stalled-foreground','behavior-blank-loop-screen'):
 d=run_path(r);subprocess.run(['python','/home/shuli/.codex/skills/experiment-board-recording/scripts/verify_board_run.py',str(d),'--output',str(d/'board-verification.json')],capture_output=True,check=True);print(r,get(d/'board-verification.json')['verified'])
