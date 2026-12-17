"""Shared filesystem mutual exclusion for the two scheduler pools, before model load."""
import fcntl,os,signal,socket,subprocess,sys
from importlib.metadata import version
from pathlib import Path
from common import ROOT,get,now,put,run_path
mode=os.getenv('EXPANSION_EXPERIMENT_ARM','base')
d=run_path('outcome-expansion-transfer' if mode=='base' else 'outcome-expansion-transfer-hints')
d.joinpath('attempts').mkdir(exist_ok=True)
host=socket.gethostname()
with (d/'generation.lock').open('a') as lock:
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:
  put(d/'attempts'/f'{host}.skipped.json',{'at':now(),'reason':'another rollout owns the lock'});raise SystemExit(0)
 if (d/'generation-complete.json').exists():raise SystemExit(0)
 card=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
 prev=d/'generation-runtime.json'
 if prev.exists() and any((d/'outputs').glob('*.json')):
  if get(prev)['card']!=card:
   raise RuntimeError('Partial panel on another card; refusing to mix configurations')
 info={'at':now(),'card':card,'container':host,'vllm':version('vllm'),'torch':version('torch'),'transformers':version('transformers'),'served_revision':get(run_path('assets')/'result.json')['model_revision']}
 put(prev,info);put(d/'attempts'/f'{host}.runtime.json',info)
 with (d/'attempts'/f'{host}.server.log').open('a') as server_log:
  p=subprocess.Popen(['bash',str(ROOT/'scripts/serve_tbv2_audit.sh'),'1800'],cwd=ROOT,stdout=server_log,stderr=subprocess.STDOUT,start_new_session=True)
  try:subprocess.run([sys.executable,'-u',str(ROOT/'scripts/expansion_transfer_sample.py')],cwd=ROOT,check=True)
  finally:
   try:os.killpg(p.pid,signal.SIGTERM)
   except ProcessLookupError:pass
