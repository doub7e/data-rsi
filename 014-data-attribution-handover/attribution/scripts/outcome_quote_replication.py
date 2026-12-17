"""Score-blind eligibility of archived completions from the disjoint s02 rollout."""
import hashlib,re,sys
from common import ROOT,get,put,run_path,now,sha,state
from behavior_scale_format import load_parser
r='outcome-quote-heldout';d=run_path(r)
if not (d/'run.json').exists():
 put(d/'run.json',dict(schema_version=1,id=r,kind='analysis',title='LoRIF · 不同原始轨迹的日志脚本复核',created_at=now(),status='planned',parameters={'protocol':'All 32 archived completions from two new contexts, count all legal full writes, retain duplicate programs and count their hashes. Same grader and paired two-character removal.'},sources={'status':f'runs/{r}/state.json','progress':f'runs/{r}/progress.json','results':f'runs/{r}/result.json'},artifacts=[{'label':'独立复核结果','path':f'runs/{r}/REPORT.md'}]))
state(r,'running','freeze_s02_queries')
rows=[];inventory=[];parser=load_parser()
for f in sorted((run_path('behavior-scale-sampling')/'samples').glob('bash-log-processor-fix*/*.json')):
 v=get(f);a=parser.parse_response(v['message'].get('content') or '')
 rec={'source':str(f.relative_to(ROOT)),'sha256':sha(f),'context':f.parent.name,'seed_id':f.stem,'accepted':not a.error,'eligible':False}
 inventory.append(rec)
 if a.error:continue
 for cmd in a.commands:
  c=cmd.keystrokes;head,_,rest=c.partition('\n')
  m=re.fullmatch(r"cat > /workdir/data/process_logs.sh << '([A-Z][A-Z0-9_]*)'",head)
  if not m or not rest.endswith('\n'+m[1]+'\n'):continue
  body=rest[:-len(m[1])-1];bare=head[:m.start(1)-1]+m[1]+'\n'+rest
  assert len(c)-len(bare)==2
  rec['eligible']=True;h=hashlib.sha256(body.encode()).hexdigest()
  rows.append(dict(id=f.parent.name.split('--')[-1]+'-'+f.stem,source=rec['source'],source_sha256=rec['sha256'],context=f.parent.name,body_sha256=h,quoted=c,bare=bare,body=body,companion=[x.keystrokes for x in a.commands if x.keystrokes!=c]))
assert len(inventory)==32 and len(rows)==7
put(d/'model-writes.json',rows);put(d/'heldout-inventory.json',inventory)
