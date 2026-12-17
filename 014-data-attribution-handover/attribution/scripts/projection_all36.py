import os,sys
from common import get,put,sha,run_path,state,now,progress
import lorif_projection_reference as ref
b=ref.D;d=run_path('lorif-projection-all-blocks')
if not (d/'run.json').exists():
 m=get(b/'run.json');m.update(id=d.name,created_at=now(),status='planned',title='全部252个模块的随机投影校准');m.pop('job',None)
 m['sources']={k:v.replace(b.name,d.name) for k,v in m['sources'].items()}
 for a in m['artifacts']:a['path']=a['path'].replace(b.name,d.name)
 put(d/'run.json',m);(d/'PROTOCOL.md').write_text((b/'PROTOCOL.md').read_text()+'\n相同面板、权重、阻尼，扩大到全部36个 transformer block。\n');state(d.name,'planned','full_depth')
q=get(b/'plan.json');q['blocks']=list(range(36));put(d/'plan.json',q)
for i in (0,17,35):
 f=b/f'gram-{i:02d}.npz';g=d/f.name;v=get(f.with_suffix('.json'));assert sha(f)==v['sha256']
 if not g.exists():os.link(f,g)
 put(g.with_suffix('.json'),{**v,'source':str(f),'plan_sha256':sha(d/'plan.json')})
if sys.argv[1]=='compute':
 ref.D=d;ref.BLOCKS=tuple(range(36));ref.work()
 r=get(d/'result.json');r['metrics']['exact_modules']=252;put(d/'result.json',r);progress(d.name,36,36,'all_blocks')
