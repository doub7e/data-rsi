from common import *
import os
base=run_path('outcome-quote-attribution');prefix='outcome-quote-support';d=run_path(prefix+'-attribution')
for suffix in ['attribution','retrieval','b300']:
    new=run_path(prefix+'-'+suffix)
    if not (new/'run.json').exists():
        m=get(run_path('outcome-quote-'+suffix)/'run.json')
        m.update(id=new.name,title='LoRIF · 同样带引号时对比展开项 · '+suffix,created_at=now())
        m.pop('job',None)
        m['parameters']={'adaptive_followup':True,'reason':'Observed zero bare examples; initial signed result preserved','primary':'action__sensitivity__mean'}
        m['sources']={k:f'runs/{new.name}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]}
        m['artifacts']=[{'label':'预注册及证据门槛','path':f'runs/{d.name}/PROTOCOL.md'},{'label':'检索结果','path':f'runs/{new.name}/REPORT.md'}]
        put(new/'run.json',m);state(new.name,'planned','registered_before_new_scores')
(d/'PROTOCOL.md').write_text('适应性后续实验。全部识别到的训练写入都带引号，原来的有无引号差分无法区分训练决策。改问：保持两边引号不变，仅对真实脚本会展开的变量位置和改成中性字母的相同位置求梯度差。预先规定主 query 为 action__sensitivity__mean，条件池为实际 quoted 文件写入有展开项 vs 无展开项；AUROC 至少 .70、去重正尾至少 6/12，并正负尾都列出。整回复、绝对正例、bare 同样做差及两个试次各自的 query 作对照。B300 重新计算，仅在源行上留出 H200。仅标记引号的损失看不到后文，相同前缀下不解释其数值差。\\n')
cfg=get(ROOT/'configs/outcome-quote.json');cfg.update(run_prefix=prefix,gradient_scopes=['full','action']);put(ROOT/'configs/outcome-quote-support.json',cfg)
src=get(base/'query-plan.json');groups=src['source_contexts'];trials=sorted({x['trial'] for x in groups})
specs=[('sensitivity','quoted','inert_q',trials),('positive','quoted',None,trials),('bare_sensitivity','bare','inert_b',trials)]
specs += [('sensitivity_'+t.split('--')[-1],'quoted','inert_q',[t]) for t in trials]
con=[]
for name,a,b,ts in specs:
    weights={}
    for t in ts:
        units=[x['unit'] for x in groups if x['trial']==t]
        for k in units:
            w=1/(len(ts)*len(units));weights[k+'-'+a]=w
            if b:weights[k+'-'+b]=-w
    con.append({'id':name+'__mean','weights':weights})
src['contrasts']=con;put(d/'query-plan.json',src)
tk=get(base/'query-tokens.json');tk['query_plan_sha256']=sha(d/'query-plan.json')
for q in tk['queries']:q['scopes']={k:v for k,v in q['scopes'].items() if k in ('full','action')}
put(d/'query-tokens.json',tk)
(d/'elementary').mkdir(exist_ok=True)
for i,q in enumerate(tk['queries']):
    f=base/'elementary'/f'q{i:04d}.safetensors';g=d/'elementary'/f.name;c=get(f.with_suffix('.json'))
    assert c['id']==q['id'] and sha(f)==c['sha256']
    if not g.exists():os.link(f,g)
    put(g.with_suffix('.json'),{**c,'query_plan_sha256':sha(d/'query-plan.json'),'token_file_sha256':sha(d/'query-tokens.json'),'compatible_gradient':str(f.relative_to(ROOT))})

