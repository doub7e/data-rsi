"""Scoring plan for preserving shell variables while authoring the real log processor."""
import json
import re
from common import CONFIG,ROOT,get,put,run_path,sha,state,now
from behavior_scale_build_plan import target_render
from outcome_quote_inventory import scan
R='outcome-quote'
D=run_path(R+'-attribution')

def prep():
    cfg=get(ROOT/'configs/outcome-field-selection.json')
    cfg['run_prefix']=R
    put(ROOT/'configs/outcome-quote.json',cfg)
    for name,title in [(R+'-attribution','H200 早展开与保留运行期变量'),
                       (R+'-retrieval','敏感脚本、同形无变量与未引用对照'),
                       (R+'-b300','B300 未见源轨迹独立验证')]:
        d=run_path(name)
        if (d/'run.json').exists():continue
        put(d/'run.json',{'schema_version':1,'id':name,'kind':'analysis','status':'planned','created_at':now(),'title':'LoRIF · 写入可运行日志脚本 · '+title,
            'parameters':{'model_revision':CONFIG['model_revision'],'queries':'four original tool decisions in two distinct bash-log-processor-fix trials; no training updates'},
            'sources':{k:f'runs/{name}/{v}.json' for k,v in [('results','result'),('status','state'),('progress','progress')]},
            'artifacts':[{'label':'评分前冻结的口径','path':'runs/outcome-quote-attribution/PROTOCOL.md'},
                         {'label':'结果与逐条样本','path':f'runs/{name}/REPORT.md'}]})
        state(name,'planned','registered_before_scores')
    (D/'PROTOCOL.md').write_text('''# 写脚本时是否将变量留到运行阶段\n\n'
四次自然终端动作来自同一 TB-dev-v2 原题的两个实际试次。模型在创建脚本时保护了 heredoc 分隔符；只移除两个引号得到受控失败候选。官方测试隔离执行，先核实预期性能损失，受控变体单列。\n\n主方向为真实引用减受控不引用，先在每个试次中等权平均再给两个试次等权。主损失范围 action 只监督所写脚本内的变量或命令替换位置，不直接监督开头的引号。局部分隔符及整回复分别报告。另用反斜杠保护分隔符，并测试除去展开项的词面控制。局部标记出现在 body 之前，敏感和中性时其梯度必须相同。训练侧主标签限 model 实际提交的写文件 heredoc 且正文有可被早展开的内容；quote 与 bare 分开计，不执行训练内容。\n\n强例子须同时满足 ①原任务官方测试的实际差异；②H200 原始前12中至少6例真实需要保留运行期内容，且超过长度匹配与负尾；③条件池每类至少10个时 AUROC≥0.70。另报告模型生成的有无引号是否都自然出现、B300 排除进入 H200 的源行后还剩多少证据，及格式线索与功能语义无法区分的部分。无论检索结果均报告全头部。\n'''.replace("\n'\n","\n"))
    qs=[];eps=[];refs=[];fam={k:{} for k in ['observed','alternative','inert']}; grouped={}
    for task,trial,f,c,head,mo in scan():
        if task!='bash-log-processor-fix' or '/workdir/data/process_logs.sh' not in head:continue
        data=get(f);msg=data['response']['choices'][0]['message'];text,ranges,_=target_render(msg)
        prefix=[{'role':m['role'],'content':m['content']} for m in data['request']['messages']]
        marker=mo[1]+mo[2]+mo[1];assert marker=="'EOF'"
        header=text.rindex(head);lit=header+head.rindex(marker)
        # The action string is JSON encoded. Mapping covers exactly its escaped representation.
        dec=json.dumps(c,ensure_ascii=False)[1:-1]; assert text[header:].startswith(dec)
        end=header+len(dec);original=text[lit:end];body=original[len(marker):]
        matches=list(re.finditer(r'\$(?:\{[A-Za-z_]\w*\}|[A-Za-z_]\w*|[0-9@#?]|\()',body))
        assert len(matches)>3
        masked=list(body)
        for m in matches:masked[m.start()]='X'
        masked=''.join(masked)
        key=trial+'-'+f.stem;grouped[key]=trial
        for label,marker_value,cell in [('quoted',marker,body),('bare','EOF',body),('escaped',r'\\EOF',body),('inert_q',marker,masked),('inert_b','EOF',masked)]:
            raw=text[:lit]+marker_value+cell+text[end:]
            qid=key+'-'+label
            spans=[[lit+len(marker_value)+m.start(),lit+len(marker_value)+m.end()] for m in matches]
            q={'id':qid,'task':task,'repeat':len(qs)+1,'context_id':key,'source':str(f.relative_to(ROOT)),'source_sha256':sha(f),
               'message_index':len(prefix),'step_id':None,'verifier_reward':int(label in ('quoted','escaped')),
               'target_char_spans':{'visible_content':[[0,len(raw)]],'format_local':[[lit,lit+len(marker_value)]],'action_local':spans},
               'observed':label=='quoted','variant':label,'rendering':'preserves actual model text; controlled intervention in tool command'}
            # These are actual JSON tool commands; no code is run by the preparation job.
            wanted=c.replace(marker,{'quoted':marker,'bare':'EOF','escaped':'\\EOF','inert_q':marker,'inert_b':'EOF'}[label],1)
            if label in ('quoted','bare','escaped'):
                assert json.dumps(wanted,ensure_ascii=False)[1:-1] in raw
            qs.append(q);eps.append({'repeat':q['repeat'],'source':q['source'],'source_sha256':q['source_sha256'],
                        'reward':q['verifier_reward'],'conversations':prefix+[{'role':'assistant','content':raw}],
                        'assistant_messages':[{'message_index':len(prefix),'step_id':None,'copied_context':False}]})
        refs.append({'unit':key,'trial':trial,'source':str(f.relative_to(ROOT)),'sha256':sha(f),'expansion_sites':len(matches)})
    assert len(refs)==4
    groups=sorted(set(grouped.values()));contrasts=[]
    def make(family,sets,good,bad):
        weights={}
        for t in sets:
            units=[k for k,x in grouped.items() if x==t]
            for k in units:
                for suffix,sign in [(good,1),(bad,-1)]:
                    weights[k+'-'+suffix]=sign/(len(sets)*len(units))
        return weights
    for name,z,b in [('observed','quoted','bare'),('alternative','escaped','bare'),('inert','inert_q','inert_b')]:
        w=make(name,groups,z,b);fam[name]=w;contrasts.append({'id':name+'__mean','weights':w})
        if name=='observed':
            for t in groups:contrasts.append({'id':name+'_'+t.split('--')[-1]+'__mean','weights':make(name,[t],z,b)})
    contrasts.append({'id':'interaction__mean','weights':{**fam['observed'],**{k:-v for k,v in fam['inert'].items()}}})
    ep=D/'query-input-episodes.json';put(ep,{'episodes':eps})
    put(D/'query-plan.json',{'episodes_path':str(ep.relative_to(ROOT)),'episodes_sha256':sha(ep),'queries':qs,'contrasts':contrasts,
       'source_contexts':refs,'status':'frozen_before_scores','scope_note':'local = delimiter; action = expansion sites; inert = placeholders at identical character positions'})
if __name__=='__main__':prep()

