"""Change only the scoring representation of fixed visible queue actions; no terminal execution."""
from common import ROOT,finish,get,now,progress,put,run_path,sha,state
from top_readback_query_plan import leading,SRC,SIDES,TOP
import sys
R='top-readback-query-boundary'
D=run_path(R)
def prepare():
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':R,'kind':'analysis','created_at':now(),'status':'planned','title':'LoRIF · 原始前三 · 推理文字与闭合标签分开改写',
          'parameters':{'source':'s06/s08 have byte-identical actions; s09 is sole actual queue rejection','selection':'unfiltered original top three','fixed_ids':TOP,'adapted_after_observing_natural_per_reply_scores':True},
          'sources':{k:'runs/'+R+'/'+v+'.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
          'artifacts':[{'label':'冻结文本和两因素设计','path':'runs/'+R+'/variants.json'},{'label':'逐条与四题分数','path':'runs/'+R+'/score-changes.json'},
                       {'label':'解释与可能限制','path':'runs/'+R+'/REPORT.md'}]})
        state(R,'planned','freeze_rendering_boundary_interventions')
    src=get(SRC/'query-plan.json');es={e['repeat']:e for e in get(ROOT/src['episodes_path'])['episodes']}
    qs={r['id'][-3:]:r for r in src['queries'] if r['context_id']=='fix_async_worker_queue--s02--c005'}
    originals={k:es[qs[k]['repeat']] for k in ('s06','s08','s09')}
    assert originals['s06']['conversations'][:-1]==originals['s08']['conversations'][:-1]==originals['s09']['conversations'][:-1]
    leads={};acts={};content={}
    for k,ep in originals.items():
        leads[k],acts[k]=leading(ep['conversations'][-1]['content'])
        content[k]=leads[k].strip().removeprefix('<think>').strip().removesuffix('</think>').strip()
    assert acts['s06']==acts['s08']
    variants=[];out=[];episodes=[]
    for k in ('s06','s08','s09'):
        q=qs[k];source=get(ROOT/q['source']);visible=source['message']['content']
        accepted=k!='s09'
        pool=[('original',leads[k]),('original_toggle_tag',leads[k].replace('</think>','') if k=='s08' else leads[k]+'</think>'),
              ('original_place_open_tag',leads[k].replace('</think>','<think>') if k=='s08' else leads[k]+'<think>')]
        if k in ('s06','s08'):
            # Identical prefix, action and whitespace for both texts. The only difference between these two variants is the closing tag itself.
            for boundary,tag in [('open',''),('closed','</think>')]:
                pool.append(('factorial_'+boundary,'<think>\n'+content[k]+'\n'+tag+'\n\n\n\n'))
        if k=='s09':
            # Contrast a longer blank separator with the closing tag when the parser still sees the same visible s09.
            pool.append(('original_linebreaks',leads[k]+'\n\n'))
        for suffix,pre in pool:
            label=k+'_'+suffix
            target=pre+acts[k]
            spec={'id':label,'source':q['source'],'source_sha256':q['source_sha256'],'context_id':q['context_id'],'repeat':len(out),
                  'task':q['task'],'message_index':q['message_index'],'verifier_reward':int(accepted),
                  'target_char_spans':{n:[[0,len(target)]] for n in ['visible_content','action_local','format_local']}}
            out.append(spec);episodes.append({'source':q['source'],'source_sha256':q['source_sha256'],'repeat':spec['repeat'],
                 'conversations':originals[k]['conversations'][:-1]+[{'role':'assistant','content':target}]})
            variants.append({'id':label,'source_query_id':q['id'],'visible_unchanged':True,'parser_accepted':accepted,
                 'old_scored_preamble':leads[k],'new_scored_preamble':pre,'action_identical':True})
    p=D/'episodes.json';put(p,{'episodes':episodes});put(D/'variants.json',variants)
    put(D/'query-plan.json',{'episodes_path':str(p.relative_to(ROOT)),'episodes_sha256':sha(p),'queries':out,'source_plan_sha256':sha(SRC/'query-plan.json')})
    state(R,'planned','frozen_same_action_factorial')
    print('registered',len(variants))
def calculate():
    import numpy as np
    from safetensors.numpy import load_file
    meta=get(SIDES/'preconditioned-train.json');p=SIDES/'preconditioned-train.safetensors'
    assert meta['sha256']==sha(p) and meta['turn_ids']==TOP
    mats=load_file(str(p));vecs=np.concatenate([mats[k] for k in meta['layer_names']],axis=1).astype(np.float64)
    vals={};tokens={};qrows=get(D/'query-tokens.json')['queries']
    for i,q in enumerate(qrows):
        f=D/'elementary'/f'q{i:04d}.safetensors';m=get(f.with_suffix('.json'));assert sha(f)==m['sha256'] and m['id']==q['id']
        key=q['id'];vals[key]=vecs@load_file(str(f))['full'].astype(np.float64)
        tokens[key]=q['target_end']-q['target_start']
    hist={r['id'][-3:]:r['scores'] for r in get(SIDES/'replies.json') if r['context']=='fix_async_worker_queue--s02--c005'}
    calib={k:float(np.max(abs(vals[k+'_original']-[hist[k][str(t)] for t in TOP]))) for k in ['s06','s08','s09']}
    pairs={'close_s06_original':('s06_original_toggle_tag','s06_original'),
           'remove_close_s08_original':('s08_original_toggle_tag','s08_original'),
           'close_s09_original':('s09_original_toggle_tag','s09_original'),
           'second_open_vs_close_s06':('s06_original_place_open_tag','s06_original_toggle_tag'),
           'second_open_vs_close_s09':('s09_original_place_open_tag','s09_original_toggle_tag'),
           'linebreak_vs_no_sep_s09':('s09_original_linebreaks','s09_original'),
           'close_s06_same_whitespace':('s06_factorial_closed','s06_factorial_open'),
           'close_s08_same_whitespace':('s08_factorial_closed','s08_factorial_open'),
           'change_text_only_open':('s08_factorial_open','s06_factorial_open'),
           'change_text_only_closed':('s08_factorial_closed','s06_factorial_closed')}
    deltas={n:(vals[x]-vals[y]).tolist() for n,(x,y) in pairs.items()}
    four={}
    for key,v in vals.items():
        sample=key[:3];w=.25 if sample=='s09' else -1/60
        four[key]=(w*(v-vals[sample+'_original'])).tolist()
    put(D/'score-changes.json',{'training_turns':TOP,'single_reply_scores':{k:v.tolist() for k,v in vals.items()},
        'supervised_tokens':tokens,'absolute_replay_errors':calib,'paired_differences':deltas,'pairs':pairs,
        'frozen_whole_query_delta':four})
    fmt=lambda nums:' / '.join(f'{v:+.3f}' for v in nums)
    lines=['# 推理正文和回复分隔符的分别作用','',
      '三个数依次对应原始全库排名前三的训练 turn 5776、1443、1681。原始 s06 与 s08 的末端分析、计划、命令、时长和格式逐字相同，两者均被工具接受。此试验一直保持 parser 所见回复不动，仅改计分文本的边界和前导文字。','',
      '|单因素对照（前者减后者）|单回复绝对分数的变化|','|---|---:|']
    lhs={'close_s06_original':'s06 原文仅加闭合标签','remove_close_s08_original':'s08 原文仅去闭合标签','close_s09_original':'s09 原文仅加闭合标签','second_open_vs_close_s06':'s06 再加开放标签 vs 正常闭合','second_open_vs_close_s09':'s09 再加开放标签 vs 正常闭合','linebreak_vs_no_sep_s09':'s09 原文仅加两个换行','close_s06_same_whitespace':'固定 s06 文字与空白，仅加闭合标签','close_s08_same_whitespace':'固定 s08 文字与空白，仅加闭合标签','change_text_only_open':'固定不闭合，s08 文字减 s06 文字','change_text_only_closed':'固定闭合，s08 文字减 s06 文字'}
    lines += ['| '+lhs[k]+' | '+fmt(v)+' |' for k,v in deltas.items()]
    lines+=['','单份恢复的差对四题总分贡献 −1/60，原 s09 的差乘 +1/4。原文再次反传与旧冻结单条分数最大绝对差 '+str(round(max(calib.values()),5))+'。对闭合符的敏感性可能来自模型预测该符号或其后的动作；此处保持作者的公开回复和真实工具结局不变。','',
       '[完整分数与实际监督长度](score-changes.json) · [每条只改哪里](variants.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(R,{'metrics':{'raw_training_turns':3,'variants':len(vals),'max_replay_error':max(calib.values())},'report':'REPORT.md','scores':'score-changes.json'})
def gpu():
    import top_readback_query_compute as core
    core.RUN=R;core.D=D;core.calculate=calculate
    core.generate()
if __name__=='__main__':{'prepare':prepare,'generate':gpu,'calculate':calculate}[sys.argv[1]]()

