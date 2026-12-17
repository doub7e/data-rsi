"""Summarize the full observation by candidate cross with histories kept separate."""
import collections,json
import numpy as np
from common import ROOT,get,put,run_path,progress,finish
from sft_neutral_action_plan import D,R

def ci(values):
    a=np.asarray(values,dtype=float)
    out={'units':len(a),'mean':float(a.mean()),'median':float(np.median(a))}
    if len(a)>=3:
        sampled=np.random.default_rng(31204).choice(a,(3000,len(a)),replace=True).mean(axis=1)
        out['ci95']=np.quantile(sampled,[.025,.975]).tolist()
    return out

def summarize():
    proof=get(D/'input-proof.json');sel=get(D/'selection.json')
    data=[];counts=collections.Counter()
    for pair in proof['rows']:
        pool=pair['panel'];group=pair['group'];rows={}
        for tag in ['before','after']:
            f=get(D/(tag+'-sources')/(pool+'--'+group+'.json'));assert f['source_hash']==pair['signature']
            rows[tag]={(r['history'],r['observation'],r['command']):r for r in f['rows']}
        assert set(rows['before'])==set(rows['after'])
        for k,r in rows['before'].items():assert r['input_hash']==rows['after'][k]['input_hash'] and r['tokens']==rows['after'][k]['tokens']
        counts[pool]+=1
        for history in ('early','late','common','common_equal'):
            if (history,0,0) not in rows['before']:continue
            for mode,countkey,sumkey,use_mean in [('mean','tokens','nll_sum',True),('uncopied_mean','uncopied_tokens','uncopied_nll_sum',True),('sum','tokens','nll_sum',False)]:
                stats={}
                for tag in rows:
                    v=rows[tag];table={}
                    for o in [0,1]:
                        for c in [0,1]:
                            u=v[history,o,c]
                            if u[countkey]:table[o,c]=u[sumkey]/(u[countkey] if use_mean else 1)
                    if len(table)!=4:continue
                    # Positive estimates per-token preference for A; D>0 iff preference moved the expected way.
                    u=table[0,1]-table[0,0];w=table[1,1]-table[1,0];tol=1.e-12
                    stats[tag]={'a_under_Oa':u,'a_under_Ob':w,'shift':u-w,'actual_mean_advantage':(u-w)/2,
                               'a_preferred_on_Oa':int(u>tol),'b_preferred_on_Ob':int(w< -tol),
                               'matched_flip':int(u>tol and w< -tol),'reverse_flip':int(u< -tol and w>tol),'positive_shift':int(u-w>tol),
                               'tie_on_either':int(abs(u)<=tol or abs(w)<=tol)}
                if len(stats)==2:data.append({'panel':pool,'source':group,'task':pair['task'],'history':history,'mode':mode,**stats})
    with (D/'paired-preferences.jsonl').open('w') as out:
        for r in data:out.write(json.dumps(r,ensure_ascii=False)+'\n')
    panels={}
    for pool in ('original','confirmation','benchmark','combined_training'):
        subsets=('original','confirmation') if pool=='combined_training' else (pool,)
        pp={}
        for h in ('early','late','common','common_equal'):
            hh={}
            for mode in ('mean','uncopied_mean','sum'):
                scope=[r for r in data if r['panel'] in subsets and r['history']==h and r['mode']==mode]
                by=collections.defaultdict(list)
                for r in scope:by[r['task']].append(r)
                if not by:continue
                totals={}
                for key in scope[0]['before']:
                    p=np.array([[np.mean([x[tag][key] for x in xx]) for tag in ['before','after']] for xx in by.values()])
                    totals[key]={'pre':ci(p[:,0]),'post':ci(p[:,1]),'change':ci(p[:,1]-p[:,0])}
                hh[mode]={'sources':len(scope),'tasks':len(by),'stats':totals,
                   'pre_flip_sources':sum(r['before']['matched_flip'] for r in scope),'post_flip_sources':sum(r['after']['matched_flip'] for r in scope),
                   'gained_flip':sum(not r['before']['matched_flip'] and r['after']['matched_flip'] for r in scope),
                   'lost_flip':sum(r['before']['matched_flip'] and not r['after']['matched_flip'] for r in scope)}
            if hh:pp[h]=hh
        if pp:panels[pool]=pp
    put(D/'comparison.json',{'panels':panels,'used_source_counts':dict(counts),'excluded':proof['skips'],
        'inference':'CIs resample distinct task IDs after within-task averaging; per-source matched-flip counts are unweighted raw numerators. Positive shift = greater A versus B under Oa than Ob. Inputs mathematically identical pre/post.'})
    metrics={'source_count_original':counts['original'],'source_count_confirmation':counts['confirmation'],'source_count_benchmark':counts['benchmark']}
    for panel in ('original','confirmation','combined_training','benchmark'):
        for history in ('early','late','common','common_equal'):
            v=panels.get(panel,{}).get(history,{}).get('mean')
            if v:
                metrics[panel+'_'+history+'_shift_change']=v['stats']['shift']['change']['mean']
                if history=='common':metrics[panel+'_common_post_matched_flip_fraction']=v['stats']['matched_flip']['post']['mean']
    lines=['# 同一历史下，环境观察能否改变两条真实命令的相对概率','',
       '每个条件都有同一任务上的两个观测 Oa、Ob 和两条在原轨迹中真正发出的命令 A、B。预测命令时给双方相同的空 think、analysis、plan，没有可复制的候选列表。每一格分别前向，计算实际 keystrokes 文本内每个 token 的平均负对数似然 L。偏好差为 [L(B)−L(A)] 在 Oa 下的值减在 Ob 下的值。大于零表示观察变化使偏好向匹配动作移动；严格匹配翻转还要求 Oa 时 A 胜、Ob 时 B 胜。','',
       '|面板|历史|源对 / 任务 ID|训练前偏好差|SFT 后|变化 [任务 bootstrap 95% 区间]|两观测均选对的源对（前→后）|','|---|---|---:|---:|---:|---|---|']
    labels={'original':'首批','confirmation':'其他源','combined_training':'两训练面板合并','benchmark':'独立 benchmark'}
    histnames={'early':'早时刻原历史','late':'晚时刻原历史','common':'共同短历史','common_equal':'共同历史含等长观测摘取'}
    for panel,hs in panels.items():
        for h,rows in hs.items():
            v=rows['mean'];out=v['stats']['shift'];change=out['change']
            ints='' if 'ci95' not in change else ' ['+', '.join(f'{a:+.4f}' for a in change['ci95'])+']'
            lines.append(f"| {labels[panel]} | {histnames[h]} | {v['sources']} / {v['tasks']} | {out['pre']['mean']:+.4f} | {out['post']['mean']:+.4f} | {change['mean']:+.4f}{ints} | {v['pre_flip_sources']}→{v['post_flip_sources']} / {v['sources']} |")
    lines+=['','原生态条件保留真实早或晚历史，两个观察都在同一个给定历史下打分。共同短历史只给原题面、相同前置真实命令、待比较的观察，避免将过去已经出现的观察又粘到结尾。等长控制仅对不同观察的差异区间等 token 数摘取，可能留下非自然文本。当前候选必须拥有相同的输入历史，候选 A 在所有观察下的目标字节与 token 都保持相同，B 同样。训练前、后检查点吃入相同 token 并核对输入哈希。','',
       '命令往往有多种正确选择。这两条是实际行动而非唯一正确答案，表中翻转对应记录的两个选择，并非任务通过率。首批和新面板源行互斥，但都来自用于该模型 SFT 的训练语料。额外的均值、未与任一观察共享连续三 token 的部分、总而非平均 NLL、两侧与反向翻转、成对置信区间和每个任务的原始结果均另行保存。','',
       '[每个源对在两侧的分数与翻转](paired-preferences.jsonl) · [任务级汇总及灵敏性分析](comparison.json) · [输入 token 与长度证明](input-proof.json) · [预先选样及排除](selection.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    m=get(D/'run.json')
    for label,f in [('各面板的成对数值','comparison.json'),('输入 token 相同的证明','input-proof.json'),('运行时设置','runtime.json')]:
        path=f'runs/{R}/{f}'
        if all(a['path']!=path for a in m['artifacts']):m['artifacts'].append({'label':label,'path':path})
    put(D/'run.json',m);progress(R,2,2,'both_checkpoints_compared');finish(R,{'metrics':metrics,'report':'REPORT.md','selection':'selection.json','detailed_scores':'paired-preferences.jsonl'})
if __name__=='__main__':summarize()

