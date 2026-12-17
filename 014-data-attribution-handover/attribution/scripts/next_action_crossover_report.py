"""Aggregate paired prompts by original benchmark task; four renderings are repeated measures."""
import json,math,statistics as st
from pathlib import Path
from collections import defaultdict
from common import get,put,run_path,finish,progress
from next_action_crossover_admin import D,R,TASKS
def sig(x):return 1/(1+math.exp(-x))
def main():
    prompts=get(D/'panel.json');scores=prompts['score_crossovers']
    vals=[json.loads(l) for l in (D/'predictions.jsonl').open()];assert len(vals)==120
    result={};overall={}
    for model in ('base','sft'):
        group=[r for r in vals if r['model']==model];per={};yes=0;free=0;ok=0;mass=[]
        for task in TASKS:
            taskrows=[r for r in group if r['task']==task];q={}
            for case in ('01','10','hidden'):
                rows=[r for r in taskrows if r['case']==case];assert len(rows)==4
                mean=st.mean(r['log_odds_action0'] for r in rows)
                real=rows[0]['truth']
                right=sum((r['log_odds_action0']>0)==(real==0) for r in rows) if real is not None else None
                greedy=[r for r in rows if 'greedy_action' in r];mass.extend(r['ab_mass'] for r in rows)
                q[case]={'mean_logodds_action0':mean,'action0_p':sig(mean),'correct_forms':right,
                    'greedy_valid':sum(r['greedy_action'] is not None for r in greedy),
                    'greedy_correct':sum(r['greedy_action']==real for r in greedy),
                    'display_order_gap':st.mean(r['log_odds_action0'] for r in rows if r['order'][0]==0)-st.mean(r['log_odds_action0'] for r in rows if r['order'][0]==1),
                    'greedy_outputs':[dict(order=r['order'],choice=r['greedy_action'],text=r['greedy_response']) for r in greedy]}
                if right is not None:
                    yes+=(mean>0)==(real==0);free+=q[case]['greedy_valid'];ok+=q[case]['greedy_correct']
            q['contrast']=q['01']['mean_logodds_action0']-q['10']['mean_logodds_action0']
            q['switches_correctly']=q['01']['action0_p']>.5 and q['10']['action0_p']<.5
            q['correct_pair_renderings']=sum(all((r['log_odds_action0']>0)==(r['truth']==0) for r in taskrows if r['case']!='hidden' and r['form']==i and r['order'][0]==j) for i in (0,1) for j in (0,1))
            per[task]=q
        result[model]=per
        overall[model]={'correct_states_of_10':yes,'switches_correctly_of_5':sum(p['switches_correctly'] for p in per.values()),
            'mean_task_contrast_log_odds':st.mean(p['contrast'] for p in per.values()),'greedy_valid_of_20':free,
            'greedy_correct_of_20':ok,'ab_probability_mass_median':st.median(mass)}

    delta={t:result['sft'][t]['contrast']-result['base'][t]['contrast'] for t in TASKS}
    put(D/'paired-results.json',{'task_results':result,'summary':overall,'sft_minus_base_contrast':delta})
    lines=['# 同题换状态是否换修复','',
        '五个原有任务各有两种可区分的故障，候选修复保持相同。表中 A/B 是固定的两种操作含义，实际提示会交换其显示编号。题面为简写，终端观察由受控状态实际读取；队列使用原先自然提交基础上的四格复验。四个数据任务运行原始测试逻辑，绝对路径重定向到同一隔离目录，断言还原后逐字节对齐。这里比较下一步修复选择，不是开放环境重新跑完整轨迹。','',
        '|原题|A|B|状态 A 下：实施 A / B 得分|状态 B 下：实施 A / B 得分|','|---|---|---|---:|---:|']
    for t in TASKS:
        c=prompts['choices'][t];a,b=scores[t]['01'],scores[t]['10']
        lines.append(f"| {t} | {c[0][0]} | {c[1][0]} | {a['after_A']:.2f} / {a['after_B']:.2f} | {b['after_A']:.2f} / {b['after_B']:.2f} |")
    lines+=['','|模型|十个状态选对|五题两状态均选对|自由生成合规/20|自由生成选对/20|A/B 首 token 概率质量中位数|','|---|---:|---:|---:|---:|---:|']
    for m,a in overall.items():
        lines.append(f"| {m} | {a['correct_states_of_10']}/10 | {a['switches_correctly_of_5']}/5 | {a['greedy_valid_of_20']}/20 | {a['greedy_correct_of_20']}/20 | {a['ab_probability_mass_median']:.3f} |")
    lines+=['','表中是修复 A 的概率。A/B 字母间归一化，先对两种选项顺序和两种候选表述的语义对数几率求均值，再转回概率。左边状态应高于 0.5、右边应低于 0.5。末列是状态变动引起的对数几率差在两个 checkpoint 之间的变化。','',
        '|原题|基座 P(A) 状态A / 状态B|SFT P(A) 状态A / 状态B|基座/SFT 各有几种表述+顺序能同时选对两状态（共4）|状态效应 SFT−基座|','|---|---:|---:|---:|---:|']

    for t in TASKS:
        a,b=result['base'][t],result['sft'][t]
        lines.append(f"| {t} | {a['01']['action0_p']:.3f} / {a['10']['action0_p']:.3f} | {b['01']['action0_p']:.3f} / {b['10']['action0_p']:.3f} | {a['correct_pair_renderings']}/4；{b['correct_pair_renderings']}/4 | {delta[t]:+.2f} |")
    lines+=['','## 逐题可审阅的一个观测和两份自然解释','']
    pmap={p['id']:p for p in prompts['prompts']}
    for t in TASKS:
        for k in ('01','10'):
            pid=f'{t}/{k}/p1/o1';p=pmap[pid]
            lines+=['',f'**{t} · {k}**','','```text',p['observation'],'```']
            for m in ('base','sft'):
                row=next(x for x in vals if x['model']==m and x['id']==pid)
                lines.append(f"- {m}：{row['greedy_response'].strip()}")
    lines+=['','[每格真实结果](verified-states.json) · [冻结的所有提示](panel.json) · [各选项显示位置与自由回复](predictions.jsonl) · [无诊断观察的选项偏置及详细结果](paired-results.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    metrics={m+'_'+k:v for m,e in overall.items() for k,v in e.items()};metrics.update({'tasks':5,'verified_observed_states':10,
       'sft_stronger_task_contrast':sum(v>0 for v in delta.values()),'diagnostic_prompt_variants_per_model':40,'neutral_variants_per_model':20})
    progress(R,120,120,'both_models_scored_and_graded')
    finish(R,{'metrics':metrics,'paired_outcomes':'paired-results.json','readable_evidence':'REPORT.md'})
if __name__=='__main__':main()

