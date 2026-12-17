"""Summarize native generations; keep strict success apart from format/truncation and surface order."""
import json
from collections import Counter
from common import ROOT,get,put,progress,finish
from next_action_extra_admin import NAT
from next_action_crossover_admin import TASKS
from common import run_path
D=run_path(NAT)
def main():
    rows=[json.loads(s) for s in (D/'responses.jsonl').open()];assert len(rows)==40
    data={};metrics={}
    lines=['# 允许先判断再给行动后，基座与 ColdStart 如何选择','',
       '本轮在相同五道任务、十个状态中沿用两种候选操作，各交换一次显示顺序。两种模型直接从开放助手回合生成，没有预填空思考。每次最多 768 个新 token。主要分数读取思考结束后单独一行的末尾 FINAL: A/B；另记录仅能读出自然收尾、截断和理由的情况。两个顺序不是两个独立情境。','',
       '|checkpoint|严格末行有效/20|严格选对/20|宽松末尾有效/20|宽松选对/20|截断/20|生成token中位|','|---|---:|---:|---:|---:|---:|---:|']
    import statistics
    for model in ['base','sft']:
        rr=[r for r in rows if r['model']==model];summary={}
        for method in ['strict','loose']:
            pred=method+'_action';summary[method+'_valid']=sum(r[pred] is not None for r in rr)
            summary[method+'_correct']=sum(r[pred]==r['truth'] for r in rr)
            summary[method+'_both_states_both_orders']=sum(all(r[pred]==r['truth'] for r in rr if r['task']==t) for t in TASKS)
        summary['truncated']=sum(r['truncated'] for r in rr);summary['median_tokens']=statistics.median(r['generated_tokens'] for r in rr)
        data[model]=summary;metrics.update({model+'_'+k:v for k,v in summary.items()})
        lines.append(f"| {model} | {summary['strict_valid']} | {summary['strict_correct']} | {summary['loose_valid']} | {summary['loose_correct']} | {summary['truncated']} | {summary['median_tokens']:.0f} |")

    lines+=['','|任务|正确动作|基座严格正确/两顺序|SFT 严格正确/两顺序|','|---|---|---:|---:|']
    for t in TASKS:
        for k in ['01','10']:
            vals=[sum(r['strict_action']==r['truth'] for r in rows if r['model']==m and r['task']==t and r['case']==k) for m in ['base','sft']]
            lines.append(f"| {t} | {('A' if k=='01' else 'B')} | {vals[0]}/2 | {vals[1]}/2 |")
    lines+=['','[原始自由回复（含思考、实际生成 token 数及截断）](responses.jsonl) · [原始 80-token 比较](../next-action-outcome-crossover/REPORT.md) · [真实行动结果](../next-action-outcome-crossover/verified-states.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    put(D/'summary.json',data);progress(NAT,40,40,'all_actual_generations_scored')
    finish(NAT,{'metrics':metrics,'independent_tasks':len(TASKS),'raw_outputs':'responses.jsonl','summary':'summary.json'})
if __name__=='__main__':main()

