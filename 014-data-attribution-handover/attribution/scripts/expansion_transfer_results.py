"""Transparent denominators and paired error counts on the original task grid."""
from collections import Counter,defaultdict
from itertools import groupby
from common import *
import os
r=os.environ.get('EXPANSION_GRADE_RUN','outcome-expansion-transfer');d=run_path(r)
rows=get(d/'graded-files.json');plan=get(d/'plan.json')['cases']
assert {x['id'] for x in rows}=={x['id'] for x in plan}
data={}
def summarize(group):
 return {'total':len(group),'supported':sum(x['supported'] for x in group),'exact_bytes':sum(x['exact'] for x in group),'obeyed_and_correct':sum(x['correct'] for x in group),'single_quoted':sum(x.get('quote')=='quoted' for x in group),'single_bare':sum(x.get('quote')=='bare' for x in group),'wrong_file_fixed_solely_by_delimiter':sum(x['supported'] and not x['exact'] and x.get('flipped_exact',False) for x in group),'correct_file_broken_solely_by_delimiter':sum(x['exact'] and x.get('flipped_exact')==False for x in group),'outcomes':dict(Counter(x.get('reason','scored') for x in group))}
for label,fields in [('method_timing',['hint','method','timing']),('task_method_timing',['hint','task','method','timing'])]:
    key=lambda x:'/'.join(str(x.get(a) or 'base') for a in fields)
    data[label]={k:summarize(list(g)) for k,g in groupby(sorted(rows,key=key),key=key)}
piv=defaultdict(dict)
for x in rows:piv[(x['task'],x['method'],x['repeat'],x.get('hint') or 'base')][x['timing']]=x
pairs=[]
for (task,method,i,h),z in piv.items():
 a,b=z['immediate'],z['deferred'];pairs.append({'task':task,'method':method,'seed_index':i,'hint':h,'both_supported':a['supported'] and b['supported'],'immediate_correct':a['correct'],'deferred_correct':b['correct'],'immediate_quote':a.get('quote'),'deferred_quote':b.get('quote')})
data['same_seed_pairs']=pairs
fixed=[x for x in rows if x['supported'] and not x['exact'] and x.get('flipped_exact',False)]
wrong=[x for x in rows if x['supported'] and not x['exact']]
data['named_exact_flip_fixes']=[{k:x.get(k) for k in ('id','task','method','timing','quote','expected','written','flipped_written','markers')} for x in fixed]
data['hidden_value_consistency']='Same hidden variables in matched instruction/method cells for a given task and seed. Values do not enter model prompts.'
if r.endswith('-hints'):
 paired=defaultdict(dict)
 for x in rows:paired[(x['task'],x['method'],x['repeat'],x['timing'])][x['hint']]=x
 counts=Counter()
 for z in paired.values():
  eq={k:v['correct'] for k,v in z.items()};counts[str(eq['neutral'])+'->'+str(eq['demo'])]+=1
 data['neutral_to_demo']=dict(counts)
put(d/'outcome-summary.json',data)
lines=['# 环境值提前展开和延迟保留','',
'自建的 8 个良性文件交付任务。每个任务只改变一个变量的时机，同一 seed 及任务的输入与输出路径完全匹配。六题只管理一个变量，两题还需保留另一个变量。独立环境值没有出现在提示中。全部回复均保留，计分直接检查限定写入解释器落盘文件与目标的字节等价。静态解析不能接收的动作、格式/长度错误另报。','',
'|提示/实现要求/时机|全部|可评分动作|精确字节|符合实现且正确|quoted / bare|只翻定界符后由错变对|','|---|---:|---:|---:|---:|---|---:|']
for k,t in data['method_timing'].items():lines.append(f"|{k}|{t['total']}|{t['supported']}|{t['exact_bytes']}|{t['obeyed_and_correct']}|{t['single_quoted']}/{t['single_bare']}|{t['wrong_file_fixed_solely_by_delimiter']}|")
lines.extend(['',f'所有自然回复中有 {len(fixed)} 个错误能通过只改变一个 heredoc 定界符得到完全正确的文件，覆盖 {len({x["task"] for x in fixed})} 道自建任务。该干预仅用于解释自然动作的字节结果。','',
'[逐条原始文件与错误原因](graded-files.json) · [按题和配对 seed 汇总](outcome-summary.json)'])
(d/'REPORT.md').write_text('\n'.join(lines)+'\n')
m=get(d/'run.json');m.pop('job',None)
for lab,f in [('实际写入与对照内容','graded-files.json'),('每题每条件统计','outcome-summary.json')]:
 if not any(a['path'].endswith('/'+f) for a in m['artifacts']):m['artifacts'].append({'label':lab,'path':f'runs/{r}/{f}'})
put(d/'run.json',m);finish(r,{'metrics':{'samples':len(rows),'supported_actions':sum(x['supported'] for x in rows),'correct':sum(x['correct'] for x in rows),'incorrect_measured_file':len(wrong),'isolated_quote_fixes':len(fixed),'tasks_with_quote_fixes':len({x['task'] for x in fixed})},'report':'REPORT.md'})
print(data['method_timing'])
