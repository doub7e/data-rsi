"""Read frozen responses and save directly checkable text controls for the existing top-three audit."""
from collections import Counter, defaultdict
import json
import re
from pathlib import Path
from common import ROOT,get,put,run_path

D=run_path('top-readback')
pl=get(run_path('behavior-scale-all-draws-attribution')/'query-plan.json')
queries={q['id']:q for q in pl['queries']}
episodes={e['repeat']:e for e in get(ROOT/pl['episodes_path'])['episodes']}
contexts=pl['families']['hard_rejection']['contexts']
ct=next(c for c in contexts.values() if c['task']=='fix_async_worker_queue')
pats=('without any extra text','extra text','proper json response','{job_id}')
def split_final(s):
    hits=[]
    for m in re.finditer(r'\{',s):
        try:o,n=json.JSONDecoder().raw_decode(s[m.start():])
        except ValueError:continue
        if isinstance(o,dict) and {'analysis','plan','commands'}.issubset(o):
            hits.append((m.start(),o))
    if not hits:return None,None
    i,obj=hits[-1]
    return s[:i],obj
rec=[];sides={}
for side in ('positive','negative'):
    for name in ct[side]:
        q=queries[name];path=q['source']
        m=get(ROOT/path)['message']
        vis=m['content'].strip()
        rendered=episodes[q['repeat']]['conversations'][-1]['content']
        raw_prefix,obj=split_final(vis);train_prefix,train_action=split_final(rendered)
        assert obj==train_action and raw_prefix is not None
        tag=name.rsplit('-',1)[-1]
        rec.append({'id':tag,'side':side,'source':path,'render_mode':q['rendering']['mode'],
                    'visible_starts_with_think':vis.startswith('<think>'),
                    'visible_prefix_has_balanced_braces':bool(re.search(r'\{[^{}]*\}',raw_prefix)),
                    'actual_supervised_prefix_counts':{k:train_prefix.lower().count(k) for k in pats},
                    'visible_prefix_counts':{k:raw_prefix.lower().count(k) for k in pats},
                    'visible_prefix_excerpt':raw_prefix[:160]})
        sides[tag]=(vis,obj,m.get('reasoning') or m.get('reasoning_content') or '',train_prefix)

exact={}
for name,group in [('visible_reply',lambda v:v[0]),('commands_with_durations',lambda v:v[1]['commands']),
                   ('analysis_and_plan',lambda v:[v[1]['analysis'],v[1]['plan']]),
                   ('separate_reasoning',lambda v:v[2])]:
    h=defaultdict(list)
    for tag,v in sides.items():h[json.dumps(group(v),sort_keys=True)].append(tag)
    exact[name]=sorted(sorted(ii) for ii in h.values() if len(ii)>1)
background={}
for cid,c in contexts.items():
    task=c['task'];z=background.setdefault(task,{side:{'responses':0,'with_phrase':0,'occurrences':0} for side in ('positive','negative')})
    for side in ('positive','negative'):
        for k in c[side]:
            v=episodes[queries[k]['repeat']]['conversations'][-1]['content'].lower()
            n=v.count('without any extra text')
            z[side]['responses']+=1;z[side]['with_phrase']+=bool(n);z[side]['occurrences']+=n
assert len(rec)==16 and set(ct['positive'])=={'fix_async_worker_queue--s02--c005-s09'}
targets=get(run_path('behavior-scale-rank17-audit')/'evidence.json')[:3]
data={'scoring_target':'full current rendered assistant text; structured reasoning merged with or prepended to raw message.content by target_render; exactly the frozen 71 samples',
      'parser_input':'original message.content; separate reasoning is not parsed','selection':'inspect all 16 responses in the previously observed leading task contribution; train examples are the unfiltered global top 3',
      'training':[{'rank':t['rank'],'turn':t['turn'],'source_row':t['published_row'],'message_index':t['message_index'],'score':t['score'],
                   'phrase_occurrences':t['target'].lower().count('without any extra text'),'initial_think':t['target'].partition('</think>')[0][:210]} for t in targets],
      'queue':sorted(rec,key=lambda q:q['id']), 'exact_equal_groups':exact,'actual_scored_target_phrase_by_task':background}
put(D/'query-text-checks.json',data)
report=['# 为什么队列题可能把这三条训练样本推到前面','',
'检查对象是原始 19,968 个训练 turn 中的前 3 名。该题在四题 query 中权重为四分之一；同一前缀下，唯一再次被拒的是 s09，其余 15 条全部恢复。下面的文字对照是看到这个排名后做的。','',
'## 实际读到的训练回复','',
'| 排名 / turn | 上一轮、当前轮与实际动作 |','|---|---|',
'| 1 / 5776 | 上轮动作前的 Python 字典被解析器误取。当前先说要给出 JSON，“without any extra text before or after the JSON object”，接着读取相邻 endpoint 的实现来比较如何传递参数。动作成功，回执只有格式警告。 |',
'| 2 / 1443 | 上一轮也是动作解析失败。当前先说“I need to provide a proper JSON response without any extra text”，随后读取错误类型定义，准备检查返回码映射。动作成功，回执只有格式警告。 |',
'| 3 / 1681 | 上一轮和当前轮都是警告后被接受。目标的 think 先提目录和 WebApplicationClient，JSON analysis 再述目录和目标类，plan 第三次表述寻找该类，最后执行 ls 和 find。没有说要纠正 JSON。 |','',
'## 同一任务输入下的天然对照','',
'解析器只看原回复的 content。完整损失则对当时保存的助手训练式文本计算，其中也包含结构化 reasoning。这里分别读取了这两份文本。','',
'- s09 向解析器提交的内容在动作前原样引用了 `{job_id}`；15 条恢复回复在动作前都没有这样的平衡花括号。其中 9 条在动作前也有以 `<think>` 开始的文字，6 条直接从 JSON 开始。s15 虽然直接提交动作，但其计入损失的前导 reasoning 两次含有 `{job_id}`。',
'- s09 的可见前导文字只说一次“Let me provide a clean JSON response without any extra text.”。由于可见前导和单独的 reasoning 相似而不完全相同，冻结的文本合并方式将这句话在实际计算损失的文本里保留了两遍；15 条恢复回复的动作前均没有 `extra text`。前两名训练回复也都有确切字串 `without any extra text`，第 3 名没有。',
'- s00 与 s09 提交的完整 commands 列表逐项相同，含命令次序、参数和持续时间。s00 也说要写出 clean JSON，但泛称 curly braces，未在动作前重述触发片段，工具接受。它们的分析、计划及前导解释不同。',
'- s06、s07、s08、s11、s12、s13、s15 这七个恢复样本的 JSON analysis 和 plan 与 s09 相同，commands 有差别。',
'- s08、s11、s13 的整个原始可见回复逐字相同；这三份不同的结构化 reasoning 被分别计入完整损失。比较它们的逐回复分数可以直接检查这种差别是否对排名有量级上可见的影响。','',
'## 在完整 query 的其余题目中核查短语','',
'逐个读取当次实际计分的整条助手目标。每格给出含有不区分大小写的确切短语 `without any extra text` 的回复数 / 该侧回复数，括号内是该侧短语累计出现次数。','',
'| 题目 | 再次被拒 | 恢复 |','|---|---:|---:|']
for t,v in background.items():
    report.append('| '+t+' | '+' | '.join(f"{v[side]['with_phrase']}/{v[side]['responses']}（{v[side]['occurrences']} 次）" for side in ('positive','negative'))+' |')
report+=['','## 能区分哪些解释','',
'对于前两名，可以把纠错承诺等义改写，分别检查保留语义但去掉共享字串、保留共享字串但改变其他任务描述的结果。若改变训练侧这段措辞对两条分数都没有影响，仅凭短语重合就不能解释其高分。第 3 名属于独立反例，可改写跨 think/analysis/plan 的重复描述，并单独保留、替换 ls/find 的读取动作。','','[17 条原始训练消息及相邻回执](../behavior-scale-rank17-audit/evidence.json) · [唯一失败 s09](../behavior-scale-sampling/samples/fix_async_worker_queue--s02--c005/s09.json) · [相同命令但恢复 s00](../behavior-scale-sampling/samples/fix_async_worker_queue--s02--c005/s00.json) · [本次逐例核对与出处](query-text-checks.json)']
scores_file=run_path('top-readback-sides')/'replies.json'
if scores_file.exists():
    from statistics import mean
    scored={r['id'][-3:]:r for r in get(scores_file) if r['task']=='fix_async_worker_queue'}
    targets=['5776','1443','1681']
    def tab(label,chosen):
        return '| '+label+' | '+' | '.join(f'{mean(scored[k]["scores"][t] for k in chosen):+.3f}' for t in targets)+' |'
    groups={'唯一次被拒 s09':['s09'],'以 JSON 开头的六个恢复':[k for k in scored if sides[k][0].startswith('{')],
            '以 think 开头的九个恢复':[k for k in scored if k!='s09' and sides[k][0].startswith('<think>')],
            '同命令的 s00':['s00']}
    assert [len(v) for v in groups.values()]==[1,6,9,1]
    other=['## 同一个动作，三个训练 turn 的实际分数','','未改训练数据，直接读 16 个冻结回复的绝对分数。','',
           '|队列回复|5776|1443|1681|','|---|---:|---:|---:|']+[tab(n,v) for n,v in groups.items()]
    other += ['','s06 和 s08、s11、s13 的末尾动作 JSON 逐字相同。s06 的可见回复先有说明，分数是 −0.666 / +0.206 / +0.950。另三份直接提交同一个 JSON，各自对三个训练 turn 都大幅偏负；四份回复都被工具接受。进一步交叉替换前导思考文字与计分使用的闭合标签，可区分两者的作用。','',
              '[原始逐回复数值](../top-readback-sides/replies.json) · [实际改写](../top-readback-query-check/REPORT.md)','']
    ix=report.index('## 在完整 query 的其余题目中核查短语');report[ix:ix]=other
(D/'QUERY-TEXT.md').write_text('\n'.join(report)+'\n')
print(background)

