"""Join the fixed 16 readback notes to the original saved histories and hashed targets."""
import hashlib
import json
from common import ROOT,get,put,run_path,sha
D=run_path('sft-thought-supervision')
notes=get(D/'read-16-notes.json')
manual=get(D/'manual-sample.json')
blind={x['turn']:x for x in get(run_path('sft-environment-to-action')/'blind-turns.json')}
assert [q[0] for q in notes]==[q['turn'] for q in manual]
fixed=[json.loads(l) for l in (run_path('behavior-scale-all-draws-retrieval')/'corpus-labels.jsonl').open()]
fixed={q['turn']:q for q in fixed}
rows=[]
for n,(m,note) in enumerate(zip(manual,notes),1):
    tid,observed,thought,action,judgment,terms=note
    original=blind[tid];prefix=original['prefix'];prev=prefix[-1]
    assert original['row']==m['row'] and original['evidence_hash']==m['evidence_hash'] and m['target']==original['target']
    assert prev['role']=='user' and prev['content'].startswith(m['previous'])
    title=prefix[0]['content'].rsplit('Task Description:',1)[-1].strip().splitlines()[0].lstrip('# ')
    afterthink=m['target'].split('</think>',1)[-1].strip();obj=json.loads(afterthink)
    evidence=[]
    for term in terms:
        hits=[(i,msg) for i,msg in enumerate(prefix) if msg['role']=='user' and term in msg['content']]
        if not hits:
            raise ValueError(f'{tid}: missing exact anchor: {term}')
        i,msg=hits[-1];offset=msg['content'].index(term)
        evidence.append({'source_message_index':i,'is_initial_prompt':i==0,'is_immediately_preceding':i==len(prefix)-1,
            'quote':term,'offset':offset,'source_sha256':hashlib.sha256(msg['content'].encode()).hexdigest()})
    if tid==9292:assert fixed[tid]['feedback_status']=='parser_rejected'
    rows.append({'sample_index':n,'row':m['row'],'turn':tid,'message_index':len(prefix),'task':title,
      'actual_observation':observed,'thought_inference':thought,'requested_action':action,'how_to_read':judgment,'source_anchors':evidence,
      'requested_commands':len(obj['commands']),'declared_complete':obj.get('task_complete',False),'target_sha256':hashlib.sha256(m['target'].encode()).hexdigest(),
      'source_selection_hash':m['evidence_hash'],'subsequent_feedback_if_separately_checked':fixed[tid]['feedback_status'] if tid==9292 else None})
put(D/'read-16.json',{'sample_source_sha256':sha(D/'manual-sample.json'),'selection':'same 16 fixed source rows and turns; no replacements','rows':rows})
lines=['# 16 个 SFT 回合里，模型被教写什么','',
  '按原先已固定的源行和回合顺序逐条读取，共 16/16。每一条的目标和 evidence_hash 都与保存完整历史的 blind-turns.json 对齐。抽样记录将前一观察截到 2,000 个字符，因此本次使用相应完整前缀，分别标明是初始题面、紧邻的工具回执，还是更早读过的内容。以下“动作”指此 turn 发出的请求；明确说明执行或结果时另有回执支持。','',
  '|序号、源行 / turn|当时实际看见什么|公开思考做了什么推断|本轮实际动作、如何核实|','|---|---|---|---|']
for r in rows:
    lines.append(f"|{r['sample_index']}．{r['row']} / **{r['turn']}**|{r['actual_observation']}|{r['thought_inference']}|{r['requested_action']} {r['how_to_read']}|")
lines+=['','## 与原始全库前三的联系','',
  '在两条开局样本 51400 和 142035 中，模型几乎按相同次序复述题意、说明先查看目录，再发出相近的 ls/find。另有 161211、143382 和 162918 根据已经出现的文件名进一步缩小查找范围。原排名第三的 1681 同样先看目录，然后在 think、analysis 和 plan 中多次表达“找指定类”，最后列目录和搜索。这是语料里可见的一类决策写法；不能仅凭相似就断定它为何在具体 query 中排第三。','',
  '同一盲样也含有超出复述的监督。59362 从代码读回发现刚引入的额外缩进，下一步马上纠正并重读；130258 将前后两份源码里的初始化与触发条件联立，给出 5 秒变 10 秒的推导；144569 把三项实测数值与预期逐一对照后决定结束。相应计划有时还未落实：171014 解释了条件取反的错并提出修、测，实际仅查看指定行。','',
  '原排名前两条 5776/1443 都回应解析错误、承诺提供干净 JSON，然后成功发出读源码动作。盲样中的 9292 面对相同类别的工具否决，也承诺修正 JSON，但还在思考里详细展开程序诊断；随后再次收到硬拒绝。同一句纠错承诺能出现在相反结果中。对回合意思的阅读与对 LoRIF 高分的数值归因要分别核实。','',
  '三个无命令的完成回合里，88950 和 183310 是工具已发出二次交卷确认，不能把当轮确认文字当成它们首次决定停止时所依据的最新检验。144569 则是在看到具体期望值与实得值一致后首次交卷。这里的数量只描述这 16 条。','',
  '[16 条目标原文](manual-sample.json) · [16 条阅读记录、证据短句、消息位置与哈希](read-16.json) · [含完整历史的固定样本](../sft-environment-to-action/blind-turns.json) · [原始前三训练样本与反馈](../behavior-scale-rank17-audit/evidence.json)']
(D/'READ-16.md').write_text('\n'.join(lines)+'\n')
m=get(D/'run.json')
for title,f in [('16条逐项原文阅读','READ-16.md'),('16条实际观察和可核实证据','read-16.json')]:
    dest=f'runs/{D.name}/{f}'
    if not any(a['path']==dest for a in m['artifacts']):m['artifacts'].append({'label':title,'path':dest})
put(D/'run.json',m)
print(len(rows),sum(x['requested_commands']==0 and x['declared_complete'] for x in rows))

