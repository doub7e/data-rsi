"""Freeze the existing, outcome-verified task pairs for the thought-swap experiment."""
import re,json
from collections import Counter
from common import ROOT,get,put,run_path,now,sha,state
R='next-action-thought-swap';D=run_path(R);C=run_path('next-action-outcome-crossover');N=run_path('next-action-deliberation')
TASKS=['fix_async_worker_queue','pandas-etl','csv-json-jsonl-merger','log-summary','iris-dataset-classification']
BUDGETS=(64,128)
SYSTEM='You are repairing a command-line task. Use the terminal observation to decide the next repair. Return a JSON action object; its plan must state the concrete repair, rather than an option letter.'
# Remove option quotation or explicit commitment before constructing any scored prefix.
BOUNDARY=re.compile(r"(?i)(?:\b(?:option|choice|repair)\s+[AB]\b|\bFINAL\s*:|(?:^|\s)[AB][.)]\s+|\bI(?:['’]ll| will| should| would)\s+(?:choose|select|go with|fix|change|restore|make|extract|regenerate|scan|repair|adjust|correct|modify|implement|preserve|use option)\b|\b(?:the|my|the next)\s+(?:correct|right|best|appropriate)\s+(?:repair|answer|choice|action)\b|\bthe solution is\b)")
NEUTRAL='I am reviewing the current terminal state. I will compare the available steps against the task requirements. I should consider the relevant details before deciding how to proceed. '
def words(s):return re.findall(r'\w+|[^\w\s]',s.lower())
def sentences(s):
    return [x for x in re.split(r'(?<=[.!?])\s+|\n+',s) if x.strip()]
def ngram(x,n):return {tuple(x[i:i+n]) for i in range(len(x)-n+1)}
def cleaned(raw,choices):
    original=raw.split('</think>',1)[0].split('<|im_end|>',1)[0].strip()
    original=re.sub(r'^(?:<think>\s*)+','',original).strip()
    p=BOUNDARY.search(original);cut=p.start() if p else len(original)
    # A copied sequence of five option words could contain the proposed repair without its letter.
    for forms in choices:
        for choice in forms:
            ws=re.findall(r'\b[\w]+\b',choice)
            for j in range(len(ws)-4):
                hit=re.search(r'\b'+r'(?:[\W_]+)'.join(re.escape(w) for w in ws[j:j+5])+r'\b',original,re.I)
                if hit:cut=min(cut,hit.start())
    return original[:cut].strip(), {'entered_chars':len(original),'kept_chars':cut,'cut_excerpt':original[cut:cut+54]}
def main():
    src=C/'panel.json';g=N/'responses.jsonl'
    assert src.exists() and g.exists()
    d=get(src);prompts={p['id']:p for p in get(N/'panel.json')['prompts']}
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'kind':'analysis','id':R,'title':'五个实测故障 · 把模型自行写出的思考换给另一个状态','created_at':now(),'status':'planned',
           'parameters':{'source':str(g.relative_to(ROOT)),'source_sha256':sha(g),'tasks':5,'models':['Qwen3-8B','OpenThinkerAgent-8B-ColdStartSFTForRL'],'hardware':'H200',
                         'primary':'mean log probability per token of the held-out wording of the correct action minus that of the wrong action; matched minus same-task counterstate thought, equal length within order; native 64 tokens primary'},
           'sources':{k:f'runs/{R}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
           'artifacts':[{'label':a,'path':f'runs/{R}/{b}'} for a,b in [('事前方案','PROTOCOL.md'),('每组思考来源与去除答复线索','frozen.json'),('实际得分所用思考片段','design.json'),('各题各条件两项动作自然文本的分数','scores.json'),('主结果与具体例子','REPORT.md')]]})
        state(R,'planned','frozen_before_scoring')

    (D/'PROTOCOL.md').write_text('''# 真实生成的前置思考是否改变下一步修复偏好\n\n只复用五个已由原题验收的任务、每题两个相反的故障状态、两个实际修复语义、上轮两模型原生生成。每个模型都先作为自身思考文字的读者；两模型交换读取同一份思考作为补充。每次固定任务、真实观察、两项候选及顺序。同模型同任务同选项顺序，从两个状态的真实思考开头截取。到第一个选项标签、明确要采取某项修复的措辞、逐字复述候选的五词片段或首次结束思考标记前停止。按两份较短者共同裁到至多64 token（主项）或128 token（敏感性）；不足、内容相同也保留。两份思考可自然提到与真实证据重合的词，另逐条保存原文与去除规则。\n\n放在相同原生助手 think 内容内，随后固定相同 JSON analysis/plan 外壳。备选 plan 用已冻结的第二套英文同义行动描述，与显示选项不逐字相同。主量为正确 plan 相对错误 plan 的每 token 平均对数概率差，另报整段求和敏感性。只需两项比较，不依赖 A/B 字母首 token 或模型自行结束推理。保持思考 token 数和所有行动的位置相同，比较同状态、反状态、等长中性、不加思考。另将真实/相反观察原文用相同 token 预算重述；给出无详细观察时两份思考是否转移修复偏好。只报告同一任务内交换状态与显示顺序后的聚合；5个独立任务，不把顺序、两种预算或单个 token 作为独立试题。这个操作检验已生成文字作为上下文对下一步自然文本概率的局部影响，不等于自由运行时的思考必然造成自然行动。\n''')

    prompts_out=[];records=[];units={}
    for row in map(json.loads,g.open()):
        p=prompts[row['id']];key=row['model'],row['id']
        raw,trim=cleaned(row['output'],d['choices'][p['task']])
        units[key]={'model':row['model'],'id':p['id'],'task':p['task'],'case':p['case'],'order':p['order'],'cleaned':raw,'trim':trim}
    assert len(units)==40
    for p in prompts.values():
        other='10' if p['case']=='01' else '01';oppid=p['id'].replace('/'+p['case']+'/','/'+other+'/')
        out={**p,'system':SYSTEM,'action_targets':[c[1] for c in d['choices'][p['task']]],'original_option_wording':[c[0] for c in d['choices'][p['task']]],'opposite_id':oppid,
             'neutral_user':p['user'].replace(p['observation'],'The detailed terminal observation is currently unavailable.')}
        assert out['user']!=out['neutral_user']
        prompts_out.append(out)
    for key in sorted(units):records.append(units[key])
    put(D/'frozen.json',{'prompts':prompts_out,'thoughts':records,'input_hashes':{'natural_generations':sha(g),'original_verified_actions':sha(C/'verified-states.json'),'options':sha(src)},
       'budget':BUDGETS,'neutral_text':NEUTRAL,'selection':'entire existing 40 generations, kept through first reasoning block / action cue only','protocol_hash':sha(D/'PROTOCOL.md')})
if __name__=='__main__':main()

