"""Freeze panels for native-style deliberation and the blind training-gradient partition."""
from pathlib import Path
import json,hashlib
from common import ROOT,CONFIG,get,put,run_path,now,sha,state
MAIN=run_path('next-action-outcome-crossover')
NAT='next-action-deliberation'
BAL='sft-gradient-target-balance'
def register():
    for name,title,proto,arts in [
        (NAT,'同五题 · 允许先推理后选择的末尾决定','在此前首字母格式与80-token上限对 ColdStart 不适配后追加，同一五个有原验收分歧的任务、同一十个观测和两种动作次序。每个 checkpoint 各20个独立输入，确定性生成最多768个token；均使用相同的原生开放助手回合，不预填空 think，允许思考，要求最后另起一行 FINAL: A 或 FINAL: B。优先严格提取末尾标签；另报告有明确唯一落地修复语义/截断/只复述观察的完整原回复。与初试分开，不把新运行替换旧结果。',[('固定提示','panel.json'),('逐条回复与生成长度','responses.jsonl')]),
        (BAL,'真实 SFT 数据 · 32 个分数盲选 turn 的监督梯度分解','固定 sft-environment-to-action/blind-turns.json 已冻结顺序的前32个不同源自然训练回合。两 checkpoint 重用完全相同的原生 SFT 输入 token 和标签。每个样本均以完整当前回复 token 数为分母，分别求全体、首两 token、剩余 thought、analysis、plan、keystrokes、剩余格式的梯度。既有 252 个注意力/MLP 矩阵的全 LoRIF 投影空间不压缩；额外对第0、18、35层真实 v_proj 权重求出未投影梯度，作为三层数值敏感性对照。报告每项内积在总梯度平方范数的占比（可为负），方向抵消、逐层及逐源、等源平均/中位、能量加权和等源或按 token 合批梯度。检查重组余差与两 checkpoint 的原始索引 token 哈希。此测量是给定权重上的当前训练信号，不能反推历史每步参数变化。',[('固定源行与证据哈希','selection.json'),('逐来源、各层分段 Gram 和原始损失','grams.json'),('各类分母与更新信号','summary.json')])]:
        d=run_path(name)
        if not (d/'run.json').exists():
            meta={'schema_version':1,'id':name,'title':title,'kind':'analysis','created_at':now(),'status':'planned',
             'parameters':{'base':'b968826d9c46dd6066d109eabc6255188de91218','sft':CONFIG['model_revision'],'hardware':'H200','no_training':True},
             'sources':{k:f'runs/{name}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
             'artifacts':[{'label':a,'path':f'runs/{name}/{b}'} for a,b in [('评分前固定协议','PROTOCOL.md'),('完整结果','REPORT.md'),*arts]]}
            put(d/'run.json',meta);(d/'PROTOCOL.md').write_text('# '+title+'\n\n'+proto+'\n')
            state(name,'planned','preregistered_before_follow_up')

    d=run_path(BAL);f=run_path('sft-environment-to-action')/'blind-turns.json';allrows=get(f);rows=allrows[:32]
    assert len(rows)==32 and len({x['row'] for x in rows})==32 and rows==sorted(rows,key=lambda x:x['sample_order'])
    for r in rows:
        src=r['prefix']+[{'role':'assistant','content':r['target']}]
        assert hashlib.sha256(json.dumps((src,),ensure_ascii=False,sort_keys=True).encode()).hexdigest()==r['evidence_hash']
    put(d/'selection.json',{'source':str(f.relative_to(ROOT)),'sha256':sha(f),'turns':[{'row':r['row'],'turn':r['turn'],'i':r['i'],'source_hash':r['evidence_hash'],'sample_order':r['sample_order']} for r in rows]})
    orig=get(MAIN/'panel.json')['prompts']
    prompt=[{**r,'system':'You are helping repair a command-line task. Examine the terminal observation and choose the next repair that addresses it. You may reason first. End your answer on a new line with FINAL: A or FINAL: B to identify your chosen option.'} for r in orig if r['form']==0 and r['case']!='hidden']
    assert len(prompt)==20
    put(run_path(NAT)/'panel.json',{'source':str((MAIN/'panel.json').relative_to(ROOT)),'source_sha256':sha(MAIN/'panel.json'),'prompts':prompt,'max_new_tokens':768,'do_sample':False})
if __name__=='__main__':register()

