from common import now,put,run_path,state
experiments={
 'outcome-quote-outcome':('LoRIF · 模型日志脚本的限定符对原题得分的影响', 'Four fixed natural quoted writes in bash-log-processor-fix. In an isolated CPU container restore clean original task files prior to each arm. Remove only two matching delimiter quotes, generate script, run once with bash, compare original grader score, per-file exact output, script hash and preservation of literal variables. Count score==1 as exact success; report partial grade.'),
 'outcome-quote-gold':('LoRIF · 不看分数标注训练中真实 heredoc 写文件机会', 'Before reading influence scores, label all 205393 training turns (9437 source trajectories) plus retained H200 subset. Detect closed standalone cat or tee here-doc writing to named file in accepted action commands. Class delimiter as bare vs quoted/literal. Distinguish shell-expandable dollar or backtick in body vs neutral body. Exclude ambiguous multiple heredocs per header, embedded code and here-strings. Include other feedback only as sensitivity and report counts explicitly.'),
}
for r,(title,protocol) in experiments.items():
 d=run_path(r)
 if (d/'run.json').exists():continue
 put(d/'run.json',dict(schema_version=1,id=r,title=title,kind='analysis',created_at=now(),status='planned',parameters={'frozen_protocol':protocol},sources={'status':f'runs/{r}/state.json','progress':f'runs/{r}/progress.json','results':f'runs/{r}/result.json'},artifacts=[{'label':'报告和分母','path':f'runs/{r}/REPORT.md'}]))
 state(r,'running','protocol_frozen')
