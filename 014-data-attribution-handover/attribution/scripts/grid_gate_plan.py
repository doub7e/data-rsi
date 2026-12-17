"""Record the two controlled feasibility analyses."""
from common import get,now,put,run_path,state
CASES = {
    'behavior-grid-stalled-foreground':('LoRIF · 等待前台计算的真实代价','Four natural scripts, equal 20/120-second budgets, original grader.'),
    'behavior-blank-loop-screen':('LoRIF · 极端重复字符在监督中的基数','All indexed assistant turn targets; count repeated newline runs and pre-action identical tokens.')
}
for key,(title,rule) in CASES.items():
    d=run_path(key)
    if not (d/'run.json').exists():
        put(d/'run.json',dict(schema_version=1,id=key,kind='analysis',title=title,status='planned',created_at=now(),parameters={'protocol':rule},sources={'status':f'runs/{key}/state.json','results':f'runs/{key}/result.json','progress':f'runs/{key}/progress.json'},artifacts=[{'path':f'runs/{key}/REPORT.md','label':'结果与核查'}]))
    state(key,'running','frozen_inputs')
