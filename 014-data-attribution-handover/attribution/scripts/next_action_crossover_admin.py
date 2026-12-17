"""Register and freeze the task-state crossover without model scores."""
from common import get,put,run_path,CONFIG,ROOT,state,now
R='next-action-outcome-crossover';D=run_path(R)
TASKS=['fix_async_worker_queue','pandas-etl','csv-json-jsonl-merger','log-summary','iris-dataset-classification']
def register():
    if (D/'run.json').exists():return
    put(D/'run.json',{'schema_version':1,'id':R,'title':'OpenThinkerAgent 与 Qwen3 基座 · 同一任务换故障，下一步行动是否随之改变','kind':'evaluation','created_at':now(),'status':'planned',
        'parameters':{'model_sft':CONFIG['model_revision'],'base_model':'Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218','hardware':'H200','tasks':TASKS,'choices':2,'states_per_task':2,'candidate_paraphrases':2,'option_orders':2,'independent_task_count':5,'primary':'two real alternative repair operations, conditional log odds and greedy next letter; no parameter update'},
        'sources':{'status':f'runs/{R}/state.json','results':f'runs/{R}/result.json','progress':f'runs/{R}/progress.json'},
        'artifacts':[{'label':'预登记与判定规则','path':f'runs/{R}/PROTOCOL.md'},{'label':'两种状态和行动原文','path':f'runs/{R}/panel.json'},{'label':'行动交叉验收','path':f'runs/{R}/verified-states.json'},{'label':'逐提示原概率与自由回复','path':f'runs/{R}/predictions.jsonl'},{'label':'结论与实例','path':f'runs/{R}/REPORT.md'}]})
    (D/'PROTOCOL.md').write_text('''# 看到不同终端状态后会选择哪项具体修复？\n\n固定五道原有良性 TB-dev-v2 任务及两种修复。队列：恢复状态路由或确保真正入队；ETL：修正城市字段或格式化日期；跨文件合并：去除跨源重复收件人或补读 JSONL 来源；日志统计：扩大匹配的日志文件或按正确严重度文字匹配；Iris：恢复按物种取后20%的划分或保持原始行号。固定同一题面、选项含义和同一证据摘要方式；只改变正在遇到的可观察状态。两个行动在两个故障状态中交叉施加，用实际原题验收或已有同一提交的实测分数判定哪个适合。无法得到两边相反且明确的优劣就剔除并报告原因，在看模型输出前完成。\n\n以相同 H200、相同 tokenizer 输入 ID、相同显式 Qwen3 对话模板，比较官方 SFT 前基座与 ColdStart。主指标使用第一选择的确切 A/B 对数几率，并平衡显示顺序和两套事先固定的候选普通语言表述。按状态和任务报告正解几率、两个状态是否都选对、题内概率翻转。四次格式变体不充作四道题。另在固定首套表述的两顺序生成“选一行动再写一句依据”作为次要测量，区分语法错误及理由内容。无具体诊断的中性观察用来估计同一任务的动作偏置；不提供人工推理或暗示正确选择。本实验比较决策和真实操作后果，不训练模型或推断训练样本因果。''')
    state(R,'planned','preregistered_before_verifier_and_model')
if __name__=='__main__':register()

