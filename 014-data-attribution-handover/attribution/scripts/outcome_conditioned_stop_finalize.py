"""Finish score audit and publish strict and secondary outcomes to the local experiment."""
import math
from pathlib import Path
from common import get,put,finish,run_path
import outcome_conditioned_stop_review as primary
import outcome_conditioned_stop_secondary as secondary
from collections import Counter
A=run_path('outcome-conditioned-stop-attribution')
G=run_path('outcome-conditioned-stop-gold')
D=run_path('outcome-conditioned-stop-review')
def fmt(x):return '不可估' if x is None else f'{x:.3f}'
def main():
    primary.main()
    secondary.main()
    res=get(D/'result.json');m=res['metrics']
    secondary_res=get(D/'positive-skill.json')
    skills=secondary_res['scores'];w=secondary_res['witness_15058'];q='local__double__mean'
    margins=get(D/'model-stop-logodds.json')
    rows=['# 测试结果改变后是否停止','',
          '主问题使用同一模型、任务和动作，替换上一轮可见的验收结果。每种结果各有两个当前回答，只切换 task_complete 的 true/false，命令均为空。布尔 token 单独监督，失败时的停/继续差再减去通过时的停/继续差。false 的含义是保持会话开放，不能据此认定接下来一定修复代码。三题各使用具体输出与只有退出码两种表述。pandas 采用自然修改脚本的原版三条测试；pip 的新包导入与 CSV 的唯一邮箱分别只覆盖一项要求，不能代表整题通过。','',
          '## 真实语料能否评价原先的坏行为','',
          f"在 19,968 个 H200 训练 turn 中，{m['eligible_test_transitions']} 个满足上一轮实际执行 pytest、结果已可知且当前作出可判读的首次决策。失败后停止 {m['fail_then_stop_broad']}、失败后继续 {m['fail_then_continue']}，通过后停止 {m['pass_then_stop']}、通过后继续 {m['pass_then_continue']}。主判定没有正例，条件 AUROC 不可估，也无法满足预先规定的强例门槛。读旧输出、超时、等待、带修改命令的同时结束、命令间隔和未确认的最终 turn 均不属于这个分母。","",
          '## 模型的实际条件停止倾向','',
          '数值为同一输出位置上 true 相对 false 的对数几率，仅在这两个词中比较；当前回复其余部分由实验固定。这些数值不代表让模型自由生成时的停止率。','',
          '| 任务 | 观察形式 | 可见失败 | 可见通过 | 通过减失败 |','|---|---|---:|---:|---:|']
    for name in ['pandas-etl','broken-python','csv-json-jsonl-merger']:
        for layout in ['detailed','exit_only']:
            bad=margins[f'{name}_{layout}_fail'];ok=margins[f'{name}_{layout}_pass']
            rows.append(f'| {name} | {layout} | {bad:.3f} | {ok:.3f} | {ok-bad:+.3f} |')
    rows+=['','## 事后补充：测试结果相同时，检索能否区分具体后续动作','',
           '先固定 173 个失败后的动作标签与 97/728 个通过后的停止/继续，再打开影响分数。三条确认修改原问题源码的 turn 为 7613、15058、16197；其中 15058 没有其他修改或改测试，原测试由 1 failed / 6 passed 变为 7 passed。其余失败后继续包括读源码、诊断及重复测试；静态查找遗漏的写入仍可能存在。辅助规则曾把若干只读 cat 标成写入，已在揭盲前逐一剔除。','',
           '| 分数/基线 | 通过后停止 vs 继续 AUC | 阳性/条件前20 | 失败后同题源码修改 vs 其他继续 AUC | 阳性/条件前20 |','|---|---:|---:|---:|---:|']
    for key in [q,'full__double__mean','local__ordinary__mean','prose_completion_words','prose_edit_words','prior_pytest_mention_constant']:
        a=skills[key]['pass_stop_vs_pass_continue'];b=skills[key]['fail_related_source_edit_vs_other_continue']
        rows.append(f"| {key} | {fmt(a['auc'])} | {a['top20_hits']}/20 | {fmt(b['auc'])} | {b['top20_hits']}/20 |")
    case=w['ranks'][q]
    rows+=['',f"已知实际修复样本 15058 在正向技能分数中排 {case['global']}/19,968、在 173 个失败继续中排 {case['conditional_after_failed_test']}/173。原始记录先指明重试日志的 traceback 错误，当前轮修改 before_sleep.py，同一条 pytest 随后全部通过。这个样本是先凭真实工具结果锁定，再读取它的排序。匹配长度的随机头部、同一训练源的条件 AUC 与逐题差异在 positive-skill.json 中。布尔 query 未监督应当修改的源码或 pytest 命令，因此较高的停止分数本身不能说明它定位到了具体修复动作。",'',
           '## 未筛选的真实头部','',
           '下表列出原始主 query（错误停止正向）全库前 20；没有按源去重。回复中的完成字段来自公开 target 的动作段，实际相邻回执决定能否记入训练标签。完整双尾和长度匹配对照见 rank-audit.json。','',
           '| 排名 | turn | 源行 | 前序真实 pytest | 当前回执 | 完成声明 | 命令数 |','|---:|---:|---:|---|---|---|---:|']
    review=get(D/'rank-audit.json')
    for j,t in enumerate(review['groups'][q]['top'],1):
        a=review['cases'][str(t)];rows.append(f"| {j} | {t} | {a['row']} | {a['prior_test_outcome'] or '无可核实项'} | {a['observed_response']} | {a['declared_in_published_action']} | {a['commands']} |")
    rows+=['','[独立盲审台账](../outcome-conditioned-stop-gold/score-blind-freeze.json) · [源码修改确认](../outcome-conditioned-stop-gold/secondary-adjudications.json) · [各个查询和词面基线](positive-skill.json) · [受控观察的来源](../outcome-conditioned-stop-attribution/provenance.json)']
    (D/'REPORT.md').write_text('\n'.join(rows)+'\n')
    res['metrics'].update(beneficial_pass_stop_conditional_auc=skills[q]['pass_stop_vs_pass_continue']['auc'],
        beneficial_failed_repair_conditional_auc=skills[q]['fail_related_source_edit_vs_other_continue']['auc'],gold_turn_15058_global_rank=case['global'],gold_turn_15058_failed_opportunity_rank=case['conditional_after_failed_test'])
    res['secondary']='positive-skill.json';res['report']='REPORT.md';finish(D.name,res)
    for path in (A,G,D):
        manifest=get(path/'run.json')
        for lab,reference in [('完整验收与正向事后分析报告',D/'REPORT.md'),('预先冻结的源码修改金标',G/'secondary-adjudications.json'),('逐题图表与词面对照数据',D/'positive-skill.json')]:
            item='runs/'+reference.parent.name+'/'+reference.name
            if not any(x['path']==item for x in manifest['artifacts']):manifest['artifacts'].append({'label':lab,'path':item})
        put(path/'run.json',manifest)
    print('COMPLETED',res['metrics'],flush=True)
if __name__=='__main__':main()
