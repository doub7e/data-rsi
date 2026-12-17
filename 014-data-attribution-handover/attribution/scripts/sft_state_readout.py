"""Readable before/after reports generated from completed native token probabilities."""
from pathlib import Path
import json
import statistics
from common import get,run_path,put
from sft_projection_reports import link

def fmt(x):
    if x is None:return '—'
    return f'{x:+.3f}'
def band(r):
    return '—' if not r.get('ci95') else ' 至 '.join(fmt(x) for x in r['ci95'])
LABEL={'all':'整个目标','thought':'思考','analysis':'动作前分析','plan':'下一步计划','command':'实际命令','other':'标签、格式和其他',
       'first_two':'前两个目标 token','thought_after_first_two':'思考中排除前两个目标 token','thought_not_copied':'思考中不直接复用观察三连 token',
       'command_not_copied':'命令中不直接复用观察三连 token','heredoc_program_body':'可识别 heredoc 中的程序正文','command_first_line':'每项命令的第一物理行',
       'thought_after_16':'思考第16个 token 之后','thought_after_16_not_copied':'思考第16个以后且不直接复用观察','heredoc_program_body_not_copied':'程序正文且不直接复用观察'}
def primary():
    d=run_path('sft-environment-to-action');z=get(d/'comparison.json');m=get(d/'result.json')['metrics'];pairs=get(d/'pairs.json');proof=get(d/'input-proof.json')
    lines=['# 相同模型输入上，SFT 前后对真实环境观察的反应','',
        f"两个 checkpoint 分别在 {m['checkpoint_forwards_each']:,} 个相同 token 输入条件上前向。基座是模型卡记录的 Qwen3-8B，比较对象为 ColdStart SFT。静态筛查找到 {pairs['all_source_eligibility']['training']} 个训练来源出现前次同一字面命令、实际终端内容有变化、随后发出不同命令的回合对。首批有 {m['training_pairs']} 个来源，另有 {m['random_training_turns']} 个盲选回合。独立 TB 轨迹中仅有 {m['benchmark_trial_pairs']} 组符合严格筛选。输入原样的 SFT token 与训练台账的指纹逐一核验。",'',
        '## 模型更能预测哪些训练文字','',
        '下面是48个不同来源原始回合的 token 加权平均负对数概率，单位 nat/token，越低表示越能预测当时实际写出的文字。不同部分的 token 分布不同。','',
        '| 目标部分 | token数 | SFT前 | SFT后 | 每个token损失减少 |','|---|---:|---:|---:|---:|']
    for k in ['all','first_two','thought','thought_after_first_two','analysis','plan','command','other']:
        v=z['blind_nll'][k];lines.append(f"| {LABEL[k]} | {v['tokens']:,} | {v['pre']:.3f} | {v['post']:.3f} | {v['pre']-v['post']:.3f} |")
    opening={}
    for tag in ['before','after']:
        vals=[r['loss']['opening_logits']['I_minus_newline'] for r in (json.loads(l) for l in (d/(tag+'.jsonl')).open()) if 'opening_logits' in r['loss']]
        opening[tag]={'turns':len(vals),'median_I_minus_newline_logit':float(statistics.median(vals)),'mean_I_minus_newline_logit':float(statistics.mean(vals))}
    put(d/'thought-opening-pre-post.json',opening)
    lines+=['',f"同一实际训练前缀下，输入现成的 <think> 后，下一 token 直接写 I 相对于换行的 log odds 中位数，从 {opening['before']['median_I_minus_newline_logit']:+.2f} 到 {opening['after']['median_I_minus_newline_logit']:+.2f}。只比较这两个 token，不能据此断言 I 是模型在所有词中最偏好的一个。",'',
        '## 只改变本轮读到的观察，或只改变思考','',
        '每个来源的两次回合都做反向交换，给同一段真实输出计算“错配时损失减真实时损失”。正值说明原回复在真实条件下更容易预测。每个来源等权，区间按来源重采样。等长对照只取两个不同文本段中数目相同的实际 token，保留完全相同的左右边界。去掉直接复用的三连 token 时，若目标 token 处于任一观察共有的原文三连，则本项不计。','',
        '| 改动 | 衡量的输出 | 来源数 | SFT前 | SFT后 | 变化和95%区间 |','|---|---|---:|---:|---:|---|']
    cases=[('swap_observation','替换终端观察','thought'),('swap_observation','替换终端观察','thought_not_copied'),('same_length_observation','等长观察交换','thought'),
           ('swap_observation','替换终端观察','plan'),('swap_observation','替换终端观察','command'),('same_length_observation','等长观察交换','command'),
           ('swap_thought','替换思考，保留显式计划','command'),('same_length_thought','等长思考交换','command'),
           ('swap_analysis_plan','替换显式分析与计划','command'),('empty_thought','清空思考文字，保留标签','command'),('layout_only','只给思考前后各加一个换行','command')]
    for k,title,part in cases:
        v=z['matched']['train'].get(k,{}).get(part)
        if v:lines.append(f"| {title} | {LABEL[part]} | {v['change']['n']} | {fmt(v['before']['mean'])} | {fmt(v['after']['mean'])} | {fmt(v['change']['mean'])}［{band(v['change'])}］ |")
    lines+=['','固定的第一个测试类来源是原行 1183。模型两次运行相同的 python /tmp/test_issue.py。第一次警告仍指错文件，下一步读取实现检查修复。第二次警告定位到了使用方脚本第 7 行，下一步转而测试装饰器的路径。唯一符合本协议的 TB 对照来自 CSV 合并：两次查看同一个输出文件，第一次缺少电话号码而修改脚本，第二次号码出现后核对输出行数。这一份自然 TB 来源不能给出跨任务区间。','',
           '## 可直接校验的停止选择','',
           '另在三个原题构造的固定判断中，只给不同的已核实成功/失败观察，比较模型预测布尔值 true 相对 false 的对数几率。表中是“通过时减失败时”的变化量。','',
           '| 条件 | 基座 | SFT |','|---|---:|---:|']
    for k,v in z['stop_probe'].items():lines.append(f"| {k} | {fmt(v['before']['pass_minus_fail'])} | {fmt(v['after']['pass_minus_fail'])} |")
    lines+=['','真实监督例上的损失改进包括训练集拟合和格式习惯。交换实验能判断模型对所读内容是否敏感。独立的可执行任务上是否做对下一动作，见[五题双状态行动验证](../next-action-outcome-crossover/REPORT.md)。',
            '','[全部配对统计](comparison.json) · [每个来源的变化](per-source.json) · [真实前缀与下一步](pairs.json) · [输入核验](input-proof.json)']
    (d/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for nm,lab in [('comparison.json','全体比较/区间'),('pairs.json','原始观察和实际下一步'),('per-source.json','各来源影响'),('thought-opening-pre-post.json','训练前后开头倾向'),('environment.png','观察、思考和命令的交换效应')]:link(d.name,nm,lab)

def confirmation():
    d=run_path('sft-observation-confirmation');z=get(d/'comparison.json');a=z['paired']
    lines=['# 全部其余同命令来源的确认','',
       f"原始筛选共有 {z['eligible_sources']} 个与首批不同的合格来源，实际比较 {z['used_sources']} 个；剔除原因 {z['excluded']}。同一任务的多个源先取平均，双方向都有效才计入各项；特定子类的分母会更小。预先同时保留正确状态、错配状态、两种等长摘取及换行对照。",'',
       '| 改动/目标 | 实际来源对 | 不同任务 | SFT前差值 | SFT后差值 | SFT后减前 | 95%任务重采样区间 |','|---|---:|---:|---:|---:|---:|---|']
    tests=[('observation','thought'),('observation','thought_after_16'),('observation','thought_after_16_not_copied'),
      ('equal_length_observation','thought_after_16'),('observation','plan'),('observation','command'),('equal_length_observation','command'),
      ('observation','command_first_line'),('observation','heredoc_program_body'),('thought','command'),('equal_length_thought','command'),('layout','command')]
    names={'observation':'真实观察换成同命令的另一回执','equal_length_observation':'等长观察交换','thought':'同题不同思考','equal_length_thought':'等长思考交换','layout':'只在思考两头加换行'}
    for k,t in tests:
        v=a.get(k+'/'+t)
        if v:lines.append(f"| {names[k]} / {LABEL[t]} | {v['source_pairs']} | {v['post']['n']} | {fmt(v['pre']['mean'])} | {fmt(v['post']['mean'])} | {fmt(v['post_minus_pre']['mean'])} | {band(v['post_minus_pre'])} |")
    lines+=['','改动差值均为逐 token 的错配损失减匹配损失，正值表示模型更倾向真实后续文字。模型、词表与原目标固定。这是训练语料中的复核，独立性指源行与首批完全不相交。','',
       '| 对真实目标的拟合 | token 数 | 基座 NLL | SFT NLL | 每 token 减少 |','|---|---:|---:|---:|---:|']
    for k in ['first_two','thought_lead','thought_after_16','analysis','plan','command','command_first_line','heredoc_program_body']:
        v=z['pooled_real_target_loss'].get(k)
        if v:lines.append(f"| {LABEL.get(k,k)} | {v['tokens']:,} | {v['pre']:.3f} | {v['post']:.3f} | {v['per_token_gain']:.3f} |")
    lines+=['','只有明确 Python 调用或写至可识别程序文件且找到配对分隔符的 heredoc 才进入程序正文子类。命令首行也可能包含业务逻辑；这些是可复核的文本边界。','',
       '[全部指标](comparison.json) · [每一来源原始差](per-source.csv) · [首批48个来源及唯一天然外部对照](../sft-environment-to-action/REPORT.md)']
    (d/'REPORT.md').write_text('\n'.join(lines)+'\n')
    for n,l in [('comparison.json','全体统计'),('per-source.csv','原始来源与条件')]:link(d.name,n,l)
if __name__=='__main__':
    import sys
    primary() if sys.argv[1]=='primary' else confirmation()

