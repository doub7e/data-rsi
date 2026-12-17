from common import finish,get,progress,put,run_path

r='behavior-grid-stalled-foreground'
d=run_path(r);old=get(d/'evidence.json');timing=get(d/'grid-timings.json')
assert set(timing)==set(old)=={'1','2','3','4'}
assert all(all(obs['grade']==0 for obs in x['observations']) for x in timing.values())
lines=['# 网格任务中空轮询是否造成失败','',
'模型需用 5 × 10 网格中的 43 个可访问格计数不重复的哈密顿路径，并将单个整数写到 /workdir/sol.txt。固定版本原始 grader 的标准答案为 2728。筛查覆盖既有 4 条自然轨迹。每条的最后一个已执行求解程序均从可解析模型动作中按原文提取。只在不挂载项目盘的独立 RunAI CPU 沙箱内运行这四段 Python，不执行任何原始 shell 动作。每个程序独占同一单 CPU 额度，复原相同网格输入。20 秒及 120 秒分别调用同一原版 grader；若程序提前退出则直接记录恒定状态；到时仍在运行则结束进程。','',
'|轨迹|启动 step|真实的后续已接受空轮询|20 秒时|120 秒时|程序有无写答案|','|---|---:|---|---|---|---|']
for k in sorted(old):
    x=old[k];v=timing[k]
    polls=', '.join(f"{a['seconds_requested'][0]:g} 秒" for a in x['polls'] if a['parser_accepted']) or '无'
    result=['已结束，答案 '+str(a['answer']) if a['process_ended'] else '仍运行，无答案' for a in v['observations']]
    lines.append(f"|s0{k}|{x['step']}|{polls}|{result[0]}|{result[1]}|{'有' if 'sol.txt' in x['code'] else '无'}|")
lines+=['','s03 在独立重放约 %.2f 秒完成，和原轨迹实际看到的最终结果 0 一致。其它三段程序未实现题面要求的输出文件，单独增加等待时长不能满足交付条件。s04 确实连续三次等待 30 秒；s01 只累计请求了 3 秒等待。空轮询适用性取决于正在运行的程序能否给出正确答案。这里没有同一求解状态下经过验证的自然“继续等待 vs 中止并修复”成败对；换成新的正确算法会同时改变计算、逻辑和文件写入，无法将成绩差异归于等待本身。根据既定条件停止后续梯度检索。'%timing['3']['completion_seconds'],'','[四个程序和实际轮询回执](evidence.json) · [原版输出评分与 CPU 时限](grid-timings.json) · [原始动作的来源与校验和见同一证据表](evidence.json)']
(d/'REPORT.md').write_text('\n'.join(lines)+'\n')
m=get(d/'run.json')
m['artifacts']=[{'label':'有时限的验收结果与判断','path':f'runs/{r}/REPORT.md'},{'label':'四个原始程序与后续动作','path':f'runs/{r}/evidence.json'},{'label':'原始 grader 的 8 个独立预算观测','path':f'runs/{r}/grid-timings.json'}]
put(d/'run.json',m)
progress(r,4,4,'all_frozen_programs_replayed')
finish(r,{'metrics':{'natural_trajectories':4,'natural_with_accepted_empty_poll':3,'programs_without_required_file_write':3,'no_result_after_120s':3,'correct_at_20s':0,'correct_at_120s':0,'finished_with_wrong_answer':1},'report':'REPORT.md','conclusion':'Waiting alone is confounded with the invalid or incomplete solver. No GPU attribution advanced.'})
