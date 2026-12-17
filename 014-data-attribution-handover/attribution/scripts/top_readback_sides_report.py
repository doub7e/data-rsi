"""Human-readable audit of side scores from the anonymous raw top-three ranking."""
from collections import defaultdict
from common import get,put,run_path
D=run_path('top-readback-sides')
T=[5776,1443,1681]

def report():
    summary=get(D/'sides.json'); vals=summary['scores']; replies=get(D/'replies.json')
    def sc(row,t):return row['scores'][str(t)]
    def avg(xs):return sum(xs)/len(xs)
    def fmt(x):return f'{x:+.4f}'
    lines=['# 同一训练 turn 对失败回复和恢复回复各自的分数','',
      '样本是原始全库最高的三个训练 turn，依次为 5776、1443、1681。表中两侧都以正权重求平均；从失败列减去恢复列得到实际检索分数。相同提示内先分别平均，再对同题提示和四道题等权平均。','',
      '| 原始排名 / turn | 失败回复均分 | 恢复回复均分 | 失败减恢复 | 原存分数 |',
      '|---|---:|---:|---:|---:|']
    for rank,t in enumerate(T,1):
        a,b=vals['overall_failure'][str(t)],vals['overall_recovery'][str(t)]
        lines.append(f'| {rank} / {t} | {fmt(a)} | {fmt(b)} | {fmt(a-b)} | {fmt(summary["historical"][str(t)])} |')
    lines += ['','## 逐个真实提示','',
             '下面的均分仍按真实回复计算。一道题有两个提示时，下一层各占该题一半。','',
             '| 题 / 提示 | 拒绝/恢复条数 | 5776 失败 / 恢复 | 1443 失败 / 恢复 | 1681 失败 / 恢复 |','|---|---:|---:|---:|---:|']
    groups=defaultdict(list)
    for r in replies:groups[r['context']].append(r)
    for c,rr in groups.items():
        pos=[v for v in rr if v['side']=='failure'];neg=[v for v in rr if v['side']=='recovery']
        cells=[fmt(avg([sc(x,t) for x in pos]))+' / '+fmt(avg([sc(x,t) for x in neg])) for t in T]
        lines.append('| '+c+f' | {len(pos)}/{len(neg)} | '+' | '.join(cells)+' |')
    by={r['id'].split('-s')[-1]:r for r in replies if r['task']=='fix_async_worker_queue'}
    assert len(by)==16
    failure=by['09'];assert failure['side']=='failure' and all(row['side']=='recovery' for key,row in by.items() if key!='09')
    same_visible=['08','11','13']
    assert len({by[k]['visible'] for k in same_visible})==1 and len({by[k]['separate_reasoning'] for k in same_visible})==3
    lines+=['','## 哪些实际回复拉开了异步队列的分数','',
            '这一题固定同一真实历史，只有 s09 再次被拒。各项用同一次 H200 的逐回复分数计算。','',
            '| 比较项 | 5776 | 1443 | 1681 |','|---|---:|---:|---:|']
    output={}
    def add(name,a):
        lines.append('| '+name+' | '+' | '.join(fmt(v) for v in a)+' |');output[name]=dict(zip(map(str,T),a))
    add('s09 失败回复本身',[sc(failure,t) for t in T])
    add('15 条恢复回复平均',[vals['queue_recovery'][str(t)] for t in T])
    add('s09 减同命令恢复 s00',[sc(failure,t)-sc(by['00'],t) for t in T])
    matched=['06','07','08','11','12','13','15']
    add('s09 减同 analysis/plan 七份恢复回复的平均',[sc(failure,t)-avg([sc(by[k],t) for k in matched]) for t in T])
    for k in same_visible:add('可见内容相同的恢复 s'+k,[sc(by[k],t) for t in T])
    lines+=['','s00 和 s09 的动作命令和 duration 全相同。标为同 analysis/plan 的七条回复与 s09 使用相同的两个 JSON 字段。s08、s11、s13 的全文可见通道逐字一致，单独的 reasoning 通道内容不一致；本次 full query 对最终重建的整个助手回复取平均，包含该通道。','',
            '| 所有 16 个队列回复 | 标签 | 5776 | 1443 | 1681 |','|---|---|---:|---:|---:|']
    for k,r in sorted(by.items()):
        lines.append(f'| s{k} | {r["side"]} | '+' | '.join(fmt(sc(r,t)) for t in T)+' |')
    lines+=['','## 相邻两名的分差来自哪里','',
            '| 对比 | 失败侧均分差 | 恢复侧均分差 | 历史总分差 |','|---|---:|---:|---:|']
    for a,b in zip(T,T[1:]):
        f=vals['overall_failure'];r=vals['overall_recovery'];h=summary['historical']
        lines.append(f'| {a} 减 {b} | {fmt(f[str(a)]-f[str(b)])} | {fmt(r[str(a)]-r[str(b)])} | {fmt(h[str(a)]-h[str(b)])} |')
    lines+=['',f'复原三条历史总分的最大绝对误差为 {summary["max_abs_reconstruction_error"]:.3g}。数值拆分针对现有排名，不代表增删训练样本后测得的任务表现。','',
          '[71 个回复的原文及逐条分数](replies.json) · [逐题均分](sides.json) · [队列匹配回复与样本间分差](matched-summary.json)']
    put(D/'matched-summary.json',output)
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':report()

