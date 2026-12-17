"""Report B300 trajectory-specific storage errors; all outputs are generated from actual runs."""
from common import get,run_path,put
from sft_projection_reports import link
def write():
    d=run_path('lorif-b300-trajectory-rank');x=get(d/'comparison.json');out=get(d/'result.json')['metrics']
    keys=list(x['panels']['first']);rs=['1','4','8','16','32']
    lines=['# B300 上一条完整轨迹的梯度压缩需要多大的秩','',
      '从同一冻结数据的 9,437 条完整轨迹中，不看分数均匀无放回抽取两组各 64 条。按原 B300 配置做一次真实反传，再在完全相同的投影矩阵上以 BF16 因子保存为多个秩。分数以该次反传的未压缩投影梯度为参考。使用四条原先在 B300 独立计算的 query；曲率由原全库存储因子决定，固定原逐层阻尼，以 FP64 直接解精确算子。','',
      '| 存储秩 | 两组都过门槛的 query（共4） | 梯度能量中位 第一/第二组 | 全8格中的最低秩相关 | 最高相对误差 | 正前10最低重合 | 负前10最低重合 |','|---:|---:|---:|---:|---:|---:|---:|']
    for r in rs:
        vals=[x['panels'][p][q]['exact'][r] for p in ('first','second') for q in keys]
        lines.append(f"| {r} | {out['passing_queries_rank_'+r]} | {x['median_retained_energy']['first'][r]:.1%} / {x['median_retained_energy']['second'][r]:.1%} | {min(v['spearman'] for v in vals):.3f} | {max(v['relative_l2'] for v in vals):.3f} | {min(v['top10_common'] for v in vals)}/10 | {min(v['bottom10_common'] for v in vals)}/10 |")
    rep=[x['panels'][p][q]['historical_rank4_replay'] for p in ('first','second') for q in keys]
    lines+=['',f"重新反传再压回 rank 4 与历史 B300 存储分数的重放秩相关范围 {min(v['spearman'] for v in rep):.4f}–{max(v['spearman'] for v in rep):.4f}，相对 L2 范围 {min(v['relative_l2'] for v in rep):.4f}–{max(v['relative_l2'] for v in rep):.4f}。",
       '','预先设定的通过要求是每个 query 在两组都满足 Spearman ≥.95、相对 L2 ≤.20，正向和负向前十至少各重合8条。完整轨迹的损失对全轨迹所有助手 token 求均值，长轨迹遵循原来的重叠窗口。新较高秩的分数只覆盖盲选的128条，不能视为已经重建全库高秩排名。',
       '','[全部 query 与秩](comparison.json) · [固定的128个来源](panel.json) · [B300原全库曲率截断误差](../lorif-b300-exact-calibration/REPORT.md)']
    (d/'REPORT.md').write_text('\n'.join(lines)+'\n');link(d.name,'comparison.json','逐面板、逐query精确曲率与点积误差')
if __name__=='__main__':write()

