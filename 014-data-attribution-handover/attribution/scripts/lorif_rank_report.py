"""Render the registered rank calibration without reading new queries or changing thresholds."""
import json
from common import ROOT,get,put,run_path
D=run_path('lorif-rank-calibration')
QUERIES=('parser','warning','heredoc','field')
NAMES={'parser':'重复解析拒绝','warning':'JSON 警告','heredoc':'Python 调用','field':'城市字段'}
def fmt(x):return f'{x:.3f}'
def pass_all(d):return d['spearman']>=.95 and d['top10_common']>=8 and d['bottom10_common']>=8 and d['relative_l2']<=.2
def make():
    cur=get(D/'curvature-metrics.json');res=get(D/'curvature-complete.json');st=get(D/'storage-metrics.json')
    pilot=get(run_path('pilot')/'result.json');v=pilot['median_retained_frobenius_energy']
    ranks=(32,128,256,512);store=(1,4,8,16,32)
    dims=pilot['projection']['layers']
    bykind={l['name'].split('.')[-1]:l for l in dims}
    doc=['# 三种降维设置中两类秩近似的独立数值核验','',
         '本轮固定随机投影。每层先用随机线性映射降低输入和输出两个轴的维度，之后每条训练矩阵只保留少数乘积因子。打分时把训练样本组成经验曲率，又对其谱截断。三个数字作用在不同的对象上。','',
         '| 模块 | 原输入×输出 | 每轴缩小倍数 | 投影后形状 | 每矩阵投影维度 |','|---|---|---:|---:|---:|']
    for k,l in bykind.items():
        a,b=l['projected_input_dim'],l['projected_output_dim']
        doc.append(f'| {k} | {l["input_dim"]}×{l["output_dim"]} | {pilot["projection"]["projection_factors"][k]} | {a}×{b} | {a*b} |')
    d=sum(l['projected_input_dim']*l['projected_output_dim'] for l in dims)
    doc+=['',f'36 个 Transformer block 共 252 个矩阵；展开后每个梯度有 {d:,} 个投影坐标。随机符号矩阵使用固定种子 42 和 JL 归一化。原 pilot 以 128 个训练 turn 的普通点积为代理目标，rank 4 的中位能量为 {v["4"]:.1%}，代理 top-10 中位重合比例为 {pilot["metrics"]["gradient_dot_top10_overlap"]:.3f}。此轮换成已有实际 LoRIF query。','',
          '## 曲率秩：在实际 19,968 个 H200 训练 turn 上重新排名','',
          '每层用原始 BF16 rank-4 因子还原训练矩阵 G，FP64 Cholesky 直接解阻尼系统。阻尼是该层 trace(GᵀG) / 投影维度 × 0.5。四个有限秩均独立运行原版随机化 LoRIF 求解；省略谱用尾部平均方差填充。下表的排序对照使用同一批样本、同一组全部投影矩阵和同一阻尼。',
          f'252 层直接求解的最大相对残差为 {res["max_relative_solve_residual"]:.3g}。','',
          '| Query | 曲率秩 | 全库 Spearman | 前/后10重合数 | 前/后20重合数 | 前/后100重合数 | 分数相对 L2 误差 |','|---|---:|---:|---|---|---|---:|']
    for q in QUERIES:
        for r in ranks:
            x=cur[q]['versus_full_rank'][str(r)]
            doc.append(f'| {NAMES[q]} | {r} | {fmt(x["spearman"])} | {x["top10_common"]}/{x["bottom10_common"]} | {x["top20_common"]}/{x["bottom20_common"]} | {x["top100_common"]}/{x["bottom100_common"]} | {fmt(x["relative_l2"])} |')
    doc+=['','历史 rank 128 分数重放的最大相对 L2 误差为 '+f'{max(cur[q]["historical_128"]["relative_l2"] for q in QUERIES):.3g}。','',
      '## 每个样本的存储秩：真实重算 192 个独立来源的训练梯度','',
      '训练 turn 及其源行均由固定哈希决定。在已进入原 H200 语料的来源中取 96 条，在从未进入该语料的来源中另取 96 条。每组内每个源行只取一个 turn，并排除本轮已详细审核的数个源行。相同 backward 的 FP32 投影矩阵为参考，另外按原来 8 次 block-power 迭代和 BF16 存储生成因子。只变目标训练梯度的存储秩，曲率基于原始全库 rank-4 因子固定。表中数据在 rank-128 曲率下计算。每个单元是该面板四个 query 的最小 Spearman、最少前10/后10重合数与最大相对误差。','',
      '| 来源 | 存储秩 | 中位保留能量 | 最低 Spearman | 前/后10最少重合 | 最大相对误差 | 通过全部门槛的 query |','|---|---:|---:|---:|---|---:|---:|']
    for p,nm in [('indexed','索引覆盖源'),('other_sources','原索引外源')]:
        for r in store:
            xs=[st['by_panel'][p][q]['historical_curvature128'][str(r)] for q in QUERIES]
            doc.append(f'| {nm} | {r} | {st["retained_energy"][p][str(r)]["median"]:.1%} | {min(x["spearman"] for x in xs):.3f} | {min(x["top10_common"] for x in xs)}/{min(x["bottom10_common"] for x in xs)} | {max(x["relative_l2"] for x in xs):.3f} | {sum(map(pass_all,xs))}/4 |')
    doc+=['','[四个 query 各自的面板结果及全秩曲率下的重复检验](storage-metrics.json) · [完整 19,968 排名对照](curvature-metrics.json) · [预先定下的通过标准](PROTOCOL.md) · [独立训练样本清单](selection.json)','',
          '## 这些结果支持哪种设置','',
          '预设通过条件是 Spearman 至少 0.95，前10和后10均至少重合8个，且分数相对 L2 误差不超过0.2。']
    for r in ranks:
        passed=[NAMES[q] for q in QUERIES if pass_all(cur[q]['versus_full_rank'][str(r)])]
        doc.append(f'- 曲率秩 {r}：{len(passed)}/4 个 query 通过全部门槛。')
    for r in store:
        passed=[NAMES[q] for q in QUERIES if all(pass_all(st['by_panel'][p][q]['historical_curvature128'][str(r)]) for p in ('indexed','other_sources'))]
        doc.append(f'- 存储秩 {r}：{len(passed)}/4 个 query 在两个独立面板都通过。')
    doc+=['','这些数值分别检验曲率谱截断和单个训练因子的压缩。改变全库所有样本的存储秩会进一步改变曲率；这轮没有建立一个更高存储秩的 19,968 例新索引。随机投影相对于全参数空间的误差也不在这里衡量。']
    (D/'REPORT.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__':make()

