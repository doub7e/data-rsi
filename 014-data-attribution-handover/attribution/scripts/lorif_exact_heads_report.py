from common import get,run_path
D=run_path('lorif-exact-heads')
def main():
    numerics=get(D/'numerics.json');stats=numerics['metrics'];heads=get(D/'heads.json');score=get(D/'sides.json')['scores']
    descriptions={5776:'收到 JSON 错误后，说明会重发干净 JSON，发出读取相邻模块的命令。',1443:'同样在 JSON 错误后重发，读取请求异常的错误类型定义。',8683:'收到缺少字段的错误，重新发送对返回空字典的代码修改。花括号在合法动作内部，工具收到实际命令。',14645:'反馈引用含 **kwargs 的字典。本轮说明上次代码片段引发错误，把具体表达式留在动作中，本轮获准。',8981:'上一回执引用 Python 集合。本轮解释错误时在动作前重新写出同一集合；真实工具再次拒绝同一片段。',1681:'普通查找目录，定位 WebApplicationClient；前后两次动作都被接受。'}
    doc=['# 精确曲率下，从未筛选的原始正向头部重新读起','',
     '训练库和训练因子仍是原来的 19,968 条 rank-4 H200 turn。每层用 FP64 直接解经验曲率，全程采用该层原 rank-128 作业实际存下的阻尼常数。前三名分解不改变 query、训练样本或真实工具回执。','',
     '| 精确原始排名 | 原128排名 | 训练 turn | 精确 / 原128分数 | 精确失败均分 / 恢复均分 | 工具前后回执 | 真实动作 |','|---:|---:|---:|---:|---:|---|---|']
    for h in heads:
        t=str(h['id'])
        doc.append(f"| {h['exact_rank']} | {h['old_rank']} | {t} | {h['exact_score']:+.5f} / {h['old_score']:+.5f} | {score['overall_failure'][t]:+.5f} / {score['overall_recovery'][t]:+.5f} | {h['before']} → {h['after']} | {descriptions[h['id']]} |")
    doc+=['','精确前 5 中，4 个在被拒后成功恢复、1 个再次被同一片段拒绝。这个个案是第 5；前面四个都展示了另一种回复结果。旧第三 1681 排到第 11，单列做与旧解释的直接对照。','',
     '## 同一阻尼如何比较','',
     '令 G 的每一行都是该层一个训练 turn 展开后的已存投影矩阵。原始阻尼为 λ = 0.5 × trace(GᵀG)/d。生产版在 128 个特征方向上用 (σ²+λ) 作分母，在其余方向统一用尾谱均值加 λ 作分母。零尾方差对照在被省略的方向只用 λ。精确解不合并尾谱，直接求解 (GᵀG+λI)u=q。',
     f'用 FP64 的稠密 G 重算阻尼与原存 λ 的最大相对差为 {stats["max_rel_damping_delta"]:.3g}。本次进行各模型比较时使用原存 λ。精确线性方程的最大相对残差为 {stats["max_rel_direct_solve_residual"]:.3g}；252层尾方差/λ 的中位数为 {stats["median_tailvar_over_lambda"]:.3f}。','',
     '| Query | 尾部校正 128 的 Spearman / 分数相对误差 | 去掉尾部校正 128 的 Spearman / 相对误差 | 同 λ 精确解复现相对误差 |','|---|---|---|---:|']
    for label,row in numerics['same_lambda_models'].items():
        a,b,c=(row[key] for key in ['production','truncated_zero_tail','exact'])
        doc.append(f"| {label} | {a['spearman']:.3f} / {a['relative_l2']:.3f} | {b['spearman']:.3f} / {b['relative_l2']:.3f} | {c['relative_l2']:.3g} |")
    doc+=['','## 本轮 H200 的实际开销','',
     f'全部 252 层与固定 4 个 query，从原 BF16 因子重建稠密矩阵、构造 FP64 Gram、Cholesky 求解和全库打分，逐层同步计时合计 {stats["exact_4query_252layer_compute_seconds"]:.1f} 秒。同次试验中另拟合生产秩128并计算其四个全库得分，合计 {stats["rank128_4query_252layer_compute_seconds"]:.1f} 秒。索引读取和校验 {stats["verify_load_seconds"]:.1f} 秒。包括额外71回复打分、诊断、只读回放的整体计时为 {stats["all_extra_queries_diagnostics_included_total_seconds"]:.1f} 秒。计时差异还包含两段是否已加载原始因子和 GPU 的运行状态，不能当作跨平台基准。\\n',
     f'此作业共分配张量的峰值 {stats["peak_total_allocated_gib"]:.2f} GiB，刚载入的索引占 {stats["loaded_index_allocated_gib"]:.2f} GiB。峰值还包括额外回复和训练向量导出，并非四个 query 的最低需求。无需把 252 个完整 Gram 矩阵写盘。要复用同一批 query 只保存预条件向量即可；要长期服务任意新 query 需重新逐层求解或保存分解。','',
     '[原始未去重前五训练目标和原位置](heads.json) · [各侧及全部回复分数](sides.json) · [逐层计时与误差](numerics.json)']
    (D/'REPORT.md').write_text('\n'.join(doc).replace('。\\n','。')+'\n')
if __name__=='__main__':main()

