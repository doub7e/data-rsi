"""Report per-target shares, between-turn interactions and true-matrix controls."""
import json
from collections import Counter
import numpy as np
from common import get,put,run_path,progress,finish
from next_action_extra_admin import BAL
D=run_path(BAL)

def bybasis(t):
    x={k:np.array(s,dtype=np.float64) for k,s in t.items()}
    x['true_3_v_proj']=sum(v for k,v in x.items() if k.endswith('v_proj'))
    return x

def stats(g):
    den=g[0,0]
    if den<=0:raise ValueError('zero full-turn gradient')
    block=g[1:,1:];off=np.triu(block,1);signed=2*off/den
    return {'shares':g[1:,0]/den,'squared_norms':np.diag(block)/den,'full_squared_norm':den,
            'negative_pair_sum':signed[signed<0].sum(),'positive_pair_sum':signed[signed>0].sum(),
            'relative_sum_error':float(np.sqrt(max(0.,1+(block.sum()-2*g[0,1:].sum())/den))),
            'pair_terms':signed}

def vector(x):return [float(v) for v in x]
def main():
    obj=get(D/'grams.json');names=obj['names'][1:];models=obj['models'];result={};banks={}
    for model,data in models.items():
        arr=data['rows'];bs={};means=bybasis(data['batch_gram_equal_turns']);poolt=bybasis(data['batch_gram_equal_tokens'])
        tokens=np.array([[r['scope_tokens'][k] for k in names] for r in arr]);lengths=tokens.sum(1)
        loss=np.array([[r['loss_contribution'][k] for k in names] for r in arr])
        for k in means:
            gs=[bybasis(r['gram'])[k] for r in arr]
            vs=[stats(g) for g in gs];bank=np.stack([v['shares'] for v in vs]);en=np.array([v['full_squared_norm'] for v in vs])
            banks[model,k]=bank
            negpairs=np.mean(np.stack([v['pair_terms'] for v in vs]),axis=0)
            norms=np.sqrt(np.maximum(0,np.stack([np.diag(z) for z in gs])))
            bs[k]={'absolute_full_norm_median':float(np.median(norms[:,0])),
                   'absolute_group_norm_medians':vector(np.median(norms[:,1:],axis=0)),
                   'absolute_group_norm_means':vector(np.mean(norms[:,1:],axis=0)),
                   'equal_turn_mean':vector(bank.mean(0)),'median':vector(np.median(bank,axis=0)),
                   'p25':vector(np.quantile(bank,.25,axis=0)),'p75':vector(np.quantile(bank,.75,axis=0)),
                   'negative_share_count':(bank<0).sum(0).tolist(),
                   'energy_weighted_mean':vector(np.average(bank,weights=en,axis=0)),
                   'token_weighted_mean_of_turn_shares':vector(np.average(bank,weights=lengths,axis=0)),
                   'pooled_equal_turn_shares':vector(stats(means[k])['shares']),
                   'pooled_equal_token_shares':vector(stats(poolt[k])['shares']),
                   'negative_pair_terms_mean':float(np.mean([z['negative_pair_sum'] for z in vs])),
                   'positive_pair_terms_mean':float(np.mean([z['positive_pair_sum'] for z in vs])),
                   'mean_pair_matrix':negpairs.tolist(),
                   'sum_error_median':float(np.median([v['relative_sum_error'] for v in vs])),
                   'sum_error_max':float(max(v['relative_sum_error'] for v in vs)),
                   'per_turn_shares':[{'turn':r['turn'],'source':r['source_row'],'shares':vector(v['shares']),
                                        'sum_error':v['relative_sum_error'],'full_norm2':v['full_squared_norm']} for r,v in zip(arr,vs)]}
        result[model]={'by_basis':bs,'token_fractions':vector(tokens.sum(0)/tokens.sum()),'turn_count':len(arr),
                       'tokens_total':int(tokens.sum()),
                       'mean_nll_per_group_token':vector((loss*lengths[:,None]).sum(0)/np.maximum(1,tokens.sum(0))),
                       'mean_per_turn_nll':float(np.mean([r['loss_contribution']['full'] for r in arr])),
                       'max_relative_reprojection_err':max(r['relative_reprojection_error_max'] for r in arr),
                       'max_loss_sum_error':max(abs(r['loss_contribution']['full']-sum(r['loss_contribution'][n] for n in names)) for r in arr)}

    assert [r['turn'] for r in models['base']['rows']]==[r['turn'] for r in models['sft']['rows']]
    rng=np.random.default_rng(121413);delta={}
    for basis in result['base']['by_basis']:
        dif=banks['sft',basis]-banks['base',basis];samples=dif[rng.integers(0,32,size=(2000,32))].mean(1)
        delta[basis]={'mean_sft_minus_base':vector(dif.mean(0)),'paired_source_bootstrap_p025':vector(np.quantile(samples,.025,axis=0)),
                      'paired_source_bootstrap_p975':vector(np.quantile(samples,.975,axis=0))}
    put(D/'summary.json',{'names':names,'models':result,'checkpoint_difference':delta})
    title={'first2':'目标首两 token','remaining_thought':'其余 thought','analysis':'analysis 内容','plan':'plan 内容','command':'keystrokes 内容','remaining_format':'其余模板及格式'}
    lines=['# 32 个真实 SFT 回合的梯度从哪里来','',
           '从已冻结的分数盲选清单取前 32 个不同来源，基座和 SFT 各自对相同的训练输入、当前回复和监督 token 重新反传。每个 token 恰分到一个部分，各损失均除以该条完整目标 token 数。首两 token 单列，其余内容采用此前全量盘点的 JSON 字符串定位及 token 中点规则。','',
           '下表为每个部分梯度和该条完整梯度的内积除以完整梯度平方范数，先算每条、再给每个源同等权重。负值表示该部分在抵消训练更新的方向。未投影用 3 个实际权重矩阵汇总，并非全模型。','',
           '|部分|全样本 token 占比|基座 252 投影均值/中位|SFT 252 投影均值/中位|基座实矩阵均值/中位|SFT 实矩阵均值/中位|',
           '|---|---:|---:|---:|---:|---:|']
    for j,name in enumerate(names):
        nums=[result[m]['by_basis'][b] for b in ['projected_252','true_3_v_proj'] for m in ['base','sft']]
        fmt=[f"{v['equal_turn_mean'][j]:.3f} / {v['median'][j]:.3f}" for v in nums]
        lines.append('| '+title[name]+f" | {result['base']['token_fractions'][j]:.1%} | "+' | '.join(fmt)+' |')

    lines+=['','## 份额与实际梯度大小','',
            '在同一组真实 v_proj 矩阵上，同时报告每条完整或分段梯度范数的中位数。分数份额可上升而绝对梯度变小。各段梯度已经除以完整当前回复的 token 数。','',
            '|参数位置|完整回复范数中位|首两、思考、分析、计划、命令、其余六段范数中位|','|---|---:|---|']
    for m in ['base','sft']:
        z=result[m]['by_basis']['true_3_v_proj']
        lines.append(f"| {m} | {z['absolute_full_norm_median']:.4g} | "+' / '.join(f'{c:.4g}' for c in z['absolute_group_norm_medians'])+' |')
    lines+=['','## 跨源合并后','',
            '把每条源历史中的梯度向量先按等源、或按目标 token 数合并，再算各部分与合批梯度的内积占比。这包含不同训练样本之间的相互抵消。两种合批口径和逐源平均回答不同的问题。','',
            '|模型 / 权重范围|等源合批，各部分依次为首两、思考、分析、计划、命令、其余|等 token 合批，同次序|','|---|---|---|']
    fmt=lambda z:' / '.join(f'{x:.3f}' for x in z)
    for m in ['base','sft']:
        for b in ['projected_252','true_3_v_proj']:
            v=result[m]['by_basis'][b]
            lines.append(f"| {m} / {b} | {fmt(v['pooled_equal_turn_shares'])} | {fmt(v['pooled_equal_token_shares'])} |")
    lines+=['','## 校准和具体例子','']
    for m in ['base','sft']:
        r=result[m];a=r['by_basis']['projected_252'];b=r['by_basis']['true_3_v_proj']
        lines.append(f"- {m}：每源各部分向量之和相对直接全反传的误差，中位/最大在 252 投影为 {a['sum_error_median']:.3g}/{a['sum_error_max']:.3g}，真矩阵为 {b['sum_error_median']:.3g}/{b['sum_error_max']:.3g}。损失求和最大差 {r['max_loss_sum_error']:.3g}。正/负交叉项之和逐源平均，在真实矩阵上为 {b['positive_pair_terms_mean']:.3f}/{b['negative_pair_terms_mean']:.3f}。")
    lines+=['','|冻结顺序前四个训练 turn|基座实矩阵六项|SFT 实矩阵六项|','|---:|---|---|']
    for j in range(4):
        a=result['base']['by_basis']['true_3_v_proj']['per_turn_shares'][j];b=result['sft']['by_basis']['true_3_v_proj']['per_turn_shares'][j]
        lines.append(f"| {a['turn']} | {fmt(a['shares'])} | {fmt(b['shares'])} |")
    lines+=['','[逐源均值/中位/四分位、能量权重、合批、段间交叉项和配对 bootstrap](summary.json) · [原始 Gram 与逐部分损失](grams.json) · [分数盲选源及原文哈希](selection.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    metrics={'turns':32,'checkpoints':2,'projected_matrices':252,'unprojected_matrices':3}
    for m in ['base','sft']:
        for b in ['projected_252','true_3_v_proj']:
            v=result[m]['by_basis'][b]
            for k,x in zip(names,v['equal_turn_mean']):metrics[m+'_'+b+'_'+k]=x
            metrics[m+'_'+b+'_max_sum_residual']=v['sum_error_max']
    progress(BAL,64,64,'all_real_gradients_scored')
    finish(BAL,{'metrics':metrics,'primary':'equal_turn_mean','raw':'grams.json','summary':'summary.json'})
if __name__=='__main__':main()

