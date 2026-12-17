"""Score retained H200 training HVPs on fixed observations, including additive dense field scores."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from common import get,put,run_path,sha,state,progress,finish
from behavior_scale_confound import strings_or_matrix

R='top-readback-edits';D=run_path(R);S=run_path('top-readback-sides');SRC=run_path('behavior-scale-all-draws-attribution')
def main():
    record=get(D/'training-vectors.json');proof=get(S/'preconditioned.json')
    assert proof['layer_names']==record['layers'] and sha(S/'preconditioned.safetensors')==proof['sha256']
    assert record['case_sha']==sha(D/'cases.json') and proof['source_plan_sha256']==sha(SRC/'query-plan.json')
    pre=load_file(str(S/'preconditioned.safetensors'));names=proof['names']
    q=np.concatenate([pre[k] for k in record['layers']],axis=1).astype('float64');del pre
    ids,matrix=strings_or_matrix(SRC/'scores.npz',['full__hard_rejection__mean']);pop=matrix['full__hard_rejection__mean']
    original={i:pop[ids.index(i)] for i in (5776,1443,1681)}
    rows=defaultdict(dict)
    for j,v in enumerate(record['vectors']):
        weights=load_file(str(D/'training-vectors'/v['file']))
        r={k:v[k] for k in ('tokens','nll','prefix_tokens')}
        for kind,vec in weights.items():
            values=q@vec.astype('float64')
            by=dict(zip(names,map(float,values)))
            for k in ('overall','queue'):
                by[k]=by[k+'_failure']-by[k+'_recovery']
            for k in names:
                if k.startswith('task:') and k.endswith(':failure'):
                    k=k.removesuffix(':failure');by[k]=by[k+':failure']-by[k+':recovery']
            assert abs(sum(by[x] for x in by if x.startswith('task:') and x.count(':')==1)/4 - by['overall'])<1e-4
            if kind=='rank4':
                # Replace just this candidate's historical score; other training units are fixed.
                by['rank']=1+sum(score>by['overall'] for i,score in zip(ids,pop) if i!=v['turn'])
            r[kind]=by
        rows[str(v['turn'])][v['mode']]=r

    groups=['thought','analysis','plan','keystrokes','format']
    calib={}
    for tid,x in rows.items():
        base=x['original'];repeat=x['original_repeat'];gs=[x['group:'+k] for k in groups]
        assert sum(y['tokens'] for y in gs)==base['tokens']
        calib[tid]={'historical':float(original[int(tid)]),'original':base['rank4']['overall'],
                    'rank4_minus_historical':base['rank4']['overall']-float(original[int(tid)]),
                    'rank4_repeat_minus_original':repeat['rank4']['overall']-base['rank4']['overall'],
                    'dense_group_sum_minus_original':{k:sum(y['dense'][k] for y in gs)-base['dense'][k] for k in ['overall','overall_failure','overall_recovery','queue','queue_failure','queue_recovery']},
                    'nll_group_sum_minus_original':sum(y['nll'] for y in gs)-base['nll'],
                    'original_dense_minus_rank4':base['dense']['overall']-base['rank4']['overall']}
    put(D/'scores.json',{'query':proof['source_query'],'preconditioned_sha256':proof['sha256'],'per_side_names':names,'scores':dict(rows),'calibration':calib})
    lines=['# 全库前三条训练回复的定点改写','',
           '每条仅改当前训练回复，保存完整对话历史。每份重新计算自身完整平均 token 损失，按原索引的 rank-4 因子计分。正分表示该训练梯度相对更偏向 26 条再次被拒的回复，而非 45 条成功恢复的回复。正负两侧各按上下文和题目等权。固定 query、训练索引曲率和模型权重。','',
           '## 原样校验','', '| turn | 历史分数 | 原样重算 | 原样重复减首次 | dense 减 rank-4 | 分段之和减 dense |',
           '|---:|---:|---:|---:|---:|---:|']
    for id,z in calib.items():
        lines.append(f"| {id} | {z['historical']:.4f} | {z['original']:.4f} | {z['rank4_repeat_minus_original']:+.4f} | {z['original_dense_minus_rank4']:+.4f} | {z['dense_group_sum_minus_original']['overall']:+.4f} |")

    for tid,x in rows.items():
        lines+=['',f'## 训练 turn {tid}','','| 改写 | 监督 token 数 | 复算总分 | 相对原样 | 失败侧变化 | 恢复侧变化 | 队列题差分变化 |',
                '|---|---:|---:|---:|---:|---:|---:|']
        old=x['original']['rank4']
        for mode,r in x.items():
            if mode.startswith('group:'):continue
            v=r['rank4']
            lines.append(f"| {mode} | {r['tokens']} | {v['overall']:+.4f} | {v['overall']-old['overall']:+.4f} | {v['overall_failure']-old['overall_failure']:+.4f} | {v['overall_recovery']-old['overall_recovery']:+.4f} | {v['queue']-old['queue']:+.4f} |")
        lines+=['','| 原文被监督的部分 | token 数 | 对全差分贡献 | 对失败侧贡献 | 对恢复侧贡献 | 对队列题贡献 |','|---|---:|---:|---:|---:|---:|']
        for k in groups:
            y=x['group:'+k];v=y['dense']
            lines.append(f"| {k} | {y['tokens']} | {v['overall']:+.4f} | {v['overall_failure']:+.4f} | {v['overall_recovery']:+.4f} | {v['queue']:+.4f} |")
    lines+=['','表中分段使用同一原始前缀和总 token 数作为分母；每个目标 token 只分给一段。段名按 token 和字符区间重叠最多的部分确定，其余标点、JSON 字段名及模板结束符归 format。无压缩投影梯度的分段可加，原先的 rank-4 梯度经过非线性压缩，不能把各段重新压缩后相加。各版本不执行训练命令，不改变网络参数。原文和逐次干预对应见 [cases.json](cases.json)，每条的正、负、各任务、改写后名次和原样误差见 [scores.json](scores.json)。']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    metrics={'raw_top_turns':len(rows),'training_text_versions':sum(not k.startswith('group:') for x in rows.values() for k in x),
             'full_index_size':len(ids),'max_abs_original_minus_historical':max(abs(v['rank4_minus_historical']) for v in calib.values()),
             'max_abs_duplicate_score_change':max(abs(v['rank4_repeat_minus_original']) for v in calib.values()),
             'max_abs_group_reconstruction_error':max(abs(v['dense_group_sum_minus_original']['overall']) for v in calib.values())}
    progress(R,3,3,'scored_all_raw_top_three');finish(R,{'metrics':metrics,'report':'REPORT.md','per_variant_and_task':'scores.json'})
    print(metrics,flush=True)
if __name__=='__main__':main()

