"""Rescore existing top-three training vectors using exact same-damping curvature."""
import numpy as np
from safetensors.numpy import load_file
from common import ROOT,get,put,run_path,sha
D=run_path('top-readback-edits');E=run_path('lorif-exact-heads')

def main():
    v=get(D/'training-vectors.json');spec=get(E/'preconditioned.json')
    assert spec['layer_names']==v['layers'];weights=load_file(str(E/'preconditioned.safetensors'))
    q=np.concatenate([weights[k] for k in v['layers']],axis=1).astype(np.float64); del weights
    rows={}
    for item in v['vectors']:
        data=load_file(str(D/'training-vectors'/item['file']))
        key=str(item['turn']);r={}
        for k,vec in data.items():
            comps=dict(zip(spec['names'],map(float,q@vec.astype('float64'))))
            for group in ('overall','queue'):
                comps[group]=comps[group+'_failure']-comps[group+'_recovery']
            r[k]=comps
        rows.setdefault(key,{})[item['mode']]=r
    put(D/'exact-readback.json',{'preconditioner_sha256':sha(E/'preconditioned.safetensors'),'rows':rows})
    old=get(D/'scores.json')['scores'];out=['# 精确曲率下重算相同训练改写','','表中固定旧索引的原前三名、同样的 rank-four 训练因子、query 和阻尼。精确计算改变曲率求逆；三个 turn 在新全库排名见精确配置的独立报告。下列为每个版本减同一配置下原样的分数变化。','','| turn | 改写 | 原配置分数差 | 精确配置分数差 | 精确配置下失败侧变化 | 精确配置下恢复侧变化 |','|---:|---|---:|---:|---:|---:|']
    for tid,new in rows.items():
        ref=new['original']['rank4'];ro=old[tid]['original']['rank4']
        for m in ['original_repeat','phrase_rephrase','think_removed','analysis_generic','commands_equivalent','command_target_switch','reason_grounded','reason_wrong_observation','reason_grounded_order']:
            x=new[m]['rank4'];o=old[tid][m]['rank4']
            out.append(f"| {tid} | {m} | {o['overall']-ro['overall']:+.4f} | {x['overall']-ref['overall']:+.4f} | {x['overall_failure']-ref['overall_failure']:+.4f} | {x['overall_recovery']-ref['overall_recovery']:+.4f} |")
    out+=['','[各个原始数值](exact-readback.json) · [原配置与分段](REPORT.md) · [精确曲率](../lorif-exact-heads/REPORT.md)']
    (D/'EXACT.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':main()

