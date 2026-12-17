"""Complete three-factor whitespace test while retaining the exact supervised denominator by token group."""
import itertools
import os
from pathlib import Path
import sys
from top_readback_whitespace_plan import R,D,JOB,SRC,SIDES,TOP
from common import CONFIG,ROOT,get,put,run_path,sha,state,progress,finish,now

def compute():
    import torch
    import torch.nn.functional as F
    import behavior_scale_h200 as core
    from collect import Collector,model_and_attention
    from attribution_compat import require_cuda_profile,require_attribution_compatibility
    from safetensors.torch import save_file
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    core.D=D;core.RUN=R;core.SCOPES=('full',)
    identity=require_cuda_profile('turn-h200')
    rows=core.tokenise(get(D/'query-plan.json'))
    ref=next(q for q in get(SRC/'query-tokens.json')['queries'] if q['id']=='fix_async_worker_queue--s02--c005-s06')
    assert all(rows[0][k]==ref[k] for k in ['ids','target_start','target_end','prefix_tokens_removed'])
    source_b=next(q for q in get(run_path('top-readback-query-boundary')/'query-tokens.json')['queries'] if q['id']=='s06_factorial_open')
    assert all(rows[-1][k]==source_b[k] for k in ['ids','target_start','target_end','prefix_tokens_removed'])
    state(R,'running','h200_shared_forward_and_separate_token_gradients')
    model,attention=model_and_attention();assert attention=='flash_attention_2'
    collector=Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    names=[l['name'] for l in layers]
    checkpoint=D/'elementary';checkpoint.mkdir(exist_ok=True)
    proof=sha(D/'query-tokens.json')
    for j,row in enumerate(rows):
        filename=checkpoint/(row['id']+'.safetensors');mark=filename.with_suffix('.json')
        if mark.exists():
            meta=get(mark);assert sha(filename)==meta['sha256'] and meta['token_hash']==proof
        else:
            start,end=row['target_start'],row['target_end'];n=end-start
            ids=torch.tensor(row['ids'][:end],device='cuda',dtype=torch.long)[None]
            hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
            # All losses use the identical full forward causal state, target tokens and divisor.
            logits=model.lm_head(hidden[start-1:end-1]).float()
            ce=F.cross_entropy(logits,ids[0,start:end],reduction='none')
            masks={'full':(0,n),'first1':(0,1),'second_token':(1,2),'first2':(0,2),'tail':(2,n)}
            outputs={};losses={}
            for key,(a,b) in masks.items():
                collector.gradients.clear();model.zero_grad(set_to_none=True)
                loss=ce[a:b].sum()/n
                loss.backward(retain_graph=key!='tail')
                assert set(collector.gradients)==set(names)
                vec=torch.cat([collector.gradients[k].reshape(-1) for k in names]).cpu()
                assert vec.isfinite().all()
                outputs[key]=vec.contiguous()
                losses[key]=float(loss.detach())
            tmp=filename.with_suffix('.partial');save_file(outputs,str(tmp));os.replace(tmp,filename)
            put(mark,{'sha256':sha(filename),'token_hash':proof,'denominator_for_all_masks':n,'losses':losses,'target_tokens':n,'first_four':row['ids'][start:start+4]})
            del ids,hidden,ce,logits,outputs,vec,loss
        progress(R,j+1,len(rows),'scored_token_groups');print(row['id'],flush=True)
    for h in collector.handles:h.remove()
    put(D/'query-runtime.json',{'identity':identity,'attention':attention,'single_forward_for_five_masks':True,
                                 'token_file_sha256':proof,'all_losses_divided_by_current_target_length':True})
    calculate()

def calculate():
    import numpy as np
    from safetensors.numpy import load_file
    def weighted(rows):
        meta=get(SIDES/'preconditioned-train.json');inv=SIDES/'preconditioned-train.safetensors'
        assert meta['turn_ids']==TOP and sha(inv)==meta['sha256']
        ims=load_file(str(inv));P=np.concatenate([ims[k] for k in meta['layer_names']],axis=1).astype(np.float64)
        scores={}
        for q in rows:
            key=q['id'];f=D/'elementary'/(key+'.safetensors');m=get(f.with_suffix('.json'));assert sha(f)==m['sha256']
            gs=load_file(str(f));scores[key]={'tokens':m['target_tokens'],'first_token_ids':m['first_four'],
                         'groups':{g:(P@v.astype(np.float64)).tolist() for g,v in gs.items()}}
        return scores
    rows=get(D/'query-tokens.json')['queries'];scores=weighted(rows)
    grp=tuple(scores['000']['groups']);v=lambda key,g:np.array(scores[key]['groups'][g])
    residual={k:{'full_minus_first2_tail':(v(k,'full')-v(k,'first2')-v(k,'tail')).tolist(),
                 'first2_minus_first_and_second':(v(k,'first2')-v(k,'first1')-v(k,'second_token')).tolist()} for k in scores}
    deltas={k:{g:(v(k,g)-v('000',g)).tolist() for g in grp} for k in scores}
    toggles={}
    for i,label in enumerate(['remove_leading_lf2','insert_lf_after_open','insert_lf5_before_json']):
        pairs=[(k,k[:i]+'1'+k[i+1:]) for k in scores if k[i]=='0']
        toggles[label]={'pairs':{lo+'->'+hi:{g:(v(hi,g)-v(lo,g)).tolist() for g in grp} for lo,hi in pairs},
                      'mean':{g:np.mean(np.stack([v(hi,g)-v(lo,g) for lo,hi in pairs]),axis=0).tolist() for g in grp}}
    prior=get(run_path('top-readback-query-boundary')/'score-changes.json')['single_reply_scores']
    cal={k:(v(k,'full')-prior[prev]).tolist() for k,prev in [('000','s06_original'),('111','s06_factorial_open')]}
    s09={k:np.array(x) for k,x in get(run_path('top-readback-query-boundary')/'score-changes.json')['single_reply_scores'].items() if k=='s09_original'}
    hist=get(SIDES/'sides.json')['historical']
    allq={k:{str(i):hist[str(i)]-deltas[k]['full'][j]/60 for j,i in enumerate(TOP)} for k in scores}
    put(D/'scores.json',{'turn_ids':TOP,'factor_bit_order':list(toggles),'cells':scores,'deltas_from_000':deltas,
       'single_factor_toggles':toggles,'within_cell_numerical_additivity_residuals':residual,
       'full_score_residuals_vs_previous_independent_runs':cal,'counterfactual_four_task_query_scores':allq,
       'weight_of_one_recovery':-1/60,'notes':'Each backpropagation uses its selected token losses SUM divided by the original full target length. BF16 rounding and attention backward introduce small measured residuals. Same turn for all eight cells.'})
    fmt=lambda x:' / '.join(f'{n:+.3f}' for n in x)
    lines=['# 哪一处换行、哪一段损失让原始前三名的分数发生变化','',
    '三个数依次对应全库原始前三个训练 turn 5776、1443、1681。所有格子都保留 s06 的原 reasoning、原末尾 JSON、原输入历史和未闭合状态。编号从左到右分别表示删除思考标签前的两个换行、在开放标签后加一个换行、在动作 JSON 前加五个换行。0 沿用原样，1 实施该操作。全回复的梯度、首 1、第二个、首 2、其余目标 token 的梯度分别从同一次前向取出，所有分母都为该格完整监督 token 数。','',
    '|格子|监督 token 数|前两个 token ID|完整回复分数|首 2 的加权贡献|余下 token 的加权贡献|','|---|---:|---|---|---|---|']
    for k,a in scores.items():lines.append(f"|{k}|{a['tokens']}|{a['first_token_ids'][:2]}|{fmt(v(k,'full'))}|{fmt(v(k,'first2'))}|{fmt(v(k,'tail'))}|")
    lines+=['','|单因素平均变化（在另两因素四种取值中取平均）|完整回复|首 1|第二个|首 2|余下|','|---|---|---|---|---|---|']
    for name,b in toggles.items():
        ds=b['mean'];lines.append('|'+name+'|'+'|'.join(fmt(ds[g]) for g in ('full','first1','second_token','first2','tail'))+'|')
    maxres=max(abs(a) for v0 in residual.values() for v1 in v0.values() for a in v1)
    lines+=['','端点从 000 到 111 的完整分差为 '+fmt(deltas['111']['full'])+'，首两个目标 token 贡献变化为 '+fmt(deltas['111']['first2'])+'，余下 token 的变化为 '+fmt(deltas['111']['tail'])+'。把这一份自然恢复按原权重替换，四题 query 的分数变化为 '+fmt(-np.array(deltas['111']['full'])/60)+'。','',
            '单格中各部分加和与直接反传的最大绝对残差为 '+f'{maxres:.4g}'+'；两端点与上个 H200 独立重算的最大差为 '+f'{max(abs(x) for v in cal.values() for x in v):.4g}'+'。固定的是一份自然回复，个别数值纹理并不等于通用的 parser 或训练效果。','',
            '[所有八格、十二个单独翻转、原实际分数和数值校验](scores.json) · [被冻结的排版规则](variants.json) · [上一实验的相同 JSON 对照](../top-readback-query-boundary/REPORT.md)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(R,{'metrics':{'training_turns':3,'variants':8,'target_partitions':5,'largest_additivity_residual':maxres,
                          'largest_endpoint_replay_error':max(abs(x) for v in cal.values() for x in v)},'score_artifact':'scores.json','report':'REPORT.md'})
if __name__=='__main__':compute()

