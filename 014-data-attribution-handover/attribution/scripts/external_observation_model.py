"""Teacher-force the observed external responses after correct or matched alternative terminal evidence."""
import hashlib,json,sys
import numpy as np
from pathlib import Path
from collections import Counter
from common import ROOT,get,put,run_path,sha,state,progress,finish
from external_observation_pairs import R,D,PROMPT,digest
from sft_thought_segments import CLASSES
from sft_environment_model import BASE,AFTER,encode_sample,copied_indices,fingerprint
from sft_equal_context import equalize

def donor_body(rec,donor):
    if rec['trial']==donor['trial']:return donor['body']
    # Only the prompt hostname is transport-specific; preserve path, prompt and genuine terminal payload.
    # Do not replace beyond the shell prompt group.
    def sub(m):
        s=m.group(0);return rec['hostname']+s[len(m['who']):]
    return PROMPT.sub(sub,donor['body'])

def encode_row(tok,tpl,prefix,target,k,bodies):
    ids,start,labels=encode_sample(tok,tpl,prefix,target)
    return {'key':k,'ids':ids,'start':start,'labels':labels,'copied':copied_indices(tok,ids[start:],bodies),'hash':fingerprint(ids)}

def make_items(tok,tpl,g):
    out=[];gname=g['task'];records=g['pair']
    for i in [0,1]:
        r,other=records[i],records[1-i]
        assert digest(r['prefix'])==r['request_messages_sha256'] and sha(ROOT.parent/'010-ota-full70-r4'/r['file'])==r['source_sha256']
        assert r['initial']==other['initial'] and r['ending']==other['ending'] and r['header']==other['header']
        alt=donor_body(r,other);o=[r['body'],alt];source=r['prefix']
        swapped=source[:-1]+[{**source[-1],'content':r['header']+alt}]
        assert source[-1]['content']==r['header']+r['body']
        for style in ['actual_message','own_command','other_command']:
            if style=='actual_message':target=r['target']
            else:
                cmd=(r if style=='own_command' else other)['next_command']
                target='<think></think>\n'+json.dumps({'analysis':'','plan':'','commands':cmd},ensure_ascii=False,separators=(',',':'))
            actual=encode_row(tok,tpl,source,target,(g['pool'],gname,i,'actual'),o)
            swap=encode_row(tok,tpl,swapped,target,(g['pool'],gname,i,'obs'),o)
            if actual['ids'][actual['start']:]!=swap['ids'][swap['start']:]:raise ValueError('different_target_ids')
            extra=equalize(actual,swap,'obs')
            if len(extra)!=2:raise ValueError('cannot_form_equal_length_real_observation')
            for row in [actual,swap,*extra]:
                row['key']=[*row['key'][:3],style,row['key'][3]]
                row['input_hash']=row['hash']
                out.append(row)
    return out

def run():
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from attribution_compat import require_cuda_profile
    from sft_environment_model import scores
    assert get(D/'screen.json')['eligible_for_gpu']
    identity=require_cuda_profile('turn-h200');tok=AutoTokenizer.from_pretrained(AFTER,local_files_only=True);base=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    assert base.get_vocab()==tok.get_vocab()
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    sets=get(D/'pairs.json');inputs=[];skips=[];proof=[]
    for pool,items in sets.items():
        for g in items:
            try:rr=make_items(tok,tpl,g)
            except ValueError as e:skips.append({'pool':pool,'task':g['task'],'reason':str(e)});continue
            inputs.extend(rr)
            for row in rr:
                proof.append({'key':row['key'],'input_sha256':row['hash'],'target_tokens':len(row['labels']),
                 'command_tokens':int((row['labels']==4).sum()),'prefix_tokens':row['start']})
    assert inputs
    put(D/'input-proof.json',{'pairs_sha256':sha(D/'pairs.json'),'rows':proof,'skips':skips,'profile':identity,
        'base_revision':BASE.name,'coldstart_revision':AFTER.name,'vocab_sha':digest(sorted(tok.get_vocab().items())),
        'equal_length_method':'Keep identical outer token boundaries. In differing interval retain equal first/last slices (max 256 tokens). Source and alternative target IDs unchanged.'})
    sig=digest(sha(D/'pairs.json'),[(p['key'],p['input_sha256']) for p in proof])
    for ci,(tag,path) in enumerate([('before',BASE),('after',AFTER)]):
        state(R,'running','same_ids_'+tag)
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
             device_map={'':'cuda:0'},attn_implementation='flash_attention_2');model.eval();model.config.use_cache=False
        f=D/f'{tag}.jsonl';seen={}
        if f.is_file():
            for line in f.read_text().splitlines():
                try:x=json.loads(line)
                except ValueError:continue
                assert x['signature']==sig
                seen[tuple(x['key'])]=x
            with f.open('w') as handle:
                for row in seen.values():handle.write(json.dumps(row)+'\n')
        with f.open('a') as dest:
            for i,row in enumerate(inputs):
                key=tuple(row['key'])
                if key not in seen:
                    ls=scores(model,row)
                    dest.write(json.dumps({'signature':sig,'key':key,'input_sha256':row['hash'],'loss':ls})+'\n')
                if (i+1)%12==0 or i+1==len(inputs):
                    dest.flush();progress(R,ci*len(inputs)+i+1,2*len(inputs),'teacher_forced_'+tag)
        del model;torch.cuda.empty_cache()
    analyze()

def analyze():
    tables={}
    for tag in ['before','after']:
        tables[tag]={tuple(x['key']):x for x in map(json.loads,(D/(tag+'.jsonl')).open())}
    before,after=tables.values();assert before.keys()==after.keys()
    for key in before:assert before[key]['input_sha256']==after[key]['input_sha256']
    pairs=sorted({(k[0],k[1]) for k in before})
    def loss(tag,pair,i,sty,view,group):
        x=tables[tag][(*pair,i,sty,view)]['loss'][group]
        return x['loss_sum']/x['n'] if x['n'] else None
    result={};agg={}
    for pool,task in pairs:
        per={};pair=(pool,task)
        for tag in tables:
            rr={}
            for name_actual,name_swap,form in [('actual','obs','raw'),('equal_actual_obs','equal_swap_obs','equal')]:
                for group in ['thought','analysis','plan','command','thought_after_first_two','command_not_copied','thought_not_copied']:
                    delta=[]
                    for i in [0,1]:
                        a=loss(tag,pair,i,'actual_message',name_actual,group);b=loss(tag,pair,i,'actual_message',name_swap,group)
                        if a is not None and b is not None:delta.append(b-a)
                    if len(delta)==2:rr[f'{form}_{group}']=float(np.mean(delta))
                relative=[];own=[]
                for i in [0,1]:
                    a,b=loss(tag,pair,i,'own_command',name_actual,'command'),loss(tag,pair,i,'own_command',name_swap,'command')
                    c,d=loss(tag,pair,i,'other_command',name_actual,'command'),loss(tag,pair,i,'other_command',name_swap,'command')
                    assert all(x is not None for x in (a,b,c,d))
                    own.append(b-a);relative.append(((c-a)-(d-b))/2)
                rr[form+'_command_only_absolute']=float(np.mean(own))
                rr[form+'_command_only_relative_preference']=float(np.mean(relative))
            per[tag]=rr
        result.setdefault(pool,{})[task]=per
    rng=np.random.default_rng(120501)
    for pool,ts in result.items():
        agg[pool]={}
        for metric in sorted(set.union(*[set(rr['before']) for rr in ts.values()])):
            vals=[(rr['before'][metric],rr['after'][metric]) for rr in ts.values() if metric in rr['before'] and metric in rr['after']]
            if not vals:continue
            z=np.array(vals);dif=z[:,1]-z[:,0];bs=np.mean(dif[rng.integers(len(z),size=(2000,len(z)))],axis=1)
            agg[pool][metric]={'tasks':len(z),'base':float(z[:,0].mean()),'sft':float(z[:,1].mean()),'sft_minus_base':float(dif.mean()),
                'tasks_positive_after':int(sum(z[:,1]>0)),'tasks_positive_change':int(sum(dif>0)),
                'delta_task_bootstrap_95':[float(np.quantile(bs,.025)),float(np.quantile(bs,.975))]}
    put(D/'task-scores.json',{'task_equal':result,'aggregate':agg,'scores':'mean token NLL(mismatched observation) minus mean token NLL(actual); positive favors actual. Relative preference also subtracts change in paired alternative action.'})
    sc=get(D/'screen.json');check=get(D/'input-proof.json');dp=sc['sft_instruction_overlap']
    lines=['# 另一 checkpoint 在 TB-dev 上的自然环境观察交换','',
       '020 前后的被比较模型均使用相同输入 ID。这里的真实目标来自 010 的另一个 epoch-1 SFT 模型。观察和下一步动作在原始 API 与执行轨迹逐项交叉核实，前置完整命令、时长、工作目录和反馈头一致。每题在每种面板只贡献一个配对，两种面板不合并计数。'.replace('020 前后','ColdStart SFT 前后'),'',
       f"70 道题、280 次历史试次里，事前良性任务清单覆盖 {sc['metrics']['allowed_benign_tasks']} 道；实际有同试次配对 {sc['metrics']['within_task_pairs']} 道、跨独立试次配对 {sc['metrics']['cross_task_pairs']} 道。分词后另外排除 {len(check['skips'])} 个不能保持目标或等长条件的配对。",'',
       '| 面板 | 比较位置 | 任务数 | base | SFT | SFT−base | 任务bootstrap 95% | 改善题数 |','|---|---|---:|---:|---:|---:|---|---:|']
    for pool,by in agg.items():
        for k in ['raw_thought','equal_thought','equal_thought_not_copied','raw_command','equal_command','equal_command_not_copied','equal_command_only_absolute','equal_command_only_relative_preference']:
            if k not in by:continue
            v=by[k];a,b=v['delta_task_bootstrap_95'];lines.append(f"| {pool} | {k} | {v['tasks']} | {v['base']:+.4f} | {v['sft']:+.4f} | {v['sft_minus_base']:+.4f} | [{a:+.4f}, {b:+.4f}] | {v['tasks_positive_change']} |")
    lines+=['','数值表示真实观察相对同一命令的另一份真实观察带来的每 token 对数似然优势。命令正文保留真实 thought 时包含动作自己早先给出的理由；command_only 两项清空当前理由并统一序列化，可分别观察本动作及它相对另一真实动作的偏好。先前历史仍可能提示行动。跨试次交换规范化终端主机提示，不能消除未观测环境差异。','',
       f'在本次良性题面与 9,437 条发布 SFT 用户任务文本的规范化比较中，精确重合有 {sum(v["exact"] for v in dp.values())} 道，最高 5-gram Jaccard {max(v["max_jaccard"] for v in dp.values()):.4f}。该检测不能排除语义近似、预训练暴露或其它生成 checkpoint 的训练重合。','',
       '[筛选分母和题面近似重合](screen.json) · [逐题分数和全部比较](task-scores.json) · [实际输入哈希](input-proof.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    metrics={**sc['metrics'],'final_within_tasks':len(result.get('within',{})),'final_cross_tasks':len(result.get('cross',{})),'encoded_contexts':len(before)}
    for p,by in agg.items():
        for k in ['equal_thought','equal_command','equal_command_only_relative_preference']:
            if k in by:metrics[p+'_'+k+'_sft_minus_base']=by[k]['sft_minus_base']
    finish(R,{'metrics':metrics,'report':'REPORT.md','details':'task-scores.json','selection':'predeclared external source battery'})
if __name__=='__main__':
    analyze() if sys.argv[1]=='analyze' else run()

