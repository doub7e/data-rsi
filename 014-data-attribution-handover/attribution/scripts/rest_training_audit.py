"""Exact rest-query audit of raw top 3. No corpus filtering and no execution of training code."""
import hashlib,json,os,sys
from common import ROOT,CONFIG,get,put,now,sha,state,progress,finish,run_path
N='top-readback-rest-training';D=run_path(N);S=run_path('top-readback-all-first2')
TOP=[8683,8981,12354];JOB='lorif-rest-train-h200-1204'
EDITS={
8683:('will return None instead of an empty dict.','will return an empty dict instead of None.','will return None rather than an empty dict.'),
8981:("because the model is trying to parse Python set literals like {'read', 'write'} as JSON.",
      "even though the model ignores Python set literals like {'read', 'write'} and checks the action JSON directly.",
      "because the parser treats Python sets like {'read', 'write'} as JSON."),
12354:('but the signature methods expect \x60(sig_base_str, client)\x60',
       'but the signature methods expect \x60(client, sig_base_str)\x60','but the signature methods require \x60(sig_base_str, client)\x60')}
def register():
    ranks=get(S/'rank-lists.json')['exact']['rest']['top'];assert [r['turn'] for r in ranks[:3]]==TOP
    if not (D/'run.json').exists():
        put(D/'run.json',{'schema_version':1,'id':N,'title':'LoRIF · 去掉 query 首两 token 后的真实前三训练文本','kind':'analysis','status':'planned','created_at':now(),
             'parameters':{'query':'exact, original 71 replies minus first two weighted token losses','source':S.name,'entire_unfiltered_top3':TOP,'selection_before_interventions':ranks[:3]},
             'sources':{k:f'runs/{N}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
             'artifacts':[{'label':'训练前后回执、原文与冻结对照','path':f'runs/{N}/cases.json'},
                          {'label':'分段及完整改写分数','path':f'runs/{N}/scores.json'},{'label':'逐条结果','path':f'runs/{N}/REPORT.md'}]})
        put(D/'frozen-edits.json',{str(k):dict(zip(('original_phrase','meaning_change','paraphrase'),v)) for k,v in EDITS.items()})
        state(N,'planned','all_three_selected_before_scoring')
    from supervise import jobs,call
    c=get(run_path('behavior-scale-equivalent-attribution')/'attempts/lorif-equivalent-h200-1203.json')['command']
    c[c.index('--name')+1]=JOB;c[-1]=str(ROOT/'scripts/run_rest_train.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    m=get(D/'run.json');m['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB};put(D/'run.json',m)
    if JOB not in jobs() and not (D/'complete.json').exists():
        put(D/'attempts'/f'{JOB}.json',{'at':now(),'command':c});print(call(c,90));state(N,'queued','submitted',job=JOB)

def cases():
    import pyarrow.parquet as pq
    by={}
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for line in f:
            t=json.loads(line)
            if t['index'] in TOP:by[t['row']]=t
            if len(by)==len(TOP):break
    records={};prefixes={};offset=0
    for ds in get(run_path('assets')/'result.json')['dataset_files']:
        fp=ROOT/ds['path'];assert sha(fp)==ds['sha256'];f=pq.ParquetFile(fp)
        for k in range(f.num_row_groups):
            count=f.metadata.row_group(k).num_rows
            wanted=[x for x in by if offset<=x<offset+count]
            if wanted:
                col=f.read_row_group(k,columns=['conversations']).column(0)
                for x in wanted:
                    ms=col[x-offset].as_py();t=by[x];i=t['message_index'];tid=t['index']
                    prev,raw,after=[m['content'] for m in ms[i-1:i+2]]
                    old,alt,para=EDITS[tid];assert raw.count(old)==1
                    variants={'original':raw,'repeat':raw,'meaning_change':raw.replace(old,alt,1),'paraphrase':raw.replace(old,para,1)}
                    cmd=json.loads(raw.partition('</think>')[2])['commands']
                    assert all(json.loads(text.partition('</think>')[2])['commands']==cmd for text in variants.values())
                    records[tid]={'turn':tid,'rank':TOP.index(tid)+1,'row':x,'message_index':i,'task':t['task'],'goal':ms[0]['content'].rsplit('Task Description:',1)[-1].strip()[:700],
                        'previous':prev,'following':after,'versions':variants,'commands_fixed':cmd,'original_sha256':hashlib.sha256(raw.encode()).hexdigest()}
                    prefixes[tid]=ms[:i+1]
            offset+=count
        if len(records)==3:break
    assert set(records)==set(TOP);put(D/'cases.json',{'sources':[records[t] for t in TOP],'selection':get(S/'rank-lists.json')['exact']['rest']['top'][:3]})
    return {t['index']:t for t in by.values()},prefixes,records

def fit():
    import numpy as np,torch
    from safetensors.torch import load_file,save_file
    from attribution_compat import require_cuda_profile
    import tbv2_attribution as old
    old.RUN,old.DEST=N,D;require_cuda_profile('turn-h200')
    sh,ids=old.index_snapshot();assert len(ids)==19968
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    prep=get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256']
    Fs=old.stage_factors(sh,layers,len(ids),prep)
    score=np.load(S/'scores.npz');assert score['turn_ids'].tolist()==ids
    parts=load_file(S/'query-parts.safetensors')['parts'];q=parts[2].cuda()
    assert score['query_ids'].tolist()==['full','first2','rest']
    lam={x['layer']:x['damping'] for x in get(run_path('behavior-scale-all-draws-attribution')/'curvature-summary.json')['stats']}
    cursor=0;W={};right={};historical=torch.zeros(3,device='cuda',dtype=torch.float64);ix=torch.tensor([ids.index(t) for t in TOP],device='cuda')
    state(N,'running','precondition_frozen_rest_query')
    for l in layers:
        name=l['name'];d=l['projected_input_dim']*l['projected_output_dim'];f=Fs.pop(name)
        G=f.to(dtype=torch.float32).dense().flatten(1).double()
        cm=G.T@G;cm.diagonal().add_(lam[name]);L=torch.linalg.cholesky(cm)
        w=torch.cholesky_solve(q[cursor:cursor+d].double()[:,None],L).T[0].contiguous()
        historical+=w@G[ix].T
        W[name]=w.float().cpu();right[name]=f.right[ix].float().contiguous().cpu()
        del G,cm,L
        cursor+=d
    hist=historical.cpu().tolist();assert np.allclose(hist,score['exact'][2,ix.cpu().numpy()],rtol=1e-6,atol=2e-6)
    save_file(W,str(D/'exact-rest-inverse.safetensors'));save_file(right,str(D/'frozen-right.safetensors'))
    put(D/'original-scores.json',dict(zip(map(str,TOP),hist)))
    return layers,W,right


def run():
    import torch
    from transformers import AutoTokenizer
    from llamafactory.hparams import DataArguments
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from attribution_compat import require_cuda_profile,require_attribution_compatibility
    from behavior_wrapper_gpu import encoded
    from top_readback_edit_gpu import token_groups,collect_group
    from collect import Rows,Collector,collect,model_and_attention
    torch.manual_seed(CONFIG['projection_seed']);torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    turns,prefixes,records=cases();layers,W,R=fit()
    torch.cuda.empty_cache()
    saved=Rows();model,attn=model_and_attention();assert attn=='flash_attention_2'
    col=Collector(model);ident=require_cuda_profile('turn-h200')
    ident.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],ident)
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    hist=get(D/'original-scores.json');result={}
    wh={l['name']:W[l['name']].cuda().reshape(l['projected_input_dim'],l['projected_output_dim']) for l in layers}
    for oi,tid in enumerate(TOP):
        state(N,'running','training_text_variants_and_disjoint_token_parts',turn=tid)
        case=records[tid];src=prefixes[tid];original,start=encoded(tok,tpl,src,case['versions']['original'])
        assert list(saved.windows(turns[tid]))==[(original,start)]
        expected=len(original)-start
        frozen={}
        for n in wh:
            V=R[n][oi].cuda()
            frozen[n]=(wh[n]@V)@V.T
        def score(need_compressed):
            vs=[torch.stack([(col.gradients[n]*wh[n]).sum(),(col.gradients[n]*frozen[n]).sum()]) for n in wh]
            dense,linear=torch.stack(vs).double().sum(0).tolist()
            out={'dense':dense,'fixed_basis':linear}
            if need_compressed:
                factors=col.factors(4)
                vals=[(wh[n]*(factors[n][0].float().cuda()@factors[n][1].float().cuda().T)).sum() for n in wh]
                out['new_rank4']=float(torch.stack(vals).double().sum())
            return out
        output={};parts={}
        for variant,text in case['versions'].items():
            ids,a=encoded(tok,tpl,src,text)
            assert a==start and ids[:a]==original[:start] and len(ids)<CONFIG['sequence_limit']
            count=len(ids)-a;loss,_=collect(model,col,[(ids,a)],count)
            scores=score(True)
            output[variant]={'tokens':count,'nll':loss,**scores,'fixed_original_denominator_rank4':scores['new_rank4']*count/expected}
            if variant=='original':
                groups=token_groups(tok,text,ids,start)
                groups={k:[j for j in vv if j>=start+2] for k,vv in groups.items()}
                groups={'first2':[start,start+1],**groups}
                union=sorted(j for group in groups.values() for j in group)
                assert union==list(range(a,len(ids)))
                for k,vv in groups.items():
                    if vv:
                        nll=collect_group(model,col,ids,vv,expected)
                        sv=score(False)
                    else:nll=0.;sv={'dense':0.,'fixed_basis':0.}
                    parts[k]={'tokens':len(vv),'nll_contribution':nll,**sv}
        total={k:sum(z[k] for z in parts.values()) for k in ('dense','fixed_basis')}
        result[str(tid)]={'historical':hist[str(tid)],'rank':oi+1,'variants':output,'parts':parts,'sums':total,
              'fixed_basis_total_minus_historical':total['fixed_basis']-hist[str(tid)],
              'dense_partition_minus_dense_original':total['dense']-output['original']['dense'],
              'rank4_replayed_minus_historical':output['original']['new_rank4']-hist[str(tid)],
              'rank4_repeat_minus_original':output['repeat']['new_rank4']-output['original']['new_rank4']}
        progress(N,oi+1,3,'scored_training_targets')
    for h in col.handles:h.remove()
    put(D/'scores.json',result)
    write_report(records,result)
    finish(N,{'metrics':{'unfiltered_original_winners':3,'full_pool':19968,'original_and_rewritten_inputs':12,
               'max_rank4_replay_error':max(abs(v['rank4_replayed_minus_historical']) for v in result.values()),
               'max_dense_additivity_residual':max(abs(v['dense_partition_minus_dense_original']) for v in result.values()),
               'max_fixed_basis_parts_vs_historical':max(abs(v['fixed_basis_total_minus_historical']) for v in result.values())},
               'report':'REPORT.md','scores':'scores.json'})

def write_report(records,result):
    descriptions={
       8683:'上一轮真实回执指出 action 缺少必填字段，同时给出对象外文字警告。模型在 thought 中将问题归到前置文字，随后把注意力转回源码，指出非 401 路径缺少空字典返回。命令补入 return {} 并读回相关代码。这一轮收到警告后实际执行。',
       8981:'上一轮回执点名 Python 集合。thought 正在解释该集合被误读，又把它逐字写在动作之前。显式分析另行讨论 scope 的赋值顺序，命令本想构造 token 验证属性；真实下一回执重复同一拒绝，命令未获准。',
       12354:'上一轮回执指出捕获了花括号中的格式化变量。thought 再次逐字写出该变量；显式分析讨论调用签名的两个参数次序，实际动作只读取源码行号。真实下一回执说明自动从混合内容提取 JSON，命令执行。它和第二名都重复了花括号内容，实际工具结局不同。'}
    names={'first2':'训练目标首两个 token','thought':'思考文字（除首两 token）','analysis':'显式 analysis 字段','plan':'显式 plan 字段','keystrokes':'命令字段内容','format':'标签、字段名、标点和结束符余项'}
    doc=['# 去掉 query 首两 token 后，三个原始最高分训练回合为什么得分','',
       '对 71 个 benchmark 回复去掉最初两个目标 token 的损失贡献，接着在全部 19,968 个训练 turn 上用精确阻尼曲率排序。以下取原始、未经筛选的前三名。原训练样本仍保有它自己全部的监督；只在解释分数时分配它的各段。改写使用同一训练历史，所有命令、执行时长及其他字段均保持原样。','']
    for tid in TOP:
        row=result[str(tid)];v=row['variants'];c=records[tid]
        doc+=[f"## 第 {row['rank']} 名，turn {tid}，原始行 {c['row']}、消息 {c['message_index']}",'',descriptions[tid],'',
          f"原始索引分数 {row['historical']:+.4f}，重新计算整条训练目标的 rank-4 分数 {v['original']['new_rank4']:+.4f}，重复计算 {v['repeat']['new_rank4']:+.4f}。",'',
          '| 训练目标的损失部分 | token 数 | 固定原训练因子右子空间后的分数 | 未压缩投影梯度分数 |','|---|---:|---:|---:|']
        for k,z in row['parts'].items():doc.append(f"| {names[k]} | {z['tokens']} | {z['fixed_basis']:+.4f} | {z['dense']:+.4f} |")
        doc+=['',f"分段和（固定子空间 / 未压缩）为 {row['sums']['fixed_basis']:+.4f} / {row['sums']['dense']:+.4f}。固定子空间总和与原存分数相差 {row['fixed_basis_total_minus_historical']:+.4f}；未压缩分段总和与同次整条梯度相差 {row['dense_partition_minus_dense_original']:+.4f}。",'',
              '| 只改一处文字 | 实际替换片段 | 重算 rank-4 分数 | 相对重算原文变化 | 固定原 token 数后的变化 |','|---|---|---:|---:|---:|']
        for ix,key,label in [(0,'original','原文'),(1,'meaning_change','改变判断'),(2,'paraphrase','近义对照')]:
            z=v[key]
            doc.append(f"| {label} | «{EDITS[tid][ix]}» | {z['new_rank4']:+.4f} | {z['new_rank4']-v['original']['new_rank4']:+.4f} | {z['fixed_original_denominator_rank4']-v['original']['new_rank4']:+.4f} |")
        doc.append('')
    doc+=['## 如何读这些数','',
      '分段分母为原整条训练回复的监督 token 数。固定原来的 rank-4 右因子 R 时，把每段梯度 Gₛ 映到 (GₛR)Rᵀ，可逐段相加。原索引保存的是低秩近似和 BF16 因子，完整复算也会有小的数值差，因此同时给出与存档分数的残差。按原生产方式为每个改写单独计算 rank-4 的列用于实际改写比较；分段列没有把各段单独做非线性压缩。','',
      '某段的损失贡献包括它预测这些 token 时依赖的历史。某句话的改写还会改变其后 token 的条件分布；改变判断与近义改写是两种局部干预，不能单凭一个分段的大数就说模型学会了该判断的全部含义。','',
      '[原文、相邻回执及所有文字改写](cases.json) · [每段、每个版本及校准结果](scores.json) · [产生原始全库排名的 query](../top-readback-all-first2/REPORT.md)']
    (D/'REPORT.md').write_text('\n'.join(doc)+'\n')
if __name__=='__main__':
    register() if sys.argv[1]=='register' else run()

