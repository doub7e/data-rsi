"""Sweep training-side stored rank on the same raw source turns and frozen LoRIF inverse."""
import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_training_regions import DIRECTIONS, RAW, SELECTED, SOURCE, SWAP, COMMON_THOUGHT_DENOMINATOR

RUN = 'think-repeat-training-rank-sweep'
DEST = run_path(RUN)
PREVIOUS = run_path('think-repeat-top-training-regions')
JOB = 'lorif-think-rank-sweep-1205'
RANKS = (4,8,16,32)


def register():
    if (DEST/'run.json').exists():
        return
    assert (PREVIOUS/'complete.json').is_file()
    src = PREVIOUS/'frozen-training-cases.json'
    put(DEST/'protocol.json',{'cases_sha256':sha(src),'control_scores_sha256':sha(SOURCE/'scores.npz'),
                             'source_turns':SELECTED,'ranks':RANKS,'bank':'Original 19,968 turn rank-4 empirical curvature fixed',
                             'projection':'Same H200 per-module projections. Dense means without training gradient factorization inside the fixed projection space.',
                             'held_out_swap':'Same two raw prefixes and exactly exchanged natural thought tokens, common token denominator 32.'})
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 固定索引曲率下真实训练样本的秩扫描',
        'kind':'analysis','status':'planned','created_at':now(),
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'parent_run':PREVIOUS.name,'training_turns':SELECTED,'ranks':RANKS,
                      'curvature':'Exact inverse of the original rank-4 bank, fixed across all variants'},
        'sources':{k:f'runs/{RUN}/{f}.json' for k,f in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':l,'path':f'runs/{RUN}/{f}'} for f,l in [
            ('protocol.json','固定原文、秩和数值口径'),
            ('measurements.json','所有分数、重构误差、范数及开闭标签损失'),
            ('REPORT.md','秩效应与同文互换'),
        ]]})
    (DEST/'attempts').mkdir(exist_ok=True)
    state(RUN,'planned','seven_existing_source_turns_frozen')


def submit():
    from supervise import call,jobs

    assert (DEST/'run.json').exists()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    cmd=get(PREVIOUS/'attempts/lorif-think-training-regions-1205.json')['command']
    cmd[cmd.index('--name')+1]=JOB
    cmd[-3:]=[RUN,'repeat_think_rank_sweep.py','compute']
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from attribution_compat import require_attribution_compatibility, require_cuda_profile
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from repeat_think_training_fit import fit
    from behavior_wrapper_gpu import encoded
    from collect import Collector,Rows,collect,model_and_attention
    from top_readback_edit_gpu import collect_group,sources

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    gpu=require_cuda_profile('turn-h200')
    proto=get(DEST/'protocol.json')
    assert sha(PREVIOUS/'frozen-training-cases.json')==proto['cases_sha256']
    assert sha(SOURCE/'scores.npz')==proto['control_scores_sha256']
    w,_,expected=fit(RUN,DEST,SOURCE,RAW,DIRECTIONS,SELECTED)
    torch.cuda.empty_cache()
    model,attention=model_and_attention()
    assert attention=='flash_attention_2'
    col=Collector(model)
    gpu.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],gpu)
    template_tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    template=get_template_and_fix_tokenizer(template_tok,DataArguments(template='qwen3_nothink'))
    ledger=Rows()
    turns={r['index']:r for r in ledger.turns if r['index'] in SELECTED}
    prefixes=sources(turns)
    records=get(PREVIOUS/'frozen-training-cases.json')['cases']
    rows=[]
    state(RUN,'running','rank_sweep_same_projected_source')

    def measure():
        dense=col.gradients
        n0=float(torch.stack([g.square().sum() for g in dense.values()]).double().sum())
        out={}
        for r in (*RANKS,'dense'):
            if r=='dense':
                reduced=dense
            else:
                reduced={k:a.float().cuda()@b.float().cuda().T for k,(a,b) in col.factors(r).items()}
            score=torch.stack([(w[k]*g).sum((-2,-1)) for k,g in reduced.items()]).double().sum(0)
            nr=float(torch.stack([g.square().sum() for g in reduced.values()]).double().sum())
            residual=float(torch.stack([(g-dense[k]).square().sum() for k,g in reduced.items()]).double().sum())
            out[str(r)]={'scores':dict(zip(DIRECTIONS,score.tolist())),
                         'norm':nr**.5,'dense_projected_norm':n0**.5,
                         'relative_projected_residual':(residual/max(n0,1e-30))**.5}
        return out

    @torch.no_grad()
    def marker_loss(ids,start):
        yy=torch.tensor(ids,device='cuda')[None]
        target=ids[start:]
        indexes=torch.tensor([start+target.index(t) for t in (151667,151668)],device='cuda')
        h=model.model(input_ids=yy,use_cache=False).last_hidden_state[0]
        logits=model.lm_head(h[indexes-1]).float()
        return dict(zip(('open','close'),F.cross_entropy(logits,yy[0,indexes],reduction='none').tolist()))

    for i,case in enumerate(records):
        t=case['turn']
        ctx=prefixes[t]
        orig,start=encoded(template_tok,template,ctx,case['target'])
        assert list(ledger.windows(turns[t]))==[(orig,start)]
        loss,_=collect(model,col,[(orig,start)],len(orig)-start)
        entry={'turn':t,'archived_full':dict(zip(DIRECTIONS,expected[i])),
               'full_loss':loss,'target_tokens':len(orig)-start,'marker_ce':marker_loss(orig,start),'full_rank_sweep':measure()}
        if t in SWAP:
            swaps=[]
            for k,u in [('original',t),('paired_other_thought',SWAP[t])]:
                ids,start2=encoded(template_tok,template,ctx,case['variants'][k])
                assert start2==start and orig[:start]==ids[:start]
                target=ids[start:]
                a,b=target.index(151667),target.index(151668)
                sub=list(range(start+a+1,start+b))
                thought=collect_group(model,col,ids,sub,COMMON_THOUGHT_DENOMINATOR)
                swaps.append({'text_source_turn':u,'common_denominator':COMMON_THOUGHT_DENOMINATOR,'nll':thought,
                              'thought_target_ids':[ids[j] for j in sub],'rank_sweep':measure()})
            entry['thought_swap']=swaps
        rows.append(entry)
        put(DEST/'measurements.json',{'rows':rows,'identity':gpu})
        progress(RUN,i+1,len(records),'same_source_training_rank_sweep')
    for handle in col.handles:
        handle.remove()
    report(rows)


def report(rows):
    b='B:fresh'
    ranks=(*RANKS,'dense')
    intro=['# 固定原投影和全库曲率的训练样本 rank 扫描','',
           '对同一个实际训练回合重新求一次投影梯度，分别用同一个 LoRIF 实现保留 4、8、16、32 个分量，然后和投影空间内未分解的梯度比较。全库 19,968 条的曲率保持原 rank-4 版本。','',
           '| turn | r4 | r8 | r16 | r32 | 投影完整梯度 | 开标签 CE | 闭标签 CE | 完整投影范数 |',
           '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        vals=' | '.join(f"{row['full_rank_sweep'][str(r)]['scores'][b]:+.6f}" for r in ranks)
        intro.append(f"| {row['turn']} | {vals} | {row['marker_ce']['open']:.6g} | {row['marker_ce']['close']:.6g} | {row['full_rank_sweep']['dense']['norm']:.5f} |")
    intro.extend(['','## 同一思考目标在两个不同原前缀','',
                  '只对思考正文计损失，每个组分母都是 32。表中的分解独立应用于每一条思考正文梯度。','',
                  '| 原前缀 turn | 文字来自 turn | r4 | r8 | r16 | r32 | 投影完整梯度 |',
                  '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |'])
    for row in rows:
        for case in row.get('thought_swap',[]):
            values=' | '.join(f"{case['rank_sweep'][str(r)]['scores'][b]:+.6f}" for r in ranks)
            intro.append(f"| {row['turn']} | {case['text_source_turn']} | {values} |")
    intro.extend(['','[逐样本全部 query 得分、投影范数和重构误差](measurements.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(intro)+'\n')
    pair={x['turn']:x['thought_swap'] for x in rows if 'thought_swap' in x}
    identical=all(pair[t][0]['thought_target_ids']==pair[u][1]['thought_target_ids'] for t,u in SWAP.items())
    error=max(abs(row['archived_full'][d]-row['full_rank_sweep']['4']['scores'][d]) for row in rows for d in DIRECTIONS)
    finish(RUN,{'metrics':{'original_turns':len(rows),'source_ranks':len(ranks),'identical_swapped_target_token_arrays':int(identical),
                           'max_r4_replay_abs_error':error},'report':'REPORT.md'})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
