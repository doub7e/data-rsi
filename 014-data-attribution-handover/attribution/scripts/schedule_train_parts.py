"""Explain the raw local-query winners by splitting their unchanged train targets."""
import argparse

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'schedule-same-prefix-local-training-parts'
SOURCE = run_path('schedule-same-prefix-action-h200')
DEST = run_path(RUN)
JOB = 'lorif-schedule-train-parts-1205'
ANCHORS = {9320: "return 'oob'", 6981: 'k.lower()', 16478: 'lines[i-1]'}
SIDES = ('mean','present','absent','split_a','split_b')


def register():
    if (DEST/'run.json').is_file():
        return
    src=SOURCE/'retrieval.json'
    chosen=get(src)['rankings']['date_end_expression']['positive'][:3]
    assert [r['source_id'] for r in chosen]==list(ANCHORS)
    put(DEST/'design.json',{'source_sha256':sha(src),'top':chosen,'markers':ANCHORS,
                           'partition':'Score original token subsets using same full train-target denominator. No rewriting or retraining.'})
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · 日期结束表达式归因的全库原始前三分解',
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':l,'path':f'runs/{RUN}/{f}'} for l,f in [
          ('原始排名及对照标记','design.json'),('训练各部分的真实得分','partition.json'),('实例解释','REPORT.md')]]})
    state(RUN,'planned','raw_unfiltered_top3_frozen')


def submit():
    from supervise import call,jobs

    assert (DEST/'run.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    prior=get(SOURCE/'run.json')['job']['name']
    cmd=get(SOURCE/'attempts'/f'{prior}.json')['command'].copy()
    cmd[cmd.index('--name')+1]=JOB
    cmd[-1]=str(ROOT/'scripts/run_schedule_train_parts.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90),flush=True)
    if get(DEST/'state.json')['state']=='planned':
        state(RUN,'queued','submitted',job=JOB)


def projector(torch,np):
    from safetensors.torch import load_file
    from attribution_compat import require_attribution_compatibility
    import tbv2_attribution as base

    ctx=get(SOURCE/'query-plan.json')
    calib=get(run_path('pilot')/'result.json')['projection']
    layers=calib['layers']
    sizes=[x['projected_input_dim']*x['projected_output_dim'] for x in layers]
    rank_identity=get(SOURCE/'result.json')['profile']
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],rank_identity)
    qs=torch.zeros((len(SIDES),sum(sizes)),device='cuda',dtype=torch.float64)
    for i,r in enumerate(ctx['query_samples'],1):
        f=SOURCE/'elementary'/f'{i:03d}.safetensors'
        proof=get(f.with_suffix('.json'))
        assert proof['id']==r['id'] and proof['sha256']==sha(f) and proof['plan_sha256']==sha(SOURCE/'query-plan.json')
        v=load_file(f)['gradient'].cuda()
        for j,name in enumerate(SIDES):
            if w:=ctx['contrasts'][name].get(r['id'],0):
                qs[j].add_(v,alpha=w)
    snap=get(SOURCE/'index-snapshot.json')
    shards=snap['shards']
    ids=[i for shard in shards for i in range(shard['start'],shard['end'])]
    assert len(ids)==19968
    ix=torch.tensor([ids.index(k) for k in ANCHORS],device='cuda')
    base.RUN,base.DEST=RUN,DEST
    factors=base.stage_factors(shards,layers,len(ids),calib['turns_ledger_sha256'])
    damp={v['layer']:v['damping'] for v in get(SOURCE/'curvature-summary.json')['stats']}
    inverse,rights={},{}
    total=torch.zeros((len(SIDES),len(ANCHORS)),dtype=torch.float64,device='cuda')
    start=0
    for r,n in zip(layers,sizes):
        name=r['name']
        f=factors.pop(name)
        g=f.to(dtype=torch.float32).dense().flatten(1).double()
        c=g.T@g
        c.diagonal().add_(damp[name])
        ch=torch.linalg.cholesky(c)
        w=torch.cholesky_solve(qs[:,start:start+n].T.contiguous(),ch).T
        total+=w@g[ix].T
        inverse[name]=w.float().reshape(len(SIDES), r['projected_input_dim'],r['projected_output_dim'])
        rights[name]=f.right[ix].float()
        start+=n
        del f,g,c,ch,w
    with np.load(SOURCE/'scores.npz',allow_pickle=False) as official:
        js=[official['query'].tolist().index(k) for k in SIDES]
        expected=official['exact'][0,js][:,ix.cpu().tolist()]
        assert np.allclose(total.cpu().numpy(),expected,rtol=2.e-5,atol=2.e-6)
    return inverse,rights,total.T.tolist()


def compute():
    import numpy as np
    import torch
    import re
    from transformers import AutoTokenizer
    from collect import Collector, Rows, model_and_attention
    from top_readback_edit_gpu import collect_group, sources, token_groups
    from attribution_compat import require_attribution_compatibility,require_cuda_profile

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    runtime=require_cuda_profile('turn-h200')
    top=get(DEST/'design.json')
    assert top['source_sha256']==sha(SOURCE/'retrieval.json')
    state(RUN,'running','replaying_full_local_query_operator')
    inverse,rights,archived=projector(torch,np)
    model,attention=model_and_attention()
    assert attention=='flash_attention_2'
    col=Collector(model)
    runtime.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],runtime)
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    bank=Rows()
    turns={t['index']:t for t in bank.turns if t['index'] in ANCHORS}
    prefixes=sources(turns)
    results=[]
    for j,(turn,anchor) in enumerate(ANCHORS.items()):
        [(ids,start)]=list(bank.windows(turns[turn]))
        raw=prefixes[turn][-1]['content']
        groups=token_groups(tok,raw,ids,start)
        decoded=tok.decode(ids[start:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        rec=tok(decoded,add_special_tokens=False,return_offsets_mapping=True)
        assert list(rec.input_ids)==ids[start:]
        locations=[m.span() for m in re.finditer(re.escape(anchor),decoded)]
        marked=[i for i in groups['keystrokes'] if any(a<rec.offset_mapping[i-start][1] and b>rec.offset_mapping[i-start][0] for a,b in locations)]
        assert marked
        groups['keystrokes']=[i for i in groups['keystrokes'] if i not in set(marked)]
        groups['selected_command_marker']=marked
        assert sorted(i for span in groups.values() for i in span)==list(range(start,len(ids)))
        fixed={name:(w@rights[name][j])@rights[name][j].T for name,w in inverse.items()}
        def dot(weights):
            terms=[(w*col.gradients[name]).sum((-2,-1)) for name,w in weights.items()]
            return dict(zip(SIDES,torch.stack(terms).double().sum(0).tolist()))
        parts={}
        for name,ii in groups.items():
            if not ii:
                continue
            collect_group(model,col,ids,ii,len(ids)-start)
            parts[name]={'tokens':len(ii),'fixed_basis':dot(fixed),'dense':dot(inverse)}
        total=collect_group(model,col,ids,list(range(start,len(ids))),len(ids)-start)
        expected=dict(zip(SIDES,archived[j]))
        redone=dot(fixed)
        residual={k:sum(r['fixed_basis'][k] for r in parts.values())-redone[k] for k in SIDES}
        results.append({'turn':turn,'marker':anchor,'archived':expected,'replayed':redone,'parts':parts,'token_additivity_residual':residual})
        put(DEST/'partition.json',{'rows':results,'profile':runtime})
        progress(RUN,j+1,len(ANCHORS),'original_train_target_token_groups')
    for h in col.handles:
        h.remove()
    report(results)


def report(results):
    lines=['# 自然日期错误的原始前三训练目标分解','',
           '每条训练目标、前缀和分母都保持原样。仅分别取各段 token 的损失。下面是投影到历史 rank-4 右侧基后与原局部 query 的乘积。标记是在看完真实召回样本后挑出的探索性对照。','',
           '| turn | 原分数 | 思考 | JSON 说明 | JSON 计划 | 命令其余 | 命令标记 | 格式 |',
           '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in results:
        parts=r['parts']
        order=('thought','analysis','plan','keystrokes','selected_command_marker','format')
        vals=[parts.get(k,{}).get('fixed_basis',{}).get('mean',0.) for k in order]
        lines.append(f"| {r['turn']} | {r['archived']['mean']:+.6f} | "+" | ".join(f'{v:+.6f}' for v in vals)+" |")
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'checked_turns':len(results),'index_size':19968,
        'max_additivity_residual':max(abs(x) for r in results for x in r['token_additivity_residual'].values()),
        'max_replay_error':max(abs(r['replayed'][k]-r['archived'][k]) for r in results for k in SIDES)},'parts':'partition.json'})


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=('register','submit','compute'))
    globals()[cli.parse_args().action]()
