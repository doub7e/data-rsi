"""Fixed-query score intervention that changes the shell wrapper of training turns."""
import json
import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments

from common import ROOT,CONFIG,get,put,sha,state,progress,finish,run_path
from attribution_compat import require_attribution_compatibility,require_cuda_profile
from collect import Rows,Collector,collect,model_and_attention
from prepare_turns import encode
import tbv2_attribution as storage
from lorif.curvature import fit_curvature
from lorif.factors import Factors
from behavior_wrapper_cases import RUN,DEST,SOURCE,QUERY,prepare

DIRECTIONS=(QUERY,'full__python_heredoc__mean','action__hard_rejection__mean','action__warning_vs_strict__mean')


def queries(layers):
    meta=get(SOURCE/'query-plan.json');scope=get(SOURCE/'scope-plan.json')
    assert sha(SOURCE/'query-plan.json')==scope['query_plan_sha256']
    names=[q['id'] for q in meta['queries']]
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    ag={r['id']:r for r in scope['aggregates']}
    wanted={n:ag[n] for n in DIRECTIONS}
    buf={}
    for key in {'action','full'}:
        s=torch.empty((len(names),sum(dims)),device='cuda',dtype=torch.float32)
        for i in range(len(names)):
            base=SOURCE/'elementary'/f'q{i:04d}.safetensors'
            aliases=get(base.with_suffix('.json'))['aliases']
            with safe_open(base,framework='pt') as f:
                s[i].copy_(f.get_tensor(aliases.get(key,key)))
        keys=[n for n,d in wanted.items() if d['scope']==key]
        w=torch.tensor([[wanted[n]['weights'].get(q,0) for q in names] for n in keys],dtype=torch.float32,device='cuda')
        c=w@s
        for i,n in enumerate(keys):buf[n]=c[i].cpu()
        del s,c
    out={}; start=0
    for layer,dim in zip(layers,dims):
        block=torch.stack([buf[n][start:start+dim] for n in DIRECTIONS])
        out[layer['name']]=block.to('cuda')
        start+=dim
    return out


def encoded(tok,tpl,prefix,raw):
    last={**prefix[-1],'content':raw}
    ids,spans,renderer=encode(tok,tpl,[*prefix[:-1],last]);origin,a,b=spans[-1]
    assert renderer=='qwen3_nothink' and origin==len(prefix)-1 and b==len(ids)
    return ids,a


def gradients(cases,turns,layers):
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    tpl=get_template_and_fix_tokenizer(tok, DataArguments(template='qwen3_nothink'))
    model,attn=model_and_attention();assert attn=='flash_attention_2'
    collector=Collector(model)
    identity=require_cuda_profile('turn-h200')
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    saved=Rows(); raw_data={l['name']:[] for l in layers}; dense_data={l['name']:[] for l in layers}
    metrics=[]
    for i,row in enumerate(cases):
        turn=turns[row['turn']]
        original,start=encoded(tok,tpl,row['messages'],row['raw'])
        original_window=list(saved.windows(turn))
        assert len(original_window)==1 and original_window[0][0]==original and original_window[0][1]==start
        edited,new_start=encoded(tok,tpl,row['messages'],row['edited'])
        assert start==new_start and original[:start]==edited[:new_start] and len(edited)<=CONFIG['sequence_limit']
        for side,ids in [('original',original),('edited',edited)]:
            count=len(ids)-start
            loss,_=collect(model,collector,[(ids,start)],count)
            vals=collector.factors(4)
            for name,(a,b) in vals.items():
                raw_data[name].append((a,b))
                dense_data[name].append(collector.gradients[name].detach().float().cpu())
            metrics.append({'turn':row['turn'],'side':side,'target_tokens':count,'nll':loss,
                            'prefix_tokens':start})
        progress(RUN,i+1,len(cases),'recompute_training_turns')
        print('PAIR',i+1,row['turn'],row['original_style'],len(original)-start,len(edited)-start,flush=True)
    put(DEST/'gradient-runtime.json',{'identity':identity,'attention':attn,'metrics':metrics,'rank':4,
        'tokenizer_parity':'All unmodified training windows matched existing rows.arrow exactly; edited token prefix unchanged.'})
    for hook in collector.handles:hook.remove()
    del model,collector
    torch.cuda.empty_cache()
    return raw_data,dense_data


@torch.no_grad()
def evaluate(cases,layer_info,reference,raw,dense):
    # The existing shard accumulator also writes status/progress. Route
    # its outputs to this intervention in this process, never the source index audit.
    storage.RUN,storage.DEST=RUN,DEST
    shards,ids=storage.index_snapshot()
    pos={int(v):i for i,v in enumerate(ids)}
    indices=torch.tensor([pos[c['turn']] for c in cases],device='cuda')
    # Use the old population for curvature, including original training factors.
    orig=storage.stage_factors(shards,layer_info,len(ids),get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256'])
    opt=get(ROOT/'configs/behavior-scale.json')['curvature']
    m=len(DIRECTIONS);n=len(cases)
    totals={k:torch.zeros((m,w),dtype=torch.float64,device='cuda') for k,w in
        [('stored_lorif',n),('stored_dot',n),('rank4_lorif',2*n),('rank4_dot',2*n),('dense_lorif',2*n),('dense_dot',2*n)]}
    for j,l in enumerate(layer_info):
        name=l['name'];f=orig.pop(name)
        def batches():
            for off in range(0,len(ids),4096):yield Factors(f.left[off:off+4096],f.right[off:off+4096])
        cur=fit_curvature(batches,f.shape,num_examples=len(ids),rank=opt['rank'],oversample=opt['oversample'],
            num_power_iterations=opt['num_power_iterations'],damping_multiplier=opt['damping_multiplier'],
            mode=opt['mode'],seed=opt['seed'],device='cuda:0',dtype=torch.float32)
        q=reference[name]
        qv=q@cur.right_vectors
        wq=(q-qv@cur.right_vectors.T)/(cur.tail_variance+cur.damping)+(qv/(cur.singular_values.square()+cur.damping))@cur.right_vectors.T
        ah,bh=zip(*raw.pop(name)); rebuilt=Factors(torch.stack(ah).to('cuda',dtype=torch.float32),torch.stack(bh).to('cuda',dtype=torch.float32)).dense().flatten(1)
        frozen=Factors(f.left[indices].float(),f.right[indices].float()).dense().flatten(1)
        full=torch.stack(dense.pop(name)).to('cuda').flatten(1)
        for prefix,x in [('stored',frozen),('rank4',rebuilt),('dense',full)]:
            totals[prefix+'_lorif']+=(wq@x.T).double();totals[prefix+'_dot']+=(q@x.T).double()
        if (j+1)%8==0 or j+1==len(layer_info):progress(RUN,j+1,len(layer_info),'score_with_frozen_index_curvature')
    arrays={k:v.cpu().numpy() for k,v in totals.items()}
    baseline=np.load(SOURCE/'scores.npz',allow_pickle=False)
    iref={int(t):i for i,t in enumerate(baseline['turn_index'])}
    iquery={str(t):i for i,t in enumerate(baseline['query_id'])}
    output=[]
    distributions={}
    for q,name in enumerate(DIRECTIONS):
        pop=np.sort(baseline['lorif'][iquery[name]])
        distributions[name]={'mean':float(pop.mean()),'sd':float(pop.std()),
                             'median':float(np.median(pop)),'min':float(pop[0]),'max':float(pop[-1])}
        for j,c in enumerate(cases):
            r={k:c[k] for k in ('turn','task','published_row','original_style','group','target_tokens','context_tokens','ast_sha256','program_byte_change')}
            r['query']=name;r['historical_lorif']=float(baseline['lorif'][iquery[name],iref[c['turn']]])
            for k,z in arrays.items():
                if k.startswith('stored'):r[k]=float(z[q,j])
                else:
                    a,b=map(float,z[q,2*j:2*j+2]);r[k+'_original']=a;r[k+'_edited']=b
                    r[k+'_heredoc_minus_inline']=b-a if c['original_style']=='inline' else a-b
            before=np.searchsorted(pop,r['rank4_lorif_original'],side='right')/len(pop)
            after=np.searchsorted(pop,r['rank4_lorif_edited'],side='right')/len(pop)
            r['heredoc_minus_inline_percentile_points']=100*(after-before if c['original_style']=='inline' else before-after)
            r['rank4_lorif_delta_in_population_sd']=r['rank4_lorif_heredoc_minus_inline']/distributions[name]['sd']
            output.append(r)
    put(DEST/'scores.json',{'directions':list(DIRECTIONS),'scores':output,'population_score_scale':distributions,
        'frozen_scope_sha256':sha(SOURCE/'scope-plan.json'),'frozen_query_plan_sha256':sha(SOURCE/'query-plan.json'),
        'curvature_policy':'Re-fit using the same fixed 19968 original rank-four factors, LoRIF version/options, chunking, seed and H200 runtime.'})
    return output


def main():
    require_cuda_profile('turn-h200');torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    state(RUN,'running','select_and_ast_check')
    cases,turns=prepare()
    assert len(cases)>=12 and len({c['published_row'] for c in cases})==len(cases)
    layers=get(run_path('pilot')/'result.json')['projection']['layers']
    state(RUN,'running','wrapper_gradients')
    data,dense=gradients(cases,turns,layers)
    ref=queries(layers)
    state(RUN,'running','wrapper_scores')
    rows=evaluate(cases,layers,ref,data,dense)
    chosen=[r for r in rows if r['query']==QUERY]
    controls=[r for r in chosen if r['group']=='score_blind_length_match']
    metrics={'paired_turns':len(cases),'independent_controls':len(controls),
        'positive_heredoc_effect':sum(r['rank4_lorif_heredoc_minus_inline']>0 for r in chosen),
        'control_positive_heredoc_effect':sum(r['rank4_lorif_heredoc_minus_inline']>0 for r in controls),
        'median_heredoc_minus_inline':float(np.median([r['rank4_lorif_heredoc_minus_inline'] for r in chosen])),
        'control_median_heredoc_minus_inline':float(np.median([r['rank4_lorif_heredoc_minus_inline'] for r in controls])),
        'max_abs_refitted_vs_historical':max(abs(r['stored_lorif']-r['historical_lorif']) for r in chosen),
        'max_abs_recomputed_original_vs_index':max(abs(r['rank4_lorif_original']-r['stored_lorif']) for r in chosen)}
    finish(RUN,{'metrics':metrics,'source_query':QUERY,'per_turn_scores':'scores.json'})
    print(metrics,flush=True)


if __name__=='__main__':main()
