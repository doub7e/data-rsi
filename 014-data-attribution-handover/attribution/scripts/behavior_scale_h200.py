"""Scope and stability comparisons for supervised behavior gradients on H200."""
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file,save_file
from transformers import AutoTokenizer
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from attribution_compat import require_cuda_profile,require_attribution_compatibility
from collect import Collector,model_and_attention
from prepare_turns import encode
from behavior_native_tokens import native_query_rows
from common import CONFIG,ROOT,finish,get,progress,put,run_path,sha,state
from tbv2_attribution import index_snapshot,stage_factors,score,candidate_examples

CONFIG_FILE=os.environ.get('TBV2_AUDIT_CONFIG','configs/behavior-scale.json')
RUN=get(ROOT/CONFIG_FILE)['run_prefix']+'-attribution'
D=run_path(RUN)
SCOPES=tuple(get(ROOT/CONFIG_FILE).get('gradient_scopes',['full','visible','edge','local','action']))


def intervals(indices):
    ranges=[]
    for i in sorted(set(indices)):
        if ranges and i==ranges[-1][1]:ranges[-1][1]+=1
        else:ranges.append([i,i+1])
    return ranges


def tokenise(plan):
    if plan.get('query_token_source')=='vllm':
        if SCOPES!=('full',):
            raise ValueError('Native query replay requires only the full completion scope')
        rows=native_query_rows(plan, CONFIG['sequence_limit'])
        put(D/'query-tokens.json',{'query_plan_sha256':sha(D/'query-plan.json'),
                                  'query_token_source':'vllm','queries':rows})
        return rows
    tokenizer=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    tpl=get_template_and_fix_tokenizer(tokenizer,DataArguments(template='qwen3_nothink'))
    source=ROOT/plan['episodes_path']
    assert sha(source)==plan['episodes_sha256']
    eps={(r['repeat'],r['source']):r for r in get(source)['episodes']}
    rows=[]
    for q in plan['queries']:
        ep=eps[q['repeat'],q['source']]
        assert sha(ROOT/ep['source'])==ep['source_sha256']
        j=q['message_index']
        prefix=ep['conversations'][:j+1]
        content=prefix[-1]['content']
        ids,ss,mode=encode(tokenizer,tpl,prefix)
        idx,start,end=ss[-1]
        assert idx==j and mode=='qwen3_nothink'
        target=ids[start:end]
        decoded=tokenizer.decode(target,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        offset=decoded.find(content)
        if offset<0: raise ValueError('Target not recovered verbatim: '+q['id'])
        encoding=tokenizer(decoded,add_special_tokens=False,return_offsets_mapping=True)
        assert list(encoding['input_ids'])==target, q['id']+' target token round trip failed'
        offsets=encoding['offset_mapping']
        def mapping(spans):
            return [start+i for i,(a,b) in enumerate(offsets) if any(
                a<offset+y and b>offset+x for x,y in spans)]
        visible=mapping(q['target_char_spans']['visible_content'])
        local=mapping(q['target_char_spans']['format_local'])
        commands=mapping(q['target_char_spans']['action_local'])
        assert visible and local and commands,q['id']
        scope={'full':[[start,end]],'visible':intervals(visible),
               'edge':intervals(visible[:32]+visible[-32:]),'local':intervals(local),'action':intervals(commands)}
        for extra in ('shell_marker','program_literal'):
            if extra in SCOPES:
                selected=mapping(q['target_char_spans'][extra])
                assert selected
                scope[extra]=intervals(selected)
        scope={k:scope[k] for k in SCOPES}
        crop=max(0,end-CONFIG['sequence_limit'])
        assert start>crop
        rows.append({'id':q['id'],'ids':ids[crop:end],'target_start':start-crop,'target_end':end-crop,
                     'prefix_tokens_removed':crop,
                     'scopes':{k:[[a-crop,b-crop] for a,b in v] for k,v in scope.items()}})
    put(D/'query-tokens.json',{'query_plan_sha256':sha(D/'query-plan.json'),'queries':rows})
    return rows


def scoped_gradient(model,col,row,spans,layer_names):
    count=sum(b-a for a,b in spans)
    assert count>0 and min(a for a,b in spans)>0
    col.gradients.clear()
    ids=torch.tensor(row['ids'][:spans[-1][1]],device='cuda',dtype=torch.long)[None]
    hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
    def ce(h,y):
        return F.cross_entropy(model.lm_head(h).float(),y,reduction='sum')
    losses=[]
    for a,b in spans:
        for left in range(a,b,256):
            right=min(left+256,b)
            h=hidden[left-1:right-1]
            y=ids[0,left:right]
            losses.append(checkpoint(ce,h,y,use_reentrant=True) if count>256 else ce(h,y))
    loss=torch.stack(losses).sum()/count
    loss.backward()
    assert set(col.gradients)==set(layer_names)
    vector=torch.cat([col.gradients[n].reshape(-1) for n in layer_names])
    if not torch.isfinite(vector).all() or not torch.isfinite(loss):
        raise ValueError('Nonfinite gradient or NLL: '+row['id'])
    return vector.detach().cpu(),float(loss.detach())


def collect_vectors(plan,rows,layers):
    identity=require_cuda_profile('turn-h200')
    model,attn=model_and_attention()
    assert attn=='flash_attention_2'
    collector=Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    layer_names=[l['name'] for l in layers]
    query_sha=sha(D/'query-plan.json')
    token_sha=sha(D/'query-tokens.json')
    checkpoints=D/'elementary'
    checkpoints.mkdir(exist_ok=True)
    for i,r in enumerate(rows):
        path=checkpoints/f'q{i:04d}.safetensors'
        mark=path.with_suffix('.json')
        if mark.exists():
            rec=get(mark)
            assert rec['id']==r['id'] and rec['query_plan_sha256']==query_sha and rec['token_file_sha256']==token_sha
            assert sha(path)==rec['sha256']
        else:
            tensors={};metrics={};aliases={};spans_seen={}
            for scope in SCOPES:
                bounds=r['scopes'][scope]
                key=tuple(map(tuple,bounds))
                if key in spans_seen:
                    aliases[scope]=spans_seen[key]
                    continue
                spans_seen[key]=scope
                t,loss=scoped_gradient(model,collector,r,bounds,layer_names)
                tensors[scope]=t
                metrics[scope]={'nll':loss,'target_tokens':sum(b-a for a,b in bounds),'norm':float(t.norm())}
            tmp=path.with_suffix('.partial')
            save_file(tensors,str(tmp))
            os.replace(tmp,path)
            put(mark,{'id':r['id'],'query_plan_sha256':query_sha,'token_file_sha256':token_sha,
                      'sha256':sha(path),'metrics':metrics,'aliases':aliases})
        progress(RUN,i+1,len(rows),'h200_query_gradients')
        print('GRADIENT',i+1,len(rows),r['id'],flush=True)
    for h in collector.handles:h.remove()
    put(D/'query-runtime.json',{'identity':identity,'attention':attn,'query_plan_sha256':query_sha,
                                'token_file_sha256':token_sha,'scopes':list(SCOPES),
                                'scope_reduction':'mean of selected teacher-forced target tokens'})
    return checkpoints


def aggregates_and_gram(checkpoints,plan,layers):
    names=[q['id'] for q in plan['queries']]
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    ag=[]; chunks=[];grams={}
    for scope in SCOPES:
        weights=[]
        for c in plan['contrasts']:
            vec=[c['weights'].get(n,0) for n in names]
            assert any(vec)
            weights.append(vec)
            ag.append({'id':scope+'__'+c['id'],'scope':scope,'weights':c['weights'],'source_contrast':c['id']})
        mat=torch.empty((len(names),sum(dims)),device='cuda',dtype=torch.float32)
        for i in range(len(names)):
            path=checkpoints/f'q{i:04d}.safetensors'
            alias=get(path.with_suffix('.json'))['aliases'].get(scope,scope)
            mat[i].copy_(load_file(path)[alias])
        gram=torch.zeros((len(names),len(names)),device='cuda',dtype=torch.float64)
        for block in mat.split(65536,dim=1):
            z=block.double()
            gram.add_(z@z.T)
        grams[scope]=gram.cpu().numpy()
        coeff=torch.tensor(weights,device='cuda',dtype=torch.float32)
        chunks.append((coeff@mat).cpu())
        del mat
    np.savez_compressed(D/'elementary-gram.npz',query_ids=names,**grams)
    put(D/'scope-plan.json',{'query_plan_sha256':sha(D/'query-plan.json'),'token_file_sha256':sha(D/'query-tokens.json'),
                             'aggregates':ag})
    block=torch.cat(chunks,dim=0)
    matrices={}
    pos=0
    for l,size in zip(layers,dims):
        matrices[l['name']]=block[:,pos:pos+size].reshape(len(ag),l['projected_input_dim'],l['projected_output_dim']).to('cuda')
        pos+=size
    return ag,matrices


def main():
    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    require_cuda_profile('turn-h200')
    plan=get(D/'query-plan.json');layers=get(run_path('pilot')/'result.json')['projection']['layers']
    state(RUN,'running','scope_tokenisation')
    rows=tokenise(plan)
    state(RUN,'running','h200_query_gradients')
    checkpoints=collect_vectors(plan,rows,layers)
    torch.cuda.empty_cache()
    ag,matrices=aggregates_and_gram(checkpoints,plan,layers)
    snapshot,ids=index_snapshot()
    ledger=get(run_path('pilot')/'result.json')['projection']['turns_ledger_sha256']
    factors=stage_factors(snapshot,layers,len(ids),ledger)
    vals,stats=score(matrices,factors,ids,layers,run=RUN)
    names=[x['id'] for x in ag]
    np.savez_compressed(D/'scores.npz',query_id=names,turn_index=ids,**vals)
    put(D/'curvature-summary.json',{'options':get(ROOT/CONFIG_FILE)['curvature'],'n_turns':len(ids),'layer_count':len(layers),'stats':stats})
    checked=[i for i,x in enumerate(ag) if x['source_contrast'].endswith('__mean')]
    if checked:
        candidate_examples({k:v[checked] for k,v in vals.items()},ids,[{'id':names[i]} for i in checked])
    finish(RUN,{'metrics':{'elementary_queries':len(rows),'query_scopes':len(SCOPES),'aggregate_directions':len(ag),
                           'curvature_turns':len(ids),'layers':len(layers)},'score_file':'scores.npz'})

if __name__=='__main__':main()
