"""Collect H200 training gradients for the fixed raw top three at their original contexts."""
import hashlib
import json
import os
import re
from pathlib import Path
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoTokenizer
from llamafactory.hparams import DataArguments
from llamafactory.data.template import get_template_and_fix_tokenizer
from attribution_compat import require_attribution_compatibility,require_cuda_profile
from behavior_wrapper_gpu import encoded
from collect import Rows,Collector,collect,model_and_attention
from common import ROOT,CONFIG,get,put,run_path,sha,state,progress
from top_readback_edit_cases import RUN,D,SOURCE,IDS


def sources(turns):
    wanted={t['row']:(i,t['message_index']) for i,t in turns.items()}
    src={};offset=0
    for spec in get(run_path('assets')/'result.json')['dataset_files']:
        f=pq.ParquetFile(ROOT/spec['path'])
        for k in range(f.num_row_groups):
            size=f.metadata.row_group(k).num_rows
            keys=[x for x in wanted if offset<=x<offset+size]
            if keys:
                col=f.read_row_group(k,columns=['conversations']).column(0)
                for x in keys:
                    tid,idx=wanted[x];src[tid]=col[x-offset].as_py()[:idx+1]
            offset+=size
            if len(src)==len(wanted):return src
    raise ValueError('Missing source rows')


def token_groups(tok,raw,ids,start):
    target=ids[start:];decoded=tok.decode(target,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    offset=decoded.find(raw)
    assert offset>=0
    enc=tok(decoded,add_special_tokens=False,return_offsets_mapping=True)
    assert list(enc['input_ids'])==target
    n=len(decoded);labels=['format']*n
    match=re.match(r'<think>(.*?)</think>',raw,re.S);assert match
    def assign(a,b,g):
        labels[offset+a:offset+b]=[g]*(b-a)
    assign(*match.span(1),'thought')
    for m in re.finditer(r'"(analysis|plan|keystrokes)"\s*:\s*("(?:\\.|[^"\\])*")',raw):
        assign(m.start(2)+1,m.end(2)-1,m[1])
    groups={g:[] for g in ('thought','analysis','plan','keystrokes','format')}
    for i,(a,b) in enumerate(enc['offset_mapping']):
        piece=labels[a:b]
        g=max(groups,key=lambda k:piece.count(k)) if piece else 'format'
        groups[g].append(start+i)
    assert sum(map(len,groups.values()))==len(target)
    return groups



def collect_group(model,col,ids,indices,denominator):
    col.gradients.clear()
    t=torch.tensor(ids,device='cuda')[None];pos=torch.tensor(indices,device='cuda')
    h=model.model(input_ids=t,use_cache=False).last_hidden_state[0]
    loss=F.cross_entropy(model.lm_head(h[pos-1]).float(),t[0,pos],reduction='sum')/denominator
    loss.backward()
    assert len(col.gradients)==len(col.specs)
    return float(loss.detach())


def save_vector(col,names,target,r4):
    tensors={'dense':torch.cat([col.gradients[n].detach().float().cpu().flatten() for n in names])}
    if r4:
        compressed=col.factors(4)
        # SVD factors stored as bfloat16, then multiplied in fp32, exactly as for the original index.
        tensors['rank4']=torch.cat([(compressed[n][0].float()@compressed[n][1].float().T).flatten() for n in names])
    assert all(torch.isfinite(x).all() for x in tensors.values())
    tmp=target.with_suffix('.partial');save_file(tensors,str(tmp));os.replace(tmp,target)


def main():
    torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    ident=require_cuda_profile('turn-h200');cases=get(D/'cases.json');saved=Rows()
    turns={t['index']:t for t in saved.turns if t['index'] in IDS}
    prefix=sources(turns);layers=get(run_path('pilot')/'result.json')['projection']['layers'];names=[x['name'] for x in layers]
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    model,attention=model_and_attention();assert attention=='flash_attention_2'
    col=Collector(model);ident.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],ident)
    buf=D/'training-vectors';buf.mkdir(exist_ok=True)
    provenance={'identity':ident,'case_sha':sha(D/'cases.json'),'scope_plan_sha':sha(SOURCE/'scope-plan.json'),
                'layers':names,'dims':[l['projected_input_dim']*l['projected_output_dim'] for l in layers],'vectors':[]}

    for oi,case in enumerate(cases['candidates']):
        tid=case['turn'];mode=case['mode'];raw=case['target']
        source=prefix[tid];orig,start=encoded(tok,tpl,source,source[-1]['content'])
        ws=list(saved.windows(turns[tid]));assert len(ws)==1 and ws[0]==(orig,start)
        ids,pos=encoded(tok,tpl,source,raw);assert start==pos and orig[:start]==ids[:start] and len(ids)<=CONFIG['sequence_limit']
        file=buf/f'{tid}-{mode}.safetensors'
        count=len(ids)-start
        loss,_=collect(model,col,[(ids,start)],count);save_vector(col,names,file,True)
        provenance['vectors'].append({'turn':tid,'mode':mode,'tokens':count,'nll':loss,'prefix_tokens':start,'file':file.name})
        if mode=='original':
            assert raw==source[-1]['content']
            groups=token_groups(tok,raw,ids,start)
            for k,idx in groups.items():
                file=buf/f'{tid}-group-{k}.safetensors';sloss=collect_group(model,col,ids,idx,count);save_vector(col,names,file,False)
                provenance['vectors'].append({'turn':tid,'mode':'group:'+k,'tokens':len(idx),'nll':sloss,'prefix_tokens':start,'file':file.name})
        progress(RUN,oi+1,len(cases['candidates']),'recompute_fixed_training_targets')
        print('TRAIN',oi+1,tid,mode,flush=True)
    for h in col.handles:h.remove()
    put(D/'training-vectors.json',provenance)
    state(RUN,'running','awaiting_frozen_query_side_products')
if __name__=='__main__':main()

