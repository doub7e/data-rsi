"""Partition the true and LoRIF-projected SFT gradient on a fixed blind panel."""
import gc,hashlib,json,sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer,AutoModelForCausalLM
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from attribution_compat import require_cuda_profile
from common import ROOT,CONFIG,get,put,run_path,sha,state,progress
from collect import Collector,Rows
from sft_environment_model import BASE,AFTER,encode_sample
from sft_thought_segments import CLASSES
from next_action_extra_admin import BAL
D=run_path(BAL)
NAMES=('full','first2','remaining_thought','analysis','plan','command','remaining_format')
EXACT=[f'model.layers.{i}.self_attn.v_proj' for i in (0,18,35)]

def replay_inputs():
    sel=get(D/'selection.json')
    f=ROOT/sel['source'];assert sha(f)==sel['sha256']
    defaults=get(f)[:32];rows=Rows();lookup={r['index']:r for r in rows.turns if r['index'] in {x['turn'] for x in defaults}}
    frozen=[];ref=None
    for checkpoints in (BASE,AFTER):
        tok=AutoTokenizer.from_pretrained(checkpoints,local_files_only=True)
        tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
        encoded=[]
        for raw,x in zip(defaults,sel['turns']):
            tid=x['turn'];assert tid==raw['turn'] and raw['evidence_hash']==x['source_hash']
            ids,start,l=encode_sample(tok,tpl,raw['prefix'],raw['target'])
            wins=list(rows.windows(lookup[tid]));assert len(wins)==1 and wins[0]==(ids,start)
            assert {v:int((l==i).sum()) for i,v in enumerate(CLASSES)}==raw['known_tokens']
            lab=np.array([{'other':5,'thought':1,'analysis':2,'plan':3,'command':4}[CLASSES[a]] for a in l])
            lab[:2]=0
            ek={'source_row':x['row'],'turn':tid,'message_index':x['i'],'ids':ids,'start':start,'labels':lab.tolist(),
                'first_tokens':tok.convert_ids_to_tokens(ids[start:start+2]),'input_sha':hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()}
            encoded.append(ek)
        if ref is not None:assert ref==encoded
        ref=encoded
    return ref


class TrueMatrices:
    def __init__(self,model):
        self.vals={};self.handles=[]
        for name,layer in model.named_modules():
            if name not in EXACT:continue
            def forward(module,args,out,n=name):
                if not torch.is_grad_enabled() or not out.requires_grad:return
                x=args[0].detach()
                def back(dy):
                    with torch.no_grad():self.vals[n]=x.squeeze(0).float().T@dy.detach().squeeze(0).float()
                out.register_hook(back)
            self.handles.append(layer.register_forward_hook(forward))
        assert len(self.handles)==len(EXACT)

def grad(model,col,exact,data,ix):
    ids=torch.tensor(data['ids'],device='cuda',dtype=torch.long)[None]
    start=data['start'];total=ids.numel()-start
    selected=torch.tensor(ix,device='cuda',dtype=torch.long)+start
    col.gradients.clear();exact.vals.clear()
    hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
    def ce(h,y):return F.cross_entropy(model.lm_head(h).float(),y,reduction='sum')
    terms=[]
    for pick in selected.split(192):
        h=hidden[pick-1];y=ids[0,pick]
        terms.append(checkpoint(ce,h,y,use_reentrant=True) if selected.numel()>192 else ce(h,y))
    loss=torch.stack(terms).sum()/total
    loss.backward()
    assert len(col.gradients)==252 and len(exact.vals)==3
    vals={'projected_252':torch.cat([col.gradients[n].detach().float().flatten() for n in col.specs])}
    parity={}
    for n in EXACT:
        full=exact.vals[n];vals[n]=full.flatten().detach()
        a,b=col.projections[n];check=a.T@full@b
        parity[n]=float((check-col.gradients[n]).norm()/check.norm().clamp_min(1e-10))
    return vals,float(loss.detach()),parity

def gram(vectors):
    g=torch.zeros((7,7),device='cuda',dtype=torch.float64)
    for block in vectors.split(65536,dim=1):
        b=block.double();g+=b@b.T
    return g.cpu().tolist()


def run(label,path,inputs,all_items):
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,
            device_map={'':'cuda:0'},attn_implementation='flash_attention_2')
    model.requires_grad_(False);model.enable_input_require_grads();model.train();model.config.use_cache=False
    assert model.config.attention_dropout==0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':True})
    col=Collector(model);exact=TrueMatrices(model);equal={};weighted={};rows=[]
    for j,x in enumerate(inputs):
        labels=np.asarray(x['labels']);n=len(labels);bank={};nll={};n_tokens={}
        errs=[]
        for k,name in enumerate(NAMES):
            ix=np.arange(n) if k==0 else np.flatnonzero(labels==k-1)
            n_tokens[name]=len(ix)
            if len(ix):
                vec,loss,err=grad(model,col,exact,x,ix);nll[name]=loss;errs.extend(err.values())
            else:vec={basis:torch.zeros_like(items[0]) for basis,items in bank.items()};nll[name]=0.
            for basis,val in vec.items():bank.setdefault(basis,[]).append(val)
        matrices={}
        for basis,vs in bank.items():
            a=torch.stack(vs)
            matrices[basis]=gram(a)
            if basis not in equal:
                equal[basis]=torch.zeros_like(a,dtype=torch.float64);weighted[basis]=torch.zeros_like(a,dtype=torch.float64)
            equal[basis]+=a;weighted[basis].add_(a,alpha=n)
        rows.append({'source_row':x['source_row'],'turn':x['turn'],'input_sha':x['input_sha'],'first_tokens':x['first_tokens'],
                     'scope_tokens':n_tokens,'loss_contribution':nll,'gram':matrices,'relative_reprojection_error_max':max(errs)})
        put(D/(label+'-partial.json'),{'rows':rows})
        progress(BAL,j+1+(len(inputs) if label=='sft' else 0),2*len(inputs),'real_training_turn_gradients',model=label,turn=x['turn'])
        del bank,matrices,a,vs,vec
    for h in [*col.handles,*exact.handles]:h.remove()
    result={'rows':rows,'batch_gram_equal_turns':{k:gram(v/len(rows)) for k,v in equal.items()},
            'batch_gram_equal_tokens':{k:gram(v/sum(len(x['labels']) for x in inputs)) for k,v in weighted.items()}}
    put(D/(label+'-gradients.json'),result)
    all_items[label]=result
    del model,col,exact,equal,weighted
    gc.collect();torch.cuda.empty_cache()


def main():
    profile=require_cuda_profile('turn-h200');torch.set_num_threads(4);torch.manual_seed(CONFIG['projection_seed']);torch.backends.cuda.matmul.allow_tf32=False
    inputs=replay_inputs()
    put(D/'runtime.json',{'profile':profile,'replay':'both tokenizers rendered exactly the same original stored SFT windows','evidence_sha':sha(D/'selection.json'),
        'target_order':NAMES,'classes':CLASSES,'actual_weights':EXACT,'dtype':'bf16 model; fp32 projected and real gradients; fp64 Gram accumulation'})
    all_items={}
    for label,path in [('base',BASE),('sft',AFTER)]:
        kept=D/(label+'-gradients.json')
        if kept.is_file():all_items[label]=get(kept);continue
        state(BAL,'running','measure_training_signal_'+label);run(label,path,inputs,all_items)
    put(D/'grams.json',{'names':NAMES,'actual_weights':EXACT,'models':all_items})
    state(BAL,'running','aggregate_frozen_grams')
if __name__=='__main__':main()

