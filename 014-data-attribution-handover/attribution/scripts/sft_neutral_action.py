"""Teacher-force A/B separately under identical observed contexts; no action is run."""
import hashlib,json,sys,time
from pathlib import Path
from sft_neutral_action_plan import *
from common import progress,finish
def freeze(tok,tpl):
    import numpy as np
    from prepare_turns import encode
    from sft_environment_model import encode_sample,fingerprint,copied_indices
    from sft_equal_context import equalize
    cfg=get(D/'selection.json');a=get(A/'pairs.json');b=get(B/'pairs.json')
    assert sha(A/'pairs.json')==cfg['original_pairs_sha256'] and sha(B/'pairs.json')==cfg['confirmation_pairs_sha256']
    pools={'original':a['training'],'confirmation':b['training'],'benchmark':a['benchmark']}
    lookup={p:{g['group']:g for g in v} for p,v in pools.items()}
    targets={r['turn'] for pool in ('original','confirmation') for group in cfg['sources'][pool] for r in lookup[pool][group]['pair']}
    ledger={}
    with (run_path('prepare')/'turns.jsonl').open() as st:
        for l in st:
            t=json.loads(l)
            if t['index'] in targets:ledger[t['index']]=t
    assert set(ledger)==targets
    allsets={};proof=[];skips=[];elig=[]
    for pool in pools:
        for g in cfg['sources'][pool]:
            pair=lookup[pool][g];rec=pair['pair'];cs=[neutral(keys(r['target'])) for r in rec]
            assert cs[0]!=cs[1]
            native=[];cells={};task=cfg['task_by_group'][pool][g]
            try:
                for j,r in enumerate(rec):
                    ids,ss,mode=encode(tok,tpl,r['prefix']+[{'role':'assistant','content':r['target']}])
                    i,aa,bb=ss[-1];assert i==len(r['prefix']) and bb==len(ids)
                    if pool!='benchmark':
                        ref=ledger[r['turn']]
                        h=hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes());h.update(aa.to_bytes(8,'little'))
                        assert h.hexdigest()==ref['fingerprint']
                    native.append(ids[:aa])
                hs={'early':rec[0]['prefix'][:-1],'late':rec[1]['prefix'][:-1],'common':common_history(pair)}
                obs=[r['body'] for r in rec];header=rec[0]['header']
                for hist,base in hs.items():
                    for o in range(2):
                        pre=base+[{'role':'user','content':header+obs[o]}]
                        for c in range(2):
                            ids,aa,labels=encode_sample(tok,tpl,pre,cs[c]);sub=ids[aa:]
                            if hist in ('early','late') and o==int(hist=='late'):assert ids[:aa]==native[o]
                            copied=copied_indices(tok,sub,obs)
                            mask=labels==4
                            if not mask.any():raise ValueError('empty_command_token_mask')
                            cells[hist,o,c]={'key':(pool,g,c,hist+str(o)),'ids':ids,'start':aa,'labels':labels,'copied':copied,'hash':fingerprint(ids)}
                for c in range(2):
                    eq=equalize(cells['common',0,c],cells['common',1,c],'obs')
                    for o,row in enumerate(eq):cells['common_equal',o,c]=row
                for hist in ('early','late','common','common_equal'):
                    if (hist,0,0) not in cells:
                        if hist=='common_equal':continue
                        raise ValueError('missing history')
                    for o in range(2):
                        a0=cells[hist,o,0];a1=cells[hist,o,1]
                        assert a0['ids'][:a0['start']]==a1['ids'][:a1['start']]
                    for c in range(2):
                        p0=cells[hist,0,c];p1=cells[hist,1,c]
                        assert p0['ids'][p0['start']:]==p1['ids'][p1['start']:]
                        assert np.array_equal(p0['labels'],p1['labels']) and np.array_equal(p0['copied'],p1['copied'])
                        canonical=cells['common',0,c]; assert p0['ids'][p0['start']:]==canonical['ids'][canonical['start']:]
                whole=[]
                for (h,o,c),r in cells.items():
                    cmdids=np.array(r['ids'][r['start']:])[r['labels']==4]
                    whole.append({'history':h,'observation':o,'command':c,'input_hash':r['hash'],'input_length':len(r['ids']),
                                  'command_ids_hash':fingerprint(cmdids),'command_tokens':len(cmdids),
                                  'prefix_hash':fingerprint(r['ids'][:r['start']]),'prefix_tokens':r['start']})
                sig=hashlib.sha256(json.dumps(whole,sort_keys=True).encode()).hexdigest()
                allsets[pool,g]=(sig,cells);proof.append({'panel':pool,'group':g,'task':task,'signature':sig,'cells':whole})
                elig.append({'panel':pool,'source':g,'task':task,'actual_previous_keystrokes_identical':True,
                    'actual_previous_command_objects_identical':True,'native_c0_token_count':int((cells['common',0,0]['labels']==4).sum()),
                    'native_c1_token_count':int((cells['common',0,1]['labels']==4).sum()),'equal_history_available':('common_equal',0,0) in cells})
            except ValueError as e:
                skips.append({'panel':pool,'source':g,'reason':str(e)})
    put(D/'input-proof.json',{'rows':proof,'skips':skips,'eligible':elig,'selection_sha256':sha(D/'selection.json'),'scoring_script_sha256':sha(Path(__file__))})
    return allsets
def run():
    import numpy as np,torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from sft_environment_model import BASE,AFTER
    from attribution_compat import require_cuda_profile
    gpu=require_cuda_profile('turn-h200')
    tok=AutoTokenizer.from_pretrained(AFTER,local_files_only=True)
    old=AutoTokenizer.from_pretrained(BASE,local_files_only=True);assert tok.get_vocab()==old.get_vocab()
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    allsets=freeze(tok,tpl);sig=sha(D/'input-proof.json')
    put(D/'runtime.json',{'gpu':gpu,'before':BASE.name,'after':AFTER.name,'attention':'flash_attention_2',
        'vocab_equal':True,'input_proof_sha256':sig,'shared_input_objects':True,'no_generation_or_command_execution':True})
    for tag,path in [('before',BASE),('after',AFTER)]:
        state(R,'running','fixed_history_'+tag)
        out=D/(tag+'-sources');out.mkdir(exist_ok=True)
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':'cuda:0'},local_files_only=True)
        model.eval();model.config.use_cache=False
        for j,((pool,g),(ss,cells)) in enumerate(allsets.items()):
            dest=out/(pool+'--'+g+'.json')
            if dest.exists() and get(dest)['signature']==sig and get(dest)['source_hash']==ss:continue
            batch=[]
            with torch.inference_mode():
                for (hist,o,c),r in cells.items():
                    xx=torch.tensor(r['ids'],device='cuda')[None];aa=r['start']
                    ix=np.flatnonzero(r['labels']==4);pos=torch.tensor(ix+aa,device='cuda')
                    hidden=model.model(input_ids=xx,use_cache=False).last_hidden_state[0].index_select(0,pos-1)
                    label=xx[0,pos];loss=torch.cat([F.cross_entropy(model.lm_head(h).float(),y,reduction='none') for h,y in zip(hidden.split(160),label.split(160))]).double().cpu().numpy()
                    assert len(loss)==len(ix) and np.isfinite(loss).all()
                    nc=~r['copied'][ix]
                    batch.append({'history':hist,'observation':o,'command':c,'input_hash':r['hash'],'tokens':len(loss),'nll_sum':float(loss.sum()),
                         'uncopied_tokens':int(nc.sum()),'uncopied_nll_sum':float(loss[nc].sum())})
            put(dest,{'panel':pool,'source':g,'signature':sig,'source_hash':ss,'rows':batch})
            if (j+1)%5==0 or j+1==len(allsets):
                progress(R,j+1,len(allsets),'fixed_history_'+tag);print(tag,j+1,len(allsets),flush=True)
        del model;torch.cuda.empty_cache()
    from sft_neutral_action_report import summarize
    summarize()
if __name__=='__main__':run()

