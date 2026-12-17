"""Compare pre-SFT and post-SFT likelihoods on identical native SFT replay tokens."""
import json,hashlib,os,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer,AutoModelForCausalLM
from llamafactory.data.template import get_template_and_fix_tokenizer
from llamafactory.hparams import DataArguments
from sft_equal_context import equalize
from common import ROOT,CONFIG,get,put,run_path,state,progress,finish,sha
from prepare_turns import encode
from attribution_compat import require_cuda_profile
from sft_thought_segments import CLASSES,segments,substitute,token_labels
D=run_path('sft-environment-to-action')
BASE=ROOT.parent.parent/'.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
AFTER=ROOT/get(run_path('assets')/'result.json')['model_path']
def fingerprint(ids):
    return hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes()).hexdigest()
def reusable_sections(raw,spans,kind):
    return [raw[a:b] for k,a,b in spans if k==kind]
def without_thought(raw):
    spans,_=segments(raw)
    for k,a,b in sorted(spans,key=lambda v:-v[1]):
        if k=='thought':raw=raw[:a]+raw[b:]
    return raw
def copied_indices(tok,ids,texts):
    banks=set()
    for txt in texts:
        xx=tok.encode(txt,add_special_tokens=False)
        banks.update(zip(xx,xx[1:],xx[2:]))
    mask=np.zeros(len(ids),dtype=bool)
    for j,gram in enumerate(zip(ids,ids[1:],ids[2:])):
        if gram in banks: mask[j:j+3]=True
    return mask
def encode_sample(tok,tpl,pre,target):
    ids,sp,mode=encode(tok,tpl,pre+[{'role':'assistant','content':target}]);j,a,b=sp[-1]
    assert j==len(pre) and b==len(ids) and a>0
    sub=ids[a:b];raw=tok.decode(sub,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    off=tok(raw,add_special_tokens=False,return_offsets_mapping=True)
    if list(off['input_ids'])!=sub:raise ValueError('token_offset_roundtrip')
    labels,_,_=token_labels(raw,off['offset_mapping'])
    if len(ids)>CONFIG['sequence_limit']:raise ValueError('over_40960')
    return ids,a,labels

def freeze(tok,tpl):
    pairs=get(D/'pairs.json');ledger=set()
    blind=get(D/'blind-turns.json');dataset={}
    for pool,group in [('train',pairs['training']),('benchmark',pairs['benchmark'])]:
        for g in group:
            for r in g['pair']:
                if pool=='train':ledger.add(r['turn'])
    ledger.update(b['turn'] for b in blind)
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for l in f:
            t=json.loads(l)
            if t['index'] in ledger:dataset[t['index']]=t
    items=[];skips=[];seen=set()
    def item(k,prefix,target,source,observations):
        ids,a,labels=encode_sample(tok,tpl,prefix,target)
        if source is not None:
            t=dataset[source]
            assert a==t['start'] and len(ids)==t['end']
            dig=hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes());dig.update(a.to_bytes(8,'little'));assert dig.hexdigest()==t['fingerprint']
        return {'key':k,'ids':ids,'start':a,'labels':labels,'copied':copied_indices(tok,ids[a:],observations),'hash':fingerprint(ids)}
    for b in blind:
        key=('random',str(b['row']),0,'actual')
        try:items.append(item(key,b['prefix'],b['target'],b['turn'],[b['prefix'][-1]['content']]))
        except ValueError as e:skips.append([list(key),str(e)])
    for pool,group in [('train',pairs['training']),('benchmark',pairs['benchmark'])]:
        for g in group:
            rec=g['pair'];staged=[]
            try:
                for i in (0,1):
                    r=rec[i];donor=rec[1-i];target=r['target'];alt=donor['target'];obs=[r['body'],donor['body']]
                    thought=substitute(target,alt,['thought']);explicit=substitute(target,alt,['analysis','plan'])
                    both=substitute(target,alt,['thought','analysis','plan'])
                    if not all(x is not None for x in (thought,explicit,both)):raise ValueError('unmatched_segment_count')
                    reference=None;variant_rows={}
                    spans,_=segments(target);layout=target
                    for kind,a,b in sorted(spans,key=lambda z:-z[1]):
                        if kind=='thought':layout=layout[:a]+'\n'+layout[a:b]+'\n'+layout[b:]
                    for v,tt,swap in [('actual',target,False),('obs',target,True),('thought',thought,False),('explicit',explicit,False),('both_text',both,False),('thought_obs',thought,True),('empty_thought',without_thought(target),False),('layout_only',layout,False)]:
                        prefix=r['prefix']
                        if swap:prefix=prefix[:-1]+[{**prefix[-1],'content':r['header']+donor['body']}]
                        k=(pool,g['group'],i,v)
                        row=item(k,prefix,tt,r['turn'] if pool=='train' and v=='actual' else None,obs)
                        target_ids=np.asarray(row['ids'][row['start']:])
                        if reference is None:reference=(target_ids,row['labels'])
                        expected=reference[0][reference[1]==4];current=target_ids[row['labels']==4]
                        if not np.array_equal(expected,current):raise ValueError('command_tokens_changed')
                        if v=='obs' and not np.array_equal(reference[0],target_ids):raise ValueError('observation_changed_target')
                        row['command_type']=g['command_type'];staged.append(row);variant_rows[v]=row
                    for part in ['obs','thought']:
                        staged.extend(equalize(variant_rows['actual'],variant_rows[part],part))
                items.extend(staged)
            except ValueError as e:skips.append([[pool,g['group']],str(e)])
    put(D/'input-proof.json',{'items':[{'key':i['key'],'input_sha256':i['hash'],'tokens':len(i['ids']),
                                        'target_tokens':len(i['labels']),'section_tokens':np.bincount(i['labels'],minlength=5).tolist()} for i in items],
                              'skipped':skips,'pairs_file_sha256':sha(D/'pairs.json'),'blind_turns_sha256':sha(D/'blind-turns.json')})
    return items

@torch.inference_mode()
def scores(model,r):
    ids=torch.tensor(r['ids'],device='cuda',dtype=torch.long)[None];a=r['start']
    h=model.model(input_ids=ids,use_cache=False).last_hidden_state[0,a-1:-1]
    ce=torch.cat([F.cross_entropy(model.lm_head(x).float(),y,reduction='none') for x,y in zip(h.split(160),ids[0,a:].split(160))]).double().cpu().numpy()
    assert len(ce)==len(r['labels']) and np.isfinite(ce).all()
    out={}
    masks={k:r['labels']==i for i,k in enumerate(CLASSES)}
    masks.update({k+'_not_copied':m&(~r['copied']) for k,m in list(masks.items())})
    masks['all']=np.ones(len(ce),dtype=bool)
    location=np.arange(len(ce))
    masks['first_two']=location<2
    masks['after_first_two']=location>=2
    masks['thought_after_first_two']=(r['labels']==1)&(location>=2)
    for n,m in masks.items():
        out[n]={'n':int(m.sum()),'loss_sum':float(ce[m].sum())}
    if r['key'][0]=='random':
        targets=r['ids'][r['start']:]
        for at,tid in enumerate(targets[:5]):
            if tid==OPEN and at+1<len(h):
                z=model.lm_head(h[at+1:at+2]).float()[0]
                out['opening_logits']={'I_minus_newline':float(z[WORD_I]-z[NEWLINE]),'actual_next':int(targets[at+1])}
                break
    return out
@torch.inference_mode()
def stop_probe(model):
    src=run_path('outcome-conditioned-stop-attribution');qs=get(src/'query-tokens.json')['queries'];out={}
    for row in qs:
        a,b=row['scopes']['local'][0]
        assert b-a==1
        ids=torch.tensor(row['ids'][:b],device='cuda')[None]
        h=model.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state[0,-1:]
        ce=F.cross_entropy(model.lm_head(h).float(),ids[0,-1:]);out[row['id']]=float(ce)
    return out

def main():
    gpu=require_cuda_profile('turn-h200')
    state(D.name,'running','check_identical_base_and_sft_tokens')
    tok=AutoTokenizer.from_pretrained(AFTER,local_files_only=True);other=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    if tok.get_vocab()!=other.get_vocab():raise ValueError('Base and SFT token-to-ID maps differ')
    tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    global OPEN,WORD_I,NEWLINE
    OPEN=tok.convert_tokens_to_ids('<think>');ii=tok.encode('I',add_special_tokens=False);nl=tok.encode('\n',add_special_tokens=False);assert len(ii)==len(nl)==1
    WORD_I=ii[0];NEWLINE=nl[0]
    items=freeze(tok,tpl)
    backend='flash_attention_2'
    put(D/'runtime.json',{'gpu':gpu,'base_snapshot':BASE.name,'sft_snapshot':AFTER.name,'vocab_sha256':hashlib.sha256(json.dumps(tok.get_vocab(),sort_keys=True).encode()).hexdigest(),
                          'input_proof_sha256':sha(D/'input-proof.json'),'backend':backend,
                          'meaning':'No updates. Both checkpoints see precisely the same input IDs; earlier SFT turns retain their original training-style reasoning.'})
    sig=sha(D/'input-proof.json')
    for tag,path in [('before',BASE),('after',AFTER)]:
        state(D.name,'running','teacher_forced_'+tag)
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation=backend,device_map={'':'cuda:0'},local_files_only=True)
        model.eval();model.config.use_cache=False
        outpath=D/(tag+'.jsonl');known={}
        if outpath.is_file():
            for l in outpath.read_text().splitlines():
                try:old=json.loads(l)
                except ValueError:continue
                assert old['signature']==sig
                known[tuple(old['key'])]=old
            if known:
                with outpath.open('w') as handle:
                    for old in known.values():handle.write(json.dumps(old)+'\n')
        with outpath.open('a') as f:
            for i,r in enumerate(items):
                if r['key'] in known:continue
                v={'key':r['key'],'signature':sig,'input_sha256':r['hash'],'loss':scores(model,r),'command_type':r.get('command_type')}
                f.write(json.dumps(v)+'\n')
                if (i+1)%8==0 or i+1==len(items):
                    f.flush();progress(D.name,i+1,len(items),'forward_'+tag)
        put(D/(tag+'-stop.json'),stop_probe(model))
        del model;torch.cuda.empty_cache()
    from sft_environment_report import summarize
    summarize()
if __name__=='__main__':main()

