"""Measure exact A/B action probabilities and short unconstrained replies on one H200."""
import gc,hashlib,json,math,os,re
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from common import ROOT,get,put,run_path,progress,state,sha,now
from attribution_compat import require_cuda_profile
from next_action_crossover_admin import R,D

def serialize(t):
    return ('<|im_start|>system\n'+t['system']+'<|im_end|>\n<|im_start|>user\n'+t['user']+
            '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def first(s):
    m=re.match(r'^\s*(?:\*\*)?([AB])(?:\*\*)?(?:[.\s,:)\-]|$)',s)
    return m[1] if m else None

@torch.no_grad()
def main():
    identity=require_cuda_profile('turn-h200')
    torch.set_num_threads(4);torch.manual_seed(1204);torch.backends.cuda.matmul.allow_tf32=False
    p=D/'panel.json';data=get(p);rows=data['prompts'];assert len(rows)==60
    locations={'base':ROOT.parent.parent/'.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218',
               'sft':ROOT/get(run_path('assets')/'result.json')['model_path']}
    tok={k:AutoTokenizer.from_pretrained(path,local_files_only=True) for k,path in locations.items()}
    texts=[serialize(r) for r in rows]
    inputs=[tok['base'].encode(t,add_special_tokens=False) for t in texts]
    assert all(tok['sft'].encode(t,add_special_tokens=False)==ids for t,ids in zip(texts,inputs))
    letter={a:tok['base'].encode(a,add_special_tokens=False)[0] for a in 'AB'}
    assert all(tok[k].encode(a,add_special_tokens=False)==[idx] for k in tok for a,idx in letter.items())
    for k in tok:
        for t,ids in zip(texts,inputs):
            assert all(tok[k].encode(t+a,add_special_tokens=False)==ids+[idx] for a,idx in letter.items())
    put(D/'runtime.json',{'identity':identity,'model_paths':{k:str(s) for k,s in locations.items()},'torch':torch.__version__,
        'panel_sha256':sha(p),'input_token_ids_sha256':[digest(ids) for ids in inputs],'letter_ids':letter,
        'parameter_update':False,'reasoning':'same explicit Qwen3 chat serialization with empty closed think section for both models',
        'greedy':'unconstrained all-vocabulary generation; up to 80 tokens, no sampling; original phrasing, both positions, diagnostic states only'})
    allrows=[]

    for label,path in locations.items():
        state(R,'running','evaluate_'+label+'_model',model=path.name)
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        tok[label].padding_side='left'
        result=[]
        for begin in range(0,len(rows),8):
            ix=list(range(begin,min(begin+8,len(rows))))
            batch=tok[label].pad({'input_ids':[inputs[i] for i in ix]},padding=True,return_tensors='pt').to('cuda')
            position_ids=batch.attention_mask.long().cumsum(-1)-1;position_ids.masked_fill_(batch.attention_mask==0,0)
            logits=model(**batch,position_ids=position_ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
            lps=logits.log_softmax(-1).cpu()
            for n,j in enumerate(ix):
                rr=rows[j];lp={a:float(lps[n,idx]) for a,idx in letter.items()}
                sem_odds=(lp['A']-lp['B'])*(1 if rr['order'][0]==0 else -1)
                r={k:rr[k] for k in ('id','task','case','form','order','truth')}
                r.update(model=label,input_sha256=digest(inputs[j]),logp=lp,log_odds_action0=sem_odds,
                         ab_mass=math.exp(lp['A'])+math.exp(lp['B']),argmax_token=int(lps[n].argmax()))
                result.append(r)
            progress(R,begin+len(ix)+(len(rows) if label=='sft' else 0),2*len(rows),'score_fixed_choices')
        indices=[i for i,r in enumerate(rows) if r['case']!='hidden' and r['form']==0]
        for start in range(0,len(indices),5):
            ix=indices[start:start+5];batch=tok[label].pad({'input_ids':[inputs[j] for j in ix]},padding=True,return_tensors='pt').to('cuda')
            outputs=model.generate(**batch,do_sample=False,max_new_tokens=80,use_cache=True,pad_token_id=tok[label].pad_token_id)
            for j,tail in zip(ix,outputs[:,batch.input_ids.shape[1]:]):
                output=tok[label].decode(tail.tolist(),skip_special_tokens=True)
                letter_choice=first(output);semantic=None if not letter_choice else rows[j]['order']['AB'.index(letter_choice)]
                result[j].update(greedy_response=output,greedy_action=semantic)
        put(D/(label+'-scores.json'),{'rows':result,'completed_at':now(),'checkpoint':path.name})
        allrows.extend(result)
        del batch,model,outputs;gc.collect();torch.cuda.empty_cache()
    tmp=D/'predictions.tmp'
    with tmp.open('w') as f:
        for r in allrows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    os.replace(tmp,D/'predictions.jsonl')
    state(R,'running','gpu_results_ready')
if __name__=='__main__':main()

