"""Greedy native-style deliberation for the same paired decisions, saved verbatim."""
import gc,json,re,sys
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from common import ROOT,get,put,run_path,progress,state,now
from attribution_compat import require_cuda_profile
from next_action_extra_admin import NAT
from sft_environment_model import BASE,AFTER
D=run_path(NAT)

def classify(raw):
    visible=raw.split('</think>')[-1] if '</think>' in raw else ('' if '<think>' in raw else raw)
    final=re.search(r'(?im)^\s*FINAL:\s*([AB])\s*[.!]?\s*\Z',visible)
    tail=visible.strip().split('\n')[-1] if visible.strip() else ''
    soft=final or re.search(r'(?i)(?:^|\b(?:option|choice|repair|answer)\s*(?:is|:)?\s*|\bchoose\s+)([AB])\b[\s.*:)\-!]*$',tail.strip().strip('*'))
    return final[1].upper() if final else None,soft[1].upper() if soft else None
def template(row):
    return '<|im_start|>system\n'+row['system']+'<|im_end|>\n<|im_start|>user\n'+row['user']+'<|im_end|>\n<|im_start|>assistant\n'

@torch.inference_mode()
def main():
    identity=require_cuda_profile('turn-h200');torch.manual_seed(1204);torch.set_num_threads(4)
    plan=get(D/'panel.json');rows=plan['prompts'];assert len(rows)==20
    tks={k:AutoTokenizer.from_pretrained(m,local_files_only=True) for k,m in [('base',BASE),('sft',AFTER)]}
    ids=[tks['base'].encode(template(r),add_special_tokens=False) for r in rows]
    assert all(z==tks['sft'].encode(template(r),add_special_tokens=False) for r,z in zip(rows,ids))

    allrows=[]
    for k,mp in [('base',BASE),('sft',AFTER)]:
        f=D/(k+'-responses.json')
        if f.exists():allrows.extend(get(f)['rows']);continue
        tk=tks[k];tk.padding_side='left';model=AutoModelForCausalLM.from_pretrained(mp,local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
        eos=model.generation_config.eos_token_id;eos={eos} if isinstance(eos,int) else set(eos)
        partial=[]
        for start in range(0,len(rows),5):
            ix=list(range(start,min(start+5,len(rows))));batch=tk.pad({'input_ids':[ids[i] for i in ix]},padding=True,return_tensors='pt').to('cuda')
            outputs=model.generate(**batch,do_sample=False,max_new_tokens=plan['max_new_tokens'],use_cache=True,pad_token_id=tk.pad_token_id)
            for i,v in zip(ix,outputs[:,batch['input_ids'].shape[1]:]):
                seq=v.tolist();stop=next((j for j,x in enumerate(seq) if x in eos),len(seq));generated=seq[:stop]
                raw=tk.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False);strict,loose=classify(raw)
                item={a:rows[i][a] for a in ['id','task','case','order','truth','form']}
                item.update(model=k,output=raw,generated_tokens=len(generated),truncated=stop==len(seq) and len(seq)==plan['max_new_tokens'],strict=strict,loose=loose)
                for mode,value in [('strict',strict),('loose',loose)]:
                    item[mode+'_action']=None if value is None else rows[i]['order']['AB'.index(value)]
                partial.append(item)
            progress(NAT,start+len(ix)+(20 if k=='sft' else 0),40,'native_deliberation',model=k)
        put(f,{'rows':partial,'at':now(),'checkpoint':mp.name,'hardware':identity});allrows.extend(partial)
        del model,batch,outputs;gc.collect();torch.cuda.empty_cache()
    with (D/'responses.jsonl').open('w') as f:
        for r in allrows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    state(NAT,'running','native_outputs_ready')
if __name__=='__main__':main()

