"""Generate with HF directly from archived prompt IDs, without an API parser."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

NAME = 'thinking-tag-direct-model'
D = run_path(NAME)
S = run_path('behavior-native-parser-sampling')
BASE = ROOT.parent.parent/'.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'
PANEL = {'monorepo-changelog-cli--s02--c003': [5,6,7,8],
         'bash-log-processor-fix--s02--c002': [1,3,6,8],
         'pandas-etl--s04--c003': [1,5,9,13]}
CAP = 192


def register():
    if not (D/'run.json').exists():
        refs = {k:[{'path':str(p.relative_to(ROOT)), 'sha256':sha(p), 'seed':get(p)['metadata']['seed']}
                   for p in (S/'samples'/k/f's{i:02d}.json' for i in repeats)]
                for k,repeats in PANEL.items()}
        model = ROOT/get(run_path('assets')/'result.json')['model_path']
        old = get(model/'generation_config.json')
        put(D/'panel.json',{'prompt_controls':'Monorepo exact source: remove the three leaked assistant openings, versus remove three nearby whitespace tokens with the same length change. Transcript text otherwise identical.','refs':refs,'cap':CAP,'base':BASE.name,'checkpoint':model.name,
                           'temperature':0.75,'top_p':old['top_p'],'top_k':old['top_k'],'eos':old['eos_token_id']})
        put(D/'run.json',{'schema_version':1,'id':NAME,'created_at':now(),'status':'planned','kind':'analysis',
            'title':'LoRIF · 用 Transformers 直接生成复验重复思考标签',
            'parameters':{'freeze':f'runs/{NAME}/panel.json','model_revision':CONFIG['model_revision'],
                          'input':'Exact archived vLLM prompt IDs; direct Transformers with independently generated output IDs'},
            'sources':{k:f'runs/{NAME}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
            'artifacts':[{'label':l,'path':f'runs/{NAME}/{a}'} for l,a in
                         [('原始 prompt 引用和参数','panel.json'),('实际生成 token 和原始标签处 logits','evidence.json'),('结果与样例','REPORT.md')]]})
        state(NAME,'planned','registered_before_native_forward')


def tags(tokens):
    marks=[(i,t) for i,t in enumerate(tokens) if t in (151667,151668)]
    first=next((i for i,t in marks if t==151668),len(tokens))
    return {'positions':marks,'double_open':sum(t==151667 and i<first for i,t in marks)>1,
            'empty_then_open':tokens[:5]==[151667,271,151668,271,151667],
            'opens_after_close':any(t==151667 and i>first for i,t in marks)}


def compute():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from attribution_compat import require_cuda_profile
    identity=require_cuda_profile('turn-h200')
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    cfg=get(D/'panel.json')
    cold=ROOT/get(run_path('assets')/'result.json')['model_path'];tok=AutoTokenizer.from_pretrained(cold,local_files_only=True)
    assert tok.decode([151667,271,151668],skip_special_tokens=False)=='<think>\\n\\n</think>'.replace('\\n','\n')
    generation=GenerationConfig(do_sample=True, max_new_tokens=CAP, temperature=cfg['temperature'],
                    top_p=cfg['top_p'],top_k=cfg['top_k'],eos_token_id=cfg['eos'],pad_token_id=151643)
    results=[]
    for marker,model_path in [('coldstart',cold),('base',BASE)]:
        state(NAME,'running','direct_transformers_'+marker)
        model=AutoModelForCausalLM.from_pretrained(model_path,local_files_only=True,dtype=torch.bfloat16,
                  device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
        for context,refs in cfg['refs'].items():
            dst=D/f'{marker}-{context}.json'
            if not dst.exists():
                outputs=[]
                with torch.inference_mode():
                    for j,ref in enumerate(refs):
                        src=ROOT/ref['path'];assert sha(src)==ref['sha256']
                        old=get(src);ids=old['native']['prompt_token_ids'];target=old['native']['completion_token_ids']
                        assert hashlib.sha256(json.dumps(ids).encode()).hexdigest()==old['metadata']['prompt_ids_sha256']
                        t=torch.tensor([ids],device='cuda');torch.manual_seed(ref['seed'])
                        seq=model.generate(t,attention_mask=torch.ones_like(t),use_cache=True,generation_config=generation)[0,len(ids):].tolist()
                        item={'source':ref,'prompt_length':len(ids),'output':seq,'raw':tok.decode(seq,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                              'tags':tags(seq),'archived_tags':tags(target)}
                        if j==0:
                            oldt=target[:CAP];pos=[i for i,x in enumerate(oldt) if x in (151667,151668)]
                            hidden=model.model(input_ids=torch.tensor([ids+oldt],device='cuda'),use_cache=False).last_hidden_state[0]
                            l=model.lm_head(hidden[[len(ids)+i-1 for i in pos]]).float().log_softmax(-1)
                            item['actual_token_at_archived_positions']=[
                                {'position':i,'actual_id':oldt[i],'probability':float(r[oldt[i]].exp()),
                                 'rank':int((r>r[oldt[i]]).sum())+1,'open_probability':float(r[151667].exp()),
                                 'close_probability':float(r[151668].exp())} for i,r in zip(pos,l)]
                            del hidden,l
                        if 'monorepo' in context:
                            markers=[i for i,x in enumerate(ids) if x==151667]
                            assert markers==[1419,2170,2600] and 151668 not in ids
                            # The same number of deletions in the same historical assistant areas.
                            whitespace=[]
                            for pos in markers:
                                pool=[i for i in range(max(0,pos-6),min(len(ids),pos+7))
                                      if ids[i] in (198,271,1022,1406)]
                                if not pool:
                                    raise ValueError('Expected archived whitespace near every leaked tag')
                                whitespace.append(min(pool,key=lambda i:abs(i-pos)))
                            item['prompt_controls']={}
                            for name,removed in [('drop_leaked_opens',markers),('drop_nearby_whitespace',whitespace)]:
                                new_ids=[x for i,x in enumerate(ids) if i not in removed]
                                tt=torch.tensor([new_ids],device='cuda')
                                torch.manual_seed(ref['seed'])
                                alt=model.generate(tt,attention_mask=torch.ones_like(tt),use_cache=True,
                                                   generation_config=generation)[0,len(new_ids):].tolist()
                                item['prompt_controls'][name]={'removed':[[i,ids[i]] for i in removed],
                                    'prompt_ids_sha256':hashlib.sha256(json.dumps(new_ids).encode()).hexdigest(),
                                    'tags':tags(alt),'output':alt,
                                    'raw':tok.decode(alt,skip_special_tokens=False,clean_up_tokenization_spaces=False)}
                        outputs.append(item)
                put(dst,{'hardware':identity,'checkpoint':marker,'context':context,'outputs':outputs})
            results.append(get(dst))
            progress(NAME,len(results),2*len(cfg['refs']),'checkpoint_context_groups')
        del model
        torch.cuda.empty_cache()
    put(D/'evidence.json',results)
    lines=['# 不通过 vLLM 的直接原始模型采样','','原样送入已保存的 prompt IDs，每份输出最多 192 个 token。Transformers 自己采样，全程不调用服务器、reasoning parser、工具执行或文本拼接。','',
           '| 模型 | 前缀 | 样本 | 第一次闭合前连开 | 空块后重开 | 闭合后重开 |','|---|---|---:|---:|---:|---:|']
    total={}
    for x in results:
        t=total.setdefault(x['checkpoint'],Counter());n=len(x['outputs'])
        fields=['double_open','empty_then_open','opens_after_close']
        nums=[sum(o['tags'][k] for o in x['outputs']) for k in fields]
        t.update(dict(zip(fields,nums)));t['n']+=n
        lines.append(f"| {x['checkpoint']} | {x['context']} | {n} | "+' | '.join(map(str,nums))+' |')
    lines+=['','## 截图 s05 的标签在独立前向中的条件概率','','| 模型 | 生成位置（从0起） | 原始 ID | 概率 | 排名 |',
            '|---|---:|---:|---:|---:|']
    for x in results:
        if 'monorepo' not in x['context']:continue
        for y in x['outputs'][0]['actual_token_at_archived_positions']:
            lines.append(f"| {x['checkpoint']} | {y['position']} | {y['actual_id']} | {y['probability']:.3%} | {y['rank']} |")
    lines+=['','## 只改同一个 monorepo prompt 中的三个历史 token','',
            '| 模型 | 条件 | 样本数 | 第一次闭合前连开 | 空块后重开 | 闭合后重开 |',
            '|---|---|---:|---:|---:|---:|']
    for x in results:
        if 'monorepo' not in x['context']:continue
        for mode in ('drop_leaked_opens','drop_nearby_whitespace'):
            tuples=[r['prompt_controls'][mode]['tags'] for r in x['outputs']]
            nums=[sum(a[k] for a in tuples) for k in ('double_open','empty_then_open','opens_after_close')]
            lines.append(f"| {x['checkpoint']} | {mode} | {len(tuples)} | "+' | '.join(map(str,nums))+' |')
    lines+=['','原样本的条件概率与自然生成分别报告。不同后端的抽样和数值实现可能不同，重复种子不要求生成完全相同。','',
            '[逐条实际 token、解码和 logits](evidence.json) · [事先固定的输入面板](panel.json)']
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(NAME,{'metrics':{f'{model}_{k}':v for model,counts in total.items() for k,v in counts.items()},'report':'REPORT.md'})


def submit():
    from supervise import jobs,call
    stage='lorif-think-direct-1204'
    if stage in jobs() or (D/'complete.json').exists():return
    argv=get(run_path('sft-environment-to-action')/'attempts/lorif-ground-next-1204.json')['command']
    argv[argv.index('--name')+1]=stage
    argv=argv[:argv.index('--command')]+['--command','--','/bin/bash',str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1),
                                          NAME,'thinking_tag_direct_model.py','compute']
    m=get(D/'run.json');m['job']={'provider':'runai','name':stage,'namespace':'runai-cvlab-shuli'}
    put(D/'run.json',m);put(D/'attempts'/f'{stage}.json',{'command':argv,'at':now()})
    print(call(argv,90));state(NAME,'queued','submitted')


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='compute':
        compute()
    else:
        register()
        if mode=='submit':
            submit()

