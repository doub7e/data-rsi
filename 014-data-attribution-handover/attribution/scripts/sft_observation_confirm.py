"""Independent complete follow-up on the eligible source rows outside the first 48."""
import json,sys,shlex
from collections import defaultdict
import re
from common import CONFIG,ROOT,run_path,get,put,sha,now,state,progress,finish
NAME='sft-observation-confirmation';D=run_path(NAME)
def register():
    if (D/'run.json').exists():return
    m=get(run_path('sft-environment-to-action')/'run.json');m.update(id=NAME,title='SFT 前后真实状态依赖 · 其余所有可比来源与代码正文',created_at=now(),status='planned')
    m.pop('job',None)
    m['parameters']={'pre_sft':'Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218','sft':CONFIG['model_revision'],
        'source_filter':'Identical to primary; include all eligible training source rows omitted from the 48-source first panel, one frozen pair per source',
        'primary':'paired observation swap on actual thought/plan/command, and paired thought swaps on command, including equal token length and non-copied tokens'}
    m['sources']={k:f'runs/{NAME}/{v}.json' for k,v in [('results','result'),('status','state'),('progress','progress')]}
    m['artifacts']=[{'label':'预先冻结的确认规则','path':f'runs/{NAME}/PROTOCOL.md'},{'label':'完整结果','path':f'runs/{NAME}/REPORT.md'}]
    put(D/'run.json',m);state(NAME,'planned','registered_before_model_outcomes')
    (D/'PROTOCOL.md').write_text('在读取首批模型比较结果前冻结。沿用完全相同的前一次实际命令、不同工具输出且下一动作也不同的配对要求；纳入符合要求且没有入选最初48个来源的全部源行，不按模型损失、主题或实际偏好挑选。测两 checkpoint 的原始观察/错配观察、真实/错配 thought；双向等长文本摘取和仅变思考换行作为对照，单列不直接复制任一观察三连token的部分。额外分别测实际命令首行、有明确 heredoc 程序时的代码正文、及思考首16 token后的内容。可比源行及回合来自用于 SFT 的公开语料，因此只检验该数据分布的状态依赖；独立任务的行动正确性由单独验证。\\n')
def prepare():
    import pyarrow.parquet as pq
    from sft_thought_census import eligible_pairs
    from sft_thought_segments import observation,commands
    parent=get(run_path('sft-environment-to-action')/'pairs.json')
    original={int(q['group']) for q in parent['training']};byrow=defaultdict(list)
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for l in f:
            t=json.loads(l)
            if t['row'] not in original and t['encoding']=='qwen3_nothink' and t['end']<=15000 and t['end']-t['start']<=1800:
                byrow[t['row']].append(t)
    state(NAME,'running','independent_all_eligible_source_scan')
    picked=[];idx=0
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/file['path'];assert sha(path)==file['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=24,columns=['conversations']):
            for ms in batch.column(0).to_pylist():
                tmp=[]
                for t in byrow.get(idx,[]):
                    i=t['message_index']
                    if i<2 or ms[i-1]['role']!='user' or ms[i-2]['role']!='assistant':continue
                    obs=observation(ms[i-1]['content'])
                    if obs:
                        tmp.append({'i':i,'turn':t['index'],'cmd':commands(ms[i-2]['content']),'prefix':lambda i=i:ms[:i],
                                    'target':ms[i]['content'],'header':obs[0],'body':obs[1],'file':file['path']})
                x=eligible_pairs(tmp,idx,'training') if tmp else None
                if x:x['task_label']=byrow[idx][0].get('task');picked.append(x)
                idx+=1
                if idx%600==0:progress(NAME,idx,9437,'complete_eligibility_screen')
    assert idx==9437 and len(picked)+len(original)==parent['all_source_eligibility']['training']
    picked.sort(key=lambda r:r['selection_hash'])
    assert not ({int(p['group']) for p in picked}&original)
    put(D/'pairs.json',{'training':picked,'benchmark':[],'primary_source_ids_excluded':sorted(original),'source_rows_screened':idx,
        'same_original_eligibility':parent['all_source_eligibility'],'parent_pair_sha256':sha(run_path('sft-environment-to-action')/'pairs.json')})
    progress(NAME,len(picked),len(picked),'independent_pairs_frozen');state(NAME,'planned','waiting_for_h200')

def extras(raw,offsets,labels,spans):
    import numpy as np
    n=len(raw);c=np.zeros(max(n,1),dtype=np.uint8)
    for k,a,b in spans:
        if k!='command' or b<=a:continue
        text=raw[a:b]
        try:cmd=json.loads('"'+text+'"')
        except ValueError:continue
        # JSON escapes encode physical newlines; skip a quoted backslash like backslash-backslash-n.
        boundaries=[]
        for hit in re.finditer(r'\\(?:u[0-9a-fA-F]{4}|.)',text):
            if hit[0] in (r'\n',r'\u000a',r'\u000A'):boundaries.append((a+hit.start(),a+hit.end()))
        first=boundaries[0][0] if boundaries else b
        c[a:first]=1
        if not boundaries:continue
        c[boundaries[0][1]:b]=2
        lines=cmd.split('\n')
        h=re.search(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?\s*$",lines[0])
        if h and (re.search(r'\bpython(?:3(?:\.\d+)?)?\s+(?:-\s+)?<<',lines[0])
                  or re.search(r'\b(?:cat|tee)\b.*\.(?:py|sh|bash|js|ts|go|rb)(?:[\'"\s]|$)',lines[0])):
            last=next((i for i,l in enumerate(lines[1:],1) if l.strip()==h[1]),None)
            if last and len(boundaries)>=last:c[boundaries[0][1]:boundaries[last-1][0]]=3
    offsets=np.asarray(offsets);mid=np.clip((offsets[:,0]+offsets[:,1]-1)//2,0,len(c)-1)
    v=c[mid];v[labels!=4]=0
    return v

def generate_items(tok,tpl,srcpair,tables):
    import numpy as np
    from sft_environment_model import fingerprint,copied_indices
    from prepare_turns import encode
    from sft_thought_segments import segments,token_labels,substitute
    from sft_equal_context import equalize
    group=srcpair['group'];group_items=[]
    for i in (0,1):
        r,alt=srcpair['pair'][i],srcpair['pair'][1-i]
        target=r['target'];swapped=substitute(target,alt['target'],['thought'])
        if swapped is None:raise ValueError('unmatched_thought')
        layout=target
        for k,a,b in sorted(segments(target)[0],key=lambda z:-z[1]):
            if k=='thought':layout=layout[:a]+'\n'+layout[a:b]+'\n'+layout[b:]
        rows={}
        for v,raw,wrong in [('actual',target,False),('obs',target,True),('thought',swapped,False),('layout_only',layout,False)]:
            prefix=r['prefix'] if not wrong else r['prefix'][:-1]+[{**r['prefix'][-1],'content':r['header']+alt['body']}]
            ids,ss,mode=encode(tok,tpl,prefix+[{'role':'assistant','content':raw}]);j,a,b=ss[-1]
            assert j==len(prefix) and b==len(ids) and mode=='qwen3_nothink'
            if b>CONFIG['sequence_limit']:raise ValueError('over_40960')
            if v=='actual':
                import hashlib
                t=tables[r['turn']]
                h=hashlib.sha256(np.asarray(ids,dtype='<i4').tobytes());h.update(a.to_bytes(8,'little'))
                assert h.hexdigest()==t['fingerprint']
            text=tok.decode(ids[a:],skip_special_tokens=False,clean_up_tokenization_spaces=False)
            rep=tok(text,return_offsets_mapping=True,add_special_tokens=False)
            if list(rep['input_ids'])!=ids[a:]:raise ValueError('nonroundtrip')
            labs,spans,_=token_labels(text,rep['offset_mapping'])
            row={'key':('train',group,i,v),'ids':ids,'start':a,'labels':labs,'hash':fingerprint(ids),'extra':extras(text,rep['offset_mapping'],labs,spans),
                 'copied':copied_indices(tok,ids[a:],[r['body'],alt['body']]),'command_type':srcpair['command_type']}
            rows[v]=row
        for v,rr in rows.items():
            if not np.array_equal(np.asarray(rows['actual']['ids'][rows['actual']['start']:])[rows['actual']['labels']==4],np.asarray(rr['ids'][rr['start']:])[rr['labels']==4]):
                raise ValueError('command_tokens_not_identical')
        group_items.extend(rows.values())
        for part in ('obs','thought'):
            fixed=equalize(rows['actual'],rows[part],part)
            # Keep only exact command labels from the unmodified original target in prefix-aligned views.
            for new,old in zip(fixed,[rows['actual'],rows[part]]):
                v=np.zeros(len(new['labels']),dtype=np.uint8);v[new['labels']==4]=old['extra'][old['labels']==4];new['extra']=v
            group_items.extend(fixed)
    return group_items

def run():
    import numpy as np,torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from attribution_compat import require_cuda_profile
    from sft_environment_model import BASE,AFTER
    from sft_thought_segments import CLASSES
    gpu=require_cuda_profile('turn-h200')
    tok=AutoTokenizer.from_pretrained(AFTER,local_files_only=True);bt=AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    assert bt.get_vocab()==tok.get_vocab();tpl=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    pairs=get(D/'pairs.json')['training'];ids={r['turn'] for g in pairs for r in g['pair']}
    lookup={}
    with (run_path('prepare')/'turns.jsonl').open() as fp:
        for l in fp:
            t=json.loads(l)
            if t['index'] in ids:lookup[t['index']]=t
    assert len(lookup)==len(ids);sig=sha(D/'pairs.json')
    put(D/'runtime.json',{'gpu':gpu,'before':BASE.name,'after':AFTER.name,'pairs_sha':sig,'input':'same frozen training template, matched observation and alternate reasoning'})
    for tag,path in [('before',BASE),('after',AFTER)]:
        state(NAME,'running','heldout_sources_'+tag)
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':'cuda:0'},local_files_only=True)
        model.eval();model.config.use_cache=False
        from sft_native_query_levels import evaluate
        evaluate(model,tok,tag,D)
        out=D/(tag+'-sources');out.mkdir(exist_ok=True)
        for j,pair in enumerate(pairs):
            outfile=out/(str(pair['group'])+'.json')
            if outfile.exists() and get(outfile)['signature']==sig:continue
            try:items=generate_items(tok,tpl,pair,lookup);error=None
            except ValueError as e:items=[];error=str(e)
            results=[]
            with torch.inference_mode():
                for r in items:
                    xx=torch.tensor(r['ids'],device='cuda')[None];aa=r['start']
                    h=model.model(input_ids=xx,use_cache=False).last_hidden_state[0,aa-1:-1]
                    ce=torch.cat([F.cross_entropy(model.lm_head(u).float(),v,reduction='none') for u,v in zip(h.split(160),xx[0,aa:].split(160))]).double().cpu().numpy()
                    lab=r['labels'];extra=r['extra'];assert len(ce)==len(lab) and np.isfinite(ce).all()
                    masks={k:lab==i for i,k in enumerate(CLASSES)}
                    thought=lab==1
                    masks.update(first_two=np.arange(len(lab))<2,thought_lead=thought&(np.cumsum(thought)<=16),
                        thought_after_16=thought&(np.cumsum(thought)>16),command_first_line=extra==1,multiline_remainder=extra>=2,
                        heredoc_program_body=extra==3,all=np.ones(len(lab),dtype=bool))
                    for k in ('thought','analysis','plan','command','thought_after_16','command_first_line','heredoc_program_body'):
                        masks[k+'_not_copied']=masks[k]&(~r['copied'])
                    loss={k:[int(v.sum()),float(ce[v].sum())] for k,v in masks.items()}
                    results.append({'i':r['key'][2],'variant':r['key'][3],'input_sha256':r['hash'],'loss':loss})
            put(outfile,{'source':pair['group'],'signature':sig,'rows':results,'skipped':error})
            if (j+1)%8==0 or j+1==len(pairs):progress(NAME,j+1,len(pairs),'independent_sources_'+tag)
        del model;torch.cuda.empty_cache()
    from sft_confirm_report import summarize
    summarize()
if __name__=='__main__':
    if sys.argv[1]=='register':register()
    elif sys.argv[1]=='prepare':prepare()
    else:run()

