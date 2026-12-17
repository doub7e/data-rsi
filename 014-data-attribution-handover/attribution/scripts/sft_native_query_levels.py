"""Replay previously frozen native query targets identically on both checkpoints."""
from common import run_path,get,put,sha
def evaluate(model,tok,tag,dest):
    import torch
    import torch.nn.functional as F
    cases=[('behavior-scale-all-draws-attribution','full__hard_rejection__mean'),
           ('behavior-scale-format-attribution','action__python_heredoc__mean'),
           ('outcome-field-selection-attribution','action__natural__mean'),
           ('async-dispatch-attribution','action__discard_vs_await__mean')]
    before=run_path('top-readback-query-whitespace')
    rows=[];coeffs={}
    for src,key in cases:
        d=run_path(src);scope=get(d/'scope-plan.json')
        g=next(c for c in scope['aggregates'] if c['id']==key)
        qk=src+'/'+key
        coeffs[qk]=g['weights']
        for r in get(d/'query-tokens.json')['queries']:
            w=g['weights'].get(r['id'])
            if w:
                rows.append((qk,r,w,r['scopes'][g['scope']]))
    for r in get(before/'query-tokens.json')['queries']:
        rows.append(('s06_layout',r,1,r['scopes']['full']))
    out=[]
    with torch.inference_mode():
        for source,r,w,spans in rows:
            a=r['target_start'];end=spans[-1][1];ids=torch.tensor(r['ids'][:end],device='cuda')[None]
            h=model.model(input_ids=ids,use_cache=False).last_hidden_state[0]
            pos=[j for l,b in spans for j in range(l,b)]
            sel=torch.tensor(pos,device='cuda');vectors=h[sel-1];ys=ids[0,sel]
            nll=torch.cat([F.cross_entropy(model.lm_head(x).float(),y,reduction='none') for x,y in zip(vectors.split(160),ys.split(160))]).double().cpu().tolist()
            n=len(nll);first=sum(z for j,z in zip(pos,nll) if j<a+2)
            row={'source':source,'id':r['id'],'weight':w,'n':n,'all':sum(nll)/n,'first_two_contribution':first/n,
                 'rest_contribution':(sum(nll)-first)/n,'first_target_ids':r['ids'][a:a+2],'first_token_losses':nll[:2]}
            pref=r['ids'][a:a+7];open_id=tok.convert_tokens_to_ids('<think>')
            if open_id in pref:
                idx=a+pref.index(open_id)
                if idx<len(h):
                    logits=model.lm_head(h[idx:idx+1]).float().log_softmax(-1)[0]
                    row['after_open_logp']={text:float(logits[tok.encode(text,add_special_tokens=False)[0]]) for text in ('I','\n','The','Let')}
            out.append(row)
    put(dest/(tag+'-native-queries.json'),{'rows':out,'weights':coeffs,'code_control':'native immutable target spans and original weights; all metrics NLL in nats; original denominator retained when reporting first two and rest'})

