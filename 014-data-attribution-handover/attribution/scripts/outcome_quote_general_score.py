from outcome_quote_general_write import *
def scores(stage,alt,turns,trajs,meta):
    b=stage.endswith('b300'); table=trajs if b else turns
    with np.load(run_path(stage)/'scores.npz',allow_pickle=False) as f:
        ids=f['trajectory_index' if b else 'turn_index'].tolist()
        names=f['query_id'].tolist();vals=f['lorif']
        assert set(ids)==set(table)
        y=np.array([bool(table[i]['quoted']) for i in ids])
        sen=np.array([bool(table[i]['sensitive_quoted']) for i in ids])
        src=np.array([table[i]['published_row'] for i in ids])
        counts=np.array([table[i].get('accepted_turns',0) if b else int(table[i]['feedback'] in AC) for i in ids])
        eh=Counter(a['published_row'] if b else a['turn'] for a in alt)
        ech=np.array([eh[i] for i in ids])
        lens=np.log(np.maximum(1,np.array([[table[i]['turns'],table[i].get('accepted_turns',0)] if b else [meta[i]['target_tokens'],meta[i]['window_tokens']] for i in ids])))
        excludes=np.array([bool(table[i]['h200_source']) if b else False for i in ids])
        records={}
        for name,v in zip(names,vals):
            fam=name.split('__')[1]
            if not name.endswith('__mean') or fam not in ('observed','sensitivity','positive','bare_sensitivity','interaction','alternative','inert'):continue
            out={}
            for pool,pool_mask in [('all',np.ones(len(ids),dtype=bool))]+([('outside_h200',~excludes)] if b else []):
                base=np.flatnonzero(pool_mask)
                ii=[ids[j] for j in base]
                yy=y[base];aa=ech[base]>0;op=counts[base]
                for subset,mask in [('accepted',op>0),('heredoc_or_other_writer',(op>0)&(yy^aa))]:
                    if not mask.any():continue
                    if np.ptp(v[base])<1e-12:
                        out[pool+'/'+subset]={'degenerate':True};continue
                    x=ranking(v[base],yy,mask,ii,src[base],lens[base],op,sen[base],'trajectory' if b else 'turn')
                    x['exclusive_controls']=int((aa&~yy).sum());x['mixed_both_styles']=int((aa&yy).sum())
                    out[pool+'/'+subset]=x
            records[name]=out
    put(D/(stage+'.json'),records)
    return records
def frozen_witnesses(results):
    h='outcome-quote-attribution';s='outcome-quote-support-attribution'
    simple=[]
    for st,k in [(h,'action__observed__mean'),(s,'action__positive__mean'),(s,'action__sensitivity__mean')]:
        if st in results:
            x=results[st][k]['all/accepted'];t=x['full_first_sensitive']['id']
            simple.append((st,k,t))
    selected={t for _,_,t in simple}
    hits={}
    for x in read(G/'opportunities.jsonl'):
        if x['turn'] in selected and x['accepted'] and x['expansion']:hits.setdefault(x['turn'],x)
    extra={};off=0
    for file in get(run_path('assets')/'result.json')['dataset_files']:
        if not hits or off>max(x['published_row'] for x in hits.values()):break
        for batch in pq.ParquetFile(ROOT/file['path']).iter_batches(batch_size=24,columns=['conversations']):
            for tid,x in hits.items():
                if off<=x['published_row']<off+len(batch):
                    ms=batch.column(0)[x['published_row']-off].as_py()
                    j=x['message_index'];dst=x['file'];short=Path(dst).name
                    assert text_hash(ms[j]['content'])==x['target_sha256']
                    later=[]
                    for k in range(j+2,min(len(ms),j+17),2):
                        txt=ms[k]['content'].split('</think>')[-1]
                        if short in txt:
                            later.append({'message_index':k,'mentions_filename':True,'supporting_sft_text_sha256':text_hash(ms[k]['content'])})
                    extra[tid]={**x,'task_title':ms[0]['content'].rsplit('Task Description:',1)[-1].strip().splitlines()[0][:170],'following_feedback_sha256':text_hash(ms[j+1]['content']),
                                'later_filename_mentions':later,'relation':'quote prevents shell-time expansion of parsed body witness; further meaning requires reading original task and command.'}
            off+=len(batch)
            if hits and off>max(x['published_row'] for x in hits.values()):break
    put(D/'sensitive-witnesses.json',{'first_by_query':simple,'rows':list(extra.values())})
def main():
    state(R,'running','read_only_broad_retrieval')
    alt=controls()
    meta={x['turn']:x for x in read(run_path('behavior-scale-all-draws-retrieval')/'corpus-labels.jsonl')}
    turns={x['turn']:x for x in read(G/'training-units.jsonl') if x['h200']}
    trajs={x['published_row']:x for x in read(G/'trajectories.jsonl')}
    assert len(turns)==19968 and len(trajs)==9437
    available=[s for s in STAGES if (run_path(s)/'scores.npz').is_file()]
    res={}
    for stage in available:
        res[stage]=scores(stage,alt,turns,trajs,meta)
        print('FINISHED',stage,flush=True)
    frozen_witnesses(res)
    put(D/'by-query.json',{'source_score_sha256':{s:sha(run_path(s)/'scores.npz') for s in available},'results':res,'missing_upstream':[s for s in STAGES if s not in available]})
    progress(R,len(available),4,'scored_available_frozen_matrices')
    print('done',available,flush=True)
if __name__=='__main__':main()
