"""Evaluate frozen dispatch gradients against score-independent observed outcomes."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from common import get,put,run_path


def auc(scores,y):
    y=np.asarray(y,dtype=bool)
    a=int(y.sum());b=len(y)-a
    if not a*b:return None
    vals,inv,cnt=np.unique(scores,return_inverse=True,return_counts=True)
    ranks=np.cumsum(cnt)-.5*(cnt-1)
    return float((ranks[inv][y].sum()-a*(a+1)/2)/(a*b))


def group_stats(scores,label,keys,source,opportunity):
    order=np.argsort(-scores,kind='stable')
    def tail(points):
        seen=set();out=[]
        for i in points:
            if source[i] in seen:continue
            seen.add(source[i]);out.append({'id':int(keys[i]),'row':int(source[i]),'positive':bool(label[i]),'score':float(scores[i])})
            if len(out)==12:break
        return out
    num=0.;pairs=0
    for count in np.unique(opportunity):
        ix=np.flatnonzero(opportunity==count);ys=label[ix];p=int(ys.sum());n=len(ys)-p
        if n*p:
            num+=auc(scores[ix],ys)*n*p;pairs+=n*p
    return {'n':len(keys),'n_positive':int(label.sum()),'sources_positive':len(set(source[label].tolist())),
          'auc':auc(scores,label),'exposure_matched_auc':num/pairs if pairs else None,'matched_pairs':pairs,
          'top12_unique':tail(order),'bottom12_unique':tail(order[::-1]),
          'first_raw_positive_rank':int(np.flatnonzero(label[order])[0])+1 if label.any() else None}


def run(r):
    H=r.endswith('attribution');d=run_path(r);db=run_path('async-dispatch-corpus')
    if not (db/'warning-excerpts.json').exists():raise FileNotFoundError('warning provenance not ready')
    scores=np.load(d/'scores.npz',allow_pickle=False)
    keys=scores['turn_index' if H else 'trajectory_index']
    ids={int(k):i for i,k in enumerate(keys)}
    n=len(keys);types=('warning','known_await','scheduling','put_nowait','strict_discard')
    event={f:np.zeros(n,dtype=bool) for f in types};op=np.zeros(n,dtype=int);lex=np.zeros(n);markers=np.zeros(n);src=np.full(n,-1)
    if H:
        import json
        with (run_path('prepare')/'turns.jsonl').open() as rd:
            for l in rd:
                row=json.loads(l)
                if row['index'] in ids:src[ids[row['index']]]=row['row']
                if row['index']>int(keys.max()):break
        hsrc=set(src.tolist())
    else:
        src=keys.copy()
        import json
        snapshot=get(run_path('behavior-scale-format-attribution')/'index-snapshot.json')
        retained={i for q in snapshot['shards'] for i in range(q['start'],q['end'])}
        hsrc=set();max_id=max(retained)
        with (run_path('prepare')/'turns.jsonl').open() as rd:
            for l in rd:
                row=json.loads(l)
                if row['index'] in retained:hsrc.add(row['row'])
                if row['index']>max_id:break
    assert min(src)>=0
    for x in get(db/'async-opportunities.json'):
        k=x['turn'] if H else x['row']
        if k not in ids:continue
        i=ids[k];op[i]+=1;lex[i]+=x['await_tokens'];markers[i]+=x['async_markers']
        event['scheduling'][i]|=x['schedule'];event['put_nowait'][i]|=x['nowait']
    for x in get(db/'matches.json'):
        k=x['turn'] if H else x['source_row']
        if k not in ids:continue
        i=ids[k];event['warning'][i]|=bool(x['observed_warning_names'])
        event['known_await'][i]|=any(t['handling']=='awaited' for t in x['events'])
        event['strict_discard'][i]|=any(t['handling']=='discarded' for t in x['events'])
    pools={'all':np.ones(n,dtype=bool),'async':(op>0)|event['warning']}
    if not H:
        held=~np.isin(src,list(hsrc));pools.update({'heldout':held,'heldout_async':held&pools['async']})
    out={}
    for pi,mask in pools.items():
        if not mask.any():continue
        yy={k:v[mask] for k,v in event.items()}
        panel={}
        for k in types:
            by={}
            for method in ('lorif','dot'):
                for qi,q in enumerate(scores['query_id'].tolist()):
                    v=scores[method][qi][mask]
                    by[method+'/'+q]=group_stats(v,yy[k],keys[mask],src[mask],op[mask])
            by['lexical/await_mentions']=group_stats(lex[mask],yy[k],keys[mask],src[mask],op[mask])
            by['lexical/async_markers']=group_stats(markers[mask],yy[k],keys[mask],src[mask],op[mask])
            panel[k]=by
        out[pi]=panel
    put(d/'semantic-retrieval.json',out)
    primary='lorif/action__discard_vs_await__mean'
    lines=['# 固定队列回复的预条件归因','',
      '正分侧采用模型原先的直接丢弃协程，负分侧采用同一行插入 await。下列为原始有符号 AUROC；以正确等待为标签时低分方向的识别率是 1−AUROC。H200 的单位为训练 turn，B300 为整条轨迹。async 条件集只含观察到异步命令或真实警告的单位。','',
      '|样本池|标签|分母|命中|源行数|有符号 AUROC|机会数匹配 AUROC|正尾/负尾各12命中|第一条正例排名|','|---|---|---:|---:|---:|---:|---:|---|---|']
    for pi,panel in out.items():
        for label,by in panel.items():
            q=by[primary]
            top=sum(x['positive'] for x in q['top12_unique']);bottom=sum(x['positive'] for x in q['bottom12_unique'])
            fmt=lambda a:'—' if a is None else f'{a:.3f}'
            lines.append(f"|{pi}|{label}|{q['n']}|{q['n_positive']}|{q['sources_positive']}|{fmt(q['auc'])}|{fmt(q['exposure_matched_auc'])}|{top}/{bottom}|{q['first_raw_positive_rank'] or '—'}|")
    lines+=['','训练动作的静态代码中没有一个样本满足已预先限定的严格直接丢弃标准。真实 RuntimeWarning 可以通过运行已有项目或故意设计的失败测试出现；它本身不能判断训练作者写错了调用。','',
            '[全部方向、原始点积、词频对照及头尾具体编号](semantic-retrieval.json) · [实际训练警告发生位置](../async-dispatch-corpus/warning-excerpts.json)']
    (d/'REPORT.md').write_text('\n'.join(lines)+'\n')
    result=get(d/'result.json')
    result['metrics']['actual_warning_sources']=out['all']['warning'][primary]['sources_positive']
    result['metrics']['explicit_discard_sources']=out['all']['strict_discard'][primary]['sources_positive']
    result['metrics']['action_warning_auc']=out['all']['warning'][primary]['auc']
    result['evaluation']='semantic-retrieval.json'
    put(d/'result.json',result)
    print(r,[(p,q['warning'][primary]['n_positive'],q['warning'][primary]['auc']) for p,q in out.items()])


if __name__=='__main__':run(sys.argv[1])

