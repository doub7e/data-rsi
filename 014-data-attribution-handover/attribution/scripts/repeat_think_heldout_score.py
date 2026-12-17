"""Verify the opening/length-controlled later-tag rank with independent seeds."""
import hashlib
import json
import os
import sys
from collections import defaultdict

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_open_control import pair_by_length

RUN = 'think-repeat-heldout-attribution'
DEST = run_path(RUN)
JOB = 'lorif-think-heldout-score-1205'
HOLD = run_path('think-repeat-heldout-sampling')
RAW = run_path('think-repeat-same-prefix-attribution')
CONTROL = run_path('think-repeat-common-opening-control')
NEW = 'heldout'
OLD = 'original'


def register():
    if (DEST/'run.json').exists():
        return
    assert (HOLD/'complete.json').is_file() and (CONTROL/'complete.json').is_file()
    put(DEST/'protocol.json',{'new_panel_sha256':sha(HOLD/'sample-evidence.json'),
                             'original_panel_sha256':sha(RAW/'query-pack.json'),
                             'method':'Peak independent seed check using only later_tags, same opening ID pairs, same original prefix, length ratio <=1.2. At least two matches per signature in each panel; equal weight across shared prefix and opening signatures.'})
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 重复 think 的后续标签归因 · 独立种子复验',
        'kind':'analysis','status':'planned','created_at':now(),
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'sampling_run':HOLD.name,'earlier_run':CONTROL.name,'training_turns':19968},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':l,'path':f'runs/{RUN}/{f}'} for f,l in [
            ('protocol.json','冻结复验协议'),('pairs.json','实际长度配对与两个面板'),
            ('scores.npz','完整全库分数'),('retrieval.json','实际召回训练回合'),('REPORT.md','复验结果'),
        ]]})
    (DEST/'attempts').mkdir(exist_ok=True)
    state(RUN,'planned','heldout_controls_frozen_before_score')


def submit():
    from supervise import call,jobs
    assert (DEST/'run.json').exists()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    argv=get(run_path('native-parser-top-mechanism')/'attempts/lorif-native-top-mech-1204.json')['command']
    argv[argv.index('--name')+1]=JOB
    argv[-1]=str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    argv.extend([RUN,'repeat_think_heldout_score.py','compute'])
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':argv})
    print(call(argv,90))
    state(RUN,'queued','submitted',job=JOB)


def build():
    from repeat_think_query_pack import ranges

    protocol=get(DEST/'protocol.json')
    assert sha(HOLD/'sample-evidence.json')==protocol['new_panel_sha256']
    assert sha(RAW/'query-pack.json')==protocol['original_panel_sha256']
    old=get(RAW/'query-pack.json')
    new=get(HOLD/'sample-evidence.json')['samples']
    contexts={r['context'] for r in new}
    groups={old['id']:j for j,old in enumerate(old['rows'])}
    bank={}
    bins=defaultdict(lambda:{True:[],False:[]})
    for row in old['rows']:
        if row['panel']!='fresh' or row['prefix_id'] not in contexts:
            continue
        bank[row['id']]={**row,'slot':groups[row['id']],'n':len(row['completion_token_ids'])}
        bins[OLD,row['prefix_id'],tuple(row['completion_token_ids'][:2])][row['behavior']].append(bank[row['id']])
    for row in new:
        shape=row['shape']
        if row['panel']!='fresh' or shape['finish']!='stop' or shape['kind'] not in ('repeat','single_nonempty'):
            continue
        source=ROOT/row['artifact']
        assert sha(source)==row['sha256']
        raw=get(source)['native']
        p,c=raw['prompt_token_ids'],raw['completion_token_ids']
        assert hashlib.sha256(json.dumps(p).encode()).hexdigest()==row['prompt_ids_sha256']
        ref=next(r for r in old['rows'] if r['prefix_id']==row['context'])
        assert p==ref['prompt_token_ids'] and row['seed']!=ref['seed']
        key=f"heldout:{row['context']}:{row['seed']}"
        bank[key]={**raw,'id':key,'seed':row['seed'],'n':len(c),'prefix_id':row['context'],
                   'scopes':ranges(c,shape),'source':row['artifact'],'source_sha256':row['sha256']}
        bins[NEW,row['context'],tuple(c[:2])][shape['kind']=='repeat'].append(bank[key])
    pairs={}
    shared=defaultdict(list)
    opens={(context,opening) for panel,context,opening in bins}
    for prefix,opening in sorted(opens):
        o,n=[pair_by_length(bins[batch,prefix,opening][True],bins[batch,prefix,opening][False]) for batch in (OLD,NEW)]
        if min(len(o),len(n))>=2:
            shared[prefix].append(opening)
            pairs[prefix,opening]=[o,n]
    assert shared
    weights={}
    evidence=[]
    for prefix,opens in sorted(shared.items()):
        for opening in opens:
            for panel,par in zip((OLD,NEW),pairs[prefix,opening]):
                w=1/(len(shared)*len(opens)*len(par))
                for r,s in par:
                    denom=(r['n']+s['n'])/2
                    weights[r['id']]=(panel,w*r['n']/denom)
                    weights[s['id']]=(panel,-w*s['n']/denom)
                evidence.append({'panel':panel,'prefix':prefix,'opening':opening,
                                 'pairs':[[r['id'],s['id'],r['n'],s['n']] for r,s in par]})
    put(DEST/'pairs.json',{'sets':evidence,'protocol_sha256':sha(DEST/'protocol.json')})
    return bank,weights,evidence


def compute():
    import numpy as np
    import torch
    from safetensors.torch import load_file,save_file
    from attribution_compat import require_attribution_compatibility,require_cuda_profile
    from behavior_scale_h200 import scoped_gradient
    from behavior_native_export_evidence import training_records
    from collect import Collector,model_and_attention
    from same_prefix_attribution import comparison,solve
    import tbv2_attribution as base

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    identity=require_cuda_profile('turn-h200')
    bank,weights,evidence=build()
    h=get(run_path('pilot')/'result.json')['projection']
    layers=h['layers']
    names=[l['name'] for l in layers]
    dims=[l['projected_input_dim']*l['projected_output_dim'] for l in layers]
    model,attention=model_and_attention()
    assert attention=='flash_attention_2'
    col=Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    outputs=torch.zeros((1,2,sum(dims)),dtype=torch.float64,device='cuda')
    cache=DEST/'elementary'
    cache.mkdir(exist_ok=True)
    state(RUN,'running','independent_native_later_tag_gradients')
    for j,(key,(panel,weight)) in enumerate(weights.items()):
        r=bank[key]
        p,c=r['prompt_token_ids'],r['completion_token_ids']
        n=len(p)
        spans=[(n+a,n+b) for a,b in r['scopes']['later_tags']]
        if panel==OLD:
            path=RAW/'elementary'/f"{r['slot']:04d}.safetensors"
            proof=get(path.with_suffix('.json'))
            assert proof['id']==key and proof['file_sha256']==sha(path)
            v=load_file(str(path))['scopes'][2]
        else:
            path=cache/f'{j:03d}.safetensors'
            stamp=path.with_suffix('.json')
            if path.is_file() and stamp.is_file():
                assert get(stamp)=={'id':key,'source_sha256':r['source_sha256'],'file_sha256':sha(path)}
                v=load_file(str(path))['later_tags']
            else:
                v=torch.zeros(sum(dims))
                if spans:
                    v,_=scoped_gradient(model,col,{'ids':p+c},spans,names)
                    v=v*sum(b-a for a,b in spans)/len(c)
                tmp=path.with_suffix('.partial')
                save_file({'later_tags':v},str(tmp))
                os.replace(tmp,path)
                put(stamp,{'id':key,'source_sha256':r['source_sha256'],'file_sha256':sha(path)})
        outputs[0,int(panel==NEW)].add_(v.cuda(),alpha=weight)
        if (j+1)%4==0 or j+1==len(weights):
            progress(RUN,j+1,len(weights),'independent_native_later_tag_gradients')
    for handle in col.handles:
        handle.remove()
    del model,col
    torch.cuda.empty_cache()
    base.RUN,base.DEST=RUN,DEST
    shards,ids=base.index_snapshot()
    assert len(ids)==19968
    factors=base.stage_factors(shards,layers,len(ids),h['turns_ledger_sha256'])
    cv=get(run_path('behavior-native-parser-attribution')/'curvature-summary.json')
    exact,dot,checks=solve(RUN,outputs,dims,layers,ids,factors,cv)
    np.savez_compressed(DEST/'scores.partial.npz',turn_index=ids,group=[OLD,NEW],exact=exact[0],dot=dot[0])
    os.replace(DEST/'scores.partial.npz',DEST/'scores.npz')
    r1,r2=[np.argsort(-x,kind='stable') for x in exact[0]]
    ctrl={k:ids[k] for k in set(r1[:10])|set(r2[:10])|set(r2[-10:])}
    raw=dict(training_records(set(ctrl.values())))
    put(DEST/'retrieval.json',{'rows':raw,'heads':{p:[ids[k] for k in r[:10]]
                                               for p,r in [(OLD,r1),(NEW,r2)]}})
    stats=comparison(*exact[0])
    stats['gradient_cosine']=float(torch.nn.functional.cosine_similarity(*outputs[0],dim=0))
    stats['n_turns']=len(ids)
    stats['max_solve_residual']=max(x['solve_residual'] for x in checks)
    put(DEST/'replay-check.json',{'stats':stats,'identity':identity,'layers':checks})
    report=['# 后续 think 标签 query 的独立种子复验','',
            '对两批种子分别在同一输入和相同生成开头内配对。只用后续开关标签损失。原批次复用同一 H200 原始梯度，新批次重新计算，再用同一经验曲率打全库 19,968 条。','',
            '| 前缀 | 批次 | 开头 token ID | 长度配对数 |','| --- | --- | --- | ---: |']
    for row in evidence:
        report.append(f"| {row['prefix']} | {row['panel']} | {row['opening']} | {len(row['pairs'])} |")
    report.extend(['',f"梯度余弦 {stats['gradient_cosine']:.4f}，全库 Spearman {stats['spearman']:.4f}，正向前 20 重合 {stats['shared_top_20']}。",
                   '', '新种子前十 turn 为 '+', '.join(str(ids[i]) for i in r2[:10])+'.',
                   '', '[真实训练回合](retrieval.json) · [每条实际配对](pairs.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(report)+'\n')
    finish(RUN,{'metrics':stats,'report':'REPORT.md'})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
