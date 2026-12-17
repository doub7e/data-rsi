"""Project the exact completion losses and score every indexed H200 training turn."""
import os
import sys
import time

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state
from repeat_think_query_pack import AUDIT, DEST, JOB, freeze

SCOPES = ('full','first_two','later_tags','body','post_thought')
MEASURED = tuple(s for s in SCOPES if s!='body')


def submit():
    from supervise import call, jobs

    assert (DEST/'run.json').is_file() and (DEST/'query-pack.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').exists():
        return
    template = run_path('native-parser-top-mechanism')/'attempts/lorif-native-top-mech-1204.json'
    command = get(template)['command']
    command[command.index('--name')+1] = JOB
    command[-1] = str(ROOT/'scripts/run_repeat_think_h200.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':command})
    print(call(command,90))
    state(AUDIT,'queued','submitted',job=JOB)


def query_vectors(pack,layers):
    import torch
    from safetensors.torch import load_file, save_file
    from attribution_compat import require_attribution_compatibility, require_cuda_profile
    from collect import Collector, model_and_attention
    from behavior_scale_h200 import scoped_gradient

    device = require_cuda_profile('turn-h200')
    state(AUDIT,'running','load_frozen_h200_checkpoint')
    model,implementation = model_and_attention()
    assert implementation=='flash_attention_2'
    collector = Collector(model)
    device.update(model_revision=CONFIG['model_revision'],
                  projection_sha256_by_module=collector.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],device)
    names = [l['name'] for l in layers]
    d = sum(l['projected_input_dim']*l['projected_output_dim'] for l in layers)
    groups = pack['groups']
    weights = {k:v['weights'] for k,v in groups.items()}
    main = weights['fresh']
    weights['fresh_positive'] = {k:v for k,v in main.items() if v>0}
    weights['fresh_negative'] = {k:-v for k,v in main.items() if v<0}
    arrays = torch.zeros((len(weights),len(SCOPES),d),dtype=torch.float32,device='cuda')
    weights_by_sample = {row['id']:[(i,w[row['id']]) for i,w in enumerate(weights.values()) if row['id'] in w]
                         for row in pack['rows']}
    cache = DEST/'elementary'
    cache.mkdir(exist_ok=True)
    frozen = sha(DEST/'query-pack.json')
    start = time.monotonic()
    state(AUDIT,'running','exact_native_completion_gradients')
    total = len(pack['rows'])
    for i,row in enumerate(pack['rows']):
        path = cache/f'{i:04d}.safetensors'
        proof = path.with_suffix('.json')
        ids = row['prompt_token_ids']+row['completion_token_ids']
        n = len(row['prompt_token_ids'])
        target = len(ids)-n
        assert len(ids)<=CONFIG['sequence_limit'] and n>0 and target>2
        assert {(a,b) for a,b in row['scopes']['full']} == {(0,target)}
        covered = sorted(j for s in SCOPES[1:] for a,b in row['scopes'][s] for j in range(a,b))
        assert covered==list(range(target)), row['id']
        if path.is_file() and proof.is_file():
            meta = get(proof)
            assert (meta['query_pack_sha256'],meta['id'],meta['file_sha256'])==(frozen,row['id'],sha(path))
            all_grads = load_file(str(path))['scopes']
        else:
            scoped = {}
            for s in MEASURED:
                spans = row['scopes'][s]
                count = sum(b-a for a,b in spans)
                if count:
                    g,_ = scoped_gradient(model,collector,{'ids':ids},[(n+a,n+b) for a,b in spans],names)
                    scoped[s] = g * (count/target)
                else:
                    scoped[s] = torch.zeros(d,dtype=torch.float32)
            scoped['body'] = scoped['full']-scoped['first_two']-scoped['later_tags']-scoped['post_thought']
            all_grads = torch.stack([scoped[s] for s in SCOPES]).contiguous()
            assert torch.isfinite(all_grads).all()
            tmp = path.with_suffix('.partial')
            save_file({'scopes':all_grads},str(tmp))
            os.replace(tmp,path)
            put(proof,{'query_pack_sha256':frozen,'id':row['id'],'file_sha256':sha(path)})
        vector = all_grads.cuda()
        for j,weight in weights_by_sample[row['id']]:
            arrays[j].add_(vector,alpha=weight)
        if (i+1)%4==0 or i+1==total:
            progress(AUDIT,i+1,total,'exact_native_completion_gradients')
            print('THINK_GRADIENTS',i+1,total,row['id'],flush=True)
    for h in collector.handles:
        h.remove()
    del collector,model
    torch.cuda.empty_cache()
    save_file({'aggregates':arrays.cpu().contiguous()},str(DEST/'query-vectors.safetensors'))
    put(DEST/'query-runtime.json',{'identity':device,'implementation':implementation,
                                 'groups':list(weights),'scopes':SCOPES,'query_pack_sha256':frozen,
                                 'elapsed_seconds':time.monotonic()-start})
    return list(weights),arrays


def scores(names,arrays,layers):
    import numpy as np
    import torch
    import tbv2_attribution as base

    base.RUN,base.DEST = AUDIT,DEST
    sh,ids = base.index_snapshot()
    assert len(ids)==19968
    profile = get(run_path('pilot')/'result.json')['projection']
    ref = get(run_path('behavior-native-parser-attribution')/'curvature-summary.json')
    damp = {x['layer']:x['damping'] for x in ref['stats']}
    factors = base.stage_factors(sh,layers,len(ids),profile['turns_ledger_sha256'])
    values = np.zeros((len(names)*len(SCOPES),len(ids)),dtype=np.float64)
    dots = np.zeros_like(values)
    start = 0
    residual = 0.
    state(AUDIT,'running','precise_covariance_all_19968_turns')
    for i,layer in enumerate(layers):
        name = layer['name']
        dim = layer['projected_input_dim']*layer['projected_output_dim']
        query = arrays[:,:,start:start+dim].reshape(-1,dim).double()
        start += dim
        g = factors.pop(name).to(dtype=torch.float32).dense().flatten(1).double()
        gram = g.T @ g
        derived = float(torch.trace(gram))*ref['options']['damping_multiplier']/dim
        assert abs(derived/damp[name]-1)<1e-4
        gram.diagonal().add_(damp[name])
        L = torch.linalg.cholesky(gram)
        solution = torch.cholesky_solve(query.T.contiguous(),L).T.contiguous()
        if i%12==0:
            residual = max(residual,float((solution@gram-query).norm()/query.norm().clamp_min(1e-12)))
        values += (solution@g.T).cpu().numpy()
        dots += (query@g.T).cpu().numpy()
        del g,gram,L,solution,query
        if (i+1)%8==0 or i+1==len(layers):
            progress(AUDIT,i+1,len(layers),'precise_covariance_all_19968_turns')
    values = values.reshape(len(names),len(SCOPES),len(ids))
    dots = dots.reshape(values.shape)
    assert residual<1e-7 and np.isfinite(values).all()
    path = DEST/'scores.npz'
    temp = path.with_suffix('.partial.npz')
    np.savez_compressed(temp,group=names,scope=SCOPES,turn_index=ids,exact=values,dot=dots)
    os.replace(temp,path)
    return ids,values,residual


def export(pack,names,ids,arr,arrays,residual):
    import numpy as np
    import torch
    from behavior_native_export_evidence import training_records

    def idx(k):
        return names.index(k)

    def order(x):
        return np.argsort(-x,kind='stable')

    def correlate(a,b):
        a = np.argsort(order(a),kind='stable')
        b = np.argsort(order(b),kind='stable')
        return float(np.corrcoef(a,b)[0,1])

    a = arr[idx('fresh')]
    contrasts = []
    for h1,h2 in [('fresh_even','fresh_odd'),('archive_overlap','fresh_overlap'),
                   ('fresh_double_open','fresh_reopened')]:
        if not (h1 in names and h2 in names):
            continue
        for i,s in enumerate(SCOPES):
            u,v = arrays[idx(h1),i],arrays[idx(h2),i]
            c = float(torch.nn.functional.cosine_similarity(u,v,dim=0))
            z1,z2 = arr[idx(h1),i],arr[idx(h2),i]
            r = order(z1)
            t = order(z2)
            contrasts.append({'left':h1,'right':h2,'scope':s,'gradient_cosine':c,
                              'full_index_spearman':correlate(z1,z2),
                              'top20_overlap':len(set(r[:20])&set(t[:20])),
                              'bottom20_overlap':len(set(r[-20:])&set(t[-20:]))})
    full_order = order(a[0])
    body_order = order(a[SCOPES.index('body')])
    fresh_heads = set(full_order[:16]) | set(full_order[-16:]) | set(body_order[:8])
    records = dict(training_records({ids[i] for i in fresh_heads}))
    ranks = {s:np.argsort(order(a[j]),kind='stable')+1 for j,s in enumerate(SCOPES)}
    main = [pos for pos in list(full_order[:16])+list(reversed(full_order[-16:]))+list(body_order[:8])]
    main = list(dict.fromkeys(main))
    data = []
    for pos in main:
        rec = records[ids[pos]]
        data.append({**rec,'rank':{s:int(ranks[s][pos]) for s in SCOPES},
                     'scores':{k:{s:float(arr[idx(k),j,pos]) for j,s in enumerate(SCOPES)} for k in names}})
    put(DEST/'head-evidence.json',{'rows':data,'group_order':names,'query_pack_sha256':sha(DEST/'query-pack.json')})
    put(DEST/'stability.json',contrasts)
    lines = [
        '# 固定失败前缀重采样，重复 think 减正常 think',
        '',
        '每个有两类结果的前缀内，先分别把对应回复的平均 token NLL 梯度取平均，再取重复开标签减单个非空闭合块。若汇总多个前缀，给每个前缀相同权重。用同一 H200 投影空间、完整 19,968 turn 以及历史阻尼重算精确曲率。',
        '单一形状或仅有一条少数类的前缀单独记录。开头两个 token、后续开闭标签、最后一个闭标签之后的文字分别计算。思考正文是剩余 token 的贡献。',
        '附加比较在同一个前缀中区分连续开两次和先闭合空块再重开。它只区分两种重复格式，单独于正常只出现一组标签的比较。',
        '',
        '| 对照 | 范围 | 第一个 query | 第二个 query | 梯度余弦 | 排名 Spearman | Top20 重合 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: |',
    ]
    for q in contrasts:
        if q['scope'] in ('full','later_tags','body','post_thought'):
            lines.append(f"| {q['left']} vs {q['right']} | {q['scope']} | {q['left']} | {q['right']} | {q['gradient_cosine']:+.4f} | {q['full_index_spearman']:+.4f} | {q['top20_overlap']} |")
    lines.extend(['','| 完整分数排名 | turn | 样本题目 | 完整 | 首两 token | 后续标签 | 正文 | 之后文字 |',
                  '| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |'])
    for r in data:
        title = r['task_title'].replace('|','\\|').replace('\n',' ')[:95]
        vals = ' | '.join(f"{r['scores']['fresh'][s]:+.6f}" for s in SCOPES)
        lines.append(f"| {r['rank']['full']} | {r['turn']} | {title} | {vals} |")
    lines.extend(['', '[抽样统计](../think-repeat-same-prefix-sampling/REPORT.md) · [原版 parser 对照](parser-comparison.json) · [排序与实际训练上下文](head-evidence.json) · [全部曲率分数](scores.npz)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    progress(AUDIT,len(ids),len(ids),'full_index_scores_and_evidence_written')
    finish(AUDIT,{'metrics':{'indexed_turns':len(ids),'sampled_query_replies':len(pack['rows']),
                            'fresh_balanced_prefixes':len(pack['groups']['fresh']['prefixes']),
                            'curvature_layers':252},
                  'max_sampled_gram_residual':residual,'stability':'stability.json','report':'REPORT.md'})


def compute():
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    pack = freeze()
    layers = get(run_path('pilot')/'result.json')['projection']['layers']
    names,arrays = query_vectors(pack,layers)
    ids,arr,residual = scores(names,arrays,layers)
    export(pack,names,ids,arr,arrays,residual)


if __name__=='__main__':
    {'submit':submit,'compute':compute}[sys.argv[1]]()
