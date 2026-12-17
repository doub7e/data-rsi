"""Cancel a shared generated opening and length-match native gradient comparisons."""
import functools
import json
import math
import os
import sys
from collections import Counter, defaultdict
from statistics import median

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

SOURCE = run_path('think-repeat-same-prefix-attribution')
RUN = 'think-repeat-common-opening-control'
DEST = run_path(RUN)
JOB = os.environ.get('THINK_OPEN_JOB', 'lorif-think-opening-control-1205')
MAX_RATIO = 1.20
MIN_SIDE = 2
SCOPES = ('full','first_two','later_tags','body','post_thought')


def register():
    if (DEST/'run.json').exists():
        return
    assert (SOURCE/'complete.json').is_file()
    protocol = {
        'source_query_pack_sha256':sha(SOURCE/'query-pack.json'),
        'source_scores_sha256':sha(SOURCE/'scores.npz'),
        'A':'Condition on the same archived benchmark prefix and same first two generated IDs. Average each class then contrast. Each common opening is counted with the same local denominator, hence cancels exactly. All later gradient terms retain original per-reply token normalization.',
        'B':'Within the same benchmark prefix and first two generated IDs, order both classes by total observed completion length. Match maximum number with ratio <= 1.20, then minimum sum of absolute log length differences. Tie break by seed. Every matched pair uses the same mean length as the denominator for both raw token loss sums.',
        'usable_group':'At least two examples in each class or two matched pairs. Equal weight per original prefix then per opening signature. Require both seed halves for split-half comparisons.',
        'preserved_index':'All 19,968 H200 training turns, same native Cache and exact historical damping.',
        'max_length_ratio':MAX_RATIO,
    }
    put(DEST/'protocol.json',protocol)
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 重复 think 归因 · 固定相同开头与长度配对',
        'kind':'analysis','status':'planned','created_at':now(),
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'source':SOURCE.name,'caliper':MAX_RATIO,'model_revision':CONFIG['model_revision'],
                      'training_turns':19968,'max_usable_index':'all committed H200 turns'},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{f}'} for label,f in [
            ('预先固定的对照规则','protocol.json'),
            ('每个已生成样本的模式、长度和配对','opening-plan.json'),
            ('完整全库分数','scores.npz'),
            ('原始召回训练数据','head-evidence.json'),
            ('对照及稳定性报告','REPORT.md'),
        ]]})
    (DEST/'attempts').mkdir(exist_ok=True)
    state(RUN,'planned','matching_rule_and_index_frozen')


def submit():
    from supervise import call,jobs

    assert (DEST/'run.json').exists()
    if JOB in jobs() or (DEST/'complete.json').exists():
        return
    cmd = get(run_path('native-parser-top-mechanism')/'attempts/lorif-native-top-mech-1204.json')['command']
    cmd[cmd.index('--name')+1] = JOB
    cmd[-1] = str(ROOT/'scripts/run_repeat_think_open_control.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    prior = get(DEST/'state.json')
    if prior['state']=='failed':
        put(DEST/'attempts'/f"prior-to-{JOB}.state.json",prior)
    manifest = get(DEST/'run.json')
    manifest['job']['name'] = JOB
    put(DEST/'run.json',manifest)
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def pair_by_length(plus,minus):
    plus = sorted(plus,key=lambda row:(row['n'],row['seed']))
    minus = sorted(minus,key=lambda row:(row['n'],row['seed']))

    @functools.lru_cache(None)
    def fit(i,j):
        if i==len(plus) or j==len(minus):
            return 0,0.,()
        alternatives = [fit(i+1,j),fit(i,j+1)]
        a,b = plus[i]['n'],minus[j]['n']
        if max(a,b)/min(a,b)<=MAX_RATIO:
            n,cost,previous = fit(i+1,j+1)
            alternatives.append((n+1,cost+abs(math.log(a/b)),((i,j),)+previous))
        return min(alternatives,key=lambda x:(-x[0],x[1],x[2]))
    return [(plus[i],minus[j]) for i,j in fit(0,0)[2]]


def build_plan(pack,protocol):
    inputs = []
    for i,row in enumerate(pack['rows']):
        opening = row['completion_token_ids'][:2]
        assert len(opening)==2
        inputs.append({'id':row['id'],'slot':i,'seed':row['seed'],'n':len(row['completion_token_ids']),
                       'context':row['prefix_id'],'opening':opening,'panel':row['panel'],
                       'label':row['behavior']})
    by_id = {x['id']:x for x in inputs}
    summaries = []
    for name,group in pack['groups'].items():
        if name not in ('fresh','fresh_even','fresh_odd','archive_overlap','fresh_overlap'):
            continue
        dit = defaultdict(list)
        for key,w in group['weights'].items():
            row = by_id[key]
            dit[row['context'],tuple(row['opening']),w>0].append((row['n'],w))
        for (ct,op,label),v in sorted(dit.items()):
            summaries.append({'group':name,'context':ct,'opening':list(op),'repeat':label,
                              'n':len(v),'median_tokens':median(n for n,w in v),
                              'original_coeff_for_mean_of_opening_token_gradients':sum(2*w/n for n,w in v)})
    discovered = {}
    for name,group in pack['groups'].items():
        if name not in ('fresh','fresh_even','fresh_odd','archive_overlap','fresh_overlap',
                        'fresh_double_open','fresh_reopened') and not name.startswith(('one:','format:')):
            continue
        data = defaultdict(lambda:{True:[],False:[]})
        for key,w in group['weights'].items():
            row = by_id[key]
            data[row['context'],tuple(row['opening'])][w>0].append(row)
        per_ctx = defaultdict(dict)
        for (ctx,opening),sides in sorted(data.items()):
            if min(len(v) for v in sides.values())<MIN_SIDE:
                continue
            per_ctx[ctx][opening] = {
                'positive':sides[True],'negative':sides[False],
                'pairs':pair_by_length(sides[True],sides[False]),
            }
        discovered[name] = per_ctx
    final = {}
    for mode in ('A','B'):
        eligible = {}
        for group,by_context in discovered.items():
            eligible[group] = {k:{o:v for o,v in kept.items() if mode=='A' or len(v['pairs'])>=MIN_SIDE}
                               for k,kept in by_context.items()}
            eligible[group] = {k:v for k,v in eligible[group].items() if v}
        for grouped in (('fresh_even','fresh_odd'),('archive_overlap','fresh_overlap')):
            a,b = grouped
            if a not in eligible or b not in eligible:
                continue
            common = set(eligible[a])&set(eligible[b])
            for context in list(common):
                shared = set(eligible[a][context])&set(eligible[b][context])
                if not shared:
                    common.remove(context)
                    continue
                for n in grouped:
                    eligible[n][context] = {o:eligible[n][context][o] for o in sorted(shared)}
            for n in grouped:
                eligible[n] = {c:eligible[n][c] for c in sorted(common)}
        for group,contexts in eligible.items():
            if not contexts:
                continue
            terms = {}
            chosen = []
            for context,opening_keys in sorted(contexts.items()):
                unit = 1/(len(contexts)*len(opening_keys))
                for opening,entry in sorted(opening_keys.items()):
                    if mode=='A':
                        for label,sign in [('positive',1),('negative',-1)]:
                            side = entry[label]
                            for row in side:
                                terms[row['id']] = sign*unit/len(side)
                        chosen.append({'context':context,'opening':list(opening),
                                       'positive':[r['id'] for r in entry['positive']],
                                       'negative':[r['id'] for r in entry['negative']]})
                    else:
                        pairs = entry['pairs']
                        for positive,negative in pairs:
                            denom = (positive['n']+negative['n'])/2
                            for row,sign in [(positive,1),(negative,-1)]:
                                terms[row['id']] = sign*unit*row['n']/(len(pairs)*denom)
                        chosen.append({'context':context,'opening':list(opening),
                                       'pairs':[[p['id'],m['id'],p['n'],m['n']] for p,m in pairs]})
            final[f'{mode}:{group}'] = {'terms':terms,'matching':chosen,'prefixes':sorted(contexts)}
    plan = {'protocol_sha256':sha(DEST/'protocol.json'),'source_query_pack_sha256':protocol['source_query_pack_sha256'],
            'original_opening_stats':summaries,'groups':final,'inputs':inputs}
    assert 'A:fresh' in final
    return plan


def build_vectors(plan,layers):
    import torch
    from safetensors.torch import load_file

    expected = plan['source_query_pack_sha256']
    source_by_id = {r['id']:r for r in plan['inputs']}
    groups = plan['groups']
    weight_at = defaultdict(list)
    for n,group in enumerate(groups.values()):
        for key,value in group['terms'].items():
            weight_at[key].append((n,value))
    dim = sum(l['projected_input_dim']*l['projected_output_dim'] for l in layers)
    out = torch.zeros((len(groups),len(SCOPES),dim),device='cuda',dtype=torch.float32)
    common_opening = {}
    max_delta = 0.0
    min_cosine = 1.0
    state(RUN,'running','reuse_verified_native_gradient_cache')
    for i,key in enumerate(weight_at):
        row = source_by_id[key]
        path = SOURCE/'elementary'/f"{row['slot']:04d}.safetensors"
        m = get(path.with_suffix('.json'))
        assert (m['id'],m['query_pack_sha256'],m['file_sha256'])==(key,expected,sha(path))
        v = load_file(str(path))['scopes'].cuda()
        assert v.shape==(len(SCOPES),dim)
        fingerprint = (row['context'],tuple(row['opening']))
        raw_opening = v[1]*(row['n']/2)
        if fingerprint not in common_opening:
            common_opening[fingerprint] = raw_opening.clone()
        else:
            check = common_opening[fingerprint]
            delta = float((raw_opening-check).norm()/check.norm().clamp_min(1e-12))
            max_delta = max(max_delta,delta)
            co = float(torch.nn.functional.cosine_similarity(raw_opening,check,dim=0))
            min_cosine = min(min_cosine,co)
        v[0].sub_(v[1])
        v[1].zero_()
        for g,w in weight_at[key]:
            out[g].add_(v,alpha=w)
        if (i+1)%16==0 or i+1==len(weight_at):
            progress(RUN,i+1,len(weight_at),'verified_native_reweighting')
    put(DEST/'numerical-checks.json',{'max_same_opening_relative_residual':max_delta,
                                     'identical_opening_vectors':len(common_opening),
                                     'min_same_opening_cosine':min_cosine,
                                     'scopes':SCOPES})
    return out,max_delta


def read_heads(plan,names,ids,values,vectors,opening_residual,score_residual):
    import numpy as np
    import torch
    from behavior_native_export_evidence import training_records
    def order(v):
        return np.argsort(-v,kind='stable')

    def rank(v):
        return np.argsort(order(v),kind='stable')

    with np.load(SOURCE/'scores.npz',allow_pickle=False) as raw:
        orig = raw['exact'][raw['group'].tolist().index('fresh')]
        assert raw['turn_index'].tolist()==ids

    labels = {name:i for i,name in enumerate(names)}
    indices = set()
    compare = []
    configs = [
        ('A:fresh_even','A:fresh_odd'),('B:fresh_even','B:fresh_odd'),
        ('A:archive_overlap','A:fresh_overlap'),('B:archive_overlap','B:fresh_overlap'),
        ('A:fresh','B:fresh'),('A:fresh_double_open','A:fresh_reopened'),
    ]
    for left,right in configs:
        if left not in names or right not in names:
            continue
        for scope in ('full','later_tags','body','post_thought'):
            j = SCOPES.index(scope)
            x,y = values[labels[left],j],values[labels[right],j]
            cosine = float(torch.nn.functional.cosine_similarity(vectors[labels[left],j],vectors[labels[right],j],dim=0))
            compare.append({'left':left,'right':right,'scope':scope,'cosine':cosine,
                            'rank_spearman':float(np.corrcoef(rank(x),rank(y))[0,1]),
                            'top20_overlap':len(set(order(x)[:20])&set(order(y)[:20]))})
    for group in ['A:fresh','B:fresh','A:format:monorepo-changelog-cli--s02--c003']:
        if group not in names:
            continue
        for scope in ('full','later_tags'):
            r = order(values[labels[group],SCOPES.index(scope)])
            indices.update(r[:10])
            indices.update(r[-5:])
    orig_top = order(orig[0])[:10]
    indices.update(orig_top)
    rec = dict(training_records({ids[i] for i in indices}))
    evidence = []
    for i in sorted(indices,key=lambda x:rank(values[labels['A:fresh'],0])[x]):
        evidence.append({**rec[ids[i]],'old_full_score':float(orig[0,i]),'old_opening_score':float(orig[1,i]),
            'old_full_rank':int(rank(orig[0])[i])+1,
            'scores':{group:{s:float(values[j,k,i]) for k,s in enumerate(SCOPES)}
                      for j,group in enumerate(names)}})
    focus = [k for k in ('A:fresh','B:fresh','A:format:monorepo-changelog-cli--s02--c003') if k in names]
    raw_top = {k:{s:[ids[i] for i in order(values[labels[k],SCOPES.index(s)])[:10]]
                  for s in ('full','later_tags')} for k in focus}
    put(DEST/'head-evidence.json',{'rows':evidence,'raw_top10':raw_top})
    put(DEST/'stability.json',compare)
    lines = ['# 控制一致开头和回复长度后的重复 think 全库归因','',
             'A 在同一 benchmark 前缀和相同生成首两个 token 的样本内作差。给共用开头一个相同的局部系数后，它严格抵消。其余 token 每条仍按原始回复长度归一。',
             'B 在相同前缀和相同开头内，只看全回复 token 个数做配对。长度比上限 1.20，先让可配对样本数最多，再让配对长度差最小。每对用同一个长度均值做分母。',
             '',f'相同前缀和相同开头的已存梯度重放最大相对差异 {opening_residual:.2g}。在对照中把共用部分固定为同一个梯度，因此逻辑上精确相消。曲率重算使用全部 {len(ids):,} 个原训练 turn。',
             '', '| 比较 | 范围 | 梯度余弦 | 全库排名 Spearman | Top20重合 |',
             '| --- | --- | ---: | ---: | ---: |']
    for c in compare:
        lines.append(f"| {c['left']} ↔ {c['right']} | {c['scope']} | {c['cosine']:+.4f} | {c['rank_spearman']:+.4f} | {c['top20_overlap']} |")
    for group in focus:
        lines.extend(['',f'## {group}', '', '| 前缀 | 相同开头 | A 组正/负或 B 配对数 |',
                      '| --- | --- | --- |'])
        for r in plan['groups'][group]['matching']:
            size = len(r['pairs']) if 'pairs' in r else f"{len(r['positive'])}/{len(r['negative'])}"
            lines.append(f"| {r['context']} | {r['opening']} | {size} |")
        lines.extend(['','| 分数范围 | 前十训练 turns |','| --- | --- |'])
        for scope in ('full','later_tags'):
            lines.append(f"| {scope} | "+', '.join(map(str,raw_top[group][scope]))+' |')
    lines.extend(['','[实际配对与长度](opening-plan.json) · [原始召回与各分量](head-evidence.json) · [稳定性](stability.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'index_turns':len(ids),'matched_length_prefixes':len(plan['groups'].get('B:fresh',{}).get('prefixes',[])),
                          'shared_prefix_directions':len(names),'opening_vector_max_relative_gap':opening_residual,
                          'max_sampled_gram_residual':score_residual},
                'report':'REPORT.md'})


def compute():
    import torch
    import repeat_think_h200 as core
    from attribution_compat import require_cuda_profile

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    require_cuda_profile('turn-h200')
    protocol = get(DEST/'protocol.json')
    path = SOURCE/'query-pack.json'
    assert sha(path)==protocol['source_query_pack_sha256']
    assert sha(SOURCE/'scores.npz')==protocol['source_scores_sha256']
    state(RUN,'running','freeze_length_matches_before_rank')
    plan = build_plan(get(path),protocol)
    put(DEST/'opening-plan.json',plan)
    layers = get(run_path('pilot')/'result.json')['projection']['layers']
    arrays,max_delta = build_vectors(plan,layers)
    core.AUDIT,core.DEST=RUN,DEST
    names = list(plan['groups'])
    ids,values,residual = core.scores(names,arrays,layers)
    read_heads(plan,names,ids,values,arrays,max_delta,residual)


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
