"""Read which supervised token regions of the actual leading turns drive later-tag recall."""
import re
import sys

from common import CONFIG, ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'think-repeat-top-training-regions'
DEST = run_path(RUN)
SOURCE = run_path('think-repeat-common-opening-control')
RAW = run_path('think-repeat-same-prefix-attribution')
JOB = 'lorif-think-training-regions-1205'
SELECTED = (7893,1443,890,19657,4778,12578,18697)
DIRECTIONS = ('A:fresh','B:fresh','A:format:monorepo-changelog-cli--s02--c003')
SWAP = {7893:12578,12578:7893}
COMMON_THOUGHT_DENOMINATOR = 32
ALT = {
    7893:'Return the structured object by itself so the runner can read the requested fields. I will resend it in that format.',
    1443:'The tool expects only the serialized action. I will send the object directly.',
    890:'The parser wants just the object. I should send the structured response on its own.',
    19657:'Locate where this Discord bot implements SimpleView so I can read the relevant code first.',
    4778:'The runner needs the JSON object alone. I can return only the required fields.',
    12578:'The runner needs the serialized action as a standalone object. I will resend just that.',
    18697:'The parser expects the required action fields by themselves. I should submit the object alone.',
}


def register():
    if (DEST/'run.json').exists():
        return
    d = get(SOURCE/'head-evidence.json')
    a,b,m = [d['raw_top10'][k]['later_tags'] for k in DIRECTIONS]
    assert tuple(a[:4])==SELECTED[:4] and tuple(b[:4])==SELECTED[:4] and m[0]==SELECTED[4]
    for group in DIRECTIONS[:2]:
        ordered = sorted(d['rows'],key=lambda row:row['scores'][group]['later_tags'])
        assert tuple(row['turn'] for row in ordered[:2])==SELECTED[-2:]
    indexed = {row['turn']:row for row in d['rows']}
    rows = []
    for turn in SELECTED:
        r = indexed[turn]
        target = r['target']
        match = re.match(r'<think>(.*?)</think>',target,re.S)
        assert match and target.count('<think>')==target.count('</think>')==1
        raw_suffix = target[match.end():]
        assert raw_suffix.strip()
        r['variants'] = {'original':target,
                         'thought_paraphrase':f'<think>{ALT[turn]}</think>'+raw_suffix,
                         'spacing_only':f'<think>\n\n{match.group(1)}</think>\n\n'+raw_suffix.lstrip()}
        if turn in SWAP:
            shared = indexed[SWAP[turn]]['target'].split('</think>',1)[0]
            r['variants']['paired_other_thought'] = shared+'</think>'+raw_suffix
        rows.append(r)
    put(DEST/'frozen-training-cases.json',{'cases':rows,'head_input_sha256':sha(SOURCE/'head-evidence.json')})
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 重复 think 后续标签的真实训练 turn 分段',
        'kind':'analysis','status':'planned','created_at':now(),
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'source':SOURCE.name,'turns':list(SELECTED),'directions':list(DIRECTIONS),
                      'selection':'Actual A/B full-bank later-tag top four and absolute bottom two, plus the screenshot-specific top one',
                      'paired_thought_only_denominator':COMMON_THOUGHT_DENOMINATOR},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{f}'} for label,f in [
            ('原训练文本与两个对照改写','frozen-training-cases.json'),
            ('每段 token 和三个已冻结 query 的分数','training-regions.json'),
            ('机制检查结果','REPORT.md'),
        ]]})
    (DEST/'attempts').mkdir(exist_ok=True)
    state(RUN,'planned','actual_leaders_and_edits_frozen')


def submit():
    from supervise import call,jobs

    assert (DEST/'run.json').exists()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    argv = get(run_path('native-parser-top-mechanism')/'attempts/lorif-native-top-mech-1204.json')['command']
    argv[argv.index('--name')+1] = JOB
    argv[-1] = str(ROOT/'scripts/run_reasoning_audit.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    argv.extend([RUN,'repeat_think_training_regions.py','compute'])
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':argv})
    print(call(argv,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    import torch
    from transformers import AutoTokenizer
    from attribution_compat import require_attribution_compatibility,require_cuda_profile
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    from behavior_wrapper_gpu import encoded
    from collect import Collector,Rows,collect,model_and_attention
    from top_readback_edit_gpu import collect_group,sources

    torch.set_num_threads(4)
    torch.manual_seed(CONFIG['projection_seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    identity=require_cuda_profile('turn-h200')
    cases=get(DEST/'frozen-training-cases.json')
    assert cases['head_input_sha256']==sha(SOURCE/'head-evidence.json')
    from repeat_think_training_fit import fit
    w,right,expected=fit(RUN,DEST,SOURCE,RAW,DIRECTIONS,SELECTED)
    torch.cuda.empty_cache()
    model,attention=model_and_attention()
    assert attention=='flash_attention_2'
    col=Collector(model)
    identity.update(model_revision=CONFIG['model_revision'],projection_sha256_by_module=col.projection_hashes)
    require_attribution_compatibility(get(run_path('index')/'attribution-identity.json')['identity'],identity)
    tok=AutoTokenizer.from_pretrained(ROOT/get(run_path('assets')/'result.json')['model_path'],local_files_only=True)
    template=get_template_and_fix_tokenizer(tok,DataArguments(template='qwen3_nothink'))
    ledger=Rows()
    turns={row['index']:row for row in ledger.turns if row['index'] in SELECTED}
    prefixes=sources(turns)
    out=[]

    def dot(grad,weight):
        v=torch.stack([(u*grad[k]).sum((-2,-1)) for k,u in weight.items()]).double().sum(0).tolist()
        return dict(zip(DIRECTIONS,v))

    for i,response in enumerate(cases['cases']):
        t=response['turn']
        hist=prefixes[t]
        orig=hist[-1]['content']
        assert orig==response['target']
        ids,start=encoded(tok,template,hist,orig)
        assert list(ledger.windows(turns[t]))==[(ids,start)]
        raw=ids[start:]
        begin=raw.index(151667)
        close=raw.index(151668)
        assert begin<close and raw.count(151667)==raw.count(151668)==1
        where = {
            'opening_region':list(range(start,start+begin+1)),
            'thought_body':list(range(start+begin+1,start+close)),
            'closing_tag':[start+close],
            'action_json':list(range(start+close+1,len(ids))),
        }
        basis = {n:(v @ right[n][i]) @ right[n][i].T for n,v in w.items()}
        parts={}
        for key,j in where.items():
            if not j:
                continue
            collect_group(model,col,ids,j,len(raw))
            parts[key]={'tokens':len(j),'first_token_ids':[ids[p] for p in j[:10]],
                        'dense':dot(col.gradients,w),'stored_basis':dot(col.gradients,basis)}
        variants={}
        for name,target in response['variants'].items():
            change,first=encoded(tok,template,hist,target)
            assert first==start and change[:first]==ids[:start]
            n=len(change)-first
            loss,_=collect(model,col,[(change,first)],n)
            g={k:a.float().cuda()@b.float().cuda().T for k,(a,b) in col.factors(4).items()}
            score=dot(g,w)
            variants[name]={'tokens':n,'nll':loss,'same_token_ids_as_original':change==ids,
                            'score':score,'fixed_denominator':{k:x*n/len(raw) for k,x in score.items()}}
            if t in SWAP and name in ('original','paired_other_thought'):
                target_ids = change[first:]
                a,b = target_ids.index(151667),target_ids.index(151668)
                positions = list(range(first+a+1,first+b))
                collect_group(model,col,change,positions,COMMON_THOUGHT_DENOMINATOR)
                variants[name]['paired_thought_tokens'] = [change[x] for x in positions]
                variants[name]['paired_thought_only'] = {'dense':dot(col.gradients,w),'stored_basis':dot(col.gradients,basis)}
        entry={'turn':t,'archived':dict(zip(DIRECTIONS,expected[i])),
               'parts':parts,'variants':variants,'first_generated_tokens':
                 [{'id':x,'piece':tok.decode([x],skip_special_tokens=False,clean_up_tokenization_spaces=False)} for x in raw[:8]]}
        out.append(entry)
        put(DEST/'training-regions.json',{'rows':out,'identity':identity})
        progress(RUN,i+1,len(SELECTED),'frozen_source_training_target_parts')
    for h in col.handles:
        h.remove()
    report(out)


def report(rows):
    lines=['# 稳定后续标签榜召回样本的训练侧机制','','同一实际训练前缀下，只对原目标中的指定部分算损失。各部分使用原目标 token 总数作分母，并用原 rank-4 的右基，以便与库中实际训练梯度比较。','','| 训练 turn | 原始归因 A | 开标签 | 思考正文 | 闭标签 | 之后文本 |','| ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        cols=[row['archived'][DIRECTIONS[0]]]+[row['parts'].get(k,{}).get('stored_basis',{}).get(DIRECTIONS[0],0.)
            for k in ('opening_region','thought_body','closing_tag','action_json')]
        lines.append(f"| {row['turn']} | "+' | '.join(f'{x:+.6f}' for x in cols)+' |')
    lines.extend(['','保持前缀和实际命令不变。下一表用重新拟合的 rank-4，并固定到原始样本长度。','',
                  '| 训练 turn | 原文重算 | 只改思考措辞 | 只改思考边界空白 |','| ---: | ---: | ---: | ---: |'])
    for row in rows:
        vals=[row['variants'][k]['fixed_denominator'][DIRECTIONS[0]]
              for k in ('original','thought_paraphrase','spacing_only')]
        lines.append(f"| {row['turn']} | "+' | '.join(f'{x:+.6f}' for x in vals)+' |')
    pairs = {row['turn']:row['variants'] for row in rows if row['turn'] in SWAP}
    same = all(pairs[t]['original']['paired_thought_tokens']==pairs[u]['paired_other_thought']['paired_thought_tokens']
               for t,u in SWAP.items())
    lines.extend(['','## 两条近乎同义的想法互换',
                  '',f'只对思考正文计损失，四个组合使用同一个分母 {COMMON_THOUGHT_DENOMINATOR}。两种想法在两个前缀内的训练目标 token 序列完全相同为 {same}。',
                  '', '| 原训练前缀来自 turn | 思考文字来自 turn | 后续标签 A 分数 | 后续标签 B 分数 |',
                  '| ---: | ---: | ---: | ---: |'])
    for t,u in SWAP.items():
        for source,key in [(t,'original'),(u,'paired_other_thought')]:
            scores = pairs[t][key]['paired_thought_only']['dense']
            lines.append(f"| {t} | {source} | {scores[DIRECTIONS[0]]:+.6f} | {scores[DIRECTIONS[1]]:+.6f} |")
    lines.extend(['','[真实训练文本与前后环境回执](frozen-training-cases.json) · [三个 query 的所有分数](training-regions.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    err=max(abs(row['archived'][d]-row['variants']['original']['score'][d]) for row in rows for d in DIRECTIONS)
    finish(RUN,{'metrics':{'original_index_size':19968,'audited_training_turns':len(rows),'tested_query_directions':len(DIRECTIONS),
                           'max_fresh_rank4_error':err},'report':'REPORT.md'})


if __name__=='__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()


