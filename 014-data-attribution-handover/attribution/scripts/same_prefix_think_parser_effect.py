"""Single-marker edits with a validated first-close extraction and pinned Harbor parser."""
from collections import Counter
import re
import sys

from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from common import ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'same-prefix-think-parser-effect'
JOB = 'lorif-think-parser-effect-1205'
DEST = run_path(RUN)
SOURCE = run_path('behavior-native-parser-sampling')
OPEN = '<think>'
CLOSE = '</think>'
DOUBLE_OPEN = re.compile(r'^(\s*<think>\s*)<think>')
EMPTY_REOPEN = re.compile(r'^\s*<think>\s*</think>(?=\s*<think>)')


def split_reasoning(raw):
    raw = raw.removesuffix('<|im_end|>')
    _, has_opening, opened = raw.partition(OPEN)
    answer = opened if has_opening else raw
    reasoning, has_end, content = answer.partition(CLOSE)
    return reasoning.replace(OPEN,'') or None, (content.replace(CLOSE,'') or None) if has_end else None


def register():
    if (DEST/'run.json').exists():
        return
    paths = sorted((SOURCE/'samples').glob('*/*.json'))
    assert len(paths) == 336
    put(DEST/'frozen-source.json', {'paths':[{'path':str(p.relative_to(ROOT)), 'sha256':sha(p)} for p in paths],
        'scope':'Archive before new attribution; finish=stop and both extracted fields must reproduce the original API.',
        'edits':['remove only the duplicated opening before the first close',
                 'remove only an initial empty block directly followed by a new opening']})
    put(DEST/'run.json', {'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'LoRIF · 重复思考标签对 Harbor 解析的单处改动验证',
        'tags':['same-prefix','reasoning-tags','parser'],
        'job':{'provider':'runai','namespace':'runai-cvlab-shuli','name':JOB},
        'parameters':{'source':SOURCE.name,'count':336,'action_execution':False},
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{file}'} for file,label in [
            ('frozen-source.json','原始生成来源及固定改动'),('effects.json','逐条原版与对照判定'),
            ('REPORT.md','因果范围和解析结果')]]})
    state(RUN,'planned','archived_completion_tokens_frozen')


def submit():
    from supervise import call, jobs, PROJECT

    assert (DEST/'run.json').is_file()
    if JOB in jobs() or (DEST/'complete.json').is_file():
        return
    base = get(run_path('top-readback-rest-training')/'attempts/lorif-rest-train-h200-1204.json')['command']
    image = base[base.index('--image')+1]
    runner = str(ROOT/'scripts/run_same_prefix_think_parser_effect.sh').replace('/mnt/cvlab/scratch','/scratch',1)
    cmd = ['runai','submit','-p',PROJECT,'--name',JOB,'--image',image,'--gpu','0',
           '--cpu','4','--memory','12G','--backoff-limit','0',
           '--existing-pvc','claimname=cvlab-scratch,path=/scratch','--run-as-uid','223974',
           '--run-as-gid','11166','--environment','USER=shuli','--environment','LOGNAME=shuli',
           '--command','--','/bin/bash',runner]
    put(DEST/'attempts'/f'{JOB}.json',{'at':now(),'command':cmd})
    print(call(cmd,90))
    state(RUN,'queued','submitted',job=JOB)


def compute():
    from transformers import AutoTokenizer

    assets = get(run_path('assets')/'result.json')
    tok = AutoTokenizer.from_pretrained(ROOT/assets['model_path'],local_files_only=True)
    parser = pinned_parser()
    frozen = get(DEST/'frozen-source.json')
    counts = Counter()
    effects = {}
    excluded = []
    state(RUN,'running','replay_original_fields_and_one_tag_edit')
    def parse(content):
        return classify_response(parser, {'choices':[{'finish_reason':'stop','message':{'content':content}}]})
    for i, ref in enumerate(frozen['paths']):
        path = ROOT/ref['path']
        assert sha(path) == ref['sha256']
        sample = get(path)
        key = path.parent.name+'/'+path.name
        counts['total'] += 1
        finish_reason = sample['metadata']['finish_reason']
        if finish_reason != 'stop':
            counts['nonstop'] += 1
            continue
        ids = sample['native']['completion_token_ids']
        raw = tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
        reason = sample['message'].get('reasoning') or sample['message'].get('reasoning_content') or None
        final = sample['message'].get('content') or None
        expected = (reason, final)
        if split_reasoning(raw) != expected:
            counts['fields_disagree'] += 1
            excluded.append({'id':key,'api_content_length':len(final or ''),
                             'decoded_content_length':len(split_reasoning(raw)[1] or ''),
                             'first_token_ids':ids[:12],'last_token_ids':ids[-12:]})
            continue
        counts['fields_verified'] += 1
        variants = {}
        if m := DOUBLE_OPEN.match(raw):
            variants['duplicate_open'] = raw[:m.end()-len(OPEN)] + raw[m.end():]
        if m := EMPTY_REOPEN.match(raw):
            variants['empty_reopen'] = raw[m.end():]
        for edit, altered in variants.items():
            actual = parse(final)
            changed_reason, changed_final = split_reasoning(altered)
            changed = parse(changed_final)
            if edit == 'duplicate_open':
                assert final == changed_final
            counts[edit+'_cases'] += 1
            counts[edit+'__'+actual['outcome']+'__'+changed['outcome']] += 1
            counts[edit+'_warning_changed'] += actual.get('warning') != changed.get('warning')
            counts[edit+'_strict_changed'] += actual.get('strict_json_only') != changed.get('strict_json_only')
            effects[key] = {'path':ref['path'],'edit':edit,'before':actual,'after':changed,
                            'changed_content':final!=changed_final,
                            'before_visible_prefix':(final or '')[:480],
                            'after_visible_prefix':(changed_final or '')[:480]}
        if (i+1)%32 == 0:
            progress(RUN,i+1,len(frozen['paths']),'replay_original_fields_and_one_tag_edit')
    put(DEST/'effects.json',{'counts':dict(counts),'edited':effects,'excluded_field_mismatches':excluded})
    progress(RUN,len(frozen['paths']),len(frozen['paths']),'replay_complete')
    lines=['# 重复思考标签对工具调用解析的影响','',
           '在原始生成上只删开头的冗余开标记，或只删一个随后重开思考的空块。所有实际命令和思考文字保持逐字相同。',
           '先从原始生成 token 还原两个 API 字段。只有能完整重现真实 API 输出的样本才进入对照。判断用与原评测一致的 Harbor 解析器。',
           '',
           f"原始归档 {counts['total']} 条，{counts['nonstop']} 条非正常停止，"
           f"{counts['fields_disagree']} 条无法逐字复现 API 字段，{counts['fields_verified']} 条验证成功。",
           '',
           '| 改动 | 实际可测试 | 原拒绝变接受 | 原接受变拒绝 | 警告变化 |',
           '|---|---:|---:|---:|---:|']
    for k in ('duplicate_open','empty_reopen'):
        lines.append(f"| {k} | {counts[k+'_cases']} | {counts[k+'__repeated_rejection__recovered']} | "
                     f"{counts[k+'__recovered__repeated_rejection']} | {counts[k+'_warning_changed']} |")
    lines.extend(['','这里测量同一生成文本经不同标记进入工具解析时的结果。任务命令没有执行。'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    if not effects or counts['fields_verified']/(counts['total']-counts['nonstop']) < .9:
        raise RuntimeError('Too few original API matches to report a parser-edit comparison')
    finish(RUN,{'metrics':dict(counts),'source_sha256':sha(DEST/'frozen-source.json')})

if __name__ == '__main__':
    {'register':register,'submit':submit,'compute':compute}[sys.argv[1]]()
