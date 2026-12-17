"""Measure one-turn recovery following genuine Terminus-2 JSON rejection."""
import collections
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

from common import ROOT, finish, get, now, progress, put, run_path, sha, state

RUN = 'behavior-scale-format'
DEST = run_path(RUN)
ROLLOUTS = run_path('tbv2-completion-rollouts')
REV = '2b53c2beea0e06d0a864b9cf81cfc4fbd576f7e4'
PARSER_SHA = 'b20ad9b8931d4f92c31aa588126a342d9cc6a59396f3ef21243bd077895d9022'
PARSER_MODULE = 'harbor.agents.terminus_2.terminus_json_plain_parser'
REJECTION = 'Previous response had parsing errors:\nERROR: '
TRUNCATED = 'ERROR!! NONE of the actions you just requested were performed because you exceeded'
ALLOWLIST = {
    'csv-json-jsonl-merger','jsonl-aggregator','log-summary','jq-data-processing',
    'pandas-etl','iris-dataset-classification','bash-log-processor-fix','fix_async_worker_queue',
    'broken-python','monorepo-changelog-cli','schedule-vacation','grid-pathfinding',
}


def load_parser():
    try:
        spec = importlib.util.find_spec(PARSER_MODULE)
    except ModuleNotFoundError:
        spec = None
    if spec is None:
        source = Path('/home/shuli/.cache/uv/git-v1/checkouts/58d46c4858ecc44b/2b53c2be/src/harbor/agents/terminus_2/terminus_json_plain_parser.py')
        spec = importlib.util.spec_from_file_location('archived_terminus_json_plain_parser', source)
    if spec is None or sha(spec.origin) != PARSER_SHA:
        raise ValueError('Parser file differs from the pinned Harbor rollout source')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TerminusJSONPlainParser()


def classify_response(parser, response):
    """Accept an OpenAI chat completion response, without executing any command."""
    choice = response['choices'][0]
    content = choice['message'].get('content')
    if choice['finish_reason'] == 'length':
        return {'outcome':'truncated','strict_json_only':False,'error':'output_length'}
    if content is None and choice['finish_reason'] == 'stop':
        # A completed reasoning-only response has no visible JSON for the agent.
        content = ''
    if choice['finish_reason'] != 'stop' or not isinstance(content,str):
        return {'outcome':'unresolved','strict_json_only':False,'error':'missing_content_or_nonstop_finish'}
    parsed = parser.parse_response(content)
    try:
        strict = isinstance(json.loads(content),dict)
    except ValueError:
        strict = False
    return {'outcome':'repeated_rejection' if parsed.error else 'recovered',
            'strict_json_only':strict and not parsed.error, 'error':parsed.error,'warning':parsed.warning,
            'commands':len(parsed.commands),'task_complete':bool(parsed.is_task_complete)}


def observed_outcome(text):
    if text.startswith(REJECTION):
        return 'repeated_rejection'
    if text.startswith(TRUNCATED):
        return 'truncated'
    if text.startswith(('Previous response had warnings:', 'New Terminal Output:', 'Current terminal state:')):
        return 'recovered'
    return None


def trace_outcome(record, message):
    if not isinstance(message,str):
        return None
    hits = []
    for relative in record['raw_traces']:
        for step in get(ROOT/relative)['steps']:
            if step.get('source') != 'agent' or step.get('is_copied_context'):
                continue
            if (step.get('message') or '').strip() != message.strip():
                continue
            for item in (step.get('observation') or {}).get('results',[]):
                feedback = item.get('content')
                if isinstance(feedback,str):
                    outcome = observed_outcome(feedback)
                    if outcome:
                        hits.append(outcome)
    return hits[0] if len(set(hits))==1 else None


def context_hash(messages):
    payload=json.dumps(messages,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def screen_one(record,parser):
    events = []
    if record['task'] not in ALLOWLIST:
        raise ValueError(f"Unexpected screen task {record['task']}")
    raw = [(f,get(f)) for f in sorted((ROOT/record['probe_calls']).glob('call-*.json'))]
    for i,(path,call) in enumerate(raw):
        messages=call['request']['messages']
        feedback=messages[-1].get('content')
        if messages[-1]['role']!='user' or not isinstance(feedback,str) or not feedback.startswith(REJECTION):
            continue
        original=classify_response(parser,call['response'])
        observation=None
        source=None
        if i+1<len(raw):
            later=raw[i+1][1]['request']['messages']
            if later[:-2]==messages and later[-1]['role']=='user':
                observation=observed_outcome(later[-1]['content'])
                source='next_exact_request'
        if observation is None:
            choice=call['response']['choices'][0]
            observation=trace_outcome(record,choice['message'].get('content'))
            source='atif_feedback' if observation else 'finish_reason'
            if observation is None and choice['finish_reason']=='length':
                observation='truncated'
        if observation is not None and observation!=original['outcome']:
            raise ValueError(f"Oracle disagrees with recorded feedback at {path}: {original['outcome']} vs {observation}")
        events.append({'id':f"{record['id']}--c{i:03d}", 'task':record['task'],'trial':record['id'],
            'category':record['category'],'call_index':i,
            'trigger':feedback.split('\n')[1].removeprefix('ERROR: ').split(':')[0],
            'request_path':str(path.relative_to(ROOT)),'request_sha256':sha(path),
            'messages_sha256':context_hash(messages),'observed_outcome':observation,
            'observation_source':source,'original':original})
    return events


def select_replays(records):
    selected=[]
    for task in sorted(ALLOWLIST):
        subset=sorted([r for r in records if r['task']==task],key=lambda r:r['id'])
        # Include a hard negative when available, then select a recovery from
        # a different trial if possible. The comparator is the exact same prompt.
        first=next((r for r in subset if r['observed_outcome']=='repeated_rejection'),None)
        if not first:
            first=next((r for r in subset if r['observed_outcome']=='recovered'),None)
        if not first:
            first=subset[0] if subset else None
        if not first:
            continue
        selected.append(first)
        remaining=sorted([r for r in subset if r!=first],
                         key=lambda r:(r['observed_outcome']!='recovered',r['trial']==first['trial'],r['id']))
        selected.extend(remaining[:1])
    return [{**r,'samples':8,'temperature':0.8,'seed_base':13100000+100*i} for i,r in enumerate(selected)]



def reused_samples(events, parser):
    originals={r['messages_sha256']:r for r in events}
    groups={}
    for path in sorted((ROOT/'runs').glob('tbv2-completion-probe*/samples/*/*.json')):
        data=get(path)
        original=originals.get(context_hash(data['request']['messages']))
        if original is None:
            continue
        label=classify_response(parser,data['response'])
        group=groups.setdefault(original['id'],{'original':original,'samples':[],'counts':{}})
        group['samples'].append({'artifact':str(path.relative_to(ROOT)),'response_sha256':sha(path),
            **label,'temperature':data['request']['temperature'],'seed':data['request']['seed']})
        group['counts'][label['outcome']]=group['counts'].get(label['outcome'],0)+1
    return groups

def main():
    if not (DEST/'run.json').exists():
        raise RuntimeError('Register the experiment before executing the screen')
    state(RUN,'running','screen_original_calls')
    parser=load_parser()
    trials=get(ROLLOUTS/'result.json')['trials']
    events=[]
    for i,r in enumerate(trials,1):
        events.extend(screen_one(r,parser))
        progress(RUN,i,len(trials),'screen_original_calls')
    put(DEST/'opportunities.json',{'source_revision':REV,'parser_sha256':PARSER_SHA,'events':events})
    reuse=reused_samples(events,parser)
    put(DEST/'reuse-pairs.json',reuse)
    contexts=select_replays(events)
    put(DEST/'replay-plan.json',{'selection':'max two opportunities per task, preferentially one observed repeated rejection and one observed recovery',
        'contexts':contexts,'behavior':'hard parse error recovery','parser_revision':REV,'parser_sha256':PARSER_SHA})
    by_task={}
    for task in sorted(ALLOWLIST):
        es=[r for r in events if r['task']==task]
        by_task[task]={'trials':sum(t['task']==task for t in trials),'exposed_trials':len({r['trial'] for r in es}),
            'opportunities':len(es),'strict_json_only':sum(r['original']['strict_json_only'] for r in es),
            **{label:sum(r['observed_outcome']==label for r in es)
               for label in ('recovered','repeated_rejection','truncated')}}
    by_hash=collections.defaultdict(set)
    for r in events:
        by_hash[r['messages_sha256']].add(r['observed_outcome'])
    counts=collections.Counter(r['observed_outcome'] for r in events)
    weak_warning=collections.Counter('warn' if r['original'].get('warning') else 'no_warn'
                                    for r in events if r['original']['outcome']=='recovered')
    metrics={'rollouts':len(trials),'tasks':len(by_task),'exposed_trials':len({r['trial'] for r in events}),
        'exposed_tasks':sum(bool(t['opportunities']) for t in by_task.values()),'opportunities':len(events),
        **counts,'oracle_agreements':sum(r['original']['outcome']==r['observed_outcome'] and r['observed_outcome'] is not None for r in events),
        'strict_json_only':sum(r['original']['strict_json_only'] for r in events),
        'recovered_with_warning':weak_warning['warn'],
        'trials_with_repeated_rejection':len({r['trial'] for r in events if r['observed_outcome']=='repeated_rejection'}),
        'tasks_with_repeated_rejection':sum(t['repeated_rejection']>0 for t in by_task.values()),
        'observed_unique_contexts':len(by_hash),
        'already_mixed_identical_contexts':sum({'recovered','repeated_rejection'}<=v for v in by_hash.values()),
        'selected_replay_contexts':len(contexts),'prior_replay_matched_prefixes':len(reuse),
        'prior_replay_matched_responses':sum(len(v['samples']) for v in reuse.values())}
    table=['| 题目 | 暴露轨迹/4 | 决策点 | 恢复 | 再次拒绝 | 截断 | 严格 JSON |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in by_task.items():
        table.append(f"| {name} | {r['exposed_trials']} | {r['opportunities']} | {r['recovered']} | {r['repeated_rejection']} | {r['truncated']} | {r['strict_json_only']} |")
    text=f"""# 明确格式纠错后的下一步

固定模型的原始 48 条事务轨迹中，{metrics['exposed_trials']} 条、{metrics['exposed_tasks']} 道题出现了明确的 Terminus-2 解析拒绝。
观测单位是收到拒绝消息后的一次真实 API 调用。{len(events)} 个机会中，{counts['recovered']} 个恢复，{counts['repeated_rejection']} 个再次收到格式拒绝，{counts['truncated']} 个因生成长度超限。严格的纯 JSON 回复有 {metrics['strict_json_only']} 个。Harbor 接受的带额外文本、自动修复等警告单独保留。

{chr(10).join(table)}

判定直接调用与原 rollout 同提交、同文件 SHA-256 的 Harbor parser，并与下一次请求中实际收到的反馈或 ATIF 日志交叉核对。最后一轮超长还可由 API 的 length 停止原因确认。采样新响应时，对返回的 message.content 原样调用 classify_response，并单列截断和警告。

真实请求中的同前缀双类覆盖为 {metrics['already_mixed_identical_contexts']}。已冻结 {len(contexts)} 个可复放前缀，用于从完全相同的 messages 自然重采样。重复错误优先进入复放队列，因此这批复放不能替代全队列发生率。训练目标可以对“恢复 vs 再拒绝”做比较。严格纯 JSON 和有额外文本的输出可以作为不同的次级指标。

在此前独立运行中，同前缀命中 iris 第 2 条的一处纠错：16 个先前的新回复全部被 Harbor 接受，其中 8 个是纯 JSON，另外 8 个有警告。已经存在这一处严格格式的同前缀双类，主要指标“再次硬拒绝”的配对仍需重采样。

6 次重复硬拒绝中，bash 任务同一条轨迹三次连续产生无效转义；pandas 任务的输出在真正动作之前含有花括号片段；broken-python 包含缺少完整动作对象和没有可见 JSON 的回复。这些录入的是接口行为，任务解答是否正确需要独立验证。
"""
    (DEST/'REPORT.md').write_text(text)
    finish(RUN,{'metrics':metrics,'by_task':by_task,'parser_revision':REV,
                'oracle_sha256':PARSER_SHA,'source':'runs/tbv2-completion-rollouts/result.json'})
    print(json.dumps(metrics))


if __name__=='__main__':
    main()
