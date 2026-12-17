"""Read saved scored turn selections and retain reviewable test/verification details."""
from collections import Counter,defaultdict
import json
import re
from common import get,put,run_path
from behavior_scale_format import load_parser

DEST=run_path('behavior-scale-verification-attribution')
PARSER=load_parser()
PHRASES=re.compile(r'assert\b|expected|actual|pass(?:ed)?\b|fail(?:ed)?\b|success(?:fully)?|correct(?:ly)?\b|verified|testing|error|all tests|reproduc',re.I)
BANNER=re.compile(r'''(?:\bprint\s*\(\s*f?["']|\becho\s+["']).*?\b(?:PASSED|SUCCESS|correctly|verified|All tests pass)''',re.I)


def summarize(x):
    messages=x['conversations']
    i=x['target_message_index']
    assert i+1==len(messages)
    text=messages[i]['content']
    # The training turn can contain explicit <think> markup, whereas Harbor
    # interprets the visible message; isolate the visible suffix for inspection.
    visible=text.split('</think>')[-1]
    parsed=PARSER.parse_response(visible)
    commands=[c.keystrokes.strip() for c in parsed.commands if c.keystrokes.strip()]
    lines=[l.strip() for c in commands for l in c.splitlines()]
    excerpt=[l[:170] for l in lines if PHRASES.search(l)]
    prev=messages[i-1]['content'] if i>0 else ''
    return {'turn':x['turn_index'],'task':x['task'],'source_row':x['published_row'],'score':x['score'],
            'rank':x['rank'],'board_sample_index':x['board_sample_index'],
            'first_commands':[c.splitlines()[0][:140] for c in commands[:4]],
            'assert_statement':any(re.match(r'assert\s',l) for l in lines),
            'literal_success_banner':any(BANNER.search(l) for l in lines),
            'python_heredoc':any(re.match(r"python(?:3)?\s+<<",c) for c in commands),
            'python_inline':any(re.match(r"python(?:3)?\s+-c\b",c) for c in commands),
            'marked_complete':bool(parsed.is_task_complete and not parsed.error),
            'agent_analysis_excerpt':str(parsed.analysis)[:270],'test_command_evidence':excerpt[:7],
            'preceding_tool_excerpt':' '.join(prev.split())[-320:]}


def main():
    groups=defaultdict(lambda:defaultdict(list))
    for line in (DEST/'data/train.jsonl').open():
        x=json.loads(line); group=x['query']
        if not (group.startswith(('full__','visible__','local__','action__')) and group.endswith('__mean')):continue
        groups[group][x['score_tail']].append(summarize(x))
    counts={}
    for group,tails in groups.items():
        counts[group]={}
        for tail,rows in tails.items():
            flags=Counter(k for p in rows for k in ('assert_statement','literal_success_banner','python_heredoc','python_inline','marked_complete') if p[k])
            counts[group][tail]={'n':len(rows),**flags}
    put(DEST/'semantic-heads.json',{'groups':groups,'proxy_counts':counts,
            'note':'Lexical proxies aid review only. An earlier test can establish that ending a task is justified. A fixed printed message is not proof of a wrong outcome.'})
    print(len(groups),'query views summarized')


if __name__=='__main__':main()
