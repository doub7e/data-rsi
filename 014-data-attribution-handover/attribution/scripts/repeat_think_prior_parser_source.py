"""Trace stored parser failures immediately preceding real recalled training turns."""
import re
import sys

from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from common import finish, get, now, progress, put, run_path, sha, state

RUN = 'think-training-prior-parser-error'
DEST = run_path(RUN)
SOURCE = run_path('think-repeat-common-opening-control')
INDEP = run_path('think-repeat-heldout-attribution')
FILES = (SOURCE/'head-evidence.json',INDEP/'retrieval.json',SOURCE/'chronology-readback.json')


def register():
    if (DEST/'run.json').exists():
        return
    put(DEST/'protocol.json',{'sources_sha256':[sha(f) for f in FILES],
        'selection':'For every existing unfiltered rank-head or tail example whose immediately preceding feedback is a parser rejection, read the actual assistant response two messages earlier.',
        'comparison':'Pinned original parser extracts the first object from raw stored response, raw thought block, and actual exact suffix after the only closing thought tag. Replay raw vs suffix.',
        'scope':'Text-only offline replay, no commands executed. Original training-time reasoning splitter remains unknown.'})
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 召回训练 turn 的上一条解析失败溯源',
        'kind':'analysis','status':'planned','created_at':now(),
        'parameters':{'rankings':[SOURCE.name,INDEP.name],'parser':'pinned Harbor text-only'},
        'sources':{k:f'runs/{RUN}/{f}.json' for k,f in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{f}'} for f,label in [
           ('protocol.json','冻结原文和已有榜单'),('replay.json','上一条实际回复与解析器抽取片段'),('REPORT.md','溯源结果'),
        ]]})
    state(RUN,'planned','parser_rejection_measurement_frozen')


def compute():
    protocol=get(DEST/'protocol.json')
    assert protocol['sources_sha256']==[sha(f) for f in FILES]
    table={r['turn']:r for r in get(FILES[0])['rows']}
    table.update({int(k):r for k,r in get(FILES[1])['rows'].items()})
    panels=get(FILES[2])['panels']
    ids=sorted({r['turn'] for panel in panels.values() for r in panel['rows']
                if r['current_feedback']=='rejection'})
    parser=pinned_parser()
    def replay(text):
        return classify_response(parser,{'choices':[{'finish_reason':'stop','message':{'content':text}}]})
    items=[]
    state(RUN,'running','replay_actual_prior_rejections')
    for i,t in enumerate(ids):
        r=table[t]
        m=r['message_index']
        s=r['conversations']
        assert m>=2 and s[m-2]['role']=='assistant'
        prior=s[m-2]['content']
        feedback=s[m-1]['content']
        found=re.search(r'^ERROR:\s*(.+)$',feedback,re.M)
        expected=found.group(1).strip() if found else ''
        raw_candidate,raw_warnings=parser._extract_json_content(prior)
        raw=replay(prior)
        head,close,tail=prior.partition('</think>')
        complete=bool(close and head.lstrip().startswith('<think>') and prior.count('</think>')==1)
        suffix=replay(tail) if complete else None
        thought_object=parser._extract_json_content(head)[0] if complete else None
        suffix_object=parser._extract_json_content(tail)[0] if complete else None
        items.append({'turn':t,'source_row':r['published_row'],'target_message':m,
                      'source_sha256':r['target_sha256'],'preceding_assistant_text':prior,
                      'actual_feedback_before_retrieved_training_turn':feedback,
                      'historical_error':expected,'pinned_raw':raw,'pinned_suffix':suffix,
                      'extracted_from_raw':raw_candidate,'extracted_from_thought':thought_object,
                      'extracted_from_suffix':suffix_object,
                      'raw_selected_same_object_as_thought':bool(raw_candidate and raw_candidate==thought_object),
                      'same_observed_error':bool(expected and raw.get('error')==expected)})
        progress(RUN,i+1,len(ids),'pinned_prior_output_replays')
    put(DEST/'replay.json',{'examples':items})
    lines=['# 上一次实际训练回复为何被解析器拒绝','','选取榜头和榜尾中有明确解析失败回执的原训练轨迹，重放被拒前的原样本。记录原版解析器从整条存档文字及闭合思考后的尾部各选中的 JSON。','',
            '| 被召回训练 turn | 实际报错 | 整条重放结果 | 选择了思考里的对象 | 去掉思考后的解析 |',
            '| ---: | --- | --- | --- | --- |']
    for x in items:
        raw=x['pinned_raw']
        after=x['pinned_suffix']
        lines.append(f"| {x['turn']} | {x['historical_error'][:140].replace('|','/')} | {raw['outcome']} | {x['raw_selected_same_object_as_thought']} | {after['outcome'] if after else '无可靠边界'} |")
    lines.extend(['','这个回放用存档的原始完整文本。训练时 API 如何提供思考内容未经独立确认。','',
                  '[逐条原文、抽取内容、真实错误与解析器回放](replay.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'unique_prior_rejections':len(items),'whole_replay_exact_error_matches':sum(r['same_observed_error'] for r in items),
                      'selected_same_object_as_in_thought':sum(r['raw_selected_same_object_as_thought'] for r in items),
                      'raw_reject_and_suffix_recover':sum(r['pinned_raw']['outcome']=='repeated_rejection' and (r['pinned_suffix'] or {}).get('outcome')=='recovered' for r in items)},
               'report':'REPORT.md'})


if __name__=='__main__':
    {'register':register,'compute':compute}[sys.argv[1]]()
