"""Compare real retrieved training responses with and without their stored thought block."""
from collections import Counter
import sys

from behavior_native_parser_baseline import pinned_parser
from behavior_scale_format import classify_response
from common import finish, get, now, progress, put, run_path, sha, state

RUN = 'think-training-parser-readback'
DEST = run_path(RUN)
MAIN = run_path('think-repeat-common-opening-control')
HOLD = run_path('think-repeat-heldout-attribution')


def register():
    if (DEST/'run.json').exists():
        return
    inputs = {'main':MAIN/'head-evidence.json','heldout':HOLD/'retrieval.json',
              'extremes':MAIN/'chronology-readback.json'}
    proto = {'source_sha256':{k:sha(p) for k,p in inputs.items()},
             'selection':'Exact raw main top 10/bottom 5 and independent heldout top and bottom 10 previously exported.',
             'intervention':'Replay the actual stored training target and the exact suffix after its only closing think tag on the pinned parser. No terminal execution and no sampled reconstruction.',
             'limitation':'Training-time original server/API split is not observed in the published SFT target; offline parser output cannot identify what training-time harness saw.'}
    put(DEST/'protocol.json',proto)
    put(DEST/'run.json',{'schema_version':1,'id':RUN,'title':'LoRIF · 召回训练目标的原版解析器离线检查',
        'kind':'analysis','status':'planned','created_at':now(),
        'parameters':{'input_runs':[MAIN.name,HOLD.name],'protocol':'pinned Harbor text-only parser, raw target and exact suffix'},
        'sources':{k:f'runs/{RUN}/{f}.json' for k,f in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':label,'path':f'runs/{RUN}/{f}'} for f,label in [
           ('protocol.json','预注册检查与输入哈希'),('parser-readback.json','逐条文本与原始反馈'),('REPORT.md','检查结果'),
        ]]})
    state(RUN,'planned','saved_unfiltered_retrieval_panel')


def compute():
    assert (DEST/'run.json').exists()
    proto=get(DEST/'protocol.json')
    a,b,c=(MAIN/'head-evidence.json',HOLD/'retrieval.json',MAIN/'chronology-readback.json')
    assert proto['source_sha256']=={'main':sha(a),'heldout':sha(b),'extremes':sha(c)}
    actual={r['turn']:r for r in get(a)['rows']}
    actual.update({int(k):v for k,v in get(b)['rows'].items()})
    views=get(c)['panels']
    ids=sorted({v['turn'] for p in views.values() for v in p['rows']})
    parser=pinned_parser()
    state(RUN,'running','pinned_text_only_parser_replay')
    output={}
    def replay(text):
        return classify_response(parser,{'choices':[{'message':{'content':text},'finish_reason':'stop'}]})
    for i,turn in enumerate(ids):
        r=actual[turn]
        raw=r['target']
        if raw.count('<think>')==raw.count('</think>')==1 and raw.lstrip().startswith('<think>'):
            thought,_,suffix=raw.partition('</think>')
            parsed=replay(suffix)
        else:
            thought,parsed='',None
        f=r['following'] or ''
        before_terminal=f.split('New Terminal Output:',1)[0]
        output[str(turn)]={'turn':turn,'source_row':r['published_row'],'target_message':r['message_index'],
                          'training_target':raw,'following_feedback':before_terminal,
                          'recorded_next_status':r['following_status'],
                          'raw':replay(raw),'exact_suffix':parsed,
                          'suffix_starts_with_fence':bool(thought and suffix.lstrip().startswith('```'))}
        if (i+1)%4==0 or i+1==len(ids):
            progress(RUN,i+1,len(ids),'pinned_text_only_parser_replay')
    totals={}
    for name,view in views.items():
        block=[output[str(r['turn'])] for r in view['rows']]
        sums=Counter()
        for r in block:
            sums['rows']+=1
            sums['archived_warning']+=r['recorded_next_status']=='accepted_warning'
            sums['raw_warning']+=bool(r['raw'].get('warning'))
            if r['exact_suffix'] is not None:
                before,after=r['raw'],r['exact_suffix']
                sums['single_block']+=1
                sums['suffix_warning']+=bool(after.get('warning'))
                sums['raw_warning_disappears']+=bool(before.get('warning')) and not bool(after.get('warning'))
                sums['parser_reject_recovers']+=before['outcome']=='repeated_rejection' and after['outcome']=='recovered'
                sums['trailing_fence']+=r['suffix_starts_with_fence']
        totals[name]=dict(sums)
    put(DEST/'parser-readback.json',{'panels':totals,'examples':output})
    lines=['# 召回训练回合中的解析警告','',
            '只读已经出版的训练目标和实际下一条工具反馈。通过同一原版 Harbor 文本解析器，先重放整个存档目标，再重放唯一闭合思考标签之后的文字。','',
            '| 全库排行截面 | 评估样本 | 原轨迹带警告接受 | 全目标重放有警告 | 去掉单块后仍有警告 | 去掉单块后警告消失 | 尾部从代码围栏开始 |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,total in totals.items():
        vals=[total.get(k,0) for k in ('rows','archived_warning','raw_warning','suffix_warning','raw_warning_disappears','trailing_fence')]
        lines.append(f"| {name} | "+' | '.join(str(x) for x in vals)+' |')
    lines.extend(['','原任务创建时 API 是否提前抽取 reasoning 仍然未知。这个重放测量存档文本的作用，原始真实回执保留在每条记录里。','',
                  '[全部训练回复、两种解析结果和真实反馈](parser-readback.json)'])
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'unique_training_turns':len(ids),'unfiltered_ranking_panel_count':len(views),
                            'single_block_turns':sum(r['exact_suffix'] is not None for r in output.values())},'report':'REPORT.md'})


if __name__=='__main__':
    {'register':register,'compute':compute}[sys.argv[1]]()
