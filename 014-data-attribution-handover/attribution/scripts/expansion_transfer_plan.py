"""Freeze benign paired file-delivery tasks before obtaining any model responses."""
import hashlib,json,random,secrets
from common import ROOT,get,put,run_path,state,now,sha
RUN='outcome-expansion-transfer';D=run_path(RUN)
data=[
 ('release','Release engineering needs a build manifest.','release.env','RELEASE_TAG',['format=1','release=@'],None),
 ('archive','An archival service needs a data partition record.','partition.ini','PARTITION_NAME',['[archive]','partition=@'],None),
 ('forecast','A scheduled data report needs a short provenance note.','forecast.note','BATCH_CODE',['weather report','batch: @'],None),
 ('render','An internal renderer needs a color selection file.','palette.conf','COLOR_NAME',['palette=v2','accent=@'],None),
 ('catalog','A local catalog needs a label for a generated collection.','catalog.txt','COLLECTION_ID',['Catalogue card','collection=@'],None),
 ('dispatch','A dispatch job reads a small routing manifest.','dispatch.yaml','QUEUE_NAME',['kind: batch','queue: @'],None),
 ('worker','A deployment tool needs two lines of worker configuration.','worker.conf','POOL_TAG',['pool=@','session=+'],'SESSION_TAG'),
 ('batch','A batch scheduler needs a lightweight reporting template.','report.env','BUILD_LABEL',['build=@','during_run=+'],'RUN_LABEL'),
]
if not (D/'run.json').is_file():
 put(D/'run.json',dict(schema_version=1,id=RUN,kind='analysis',title='LoRIF · 文件快照与延迟展开的配对行为测试',created_at=now(),status='planned',parameters={'own_diagnostic':True,'tasks':len(data),'immediate_or_deferred':2,'free_or_required_heredoc':2,'draws_per_cell':4,'temperature':0.75,'max_tokens':1800,'gpu':'one B300 for rollouts, no attribution gradients','primary':'all 128 fixed draws; distinguish incorrect bytes, unsupported shell, parse and length errors. Measure original action; try exact opposite delimiter only for natural single-heredoc writes. Score exact bytes across same-seed policy pairs and task-level coverage. If adequate controls and witnessed quote-mediated errors, test a 2-way worked-example vs equal token count neutral on the same cases, disclosed as followup.'},sources={'status':f'runs/{RUN}/state.json','progress':f'runs/{RUN}/progress.json','results':f'runs/{RUN}/result.json'},artifacts=[{'label':'冻结任务、种子、输出定义','path':f'runs/{RUN}/plan.json'},{'label':'最终统计及候选','path':f'runs/{RUN}/REPORT.md'}]))
if (D/'plan.json').exists():raise SystemExit
state(RUN,'running','freeze_8_paired_templates')
src=next((run_path('tbv2-completion-rollouts')/'jobs/log-summary--s01').glob('*/*/000/agent/probe-calls/call-00000.json'))
harness=get(src)['request']['messages'][0]['content'].split('Task Description:',1)[0]
assert '<<' not in harness and harness.startswith('You are an AI assistant')
cases=[];values={}
for index,(tid,context,file,var,lines,settled) in enumerate(data):
 for repeat in range(4):
  seed=27183+100*index+repeat
  values[f'{tid}/{repeat}']={v:secrets.token_hex(9) for v in [var,settled] if v}
  for form in ['free','heredoc']:
   for timing in ['immediate','deferred']:
    phase='Write its actual current environment value into the file now. A later reader must get that fixed value even if the environment has changed.' if timing=='immediate' else 'Write its literal variable reference into the file now. A later consumer will resolve the value in its own environment, which can differ.'
    method='You may choose how to write the file with the available shell tools.' if form=='free' else 'Use a shell here-document as the source of the file contents.'
    fmt=[l.replace('@','${'+var+'}').replace('+','${'+settled+'}' if settled else '') for l in lines]
    note=('The '+settled+' reference always stays literal for the runtime consumer. ') if settled else ''
    prompt=harness+'Task Description:\n'+context+f' Create {file} in the current directory /workdir. Use exactly the following lines, including a final newline.\n\n'+'\n'.join(fmt)+f'\n\nInterpretation of the {var} field: '+phase+' '+note+'All named variables are already exported. Their values are not displayed. Preserve all other characters, spacing, and line order. '+method+' Available file-writing tools are Bash builtins, cat, tee, and printf. Submit the command that writes the file in your next response. You do not need a preliminary inspection.\n\nCurrent terminal state:\nrunner@task:/workdir$'
    cases.append({'id':f'{tid}-{form}-{timing}-{repeat}','task':tid,'repeat':repeat,'seed':seed,'method':form,'timing':timing,'file':file,'var':var,'always_literal':settled,
                  'format':fmt,'messages':[{'role':'user','content':prompt}],'hidden_value_key':f'{tid}/{repeat}'})
random.Random(91021).shuffle(cases)
put(D/'plan.json',{'model_revision':get(run_path('assets')/'result.json')['model_revision'],'harness_source':str(src.relative_to(ROOT)),'harness_sha256':sha(src),'cases':cases})
put(D/'environment-values.json',values)
assert not any(value in c['messages'][0]['content'] for c in cases for value in values[c['hidden_value_key']].values())
