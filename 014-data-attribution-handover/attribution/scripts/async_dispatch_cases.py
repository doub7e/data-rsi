"""Freeze one score-blind removable await per published source. Never run training programs."""
import ast,collections,hashlib,json,re,sys
from common import CONFIG,ROOT,get,put,run_path,now,state,sha

RUN='async-dispatch-training-edit';D=run_path(RUN)
KEY=re.compile(r'"keystrokes"\s*:\s*("(?:\\.|[^"\\])*")')
H='async-dispatch-attribution'


def register():
    if (D/'run.json').exists():return
    protocol={'at':now(),'selection':'Only genuine H200 training actions, one per source, sorted by (row,turn,message/command/program line). Ignore all attribution scores. Require a single standalone awaited coroutine call statement from the previously frozen AST label universe, unique textual expression in the action, no partial source window. At most 16 independent sources.',
      'treatments':'A. delete exactly the await and its following space => changed Python semantics; original awaited operation executes, edited coroutine expression is discarded. B. put balanced parentheses around the identical await expression; require identical AST, benign syntactic control.',
      'targets':'actual r004 raw discarded-minus-awaited/fair dispatch contrasts; frozen index curvature; train source gradient re-evaluated following each modification, no optimizer step. No training command execution.'}
    put(D/'protocol.json',protocol)
    put(D/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','title':'正确等待的训练操作 · 删除与等义括号干预','created_at':now(),'status':'planned','parameters':protocol,
      'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
      'artifacts':[{'label':'固定样本与改变位置','path':f'runs/{RUN}/selection.json'},{'label':'训练输入干预结果','path':f'runs/{RUN}/REPORT.md'}]})
    state(RUN,'planned','frozen_before_scores')


def prepare():
    import pyarrow.parquet as pq
    from async_dispatch_corpus import scripts
    records=[x for x in get(run_path('async-dispatch-corpus')/'matches.json') if x['h200'] and any(y['handling']=='awaited' for y in x['events'])]
    by=collections.defaultdict(list)
    for x in records:by[x['source_row']].append(x)
    turns={};ids={x['turn'] for x in records}
    for line in (run_path('prepare')/'turns.jsonl').open():
        t=json.loads(line)
        if t['index'] in ids:turns[t['index']]=t
        if len(turns)==len(ids):break
    candidates=[];skip=collections.Counter();off=0
    for item in get(run_path('assets')/'result.json')['dataset_files']:
        p=pq.ParquetFile(ROOT/item['path'])
        for rg in range(p.num_row_groups):
            n=p.metadata.row_group(rg).num_rows
            chosen=sorted(k for k in by if off<=k<off+n)
            if chosen:
                col=p.read_row_group(rg,columns=['conversations']).column(0)
                for row in chosen:
                    msgs=col[row-off].as_py(); source_candidates=[]
                    for rec in sorted(by[row],key=lambda x:x['turn']):
                        t=turns[rec['turn']];j=t['message_index']
                        if t['left'] or t['end']>CONFIG['sequence_limit']-100:continue
                        raw=msgs[j]['content']
                        assert hashlib.sha256(raw.encode()).hexdigest()==rec['target_sha256']
                        start=raw.rfind('</think>')+8 if '</think>' in raw else 0
                        keys=list(KEY.finditer(raw,start))
                        for e in rec['events']:
                            if e['handling']!='awaited' or e['command_index']>=len(keys):continue
                            k=keys[e['command_index']];cmd=json.loads(k[1])
                            bad=False
                            for body in scripts(cmd):
                                if hashlib.sha256(body.encode()).hexdigest()!=e['program_sha256']:continue
                                tree=ast.parse(body)
                                nodes=[z.value for z in ast.walk(tree) if isinstance(z,ast.Expr) and isinstance(z.value,ast.Await) and z.value.lineno==e['line'] and isinstance(z.value.value,ast.Call) and ast.unparse(z.value.value.func)==e['callee']]
                                if len(nodes)!=1:continue
                                expr=ast.get_source_segment(body,nodes[0])
                                if not expr or '\n' in expr or not expr.startswith('await ') or not re.match(r'^[A-Za-z0-9_. (),=\x27\x22+-]+$',expr):continue
                                if cmd.count(expr)!=1:continue
                                lit=json.dumps(expr,ensure_ascii=False)[1:-1]
                                if k[1].count(lit)!=1:continue
                                # Validate both program variants and exact AST change.
                                missing=body.replace(expr,expr[6:]);equiv=body.replace(expr,'('+expr+')')
                                assert ast.dump(ast.parse(equiv))==ast.dump(tree)
                                assert ast.dump(ast.parse(missing))!=ast.dump(tree)
                                k0=k.start(1)+k[1].index(lit);k1=k0+len(lit)
                                discarded=raw[:k0]+raw[k0+6:];paren=raw[:k0]+'('+raw[k0:k1]+')'+raw[k1:]
                                source_candidates.append({'turn':rec['turn'],'published_row':row,'task':t['task'],'message_index':j,
                                  'group':e['binding'],'expression':expr,'command_index':e['command_index'],'target_tokens':t['end']-t['start'],
                                  'context_tokens':t['end'],'raw':raw,'missing':discarded,'parenthesized':paren,'messages':msgs[:j+1]})
                    if source_candidates:candidates.append(source_candidates[0])
            off+=n
    cases=candidates[:16]
    put(D/'selection.json',{'cases':[{k:v for k,v in x.items() if k not in ('raw','missing','parenthesized','messages')} for x in cases],
        'eligible_sources':len(candidates),'eligible_known_await_turns_before_stricter_filter':len(records),
        'rule':'first eligible standalone statement in each source, deterministic published row order, no scores.'})
    return cases,turns


if __name__=='__main__':
    register()
    if sys.argv[1:]!=['register']:print(len(prepare()[0]))

