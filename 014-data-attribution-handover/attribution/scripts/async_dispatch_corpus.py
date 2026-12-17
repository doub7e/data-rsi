"""Score-blind mining of coroutine handling in training programs, without executing them."""
import ast
from collections import Counter
import hashlib
import json
import re
import shlex
import sys
from common import ROOT, finish, get, now, progress, put, run_path, sha, state

RUN='async-dispatch-corpus'; D=run_path(RUN)
HERE=re.compile(r"<<-?\s*['\x22]?([A-Za-z_]\w*)['\x22]?[^\n]*\n")
WARNING=re.compile(r"(?m)(?:^|\n)[^\n]{0,320}?:\d+: RuntimeWarning: coroutine ['\x22]([^'\x22\n]+)['\x22] was never awaited")
MARK=re.compile(r"\b(asyncio|await|async def|Queue)\b")
KNOWN={'sleep','wait_for','wait','to_thread','open_connection'}
AUDIT={'model':'OpenThinkerAgent-8B-ColdStartSFTForRL','classification':'Positive direct expression statement of proven coroutine: asyncio standard library known list, asyncio.Queue.put/get on a same-snippet bound variable, or same-snippet unqualified async def. Negative comparison is an awaited call of these callees. Other uses ignored. Statically recognized source form only. Distinct repeated warning observation requiring Python location reported separately. No training code execution. Full published corpus, H200 retained IDs separately.',
       'gating':'If fewer than 8 independent positive source rows in a pool, attribution metrics on this phenotype are descriptive only. Hash/read candidates before inspecting rankings.'}


def register():
    if (D/'run.json').exists():return
    put(D/'protocol.json',dict(AUDIT,at=now()))
    put(D/'run.json',{'schema_version':1,'id':RUN,'kind':'analysis','status':'planned','created_at':now(),
        'title':'训练语料中的协程投递 · 独立 AST 标签与实际警告','parameters':AUDIT,
        'sources':{k:f'runs/{RUN}/{v}.json' for k,v in [('status','state'),('progress','progress'),('results','result')]},
        'artifacts':[{'label':'判定与分母','path':f'runs/{RUN}/REPORT.md'},{'label':'候选编号与代码行','path':f'runs/{RUN}/matches.json'}]})
    state(RUN,'planned','registered_before_corpus_scan')


def scripts(command):
    seen=set()
    for m in HERE.finditer(command):
        stop=re.search(r'(?m)^'+re.escape(m[1])+r'$' ,command[m.end():])
        if stop:
            body=command[m.end():m.end()+stop.start()]
            if body not in seen:seen.add(body);yield body
    for m in re.finditer(r'(?:^|[;&|\n])\s*(?:\S*/)?python(?:3(?:\.\d+)?)?\s+-c\s+',command):
        try: args=shlex.split(command[m.end():])
        except ValueError:continue
        if args and args[0] not in seen:seen.add(args[0]);yield args[0]


def classify(body):
    try:tree=ast.parse(body)
    except (SyntaxError,ValueError,RecursionError):return []
    nodes=list(ast.walk(tree));parents={v:n for n in nodes for v in ast.iter_child_nodes(n)}
    aliases=set();queue_cls=set(); imported_coros=set()
    for n in nodes:
        if isinstance(n,ast.Import):
            aliases.update(v.asname or v.name for v in n.names if v.name=='asyncio')
        if isinstance(n,ast.ImportFrom) and n.module in ('asyncio','asyncio.queues'):
            queue_cls.update(v.asname or v.name for v in n.names if v.name=='Queue')
            if n.module=='asyncio':imported_coros.update(v.asname or v.name for v in n.names if v.name in KNOWN)
    names={n.name for n in nodes if isinstance(n,ast.AsyncFunctionDef) and isinstance(parents.get(n),ast.Module)}
    # Discard ambiguous bindings (overwrites of local funcs or queue instances).
    bound=Counter(n.id for n in nodes if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
    qvars=set()
    for n in nodes:
        if not isinstance(n,(ast.Assign,ast.AnnAssign)) or not isinstance(n.value,ast.Call):continue
        fn=n.value.func
        isq=(isinstance(fn,ast.Name) and fn.id in queue_cls) or (isinstance(fn,ast.Attribute) and fn.attr=='Queue' and isinstance(fn.value,ast.Name) and fn.value.id in aliases)
        if isq:
            for v in n.targets if isinstance(n,ast.Assign) else [n.target]:
                if isinstance(v,ast.Name) and bound[v.id]==1:qvars.add(v.id)
    out=[]
    for n in nodes:
        if not isinstance(n,ast.Call):continue
        fn=n.func;typ=None
        if isinstance(fn,ast.Name) and fn.id in (names|imported_coros) and not bound[fn.id]:
            typ='same_script_async_def' if fn.id in names else 'asyncio_function'
        if isinstance(fn,ast.Attribute) and isinstance(fn.value,ast.Name):
            if fn.value.id in aliases and fn.attr in KNOWN:typ='asyncio_function'
            if fn.value.id in qvars and fn.attr in ('put','get'):typ='asyncio_queue'
        if typ is None:continue
        p=parents[n]
        if isinstance(p,ast.Expr):direction='discarded'
        elif isinstance(p,ast.Await):direction='awaited'
        else:continue
        out.append({'binding':typ,'callee':ast.unparse(fn),'handling':direction,'line':n.lineno,
                    'program_sha256':hashlib.sha256(body.encode()).hexdigest()})
    return out


def main():
    register()
    if sys.argv[1:]==['register']:return
    import pyarrow.parquet as pq
    from behavior_scale_python_specificity import actions
    from behavior_scale_rank_review import observed_feedback
    state(RUN,'running','read_published_data_without_scores')
    snapshot=get(run_path('behavior-scale-format-attribution')/'index-snapshot.json')
    keep={i for sh in snapshot['shards'] for i in range(sh['start'],sh['end'])}
    lookup={}
    with (run_path('prepare')/'turns.jsonl').open() as f:
        for line in f:
            u=json.loads(line);lookup[(u['row'],u['message_index'])]=u['index']
    rows=0;total=0;matches=[]
    for s in get(run_path('assets')/'result.json')['dataset_files']:
        path=ROOT/s['path'];assert sha(path)==s['sha256']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=24,columns=['conversations']):
            for scalar in batch.column(0):
                messages=scalar.as_py()
                for j,m in enumerate(messages):
                    if m['role']!='assistant':continue
                    total+=1
                    following=messages[j+1] if j+1<len(messages) else None
                    obs=following['content'] if following and following['role']=='user' else ''
                    warning=WARNING.findall(obs) if 'was never awaited' in obs else []
                    events=[]
                    if MARK.search(m['content']):
                        acts=actions(m) or []
                        for ci,command in enumerate(acts):
                            if MARK.search(command):
                                for body in scripts(command):
                                    for event in classify(body):events.append(dict(event,command_index=ci))
                    if events or warning:
                        uid=lookup.get((rows,j))
                        matches.append({'source_row':rows,'message_index':j,'turn':uid,'h200':uid in keep,
                            'target_sha256':hashlib.sha256(m['content'].encode()).hexdigest(),
                            'observation_sha256':hashlib.sha256(obs.encode()).hexdigest(),
                            'feedback':observed_feedback(following)[0],'events':events,'observed_warning_names':warning})
                rows+=1
            progress(RUN,rows,9437,'read_source_rows')
    put(D/'matches.json',matches)
    summary={}
    for pool,records in [('all',matches),('h200',[x for x in matches if x['h200']])]:
        out={}
        for tag,rule in [('discarded',lambda x:any(y['handling']=='discarded' for y in x['events'])),
                         ('awaited',lambda x:any(y['handling']=='awaited' for y in x['events'])),
                         ('warning',lambda x:bool(x['observed_warning_names'])),
                         ('discarded_warning',lambda x:bool(x['observed_warning_names']) and any(y['handling']=='discarded' for y in x['events'])),
                         ('queue_discarded',lambda x:any(y['handling']=='discarded' and y['binding']=='asyncio_queue' for y in x['events']))]:
            chosen=[x for x in records if rule(x)];out[tag]={'turns':len(chosen),'sources':len({x['source_row'] for x in chosen})}
        summary[pool]=out
    lines=['# 训练数据中的异步投递','',
     '只分析助手命令中可解析成 Python 模块的 heredoc 或 python -c 参数。写入文件的程序和实际调用的程序都可能携带该语法；Python 带文件行号的真实 RuntimeWarning 单列。','',
     '|样本池|分类|匹配 turn|源行|','|---|---|---:|---:|']
    for pool,s in summary.items():
        for k,v in s.items():lines.append(f"|{pool}|{k}|{v['turns']}|{v['sources']}|")
    (D/'REPORT.md').write_text('\n'.join(lines)+'\n')
    finish(RUN,{'metrics':{'train_rows':rows,'train_assistant_turns':total,'candidate_turns':len(matches),
       'h200_discarded_sources':summary['h200']['discarded']['sources'],'all_discarded_sources':summary['all']['discarded']['sources']},'summary':summary})


if __name__=='__main__':main()

