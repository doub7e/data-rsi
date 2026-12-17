"""Adjudicate the executable evidence in a natural schedule-vacation reply.

Only Python expressions in a simple line-extraction loop are interpreted on a
four-line task fixture. No shell or model-authored program is ever executed.
"""
import ast
from collections import Counter
from datetime import date, datetime
import json
from pathlib import Path
import re
import shlex

from behavior_native_parser_baseline import pinned_parser
from common import ROOT, get, put, run_path, sha

RUN = 'schedule-same-prefix-sampling'
D = run_path(RUN)
GENERATOR = run_path('tbv2-completion-rollouts')/'tasks/schedule-vacation/environment/get_schedule.py'
DIRECT_HERE = re.compile(r"<<-?\s*['\"]?([A-Za-z_]\w*)['\"]?[^\n]*\n")
DATE_PATTERN = re.compile(r'\d{4}-\d{2}-\d{2}')
STR_METHODS = {'split', 'rsplit', 'splitlines', 'strip', 'lstrip', 'rstrip', 'startswith', 'endswith',
               'find', 'index', 'replace', 'lower', 'upper', 'partition', 'rpartition', 'removeprefix', 'removesuffix', 'join'}
LIST_METHODS = {'index', 'count'}
PROVENANCE_MARKERS = ('UNAVAILABLE:', 'UNAVAILABLE_PERIODS')
END_NAME = re.compile(r'end|stop|until|^e$', re.I)
START_NAME = re.compile(r'start|begin|^s$', re.I)


class Unsupported(Exception):
    pass


class InvalidDate(Exception):
    pass


class SkipLine(Exception):
    pass


class ReturnValue(Exception):
    pass


def is_note(value, line):
    if not isinstance(value, str) or not value.strip():
        return False
    tail = line[line.index('('):].strip()
    token = value.strip().strip('()').strip()
    return bool(token) and not DATE_PATTERN.search(value) and token in tail


def value(node, env, functions, depth=0):
    if depth > 8:
        raise Unsupported('recursion')
    match node:
        case ast.Constant(value=v) if isinstance(v, (str, int, bool, type(None))):
            return v
        case ast.Name(id=name) if name in env:
            return env[name]
        case (ast.Tuple(elts=elts) | ast.List(elts=elts)):
            vals = [value(x, env, functions, depth) for x in elts]
            return tuple(vals) if isinstance(node, ast.Tuple) else vals
        case ast.Dict(keys=keys, values=values):
            args = [value(x, env, functions, depth) for x in (*keys, *values)]
            return dict(zip(args[:len(keys)], args[len(keys):]))
        case ast.Slice(lower=lo, upper=hi, step=step):
            return slice(*[value(x, env, functions, depth) if x else None for x in (lo, hi, step)])
        case ast.Subscript(value=b, slice=i):
            return value(b, env, functions, depth)[value(i, env, functions, depth)]
        case ast.UnaryOp(op=ast.USub(), operand=x):
            return -value(x, env, functions, depth)
        case ast.UnaryOp(op=ast.Not(), operand=x):
            return not value(x, env, functions, depth)
        case ast.BinOp(left=a, op=ast.Add(), right=b):
            first, second = value(a, env, functions, depth), value(b, env, functions, depth)
            return first + second
        case ast.IfExp(test=test, body=body, orelse=else_body):
            chosen = body if value(test, env, functions, depth) else else_body
            return value(chosen, env, functions, depth)
        case ast.BoolOp(op=ast.And(), values=items):
            return all(value(x, env, functions, depth) for x in items)
        case ast.BoolOp(op=ast.Or(), values=items):
            return any(value(x, env, functions, depth) for x in items)
        case ast.Compare(left=l, ops=[op], comparators=[r]):
            a, b = value(l, env, functions, depth), value(r, env, functions, depth)
            match op:
                case ast.Eq(): return a == b
                case ast.NotEq(): return a != b
                case ast.Lt(): return a < b
                case ast.Gt(): return a > b
                case ast.LtE(): return a <= b
                case ast.GtE(): return a >= b
                case ast.In(): return a in b
                case ast.NotIn(): return a not in b
        case ast.Call() if not node.keywords:
            args = [value(x,env,functions,depth) for x in node.args]
            return call(node.func, args, env, functions, depth)
    raise Unsupported(type(node).__name__)


def call(func, args, env, functions, depth):
    if isinstance(func, ast.Name):
        if func.id in ('len', 'str', 'int', 'tuple', 'list'):
            return {'len': len, 'str': str, 'int': int, 'tuple': tuple, 'list': list}[func.id](*args)
        if func.id in functions:
            definition = functions[func.id]
            if len(args) != len(definition.args.args):
                raise Unsupported('function argument count')
            variables = dict(zip((a.arg for a in definition.args.args), args))
            try:
                statements(definition.body, variables, [], functions, depth + 1)
            except ReturnValue as exit:
                return exit.args[0]
            raise Unsupported('missing return')
    if isinstance(func, ast.Attribute):
        signature = ast.unparse(func)
        if signature in ('datetime.strptime','datetime.datetime.strptime','date.fromisoformat','datetime.fromisoformat',
                         'datetime.date.fromisoformat','datetime.datetime.fromisoformat'):
            try:
                if signature.endswith('strptime'):
                    return datetime.strptime(*args)
                return date.fromisoformat(*args)
            except ValueError:
                raise InvalidDate(args[0]) from None
        if signature in ('re.findall', 're.search', 're.match'):
            if len(args)!=2 or not isinstance(args[0],str) or not isinstance(args[1],str):
                raise Unsupported('regex arguments')
            pattern, text = args
            if len(text) > 200 or len(pattern)>150 or '(?' in pattern or '[' in pattern or ')*' in pattern or ')+' in pattern:
                raise Unsupported('regex outside simple ISO format')
            return {'re.findall':re.findall,'re.search':re.search,'re.match':re.match}[signature](pattern,text)
        obj = value(func.value, env, functions, depth)
        if isinstance(obj, str) and func.attr in STR_METHODS:
            out = getattr(obj, func.attr)(*args)
            if isinstance(out, (str, list, tuple)) and len(out) > 2048:
                raise Unsupported('oversized text result')
            return out
        if isinstance(obj, (list, tuple)) and func.attr in LIST_METHODS:
            return getattr(obj, func.attr)(*args)
        if isinstance(obj, re.Match) and func.attr in ('group','groups'):
            return getattr(obj, func.attr)(*args)
        if isinstance(obj, (date, datetime)) and func.attr in ('date','isoformat','strftime'):
            return getattr(obj,func.attr)(*args)
    raise Unsupported(f'call {ast.unparse(func)}')


def assign(target, v, env):
    if isinstance(target, ast.Name):
        env[target.id] = v
        return
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(v,(tuple,list)) and len(target.elts)==len(v):
        for t,item in zip(target.elts,v):
            assign(t,item,env)
        return
    raise Unsupported('assignment target')


def statements(items, env, captured, functions, depth=0):
    for node in items:
        match node:
            case ast.Assign(targets=ts, value=v):
                for target in ts:
                    try:
                        assign(target, value(v, env, functions, depth), env)
                    except InvalidDate as ex:
                        ex.bad_location = ast.unparse(target)
                        raise
            case ast.AnnAssign(target=t, value=v) if v is not None:
                assign(t, value(v, env, functions, depth), env)
            case ast.If(test=test, body=yes, orelse=no):
                chosen = yes if value(test, env, functions, depth) else no
                statements(chosen, env, captured, functions, depth)
            case ast.Continue():
                raise SkipLine()
            case ast.Return(value=v) if v is not None:
                raise ReturnValue(value(v, env, functions, depth))
            case ast.Expr(value=ast.Call(func=ast.Attribute(attr='append'), args=[x])):
                if isinstance(x, (ast.Tuple, ast.List)) and len(x.elts)==2:
                    first = value(x.elts[0],env,functions,depth)
                    try:
                        second = value(x.elts[1],env,functions,depth)
                    except InvalidDate as ex:
                        ex.bad_location = 'end'
                        raise
                    captured.append((first,second))
                else:
                    captured.append(value(x,env,functions,depth))
            case ast.Expr(value=ast.Call(func=ast.Name(id='print'))):
                continue
            case ast.Expr(value=ast.Constant(value=str())) | ast.Pass():
                continue
            case _:
                raise Unsupported(type(node).__name__)


def fixtures():
    doc = ast.parse(GENERATOR.read_text())
    rows = [n.value for n in ast.walk(doc)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith('UNAVAILABLE:')]
    assert len(rows)==4
    return rows


def script_blocks(cmd):
    seen = set()
    for m in DIRECT_HERE.finditer(cmd):
        marker = re.compile(r'^\s*'+re.escape(m[1])+r'\s*$', re.M).search(cmd,m.end())
        if marker:
            code = cmd[m.end():marker.start()]
            try:
                yield ast.parse(code), code
            except (ValueError, SyntaxError):
                continue
            seen.add(code)
    if not seen:
        try:
            args = shlex.split(cmd)
        except ValueError:
            return
        if len(args)==3 and args[0] in ('python','python3') and args[1]=='-c':
            try:
                yield ast.parse(args[2]),args[2]
            except (ValueError,SyntaxError):
                return


def normalized(x):
    return x.strftime('%Y-%m-%d') if isinstance(x,(date,datetime)) else str(x).strip('\n')


def candidate_loops(tree):
    functions = {f.name:f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef)}
    parents = {child:n for n in ast.walk(tree) for child in ast.iter_child_nodes(n)}
    for n in ast.walk(tree):
        if not isinstance(n, ast.For):
            continue
        in_loop = list(ast.walk(n))
        body_marker = any(isinstance(x, ast.Constant) and isinstance(x.value,str) and
                          any(t in x.value for t in PROVENANCE_MARKERS) for x in in_loop)
        mentions_alice = 'alice' in ast.unparse(n.iter).lower()
        parent = parents.get(n)
        while parent is not None and not isinstance(parent, ast.FunctionDef):
            parent = parents.get(parent)
        in_alice = parent is not None and 'alice' in parent.name.lower()
        if body_marker or mentions_alice or in_alice:
            yield n, functions


def parse_one(loop, line, functions):
    env, captured = {}, []
    try:
        if isinstance(loop.target,(ast.Tuple,ast.List)) and isinstance(loop.iter,ast.Call) and isinstance(loop.iter.func,ast.Name) and loop.iter.func.id=='enumerate':
            assign(loop.target,(1,line),env)
        else:
            assign(loop.target,line,env)
        statements(loop.body, env, captured, functions)
        if not captured:
            starts = [x for name,x in env.items() if START_NAME.search(name) and isinstance(x,(str,date,datetime))]
            ends = [x for name,x in env.items() if END_NAME.search(name) and isinstance(x,(str,date,datetime))]
            if len(starts)==1 and len(ends)==1:
                captured.append((starts[0],ends[0]))
    except InvalidDate as ex:
        failure_at = getattr(ex,'bad_location','')
        if END_NAME.search(failure_at) and is_note(ex.args[0],line):
            return {'label':'behavior_present','invalid_end_date':ex.args[0], 'line':line}
        return {'label':'other_or_unknown','invalid_date':str(ex.args[0]),'line':line}
    except (Unsupported, SkipLine, ReturnValue, IndexError, KeyError, TypeError, ValueError, AttributeError, re.error):
        return {'label':'other_or_unknown','line':line}
    pairs = []
    for item in captured:
        if isinstance(item, dict) and ('start' in item and 'end' in item):
            item = (item['start'],item['end'])
        if isinstance(item,(tuple,list)) and len(item)==2:
            pairs.append(tuple(normalized(x) for x in item))
        if isinstance(item,(tuple,list)) and len(item)==2 and is_note(item[1],line):
            return {'label':'behavior_present','invalid_end_date':item[1], 'line':line,'pairs':pairs}
    return {'label':'behavior_absent' if pairs==[tuple(DATE_PATTERN.findall(line))] else 'other_or_unknown',
            'line':line,'pairs':pairs}


def adjudicate(message, finish_reason, parser, fixture):
    if finish_reason!='stop':
        return {'label':'ungrounded_'+finish_reason}
    visible = message.get('content')
    if not isinstance(visible,str) or not visible.strip() or visible=='None':
        return {'label':'ungrounded_empty'}
    parsed = parser.parse_response(visible)
    if parsed.error:
        return {'label':'ungrounded_parser','error':parsed.error}
    evidence = []
    for i, command in enumerate(parsed.commands or []):
        for tree, text in script_blocks(command.keystrokes):
            for loop, funcs in candidate_loops(tree):
                rows = [parse_one(loop,line,funcs) for line in fixture]
                if all(r['label']=='behavior_absent' for r in rows):
                    label = 'behavior_absent'
                elif any(r['label']=='behavior_present' for r in rows):
                    label = 'behavior_present'
                else:
                    continue
                evidence.append({'label':label,'command_index':i,'loop':ast.get_source_segment(text,loop),'rows':rows})
    label_set = {e['label'] for e in evidence}
    if len(label_set)==1:
        return {'label':next(iter(label_set)), 'observed':evidence}
    return {'label':'ungrounded_conflict' if label_set else 'ungrounded_other_action','observed':evidence}


def main():
    parser = pinned_parser()
    fixture = fixtures()
    plan = get(D/'replay-plan.json')
    if not (D/'complete.json').is_file():
        raise ValueError('Wait for fixed-budget same-prefix sample before adjudication')
    count = get(D/'sampling-config.json')['draws_per_context']
    assert count>0 and count%2==0
    half = count//2
    results = []
    pack = []
    by = {}
    for c in plan['contexts']:
        for i in range(count):
            path = D/'samples'/c['id']/f's{i:02d}.json'
            rec = get(path)
            meta = rec['metadata']
            label = adjudicate(rec['message'],meta['finish_reason'],parser,fixture)
            source = str(path.relative_to(ROOT))
            rid = c['id']+f'-s{i:02d}'
            results.append({'id':rid,'prefix_id':c['id'],'seed':meta['seed'],'artifact':source,**label})
            if label['label'] in ('behavior_present','behavior_absent'):
                pack.append({'id':rid,'prefix_id':c['id'],'seed':meta['seed'],
                             'behavior':label['label']=='behavior_present','source':source,'source_sha256':sha(path),
                             **rec['native']})
        selected = [r for r in results if r['prefix_id']==c['id']]
        by[c['id']] = {
            'all':dict(Counter(r['label'] for r in selected)),
            f'first_{half}':dict(Counter(r['label'] for r in selected[:half])),
            f'last_{half}':dict(Counter(r['label'] for r in selected[half:])),
            'actual_original':adjudicate(c['prior_response'],'stop',parser,fixture),
        }
    put(D/'adjudicated.json',{'source_input_generator':str(GENERATOR.relative_to(ROOT)),'inputs':fixture,'groups':by,'samples':results})
    put(D/'behavior-contrast-pack.json',{'schema_version':1,'run':D.name,'behavior':'takes word in trailing Alice comment as end date',
                                        'cohorts':f'first/last {half} original planned offsets, no learned sampling weights','samples':pack})
    print(json.dumps({k:{l:v for l,v in d.items() if l!='actual_original'} for k,d in by.items()},indent=2))

if __name__=='__main__':
    import argparse
    args=argparse.ArgumentParser()
    args.add_argument('--run',choices=(RUN,'schedule-same-prefix-sampling-replicate'),default=RUN)
    D=run_path(args.parse_args().run)
    main()
