"""Construct shell-wrapper-only edits with a byte/AST-preserving Python payload."""
import ast
from collections import Counter
import hashlib
import json
import math
import random
import re
import shlex

from common import ROOT,get,put,run_path,sha
from behavior_scale_format import load_parser,PARSER_SHA
import importlib.util
import sys

RUN='behavior-wrapper-intervention'
DEST=run_path(RUN)
SOURCE=run_path('behavior-scale-format-attribution')
QUERY='action__python_heredoc__mean'
ANCHORS=(13696,5314,3173,16207)
INTERP=r'(python(?:3(?:\.\d+)?)?)'
HEREDOC=re.compile(r'^([ \t]*)'+INTERP+r'''[ \t]+<<[ \t]*(['"])([A-Za-z_]\w*)\3[ \t]*\n(.*?)\n\4(\n?)$''',re.S)
INLINE=re.compile(r'^([ \t]*)'+INTERP+r'''[ \t]+-c[ \t]+(['"])(.*)\3(\n?)$''',re.S)
KEY=re.compile(r'"keystrokes"\s*:\s*("(?:\\.|[^"\\])*")',re.S)
SPECIAL=re.compile(r'\\(["`$\\\n])|(["`$])')


def decode_double(raw):
    pieces=[];end=0
    for m in SPECIAL.finditer(raw):
        if m.group(2):
            raise ValueError('unescaped_shell_expansion_or_quote')
        pieces.extend([raw[end:m.start()],'' if m.group(1)=='\n' else m.group(1)])
        end=m.end()
    return ''.join(pieces)+raw[end:]


def escape_double(body):
    return ''.join('\\'+c if c in ('\\','"','$','`') else c for c in body)


def parsed_ast(program):
    tree=ast.parse(program)
    for node in ast.walk(tree):
        if isinstance(node,ast.Name) and node.id in ('__file__','__spec__','__loader__','input','breakpoint'):
            raise ValueError('program_depends_on_invocation_mode')
        if isinstance(node,ast.Attribute) and node.attr in ('argv','orig_argv','stdin','__file__','_getframe','co_filename'):
            raise ValueError('program_depends_on_invocation_mode')
    return ast.dump(tree,annotate_fields=True,include_attributes=False)


def swap(shell):
    # Validate a single whole standalone command; no substitution, env, redirect
    # or trailing shell pipeline is permitted outside the Python invocation.
    h=HEREDOC.fullmatch(shell)
    c=INLINE.fullmatch(shell)
    if h:
        indent,python,_quotes,terminator,payload,outer_newline=h.groups()
        if terminator in payload.splitlines():
            raise ValueError('embedded_heredoc_terminator')
        body=payload+'\n'
        if '!' in body:
            argument=shlex.quote(body)
            assert shlex.split(argument)==[body]
        else:
            argument='"'+escape_double(body)+'"'
            assert decode_double(argument[1:-1])==body
        rewritten=f'{indent}{python} -c {argument}'+outer_newline
        recovered=body; style='heredoc'
    elif c:
        indent,python,quote,raw,outer_newline=c.groups()
        if quote=="'":
            if "'" in raw:
                raise ValueError('compound_quoted_argument')
            body=raw
        else:
            if '!' in raw:raise ValueError('possible_interactive_history_expansion')
            body=decode_double(raw)
        delimiter='EOF'
        if delimiter in body.splitlines():
            delimiter='PYTHON_CODE'
        if delimiter in body.splitlines():raise ValueError('delimiter_collision')
        recovered=body if body.endswith('\n') else body+'\n'
        rewritten=f"{indent}{python} << '{delimiter}'\n"+recovered+delimiter+outer_newline
        assert HEREDOC.fullmatch(rewritten).group(5)+'\n'==recovered
        style='inline'
    else:
        raise ValueError('not_simple_quoted_python')
    if body.rstrip('\n')!=recovered.rstrip('\n') or parsed_ast(body)!=parsed_ast(recovered):
        raise ValueError('python_program_changed')
    if not body.strip():raise ValueError('empty_python_program')
    return rewritten,{'original_style':style,'program_sha256':hashlib.sha256(body.encode()).hexdigest(),
        'rewritten_program_sha256':hashlib.sha256(recovered.encode()).hexdigest(),
        'ast_sha256':hashlib.sha256(parsed_ast(body).encode()).hexdigest(),
        'program_byte_change':'none' if body==recovered else 'one_terminal_lf'}


def edit_target(raw,parser):
    offset=raw.rfind('</think>')+len('</think>') if '</think>' in raw else 0
    visible=raw[offset:]
    original=parser.parse_response(visible)
    if original.error:raise ValueError('original_action_not_parsed')
    found=[]
    decoder=json.JSONDecoder()
    for brace in re.finditer(r'\{',visible):
        try:obj,size=decoder.raw_decode(visible[brace.start():])
        except ValueError:continue
        if not isinstance(obj,dict) or not all(k in obj for k in ('analysis','plan','commands')):continue
        if not isinstance(obj['commands'],list):continue
        start=offset+brace.start()
        found.append((obj,start,start+size))
    if len(found)!=1:raise ValueError('ambiguous_raw_action_object')
    obj,lo,hi=found[0]
    expected=[c.keystrokes for c in original.commands]
    matches=list(KEY.finditer(raw,lo,hi))
    assert all(m.start(1)>=lo for m in matches)
    if [json.loads(m.group(1)) for m in matches]!=expected:
        raise ValueError('raw_command_to_parsed_action_mismatch')
    reasons=[]
    for i,m in enumerate(matches):
        try:new,info=swap(expected[i])
        except (ValueError,SyntaxError) as e:
            reasons.append(str(e) if isinstance(e,ValueError) else 'invalid_python_syntax')
            continue
        # Keep original JSON text outside this one literal, even whitespace.
        if json.dumps(expected[i],ensure_ascii=False)!=m.group(1):
            reasons.append('noncanonical_json_escape_spelling');continue
        new_literal=json.dumps(new,ensure_ascii=False)
        edited=raw[:m.start(1)]+new_literal+raw[m.end(1):]
        parsed=parser.parse_response(edited[offset:])
        if parsed.error or parsed.analysis!=original.analysis or parsed.plan!=original.plan or parsed.is_task_complete!=original.is_task_complete:
            raise ValueError('harbor_action_semantics_changed')
        exp=expected.copy();exp[i]=new
        if exp!=[c.keystrokes for c in parsed.commands] or [c.duration for c in parsed.commands]!=[c.duration for c in original.commands]:
            raise ValueError('other_commands_changed')
        return edited,{**info,'command_index':i,'old_literal_bounds':[m.start(1),m.end(1)],
            'new_literal_bounds':[m.start(1),m.start(1)+len(new_literal)],'command_count':len(expected),
            'wrapper_mentioned_outside_command':bool(re.search(r'heredoc|here.document|python3?\s+-c',raw[:m.start(1)]+raw[m.end(1):],re.I))}
    meaningful=next((r for r in reasons if r!='not_simple_quoted_python'),None)
    raise ValueError(meaningful or 'no_standalone_wrapper')


def select(score_rows,eligible,originals):
    # Identities of the control pool are independent of the edited gradients;
    # among 30 nearest length candidates use a fixed seeded random draw.
    used_rows=set(); cases=[]
    rng=random.Random(1203)
    def add(i,group):
        row=originals[i]
        if row['row'] in used_rows:return False
        used_rows.add(row['row']);cases.append({'turn':i,'group':group});return True
    for i in ANCHORS:
        if i in eligible:add(i,'named_prior_case')
    for group,style,sign in [('ranked_heredoc','heredoc',-1),('ranked_inline','inline',1)]:
        ids=sorted((i for i,v in eligible.items() if v['original_style']==style),key=lambda i:(sign*score_rows[i],i))
        take=0
        for i in ids:
            if add(i,group):take+=1
            if take==4:break
    for style in ('heredoc','inline'):
        refs=[originals[c['turn']] for c in cases if eligible[c['turn']]['original_style']==style]
        for j in range(6):
            ref=refs[j%len(refs)]
            def dist(i):
                r=originals[i]
                return abs(math.log((r['end']-r['left'])/(ref['end']-ref['left'])))+abs(math.log((r['end']-r['start'])/(ref['end']-ref['start'])))
            pool=[i for i,v in eligible.items() if v['original_style']==style and originals[i]['row'] not in used_rows]
            near=sorted(pool,key=lambda i:(dist(i),i))[:30]
            if not near:break
            add(rng.choice(near),'score_blind_length_match')
    return cases


def prepare():
    import numpy as np
    import pyarrow.parquet as pq
    loaded=np.load(SOURCE/'scores.npz',allow_pickle=False)
    j=list(loaded['query_id']).index(QUERY)
    scores=dict(zip(loaded['turn_index'].astype(int).tolist(),loaded['lorif'][j].tolist()))
    needed=set(scores);turns={}
    for line in (run_path('prepare')/'turns.jsonl').open():
        y=json.loads(line)
        if y['index'] in needed:turns[y['index']]=y
        if len(turns)==len(needed):break
    by_row={}
    for tid,t in turns.items():by_row.setdefault(t['row'],[]).append(tid)
    parser_file=DEST/'runtime/terminus_json_plain_parser.py'
    assert sha(parser_file)==PARSER_SHA
    spec=importlib.util.spec_from_file_location('pinned_wrapper_parser',parser_file)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    parser=module.TerminusJSONPlainParser(); eligible={};errors=Counter();failure_by_id={};row_offset=0
    last=max(by_row); relevant={}
    for d in get(run_path('assets')/'result.json')['dataset_files']:
        pf=pq.ParquetFile(ROOT/d['path'])
        for batch in pf.iter_batches(columns=['conversations'],batch_size=16):
            for x in batch.to_pylist():
                if row_offset in by_row:
                    msgs=x['conversations']
                    for tid in by_row[row_offset]:
                        raw=msgs[turns[tid]['message_index']]['content']
                        if turns[tid]['end']>39_936:
                            errors['too_close_to_context_limit_for_prefix_invariance']+=1
                            if tid in ANCHORS:failure_by_id[tid]='context_limit'
                            continue
                        if 'python' not in raw:
                            errors['no_python_mention']+=1
                            if tid in ANCHORS:failure_by_id[tid]='no_python_mention'
                            continue
                        try:edited,info=edit_target(raw,parser)
                        except (ValueError,SyntaxError) as error:
                            reason=str(error);errors[reason]+=1
                            if tid in ANCHORS:failure_by_id[tid]=reason
                            continue
                        eligible[tid]={**info,'raw':raw,'edited':edited}
                    if any(i in eligible for i in by_row[row_offset]):
                        relevant[row_offset]=msgs
                row_offset+=1
            if row_offset>last:break
        if row_offset>last:break
    selected=select(scores,eligible,turns)
    rows=[]
    for c in selected:
        tid=c['turn'];t=turns[tid];v=eligible[tid]
        context=relevant[t['row']][:t['message_index']+1]
        assert context[-1]['content']==v['raw']
        rows.append({**c,**v,'published_row':t['row'],'task':t['task'],'message_index':t['message_index'],
            'target_tokens':t['end']-t['start'],'context_tokens':t['end']-t['left'],
            'old_recorded_score':scores[tid],'messages':context})
    put(DEST/'cases.json',{'frozen_before_counterfactual_scoring':True,'query':QUERY,'source_score_sha256':sha(SOURCE/'scores.npz'),
        'pool':len(scores),'eligible':dict(Counter(x['original_style'] for x in eligible.values())),
        'named_ineligible':failure_by_id,'excluded_reasons':dict(errors),'selected':rows})
    return rows,turns
