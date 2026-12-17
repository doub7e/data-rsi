"""Attribute the native date-end expression inside natural matched actions."""
import ast
import json
import re
from textwrap import dedent

KEYSTROKES = re.compile(r'"keystrokes"\s*:\s*')
END_NAME = re.compile(r'^(?:end|end_(?:str|date|date_str|token)|date_end|enddate|unavailable_end)$', re.I)


def assigned_end(loop):
    """Choose the producer statement for the value that the action puts in the end field."""
    code = dedent(loop)
    tree = ast.parse(code)
    statements = sorted(ast.walk(tree), key=lambda n:(getattr(n,'lineno',-1),getattr(n,'col_offset',-1)))
    append_end = []
    for n in statements:
        if not isinstance(n,ast.Call) or not isinstance(n.func,ast.Attribute) or n.func.attr!='append' or len(n.args)!=1:
            continue
        x = n.args[0]
        if isinstance(x,(ast.Tuple,ast.List)) and len(x.elts)==2:
            append_end.append(x.elts[1])
        if isinstance(x,ast.Dict):
            for k,v in zip(x.keys,x.values):
                if isinstance(k,ast.Constant) and k.value=='end':
                    append_end.append(v)
    value_list = []
    for val in append_end:
        if not isinstance(val,ast.Name):
            value_list.append(val)
            continue
        providers = [n.value for n in statements if isinstance(n,ast.Assign) and n.lineno < val.lineno
                     and any(isinstance(x,ast.Name) and x.id==val.id for x in n.targets)]
        if len(providers)==1:
            value_list.extend(providers)
    strategy = 'end_field_producer'
    if not value_list:
        candidates = []
        for n in statements:
            if not isinstance(n,ast.Assign):
                continue
            for t in n.targets:
                if isinstance(t,ast.Name) and END_NAME.fullmatch(t.id):
                    candidates.append(n.value)
                if isinstance(t,(ast.Tuple,ast.List)) and any(isinstance(x,ast.Name) and END_NAME.fullmatch(x.id) for x in t.elts):
                    candidate = n.value
                    if isinstance(candidate,(ast.Tuple,ast.List)) and len(t.elts)==len(candidate.elts):
                        candidates.extend(v for x,v in zip(t.elts,candidate.elts) if isinstance(x,ast.Name) and END_NAME.fullmatch(x.id))
                    elif len(t.elts)==2:
                        candidates.append(candidate)
        value_list = candidates
        strategy = 'unique_explicit_end_assignment'
    snippets = {ast.get_source_segment(code,node) for node in value_list}
    if len(snippets)!=1:
        raise ValueError('no unique semantic start/end assignment span')
    val = next(iter(snippets))
    if not val or '\n' in val or loop.count(val)!=1:
        raise ValueError('ambiguous or multiline end expression')
    return val,strategy


def expression_chars(raw, observations):
    """Locate the adjudicated statement in the original escaped JSON action."""
    decoder = json.JSONDecoder()
    candidates = set()
    for proof in observations:
        loop = proof['loop']
        try:
            expr,strategy = assigned_end(loop)
        except (ValueError,SyntaxError):
            continue
        for m in KEYSTROKES.finditer(raw):
            try:
                command, length = decoder.raw_decode(raw[m.end():])
            except (ValueError,RecursionError):
                continue
            if not isinstance(command,str) or command.count(loop)!=1:
                continue
            literal = raw[m.end():m.end()+length]
            encoding = next((ascii_only for ascii_only in (False,True)
                             if json.dumps(command,ensure_ascii=ascii_only)==literal),None)
            if encoding is None:
                continue
            start_in_command = command.index(loop)+loop.index(expr)
            def length_before(n):
                return len(json.dumps(command[:n],ensure_ascii=encoding))-1
            begin = m.end()+length_before(start_in_command)
            end = m.end()+length_before(start_in_command+len(expr))
            if json.loads('"'+raw[begin:end]+'"')==expr:
                candidates.add((begin,end,expr,strategy))
    if len(candidates)!=1:
        raise ValueError('no unique raw completion substring for the audited end expression')
    return next(iter(candidates))


def completion_span(tok, ids, evidence):
    def decode(n):
        return tok.decode(ids[:n],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    raw = decode(len(ids))
    begin,end,expr,strategy = expression_chars(raw,evidence)
    offsets = tok(raw,add_special_tokens=False,return_offsets_mapping=True)
    if list(offsets['input_ids'])==ids:
        changed = [i for i,(a,b) in enumerate(offsets['offset_mapping']) if a<end and b>begin]
        if not changed or changed!=list(range(changed[0],changed[-1]+1)):
            raise ValueError('noncontiguous token span')
        left,right=changed[0],changed[-1]+1
    else:
        def first_at_least(pos):
            lo,hi = 0,len(ids)
            while lo<hi:
                mid=(lo+hi)//2
                if len(decode(mid))<pos:
                    lo=mid+1
                else:
                    hi=mid
            return lo
        left=first_at_least(begin)
        if len(decode(left))>begin:
            left-=1
        right=first_at_least(end)
    ltxt,rtxt=decode(left),decode(right)
    if not (0 <= left < right <= len(ids) and raw.startswith(ltxt) and raw.startswith(rtxt)
            and len(ltxt)<=begin<end<=len(rtxt) and 1<=right-left<=64):
        raise ValueError('raw native token boundary could not be proved')
    return {'expression':expr,'selection':strategy,'completion_token_span':[left,right],
            'native_tokens':ids[left:right],'raw_scored_text':rtxt[len(ltxt):]}
