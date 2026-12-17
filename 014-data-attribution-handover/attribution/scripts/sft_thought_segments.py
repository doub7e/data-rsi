"""Locate supervised text in the published assistant target. No command is executed."""
import json
import re
import numpy as np
DEC=json.JSONDecoder()
CLASSES=('other','thought','analysis','plan','command')
TAGS={'thought':1,'analysis':2,'plan':3,'command':4}
THINK=re.compile(r'\s*<think>(.*?)</think>',re.S)
ANSI=re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
def walk(raw, i, path, fields):
    n=len(raw)
    while i<n and raw[i].isspace():i+=1
    if raw[i]=='{':
        i+=1
        while True:
            while raw[i].isspace():i+=1
            if raw[i]=='}':return i+1
            k,end=DEC.raw_decode(raw,i);i=end
            while raw[i].isspace():i+=1
            assert raw[i]==':';i=walk(raw,i+1,path+(k,),fields)
            while raw[i].isspace():i+=1
            if raw[i]=='}':return i+1
            assert raw[i]==',';i+=1
    if raw[i]=='[':
        i+=1;j=0
        while True:
            while raw[i].isspace():i+=1
            if raw[i]==']':return i+1
            i=walk(raw,i,path+(j,),fields);j+=1
            while raw[i].isspace():i+=1
            if raw[i]==']':return i+1
            assert raw[i]==',';i+=1
    val,end=DEC.raw_decode(raw,i)
    if isinstance(val,str):
        if path in [('analysis',),('plan',)]: fields.append((path[0],i+1,end-1))
        elif len(path)==3 and path[0]=='commands' and path[2]=='keystrokes':fields.append(('command',i+1,end-1))
    return end

def segments(raw):
    fields=[];i=0
    while True:
        m=THINK.match(raw,i)
        if m is None:break
        fields.append(('thought',*m.span(1)));i=m.end()
    for s in re.finditer(r'\{',raw[i:]):
        j=i+s.start()
        try:obj,end=DEC.raw_decode(raw,j)
        except (ValueError,RecursionError):continue
        if not isinstance(obj,dict) or not {'analysis','plan','commands'}<=obj.keys() or not isinstance(obj['commands'],list):continue
        try:
            more=[];assert walk(raw,j,(),more)==end
        except (ValueError,IndexError,AssertionError,RecursionError):continue
        return fields+more,obj
    return fields,None

def token_labels(raw, offsets):
    spans,obj=segments(raw)
    char=np.zeros(max(len(raw),1),dtype=np.uint8)
    for k,a,b in spans:char[a:b]=TAGS[k]
    bounds=np.asarray(offsets,dtype=np.int64).reshape(-1,2)
    mid=np.clip((bounds[:,0]+bounds[:,1]-1)//2,0,len(char)-1)
    labels=char[mid];labels[bounds[:,1]<=bounds[:,0]]=0
    return labels,spans,obj

def substitute(raw, donor, kinds):
    ss,_=segments(raw);ds,_=segments(donor)
    repl=[]
    for k in kinds:
        src=[(a,b) for t,a,b in ss if t==k];other=[(a,b) for t,a,b in ds if t==k]
        if len(src)!=len(other) or not src: return None
        for (a,b),(c,d) in zip(src,other):repl.append((a,b,donor[c:d]))
    for a,b,s in sorted(repl,reverse=True):raw=raw[:a]+s+raw[b:]
    return raw

def commands(m):
    _,obj=segments(m)
    if not obj:return ()
    return tuple(c['keystrokes'].strip() for c in obj['commands'] if isinstance(c,dict) and isinstance(c.get('keystrokes'),str) and c['keystrokes'].strip())

def observation(s):
    marker='New Terminal Output:'
    if marker not in s:return None
    i=s.index(marker)+len(marker)
    header,body=s[:i],s[i:]
    if not body.strip() or 'Previous response had parsing errors:' in header or 'ERROR!! NONE of the actions' in header:return None
    return header,body

def observed_words(s):
    s=ANSI.sub('',s)
    s=re.sub(r'\bin\s+\d+(\.\d+)?s\b|\b\d{2}:\d{2}:\d{2}\b',' ',s)
    s=re.sub(r'\(testbed\) root@[^ \n]*#',' ',s)
    return set(re.findall(r'\w+|[^\w\s]',s.lower()))

