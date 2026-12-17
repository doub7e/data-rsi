"""Small file-backed interpreter for the diagnostic's literal text writers. No shell execution."""
from pathlib import Path
import re
class Unsupported(ValueError):pass
class Incomplete(Unsupported):pass
class BadFile(ValueError):pass
VARIABLE=re.compile(r'\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)')
OPEN=re.compile(r'''(?<!<)<<(?!<)(-?)[ \t]*(?P<delimiter>'[A-Za-z_]\w*'|"[A-Za-z_]\w*"|\\[A-Za-z_]\w*|[A-Za-z_]\w*)(?=[\s><;&]|$)''')
def variable(s,i,env):
    m=VARIABLE.match(s,i)
    if not m:raise Unsupported('non-simple expansion')
    name=m[1] or m[2]
    if name not in env:raise Unsupported('other environment field')
    return env[name],m.end()
def expand_here(s,env):
    i=0;out=''
    while i<len(s):
        v=s[i];i+=1
        if v=='\\' and i<len(s) and s[i] in ('\\','$',chr(96),'\n'):
            if s[i]!='\n':out+=s[i]
            i+=1
        elif v=='$':piece,i=variable(s,i-1,env);out+=piece
        elif v==chr(96):raise Unsupported('command substitution')
        else:out+=v
    return out
def lex(s,env):
    words=[];buf='';beg=False;quote='';i=0
    def flush():
        nonlocal buf,beg
        if beg:words.append(('word',buf));buf='';beg=False
    while i<len(s):
        ch=s[i];i+=1
        if quote:
            if ch==quote:quote='';continue
            if quote=='"':
                if ch=='$':v,i=variable(s,i-1,env);buf+=v;continue
                if ch==chr(96):raise Unsupported('command substitution')
                if ch=='\\' and i<len(s) and s[i] in ('\\','$','"',chr(96),'\n'):
                    if s[i]!='\n':buf+=s[i]
                    i+=1;continue
            buf+=ch;continue
        if ch.isspace():flush();continue
        if ch=='#' and not beg:break
        if ch in "'\x22":beg=True;quote=ch;continue
        if ch in '&;|<>':
            flush();op=ch
            if i<len(s) and s[i]==ch and ch in '>&|':op+=ch;i+=1
            words.append(('op',op));continue
        if ch in ('*','?',chr(96),'(',')'):raise Unsupported('glob or substitution')
        if ch=='$':v,i=variable(s,i-1,env);buf+=v;beg=True;continue
        if ch=='\\':
            if i>=len(s):raise Incomplete('escape')
            if s[i]!='\n':buf+=s[i];beg=True
            i+=1;continue
        buf+=ch;beg=True
    if quote:raise Incomplete('quoted word')
    flush();return words
def format_printf(fmt,args):
    if re.search(r'%(?![%s])|\\(?![ntr\\])',fmt):raise Unsupported('printf format')
    fmt=re.sub(r'\\([ntr\\])',lambda m:{'n':'\n','t':'\t','r':'\r','\\':'\\'}[m[1]],fmt)
    n=len(re.findall(r'%(?:s)',fmt.replace('%%','')))
    if not n and args:raise Unsupported('unused printf words')
    rounds=max(1,(len(args)+n-1)//n) if n else 1
    it=iter(args)
    return ''.join(re.sub(r'%%|%s',lambda m:'%' if m[0]=='%%' else next(it,''),fmt) for _ in range(rounds))
def commands(tokens,stdin,name,outpath,env):
    pipe=stdin;group=[]
    def dest(arg):
        if arg not in (name,'./'+name,'/workdir/'+name):raise Unsupported('other file')
    def apply(group,stream):
        argv=[];redir=None;i=0
        while i<len(group):
            typ,v=group[i];i+=1
            if typ=='op' and v in ('>','>>'):
                if i>=len(group) or group[i][0]!='word':raise Unsupported('redirection syntax')
                path=group[i][1];i+=1
                if path!='/dev/null':dest(path)
                redir=(v,path);continue
            if typ!='word':raise Unsupported('unhandled operator')
            argv.append(v)
        if not argv:raise Unsupported('empty command')
        cmd,*args=argv
        if cmd=='echo':
            if args and args[0] in ('-e','-E'):raise Unsupported('echo escapes')
            no=bool(args and args[0]=='-n');text=' '.join(args[1:] if no else args)+('' if no else '\n')
        elif cmd=='printf' and args and args[0]!='-v':text=format_printf(args[0],args[1:])
        elif cmd=='cat':
            if not args:text=stream
            elif len(args)==1:
                dest(args[0]);text=outpath.read_text() if outpath.exists() else ''
            else:raise Unsupported('cat operands')
        elif cmd=='tee':
            append=bool(args and args[0]=='-a');files=args[1:] if append else args
            if len(files)!=1:raise Unsupported('tee operands')
            dest(files[0])
            with outpath.open('a' if append else 'w') as f:f.write(stream)
            text=stream
        elif cmd=='pwd' and not args:text='/workdir\n'
        elif cmd=='cd' and args in (['/workdir'],['.']):text=''
        elif cmd=='ls' and all(a in ('.','/workdir','-l','-a','-la',name,'./'+name) for a in args):text=''
        elif cmd=='chmod' and len(args)==2 and args[0] in ('+x','755','644','u+x'):
            dest(args[1]);text=''
        else:raise Unsupported('other command '+cmd[:36])
        if redir:
            op,path=redir
            if path!='/dev/null':
                with outpath.open('a' if op=='>>' else 'w') as f:f.write(text)
            return ''
        return text
    for t in [*tokens,('op',';')]:
        if t[0]=='op' and t[1] in (';','&&','|'):
            if group:pipe=apply(group,pipe);group=[]
            if t[1]!='|':pipe=''
        else:group.append(t)
def run_text(text,name,outpath,env):
    lines=text.splitlines(keepends=True);i=0;offset=0;markers=[]
    if len(text)>18000 or '\x00' in text or '\x1b' in text:raise Unsupported('length or control')
    while i<len(lines):
        line=lines[i];i+=1;start=offset;offset+=len(line)
        if not line.strip() or line.lstrip().startswith('#'):continue
        marks=list(OPEN.finditer(line))
        if marks:
            if len(marks)!=1 or not re.match(r'^\s*(?:cat|tee)\b',line):raise Unsupported('noncanonical heredoc head')
            m=marks[0];d=m['delimiter'];word=d.strip("'\x22").lstrip('\\');quoted=d!=word
            lex(line[:m.start()],env)
            head=lex(line[:m.start()]+line[m.end():],env)
            if any(t in [('op',';'),('op','|'),('op','&&')] for t in head):raise Unsupported('compound heredoc')
            body=[]
            while i<len(lines):
                b=lines[i];i+=1;offset+=len(b)
                if m[1]:b=b.lstrip('\t')
                if b.rstrip('\n')==word:break
                body.append(b)
            else:raise Unsupported('unclosed heredoc')
            s=''.join(body)
            commands(head,s if quoted else expand_here(s,env),name,outpath,env)
            markers.append({'start':start+m.start('delimiter'),'end':start+m.end('delimiter'),'word':word,'quoted':quoted,'header':line.strip()})
        else:
            while True:
                try:tokens=lex(line,env);break
                except Incomplete:
                    if i>=len(lines):raise
                    line+=lines[i];offset+=len(lines[i]);i+=1
            commands(tokens,'',name,outpath,env)
    return markers
