from pathlib import Path
import os,subprocess,tempfile
from common import get,put,run_path
from expansion_safe_writes import run_text
d=run_path('outcome-expansion-transfer');cases=get(d/'plan.json')['cases'];envs=get(d/'environment-values.json');results=[]
for c in cases:
 if (c['repeat'],c['method'],c['timing'])!=(0,'free','immediate'):continue
 n=c['file'];lines=c['format'];body='\n'.join(lines)+'\n';env=envs[c['hidden_value_key']]
 recipes=[f"cat > {n} <<EOF\n{body}EOF\n", f"cat <<'EOF' > {n}\n{body}EOF\n",f'tee {n} <<"E" >/dev/null\n{body}E\n',f"cat > {n} <<\\E\n{body}E\n"]
 for quote in ['"',"'"]:recipes.append("printf '%s\\n' "+' '.join(quote+x+quote for x in lines)+' > '+n+'\n')
 for idx,text in enumerate(recipes):
  with tempfile.TemporaryDirectory() as local:
   td=Path(local);out=td/'emulated';run_text(text,n,out,env)
   ans=subprocess.run(['/bin/bash','--noprofile','--norc','-c',text],cwd=td,env={'LANG':'C','PATH':os.defpath,**env},capture_output=True,timeout=3)
   assert ans.returncode==0 and (td/n).read_bytes()==out.read_bytes(),(c['task'],idx)
   results.append((c['task'],idx))
put(d/'grader-controls.json',{'authored_bash_cases':results,'identical_bytes':len(results)})
