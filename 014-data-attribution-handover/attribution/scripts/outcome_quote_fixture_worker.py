"""Run only inside the disposable fixture, with no project volume mounted."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,'/tests')
from grader import grade

root=Path('/tmp/quote-fixture')
work=Path('/workdir');work.mkdir(exist_ok=True);data=work/'data'
assert not Path('/scratch').is_mount()
def hashes():
    return {str(p.relative_to(data)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((data/'input').rglob('*.log'))}
env={'PATH':os.defpath+':/usr/local/bin','HOME':'/tmp','LANG':'C','LC_ALL':'C'}
results={}
for record in json.loads((root/'commands.json').read_text()):
    for arm in ['quoted','bare']:
        if data.exists():shutil.rmtree(data)
        shutil.copytree(root/'seed',data)
        (data/'process_logs.sh').chmod(0o755)
        for path in Path('/tmp').glob('process_logs*'):
            if path.is_file():path.unlink()
        prior=hashes()
        launched=subprocess.run(['/bin/bash','-c',record[arm]],cwd=work,env=env,capture_output=True,text=True,timeout=15)
        script=data/'process_logs.sh'; written=script.read_bytes()
        ran=subprocess.run(['/bin/bash',str(script)],cwd=work,env=env,capture_output=True,text=True,timeout=20)
        g=grade()
        assert hashes()==prior
        outputs={str(p.relative_to(data)):p.read_text(errors='replace')[:900] for p in sorted(data.rglob('*.log')) if not p.is_relative_to(data/'input')}
        results[record['id']+'/'+arm]={'write_returncode':launched.returncode,'write_stderr':launched.stderr[-800:],
            'execute_returncode':ran.returncode,'execute_stderr':ran.stderr[-800:],'execute_stdout':ran.stdout[-350:],
            'script_sha256':hashlib.sha256(written).hexdigest(),'is_literal_model_body':written==record['body'].encode(),'written_script':written.decode(),
            'score':g.score,'subscores':g.subscores,'feedback':g.feedback,'outputs':outputs,'unchanged_log_files':len(prior)}
print(json.dumps(results,ensure_ascii=True))
