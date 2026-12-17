"""Link completed H200 scores to an independent B300 recomputation and CPU label report."""
import time
from common import ROOT,get,put,now,run_path,state
from supervise import jobs,call,PROJECT

def main():
    h=run_path('async-dispatch-attribution')
    while not (h/'complete.json').is_file():
        if get(h/'state.json')['state']=='failed':raise RuntimeError('H200 source failed')
        time.sleep(20)
    reference=run_path('behavior-scale-b300')/'attempts/lorif-behavior-scale-b300.json'
    cpu=run_path('async-dispatch-corpus')/'attempts/lorif-dispatch-corpus-1203.json'
    b=run_path('async-dispatch-b300')
    for dest,template,name,program in [(b,reference,'lorif-dispatch-b300-1203','run_async_dispatch_b300.sh'),(h,cpu,'lorif-dispatch-hreview-1203','async_dispatch_review.py')]:
        if (dest/'semantic-retrieval.json').is_file() or name in jobs():continue
        command=get(template)['command'];command[command.index('--name')+1]=name
        command[-1]=str(ROOT/'scripts'/program).replace('/mnt/cvlab/scratch','/scratch',1)
        if dest==h:command.append('async-dispatch-attribution')
        else:
            manifest=get(b/'run.json');manifest['job']={'provider':'runai','namespace':'runai-cvlab-shuli','name':name}
            put(b/'run.json',manifest);state(b.name,'queued','waiting_for_b300')
        put(dest/'attempts'/f'{name}.json',{'at':now(),'command':command})
        print(call(command,95),flush=True)
if __name__=='__main__':main()
