"""Export actual one-step model dialogues and plot paired family-level decisions."""
from pathlib import Path
import json
from common import get,put,now
from next_action_crossover_admin import R,D,TASKS

def export():
    prompt={x['id']:x for x in get(D/'panel.json')['prompts']};result=get(D/'paired-results.json')
    directory=D/'jobs'
    for model in ('base','sft'):
        source=get(D/(model+'-scores.json'));ts=source['completed_at'];counter=0;passed=0
        for row in source['rows']:
            if 'greedy_response' not in row:continue
            p=prompt[row['id']];tid=row['id'].replace('/','--');root=directory/model/tid
            reward=int(row['greedy_action']==row['truth'])
            put(root/'result.json',{'task_name':row['task'],'finished_at':ts,'verifier_result':{'rewards':{'reward':reward}},
                 'prompt_id':p['id'],'expected_semantic_action':row['truth'],'observed_semantic_action':row['greedy_action'],
                 'grading_rule':'leading chosen letter decoded under that option ordering, verified against the paired repairs'})
            put(root/'agent/trajectory.json',{'schema_version':'ATIF-v1.2','session_id':tid,'agent':{'name':model,'version':source['checkpoint']},
                'steps':[{'step_id':1,'source':'system','message':p['system']},{'step_id':2,'source':'user','message':p['user']},
                         {'step_id':3,'source':'agent','message':row['greedy_response']}],
                'extra':{'single_step_generation':True,'tool_calls':0,'model_score':reward}})
            counter+=1;passed+=reward
        assert counter==20
        put(directory/model/'result.json',{'n_total_trials':20,'finished_at':ts,'stats':{'n_completed_trials':20,'n_errored_trials':0,
            'n_running_trials':0,'n_retries':0,'n_cancelled_trials':0,'evals':{model:{'reward_stats':{'reward':{'1.0':passed,'0.0':20-passed}}}}}})
    m=get(D/'run.json')
    for lab,name in [('逐题概率与三个观察条件','paired-results.json'),('采样、模型、逐输入哈希','runtime.json'),('环境证据对下一步动作的影响','action-state-probabilities.png')]:
        if all(x['path']!=f'runs/{R}/{name}' for x in m['artifacts']):m['artifacts'].append({'label':lab,'path':f'runs/{R}/{name}'})
    put(D/'run.json',m)

def plot():
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    result=get(D/'paired-results.json')['task_results'];fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout='constrained',sharey=True)
    short=['Queue service','CSV transformation','Union of sources','Log counts','Iris split & IDs']
    for ax,model in zip(axes,['base','sft']):
        for i,t in enumerate(TASKS):
            r=result[model][t];x=r['01']['action0_p'];y=r['10']['action0_p'];bias=r['hidden']['action0_p']
            ax.plot([y,x],[i,i],lw=2,c='#a0adb1',zorder=1)
            ax.scatter(x,i,s=47,marker='o',color='#1e7773',label='State requiring A' if i==0 else None,zorder=3)
            ax.scatter(y,i,s=50,marker='s',color='#bd6d47',label='State requiring B' if i==0 else None,zorder=2)
            ax.scatter(bias,i,s=40,marker='|',c='#494951',label='Observation hidden' if i==0 else None,zorder=4)
        ax.axvline(.5,c='#666666',ls='--',lw=.7);ax.set(xlabel='Probability of action A among A/B',xticks=np.arange(0,1.01,.25),xlim=(-.035,1.035),title='Qwen3-8B' if model=='base' else 'OpenThinkerAgent-8B ColdStart')
        ax.spines[['right','top']].set_visible(False)
    axes[0].set(yticks=range(len(short)),yticklabels=short);axes[0].invert_yaxis();axes[1].legend(fontsize=8,loc='lower left',bbox_to_anchor=(-.13,-.40),ncol=2)
    fig.savefig(D/'action-state-probabilities.png',dpi=160)
if __name__=='__main__':plot();export()

