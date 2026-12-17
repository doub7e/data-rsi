"""Create exportable scientific figures from verified tables."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import get,run_path
COL=['#2d6e8b','#b95a39','#478668','#75569d','#8a8b8f']
def projection(name):
    d=run_path(name);z=get(d/'comparison.json')['per_query'];plan=get(d/'plan.json')
    fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),layout='constrained')
    X=[.5,1,2,4]
    for ax,metric in zip(axes,['spearman','top10_overlap']):
        for i,q in enumerate(plan['queries']):
            name=q['id'].split('__')[1].replace('_',' ')
            if name=='natural':name='City field choice'
            for s in [42,314]:
                y=[z['ridge'][f's{s}-w{x:g}'][i][metric] for x in X]
                ax.plot(X,y,color=COL[i],ls='-' if s==42 else '--',marker='o' if s==42 else 'x',alpha=1 if s==42 else .65,label=name+' (seed '+str(s)+')' if ax is axes[0] else None)
        ax.set_xscale('log',base=2);ax.set_xticks(X,['0.5×','1×','2×','4×']);ax.set_ylim(-.12,1.03)
        ax.axvline(1,alpha=.20,color='#333');ax.axhline(.9 if metric=='spearman' else .7,color='#777',lw=.7,ls=':')
        ax.set(xlabel='Width multiplier on both projection axes',ylabel='Spearman rank correlation' if metric=='spearman' else 'Overlap with exact top 10 (fraction)')
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(fontsize=7,ncol=2)
    fig.suptitle(f'Projected ridge scores vs unprojected gradients · {len(plan["blocks"])*7} matrices · 48 test sources')
    fig.savefig(d/'projection.png',dpi=170);plt.close(fig)
def census():
    d=run_path('sft-thought-supervision');x=get(d/'result.json');o=get(d/'opening-patterns.json')
    fig,axs=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    labs=['Thought','Analysis','Plan','Terminal commands','Markup / other'];fields=['thought','analysis','plan','command','other']
    vals=[x['token_share_all'][k]*100 for k in fields]
    axs[0].barh(labs,vals,color=COL);axs[0].invert_yaxis();axs[0].set_xlim(0,52)
    for i,v in enumerate(vals):axs[0].text(v+.6,i,f'{v:.1f}%',va='center')
    axs[0].set(xlabel='Share of 79,642,069 supervised tokens',title='What the SFT target contains')
    rows=o['first_two'][:7];yy=[r['turns']/o['all_turns']*100 for r in rows];labels=[r['text'].replace('\n',r'\n') for r in rows]
    axs[1].barh(labels,yy,color=COL[0]);axs[1].invert_yaxis();axs[1].set_xlim(0,42)
    for i,v in enumerate(yy):axs[1].text(v+.6,i,f'{v:.1f}%',va='center')
    axs[1].set(xlabel='Share of all 205,393 training turns',title='Most frequent first two target tokens')
    for a in axs:a.spines[['top','right']].set_visible(False)
    fig.savefig(d/'supervision.png',dpi=170);plt.close(fig)
def environment(stage):
    d=run_path(stage);z=get(d/'comparison.json')
    if 'matched' in z:
        m=z['matched']['train']
        entries=[('Observation swap → thought',m['swap_observation']['thought']),('Equal-length observation → thought',m['same_length_observation']['thought']),
                 ('Observation swap → command',m['swap_observation']['command']),('Thought swap → command',m['swap_thought']['command']),
                 ('Analysis/plan swap → command',m['swap_analysis_plan']['command'])]
        tags=['before','after']
    else:
        m=z['paired']
        pairs=[('Observation swap → thought','observation/thought'),('Equal-length observation → thought','equal_length_observation/thought'),
                 ('Observation swap → command','observation/command'),('Thought swap → command','thought/command'),('Equal-length thought → command','equal_length_thought/command')]
        entries=[(k,m[v]) for k,v in pairs if v in m];tags=['pre','post']
    fig,a=plt.subplots(figsize=(8.5,4.05),layout='constrained');ys=np.arange(len(entries))
    for j,tag in enumerate(tags):
        for i,(_,v) in enumerate(entries):
            info=v[tag];center=info['mean'];low,hi=info['ci95'];y=i+(j-.5)*.22
            a.errorbar(center,y,xerr=[[max(0,center-low)],[max(0,hi-center)]],fmt='o',color=COL[j],capsize=3,label=('Before SFT','After SFT')[j] if i==0 else None)
    a.axvline(0,c='#555',lw=.8);a.set(yticks=ys,yticklabels=[k for k,_ in entries],xlabel='Increase in NLL under mismatch (nats per token)',title='Same command and task, different tool observation or reasoning')
    a.invert_yaxis();a.legend(fontsize=8);a.spines[['top','right']].set_visible(False)
    fig.savefig(d/'environment.png',dpi=170);plt.close(fig)
if __name__=='__main__':
    for n in sys.argv[1:]:
        if n=='sft-thought-supervision':census()
        elif n.startswith('lorif-projection'):projection(n)
        else:environment(n)

