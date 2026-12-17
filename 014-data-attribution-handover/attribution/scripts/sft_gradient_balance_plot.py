"""Plot actual source distributions and verified state-dependent actions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import get,put,run_path
from next_action_extra_admin import BAL,NAT

def link(d,entry):
    m=get(d/'run.json')
    if all(a['path']!=entry['path'] for a in m['artifacts']):m['artifacts'].append(entry);put(d/'run.json',m)

def main():
    d=run_path(BAL);o=get(d/'summary.json');names=['First two','Rest of thought','Analysis','Plan','Commands','Other']
    fig,axes=plt.subplots(1,2,figsize=(11,4.4),layout='constrained',sharey=True)
    for ax,b,title in zip(axes,['projected_252','true_3_v_proj'],['252 projected matrices','3 full value-projection matrices']):
        for j,(m,c,mark) in enumerate([('base','#8a5c37','s'),('sft','#287b77','o')]):
            x=o['models'][m]['by_basis'][b];ix=np.arange(6)+(j-.5)*.24
            med=np.array(x['median']);lw=np.array(x['p25']);hi=np.array(x['p75'])
            ax.errorbar(ix,med,yerr=np.stack([med-lw,hi-med]),fmt=mark,ms=5,c=c,lw=1.3,capsize=3,label=('Qwen3-8B' if not j else 'ColdStart')+' median / IQR')
            ax.scatter(ix,x['equal_turn_mean'],marker='x',c=c,s=28)
        ax.set(xticks=np.arange(6),xticklabels=names,title=title);ax.tick_params(axis='x',rotation=25)
        ax.axhline(0,c='gray',lw=.8);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Share of full gradient direction per source')
    axes[1].legend(fontsize=8);fig.savefig(d/'gradient-shares.png',dpi=160);plt.close(fig)
    link(d,{'label':'分段梯度占比，每源中位/四分位与均值','path':f'runs/{BAL}/gradient-shares.png'})
    d=run_path(NAT)
    if (d/'summary.json').exists():
        s=get(d/'summary.json');fig,ax=plt.subplots(figsize=(6,3.6),layout='constrained')
        x=np.arange(3)
        for i,(m,c) in enumerate([('base','#8a5c37'),('sft','#287b77')]):
            z=s[m];ax.bar(x+(i-.5)*.35,[z['strict_valid'],z['strict_correct'],z['truncated']],width=.34,color=c,label=m)
        ax.set(xticks=x,xticklabels=['Valid final line','Correct choice','Reached token cap'],ylabel='Generated responses (out of 20)',ylim=(0,21));ax.legend();ax.spines[['top','right']].set_visible(False)
        fig.savefig(d/'native-outcomes.png',dpi=160);plt.close(fig)
        link(d,{'label':'实际生成的末尾选择及截断','path':f'runs/{NAT}/native-outcomes.png'})
if __name__=='__main__':main()

