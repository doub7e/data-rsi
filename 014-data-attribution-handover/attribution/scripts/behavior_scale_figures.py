"""Generate the saved H200 stability and retrieval figures for the comparison run."""
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import get,run_path

D=run_path('behavior-scale-comparison')
S=run_path('behavior-scale-format-attribution')
R=run_path('behavior-scale-retrieval')

def main():
    stability=get(S/'stability.json')['results']
    colors={'full':'#2863a1','visible':'#2d847b','edge':'#dd9240','local':'#8f5fa7','action':'#b04446'}
    fig,axes=plt.subplots(1,2,figsize=(10,4.1),layout='constrained')
    for scope,color in colors.items():
        v=stability['warning_vs_strict/'+scope]['task_subset_cosine']
        sizes=sorted(map(int,v))
        axes[0].plot(sizes,[v[str(n)]['median'] for n in sizes],label=scope,color=color,marker='o')
    axes[0].axhline(0,color='#777',linewidth=.7)
    axes[0].set(xlabel='Tasks in each disjoint half',ylabel='Median gradient cosine',title='Accepted with warning vs strict JSON')
    axes[0].legend(fontsize=8,ncol=2)
    rows=list(csv.DictReader((R/'rank-review.csv').open()))
    for i,group in enumerate(['top','bottom','random']):
        values=[]
        for scope in colors:
            x=next(d for d in rows if d['query']==scope+'__python_heredoc__mean' and d['method']=='lorif'
                   and d['phenotype']=='python_heredoc' and d['group']==group)
            values.append(100*float(x['rate']))
        axes[1].bar([j+0.24*(i-1) for j in range(5)],values,width=.23,label=group,
                    color=['#2863a1','#dd9240','#999'][i])
    bg=next(d for d in rows if d['query']=='full__python_heredoc__mean' and d['method']=='lorif' and
            d['phenotype']=='python_heredoc' and d['group']=='corpus')
    axes[1].axhline(100*float(bg['rate']),color='#333',ls='--',label='corpus')
    axes[1].set(xticks=list(range(5)),xticklabels=list(colors),ylabel='Turns with Python heredoc (%)',
                title='H200 retrieval, 12 distinct sources per tail',ylim=(0,105))
    axes[1].legend(fontsize=8,ncol=2)
    fig.savefig(D/'stability-and-retrieval.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':main()
